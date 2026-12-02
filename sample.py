"""Generate text from a checkpoint.

  python sample.py --ckpt out/best.pt --data data --prompt "The quick brown fox" --tokens 200
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from model import ModelConfig, Transformer, state_has_tricks


def load_tokenizer(data_dir: Path):
    path = data_dir / "tokenizer.json"
    if path.exists():
        try:
            from tokenizers import Tokenizer
            return "bpe", Tokenizer.from_file(str(path))
        except ImportError:
            print("[sample] `tokenizers` not installed; decoding as raw bytes (text will look broken)")
    return "bytes", None


def encode(mode, tok, text: str, eos_id: int = 256):
    if mode == "bpe":
        return tok.encode(text, add_special_tokens=False).ids
    return list(text.encode("utf-8", errors="replace"))


def decode(mode, tok, ids):
    if mode == "bpe":
        return tok.decode(ids)
    return bytes([i for i in ids if 0 <= i < 256]).decode("utf-8", errors="replace")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/best.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=1.0,
                    help="nucleus sampling: keep the smallest set of tokens whose "
                         "probability reaches this (1.0 = off)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    # a checkpoint that predates the residual-stream tricks has no resid_lambdas:
    # build the plain baseline for it, otherwise the trick parameters would be
    # randomly initialised and silently change the model
    ckpt["cfg"]["tricks"] = state_has_tricks(ckpt["model"])
    cfg = ModelConfig(**ckpt["cfg"])
    model = Transformer(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    mode, tok = load_tokenizer(Path(args.data))
    eos_id = 256 if mode == "bytes" else tok.token_to_id("<|endoftext|>")
    # prepare_data.py records the EOS id it actually trained on; a tokenizer built
    # elsewhere (or a fine-tuned vocab) can disagree with the default guess
    meta_path = Path(args.data) / "meta.json"
    if meta_path.exists():
        try:
            eos_id = int(json.loads(meta_path.read_text()).get("eos_id", eos_id))
        except (ValueError, TypeError):
            pass
    if eos_id is None:
        raise SystemExit("[sample] this tokenizer has no <|endoftext|> token: "
                         "rebuild data/ with prepare_data.py")

    ids = encode(mode, tok, args.prompt, eos_id) or [eos_id]
    prompt_len = len(ids)
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    with torch.no_grad():
        out = model.generate(idx, args.tokens, temperature=args.temperature,
                             top_k=args.top_k, top_p=args.top_p)

    gen = out[0, prompt_len:].tolist()
    print("-" * 70)
    print(decode(mode, tok, gen))
    print("-" * 70)
    if ckpt.get("val_loss") is not None:
        print(f"checkpoint val loss {ckpt['val_loss']:.4f}")


if __name__ == "__main__":
    main()
