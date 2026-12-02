"""Post-training: the Fable-5.2-shaped second half of the recipe.

Anthropic's published method (Constitutional AI, 2022, still the shape of it in the
Fable 5.2 system card) has two stages after pretraining:

  1. Supervised: sample answers, have the model critique and revise them against a
     written constitution, then fine-tune on the revisions.
  2. Preference: have a model judge pairs of answers against a constitution principle
     ("which is more honest?"), then optimise against those preferences.

Stage 2 was PPO+RLAIF at their scale. On 4 GB you do the same thing with **DPO**:
no reward model, no value head, no rollouts — one forward pass through a frozen copy
of the starting model, and a loss that is mathematically the same preference objective.

  # stage 1
  python posttrain.py sft --data data --init out/best.pt \
      --train examples/posttrain_sft.jsonl --out out/sft --steps 300

  # stage 2, starting from the SFT model
  python posttrain.py dpo --data data --init out/sft/best.pt \
      --train examples/posttrain_dpo.jsonl --out out/dpo --steps 200

Data formats (JSONL, one object per line):
  sft: {"prompt": "...", "response": "..."}          or {"text": "..."}
  dpo: {"prompt": "...", "chosen": "...", "rejected": "..."}

Loss is computed on the response tokens only; prompt tokens are masked, which is what
makes this instruction-following rather than more pretraining.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F

import gpu
from model import ModelConfig, Transformer, require_cuda


class Tok:
    def __init__(self, data_dir: str) -> None:
        path = Path(data_dir) / "tokenizer.json"
        self.mode = "bpe" if path.exists() else "bytes"
        if self.mode == "bpe":
            from tokenizers import Tokenizer
            self.tk = Tokenizer.from_file(str(path))
            self.eos = self.tk.token_to_id("<|endoftext|>")
        else:
            self.tk, self.eos = None, 256

    def encode(self, text: str):
        if self.mode == "bpe":
            return self.tk.encode(text, add_special_tokens=False).ids
        return list(text.encode("utf-8", errors="replace"))


def read_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"{path} is empty")
    return rows


def build_sft(row: dict, tok: Tok, max_len: int):
    if "text" in row:
        prompt, response = "", row["text"]
    elif "messages" in row:
        # chat-style: everything except the final assistant turn is the prompt
        msgs = row["messages"]
        prompt = "".join(m["content"] for m in msgs[:-1])
        response = msgs[-1]["content"]
    else:
        prompt, response = row.get("prompt", ""), row["response"]
    p = tok.encode(prompt)
    r = tok.encode(response) + [tok.eos]
    r = r[:max_len]
    budget = max_len - len(r)
    if budget <= 0:
        p = []
    else:
        p = p[-budget:]  # keep the end of a long prompt
    return p + r, [-1] * len(p) + r


def build_dpo(row: dict, tok: Tok, max_len: int):
    p = tok.encode(row.get("prompt", ""))
    out = []
    for key in ("chosen", "rejected"):
        r = tok.encode(row[key]) + [tok.eos]
        budget = max(1, max_len - len(p))
        r = r[:budget]
        out.append((p + r, [-1] * len(p) + r))
    return out[0], out[1]


def collate(examples, pad_id: int, device):
    length = max(len(ids) for ids, _ in examples)
    ids = torch.full((len(examples), length), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), length), -1, dtype=torch.long)
    for i, (x, y) in enumerate(examples):
        ids[i, :len(x)] = torch.tensor(x, dtype=torch.long)
        labels[i, :len(y)] = torch.tensor(y, dtype=torch.long)
    return ids.to(device), labels.to(device)


def seq_logprob(model, ids, labels):
    """Sum of log p(token) over the non-masked (response) positions."""
    _, logits = model(ids)
    logits = logits[:, :-1].float()
    target = ids[:, 1:]
    mask = labels[:, 1:] != -1
    logp = F.log_softmax(logits, dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return (logp * mask).sum(-1)


def holdout(rows: list[dict], frac: float) -> tuple[list[dict], list[dict]]:
    """Deterministic (val, train) split: the first rows, never shuffled.

    `frac <= 0` means "no validation", and a corpus under 5 examples has no
    held-out split either. The previous `max(1, ...)` turned `--eval-frac 0`
    into a one-example validation set, which is not what it says.
    """
    if frac <= 0 or len(rows) < 5:
        return [], list(rows)
    n_val = min(len(rows) - 1, max(1, int(len(rows) * frac)))
    return list(rows[:n_val]), list(rows[n_val:])


def is_better(mode: str, score: float, best: float) -> bool:
    """SFT minimises validation loss; DPO maximises preference accuracy."""
    return score < best if mode == "sft" else score > best


def batches(rows, batch, shuffle=True):
    order = list(range(len(rows)))
    if shuffle:
        random.shuffle(order)
    # include the final partial chunk: a val split smaller than one batch must
    # still be evaluated, not silently skipped
    for i in range(0, len(order), batch):
        yield [rows[j] for j in order[i:i + batch]]


def make_optimizer(model, lr: float, weight_decay: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 or "tok_emb" in name else decay).append(p)
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=lr, betas=(0.9, 0.95), eps=1e-8)


def lr_at(step, total, warmup, base, min_ratio=0.1):
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    t = (step - warmup) / max(1, total - warmup)
    return base * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sft", "dpo"])
    ap.add_argument("--data", default="data", help="dir with tokenizer.json (and meta.json)")
    ap.add_argument("--init", default="out/best.pt", help="checkpoint to start from")
    ap.add_argument("--train", required=True, help="jsonl file")
    ap.add_argument("--out", default="out/post")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=None, help="default: 1e-4 sft, 5e-5 dpo")
    ap.add_argument("--beta", type=float, default=0.1, help="DPO strength (0.1 typical)")
    ap.add_argument("--weight-decay", type=float, default=0.0,
                    help="0 is deliberate: post-training should not reshape weights much")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-frac", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # post-training is training: GPU only, same as train.py
    require_cuda("post")
    device = gpu.pick_device(args.gpu)
    print(f"[post] {gpu.describe(args.gpu).summary()}")
    tok = Tok(args.data)

    lr = args.lr if args.lr is not None else (1e-4 if args.mode == "sft" else 5e-5)

    ckpt = torch.load(args.init, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["cfg"])
    model = Transformer(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    ref = None
    if args.mode == "dpo":
        ref = copy.deepcopy(model).eval()
        for p in ref.parameters():
            p.requires_grad_(False)

    # bf16 where the GPU supports it, otherwise plain fp32: fp16 here would
    # need a GradScaler, which post-training does not use
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else None
    autocast = torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None)

    rows = read_jsonl(args.train)
    val_rows, train_rows = holdout(rows, args.eval_frac)

    builder = build_sft if args.mode == "sft" else build_dpo
    def prep(row):
        if args.mode == "sft":
            return builder(row, tok, args.max_len)
        a, b = builder(row, tok, args.max_len)
        return (a, b)

    print(f"[post] {args.mode}: {len(train_rows)} train / {len(val_rows)} val examples, "
          f"{model.n_params()/1e6:.2f}M params, device={device}")
    if len(train_rows) < 50:
        print("[post] warning: under ~50 examples the model will memorise them; "
              "expect perfect train loss and no generalisation")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    opt = make_optimizer(model, lr, args.weight_decay)
    # SFT keeps the lowest val loss, DPO the highest preference accuracy; the
    # old single -inf start made every SFT eval look better than the last one
    best = float("inf") if args.mode == "sft" else float("-inf")
    step = 0

    def evaluate(rows_eval):
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for chunk in batches(rows_eval, args.batch, shuffle=False):
                if args.mode == "sft":
                    ex = [prep(r) for r in chunk]
                    ids, labels = collate(ex, tok.eos, device)
                    with autocast:
                        _, logits = model(ids)
                    loss = F.cross_entropy(logits[:, :-1].transpose(1, 2).float(),
                                           labels[:, 1:], ignore_index=-1)
                    tot += loss.item() * ids.numel()
                    n += ids.numel()
                    # implicit-reward accuracy is meaningless for sft; report loss
                else:
                    ex = [prep(r) for r in chunk]
                    cc, rr = collate([e[0] for e in ex], tok.eos, device), collate([e[1] for e in ex], tok.eos, device)
                    with autocast:
                        pc = seq_logprob(model, *cc)
                        pr = seq_logprob(model, *rr)
                        rc = seq_logprob(ref, *cc)
                        rr_ = seq_logprob(ref, *rr)
                    margin = (pc - rc) - (pr - rr_)
                    tot += (margin > 0).float().sum().item()
                    n += margin.numel()
        model.train()
        return tot / max(1, n)

    for step in range(args.steps):
        scale = lr_at(step, args.steps, args.warmup, lr)
        for g in opt.param_groups:
            g["lr"] = scale

        step_loss, n_chunks = 0.0, 0
        for chunk in batches(train_rows, args.batch):
            n_chunks += 1
            ex = [prep(r) for r in chunk]
            if args.mode == "sft":
                ids, labels = collate(ex, tok.eos, device)
                with autocast:
                    _, logits = model(ids)
                loss = F.cross_entropy(logits[:, :-1].transpose(1, 2).float(),
                                       labels[:, 1:], ignore_index=-1)
            else:
                (cid, clab), (rid, rlab) = collate([e[0] for e in ex], tok.eos, device), \
                                           collate([e[1] for e in ex], tok.eos, device)
                with autocast:
                    pc = seq_logprob(model, cid, clab)
                    pr = seq_logprob(model, rid, rlab)
                    with torch.no_grad():
                        rc = seq_logprob(ref, cid, clab)
                        rr_ = seq_logprob(ref, rid, rlab)
                    margin = args.beta * ((pc - rc) - (pr - rr_))
                    loss = -F.logsigmoid(margin).mean()
                    acc = (margin > 0).float().mean().item()

            (loss / args.grad_accum).backward()
            step_loss += loss.item()
            opt.step()
            opt.zero_grad(set_to_none=True)

        if (step + 1) % args.log_every == 0:
            msg = f"step {step+1:>5}/{args.steps} | loss {step_loss/max(1, n_chunks):.4f} | lr {scale:.2e}"
            if args.mode == "dpo":
                msg += f" | pref acc {acc:.2f}"
            print(msg, flush=True)

        if val_rows and (step + 1) % args.eval_every == 0:
            score = evaluate(val_rows)
            if args.mode == "sft":
                print(f"  -> val loss {score:.4f}", flush=True)
            else:
                print(f"  -> val preference accuracy {score:.3f}", flush=True)
            if is_better(args.mode, score, best):
                best = score
                torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "step": step + 1,
                            "val_loss": best if args.mode == "sft" else None}, out / "best.pt")

        if (step + 1) % args.save_every == 0:
            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "step": step + 1},
                       out / "ckpt.pt")

    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "step": args.steps}, out / "final.pt")
    if not (out / "best.pt").exists():
        torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "step": args.steps}, out / "best.pt")
    print(f"[post] done -> {out}/best.pt")
    print(f"[post] sample: python sample.py --ckpt {out}/best.pt --data {args.data} --prompt '...'")


if __name__ == "__main__":
    main()
