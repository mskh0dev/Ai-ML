"""Train the transformer on one consumer GPU (tested shape: RTX 3050 4 GB).

CUDA is required: train.py has no CPU mode (it exits with an error if no GPU
is visible). Use `--synthetic` for a smoke test of the launch itself, not as a
CPU fallback.

  python train.py --preset micro --data data          # your real dataset
  python train.py --preset micro --synthetic          # smoke test, no data needed

The recipe is the point. Every default below is a decision that measurably lowers
validation loss at a fixed compute budget:

  AdamW/Muon split      hidden matrices on Muon, embeddings+norms on AdamW
  warmup + cosine decay to 10% of peak          (biggest single loss win vs constant LR)
  decoupled weight decay 0.1 on matrices only   (0.0 on norms/embeddings)
  gradient clipping 1.0 + z-loss                (no loss spikes, no restarts)
  bf16 autocast, fp16+GradScaler fallback       (2x throughput on Ampere)
  gradient accumulation                          (big effective batch, small VRAM)
  token packing, no padding                      (no wasted FLOPs on pad tokens)
  held-out val loss + bits-per-byte              (the only comparable numbers across tokenizers)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from model import ModelConfig, Muon, Transformer

# ----------------------------------------------------------------------------------
# Presets, sized to fit 4 GB of VRAM with room for the driver and the desktop.
# tokens/step = batch * seq_len * grad_accum
# ----------------------------------------------------------------------------------
PRESETS = {
    "nano": dict(dim=256, n_layers=6, n_heads=8, n_kv_heads=2, ffn_hidden=704,
                 seq_len=512, batch=8, grad_accum=8, lr=0.02, lr_adamw=1e-3),
    "micro": dict(dim=384, n_layers=8, n_heads=8, n_kv_heads=2, ffn_hidden=1152,
                  seq_len=512, batch=4, grad_accum=16, lr=0.02, lr_adamw=1e-3),
    "small": dict(dim=512, n_layers=10, n_heads=8, n_kv_heads=2, ffn_hidden=1408,
                  seq_len=512, batch=2, grad_accum=32, lr=0.02, lr_adamw=8e-4),
}


def lr_scale(step: int, warmup: int, max_steps: int, min_ratio: float = 0.1) -> float:
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    if step >= max_steps:
        return min_ratio
    t = (step - warmup) / max(1, max_steps - warmup)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * t))


def get_batch(arr: np.ndarray, batch: int, seq_len: int, device):
    n = len(arr)
    ix = np.random.randint(0, n - seq_len - 1, size=batch)
    x = np.stack([arr[i:i + seq_len] for i in ix]).astype(np.int64)
    y = np.stack([arr[i + 1:i + 1 + seq_len] for i in ix]).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


# embeddings (token and value), the head, and the 1-row trick gates belong on
# AdamW: orthogonalising an embedding table is meaningless, and the gates start at 0
_ADAMW_ONLY = ("emb", "lm_head", "ve_gate", "smear_gate", "skip_gate")


def build_param_groups(model: Transformer):
    """Muon gets the hidden 2-D matrices; everything else goes to AdamW."""
    muon, adamw_decay, adamw_no_decay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and not any(s in name for s in _ADAMW_ONLY):
            muon.append(p)
        elif p.ndim >= 2:
            adamw_decay.append(p)
        else:
            adamw_no_decay.append(p)
    return muon, adamw_decay, adamw_no_decay


def evaluate(model, val_batches, autocast_ctx):
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for x, y in val_batches:
            with autocast_ctx:
                loss, _ = model(x, y)
            total += loss.item() * x.numel()
            count += x.numel()
    model.train()
    return total / max(1, count)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=PRESETS, default="micro")
    ap.add_argument("--data", default="data", help="folder from prepare_data.py")
    ap.add_argument("--out", default="out")
    ap.add_argument("--synthetic", action="store_true", help="random tokens, no dataset needed")
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=None, help="micro-batch per forward")
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--vocab-size", type=int, default=None, help="synthetic mode only")
    ap.add_argument("--lr", type=float, default=None, help="Muon LR (hidden matrices)")
    ap.add_argument("--lr-adamw", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    ap.add_argument("--no-tricks", action="store_true",
                    help="disable the residual-stream tricks (A/B baseline; ignored on --resume)")
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--compile", action="store_true", help="torch.compile (Linux only)")
    args = ap.parse_args()

    preset = PRESETS[args.preset]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # GPU only, by design: a CPU run of a real training schedule is not a
    # useful measurement, so refuse instead of pretending it is
    if not torch.cuda.is_available():
        raise SystemExit(
            "[train] CUDA is required: this trainer has no CPU mode.\n"
            "        check `nvidia-smi`, and install the CUDA wheel if needed:\n"
            "        pip install torch --index-url https://download.pytorch.org/whl/cu124"
        )
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    batch = args.batch or preset["batch"]
    grad_accum = args.grad_accum or preset["grad_accum"]
    seq_len = args.seq_len or preset["seq_len"]
    lr_muon = args.lr if args.lr is not None else preset["lr"]
    lr_adamw = args.lr_adamw if args.lr_adamw is not None else preset["lr_adamw"]

    # ---- data -------------------------------------------------------------------
    if args.synthetic:
        vocab_size = args.vocab_size or 4096
        train_arr = np.random.randint(0, vocab_size, size=max(seq_len * 4096, 1 << 20), dtype=np.uint16)
        val_arr = np.random.randint(0, vocab_size, size=max(seq_len * 256, 1 << 16), dtype=np.uint16)
        bpt = 3.5
        print(f"[train] synthetic data: vocab={vocab_size} (loss will bottom out near ln({vocab_size})="
              f"{math.log(vocab_size):.2f})")
    else:
        data_dir = Path(args.data)
        meta_path = data_dir / "meta.json"
        if not meta_path.exists():
            raise SystemExit(f"{meta_path} missing - run prepare_data.py first (or use --synthetic)")
        meta = json.loads(meta_path.read_text())
        vocab_size = args.vocab_size or meta["vocab_size"]
        dtype = np.uint16 if meta["dtype"] == "uint16" else np.uint32
        train_arr = np.memmap(data_dir / "train.bin", dtype=dtype, mode="r")
        # a tiny corpus can leave val.bin empty, and an empty file cannot be mmapped
        val_path = data_dir / "val.bin"
        val_arr = np.memmap(val_path, dtype=dtype, mode="r") if val_path.stat().st_size else np.empty(0, dtype=dtype)
        bpt = meta.get("bytes_per_token", 1.0)
        print(f"[train] {len(train_arr):,} train tokens / {len(val_arr):,} val tokens "
              f"| vocab {vocab_size} | {bpt} bytes/token")

    if len(train_arr) <= seq_len + 2:
        raise SystemExit("training data is shorter than one sequence - add more text")

    # ---- model ------------------------------------------------------------------
    out = Path(args.out)
    resume_ckpt = None
    if args.resume and (out / "ckpt.pt").exists():
        resume_ckpt = torch.load(out / "ckpt.pt", map_location=device, weights_only=False)

    cfg = ModelConfig(
        vocab_size=int(vocab_size), n_layers=preset["n_layers"], dim=preset["dim"],
        n_heads=preset["n_heads"], n_kv_heads=preset["n_kv_heads"],
        ffn_hidden=preset["ffn_hidden"], seq_len=seq_len, tricks=not args.no_tricks,
    )
    if resume_ckpt is not None:
        # the checkpoint's architecture wins; --no-tricks is only for fresh runs
        cfg.tricks = "resid_lambdas" in resume_ckpt["model"]
        print(f"[train] resuming: {'tricks on' if cfg.tricks else 'plain baseline'} (from checkpoint)")
    model = Transformer(cfg).to(device)

    if args.dtype == "auto":
        # bf16 on Ampere and newer (the 3050 is sm_86), fp16 + GradScaler before that
        dtype_tag = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    else:
        dtype_tag = args.dtype
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype_tag]
    use_scaler = dtype_tag == "fp16"
    autocast_ctx = torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=dtype_tag != "fp32")
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)

    if args.compile:
        model = torch.compile(model)

    tokens_per_step = batch * seq_len * grad_accum
    print(f"[train] device={device} dtype={dtype_tag} params={model.n_params()/1e6:.2f}M "
          f"(non-embedding {model.n_params(non_embedding=True)/1e6:.2f}M) "
          f"| tricks={'on' if cfg.tricks else 'off'}")
    print(f"[train] batch={batch} x seq={seq_len} x accum={grad_accum} "
          f"= {tokens_per_step:,} tokens/step, {args.max_steps} steps "
          f"~ {tokens_per_step * args.max_steps/1e6:.0f}M tokens seen")

    # ---- optimizers -------------------------------------------------------------
    muon_params, adamw_decay, adamw_no_decay = build_param_groups(model)
    optimizers = []
    if args.optimizer == "adamw":
        adamw_decay = adamw_decay + muon_params
        muon_params = []
    if muon_params:
        optimizers.append(Muon(muon_params, lr=lr_muon, momentum=0.95, weight_decay=args.weight_decay))
    optimizers.append(torch.optim.AdamW([
        {"params": adamw_decay, "weight_decay": args.weight_decay},
        {"params": adamw_no_decay, "weight_decay": 0.0},
    ], lr=lr_adamw, betas=(0.9, 0.95), eps=1e-8))
    base_lrs = [g["lr"] for opt in optimizers for g in opt.param_groups]

    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "log.csv"
    step = 0
    best_val = float("inf")

    if resume_ckpt is not None:
        ckpt = resume_ckpt
        raw = model._orig_mod if hasattr(model, "_orig_mod") else model
        raw.load_state_dict(ckpt["model"])
        for opt, state in zip(optimizers, ckpt["optim"]):
            opt.load_state_dict(state)
        step = ckpt["step"]
        best_val = ckpt.get("best_val", best_val)
        torch.set_rng_state(ckpt["rng"])
        print(f"[train] resumed from step {step} (best val {best_val:.4f})")

    # fixed validation batches so eval numbers are comparable across the whole run
    eval_rng_state = np.random.get_state()
    np.random.seed(1234)
    val_arr_len = len(val_arr)
    val_batches = []
    if val_arr_len > seq_len + 2:
        vb = min(args.eval_batches, max(1, (val_arr_len - seq_len - 1) // batch))
        for _ in range(vb):
            val_batches.append(get_batch(val_arr, batch, seq_len, device))
    np.random.set_state(eval_rng_state)

    with open(log_path, "a", newline="") as fh:
        writer = csv.writer(fh)
        if fh.tell() == 0:
            writer.writerow(["step", "train_loss", "val_loss", "val_bpb", "lr_scale", "tokens", "tok_per_s"])

        t_start = time.time()
        tokens_done = 0
        running = []
        for step in range(step, args.max_steps):
            scale = lr_scale(step, args.warmup, args.max_steps, args.min_lr_ratio)
            # every param group keeps its own base lr, scaled by the same cosine factor
            k = 0
            for opt in optimizers:
                for g in opt.param_groups:
                    g["lr"] = base_lrs[k] * scale
                    k += 1

            optimizers_all = optimizers
            for _ in range(grad_accum):
                x, y = get_batch(train_arr, batch, seq_len, device)
                with autocast_ctx:
                    loss, _ = model(x, y)
                loss = loss / grad_accum
                scaler.scale(loss).backward()
                running.append(loss.item())
                tokens_done += x.numel()

            if args.grad_clip > 0:
                for opt in optimizers_all:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            for opt in optimizers_all:
                scaler.step(opt)
            scaler.update()
            for opt in optimizers_all:
                opt.zero_grad(set_to_none=True)

            if (step + 1) % args.log_every == 0:
                dt = time.time() - t_start
                tps = tokens_done / max(dt, 1e-9)
                train_loss = sum(running) / max(1, len(running))
                running.clear()
                msg = f"step {step+1:>6}/{args.max_steps} | loss {train_loss:.4f} | lr {scale:.3f} | {tps:,.0f} tok/s"
                if device.type == "cuda":
                    msg += f" | {torch.cuda.max_memory_allocated()/2**30:.2f} GB peak"
                    torch.cuda.reset_peak_memory_stats()
                print(msg, flush=True)

            if val_batches and (step + 1) % args.eval_every == 0:
                val_loss = evaluate(model, val_batches, autocast_ctx)
                val_bpb = val_loss / (bpt * math.log(2)) if bpt else float("nan")
                train_loss = sum(running) / max(1, len(running)) if running else float("nan")
                print(f"  -> val loss {val_loss:.4f} | {val_bpb:.4f} bits/byte | ppl {math.exp(val_loss):.2f}",
                      flush=True)
                writer.writerow([step + 1, f"{train_loss:.5f}", f"{val_loss:.5f}", f"{val_bpb:.5f}",
                                 f"{scale:.4f}", tokens_done, int(tokens_done / max(time.time() - t_start, 1e-9))])
                fh.flush()
                if val_loss < best_val:
                    best_val = val_loss
                    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
                    torch.save({"model": raw.state_dict(), "cfg": cfg.__dict__, "step": step + 1,
                                "val_loss": val_loss, "val_bpb": val_bpb, "meta": {"dtype": "uint16"}},
                               out / "best.pt")

            if (step + 1) % args.save_every == 0:
                raw = model._orig_mod if hasattr(model, "_orig_mod") else model
                torch.save({"model": raw.state_dict(), "optim": [o.state_dict() for o in optimizers],
                            "step": step + 1, "best_val": best_val, "cfg": cfg.__dict__,
                            "rng": torch.get_rng_state()}, out / "ckpt.pt")

    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    torch.save({"model": raw.state_dict(), "cfg": cfg.__dict__, "step": args.max_steps,
                "val_loss": best_val, "meta": {"dtype": "uint16"}}, out / "final.pt")
    print(f"[train] done. checkpoints in {out}/best.pt, {out}/final.pt")
    print(f"[train] sample: python sample.py --ckpt {out}/best.pt --prompt \"Once upon a time\"")


if __name__ == "__main__":
    main()
