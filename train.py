"""Train the transformer on one GPU, from 2 GB to 24 GB of VRAM.

CUDA is required: train.py has no CPU mode (it exits with an error if no GPU
is visible). `--synthetic` is a smoke test of the launch, not a CPU fallback.

  python train.py --data data                        # budget from the card
  python train.py --vram 4 --data data               # pretend the card has 4 GB
  python train.py --preset small --vram 8 --data data  # manual sizing
  python train.py --list-gpus                         # what this stack sees
  python train.py --bench --data data                 # 30 steps, tok/s only

Sizing: `--vram` is the budget (auto = the card's total VRAM, because Windows
reports far less free memory than the card has); the preset is
chosen from it (tiny 2, nano 3, micro 4, small 6, base 12, large 24 GB) and the
micro-batch grows with spare room. Every preset advances 32K tokens per step.
If a step still runs out of memory, the trainer halves the micro-batch and
doubles accumulation to keep tokens/step constant, then halves the sequence
length, and only then stops with a message. `--batch/--grad-accum/--seq-len/
--preset` always win over the budget.

TUI: `--tui auto|on|off` shows a live box with progress, loss sparkline, val
loss/BPB, tok/s, peak VRAM and ETA. auto = only when stdout is a terminal, so
a piped run keeps line-per-log output (`log.csv` is written either way).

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
import time
from pathlib import Path

import numpy as np
import torch

import gpu
import presets
from model import ModelConfig, Muon, Transformer, require_cuda, state_has_tricks
from tui import Dashboard, fmt_time

PRESETS = presets.PRESETS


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


def make_val_batches(val_arr: np.ndarray, batch: int, seq_len: int, n: int, device):
    """Fixed validation batches, deterministic, so evals stay comparable."""
    if len(val_arr) <= seq_len + 2:
        return []
    state = np.random.get_state()
    np.random.seed(1234)
    try:
        count = min(n, max(1, (len(val_arr) - seq_len - 1) // batch))
        return [get_batch(val_arr, batch, seq_len, device) for _ in range(count)]
    finally:
        np.random.set_state(state)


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


def optimizer_states_fit(saved: list[dict], optimizers) -> bool:
    """Whether saved optimizer state_dicts match the current optimizer list.

    `--resume` used to zip the two lists, so resuming a Muon run with
    `--optimizer adamw` (or the reverse) silently loaded one optimizer's moments
    into another's buffers. Optimizer ordering is derived from parameter names,
    so shapes are a sound structural check: same number of optimizers, same
    groups, same parameters per group.
    """
    if len(saved) != len(optimizers):
        return False
    for state, opt in zip(saved, optimizers):
        groups = state.get("param_groups", [])
        if len(groups) != len(opt.param_groups):
            return False
        for saved_group, live_group in zip(groups, opt.param_groups):
            if len(saved_group.get("params", [])) != len(live_group["params"]):
                return False
    return True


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


def evaluate_safe(model, val_batches, autocast_ctx):
    """Evaluate, dropping half the val batches per OOM; None when none fit."""
    batches = list(val_batches)
    while batches:
        try:
            return evaluate(model, batches, autocast_ctx)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            batches = batches[: len(batches) // 2]
    return None


def make_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=["auto", *PRESETS], default="auto",
                    help="model size; auto picks the largest that fits --vram")
    ap.add_argument("--vram", default="auto",
                    help="VRAM budget in GB for the preset/batch sizing, or auto "
                         "(the card's total VRAM)")
    ap.add_argument("--gpu", type=int, default=0, help="CUDA device index (--list-gpus)")
    ap.add_argument("--list-gpus", action="store_true", help="print the GPUs and exit")
    ap.add_argument("--bench", action="store_true",
                    help="run 30 steps and print tokens/s and peak VRAM, save nothing")
    ap.add_argument("--tui", choices=["auto", "on", "off"], default="auto",
                    help="live dashboard; auto = on when stdout is a terminal")
    ap.add_argument("--data", default="data", help="folder from prepare_data.py")
    ap.add_argument("--out", default="out")
    ap.add_argument("--synthetic", action="store_true", help="random tokens, no dataset needed")
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--epochs", type=float, default=0.0,
                    help="set --max-steps from this many passes over data/ (0 = off; "
                         "the same step count means a different amount of data on every "
                         "preset)")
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
    return ap


def main() -> None:
    args = make_arg_parser().parse_args()

    # GPU only, by design: a CPU run of a real training schedule is not a
    # useful measurement, so refuse instead of pretending it is
    require_cuda("train")
    if args.list_gpus:
        for info in gpu.list_gpus():
            print(info.summary())
            print(info.detail())
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device = gpu.pick_device(args.gpu)
    info = gpu.describe(args.gpu)
    budget = gpu.vram_budget(info, args.vram)
    preset_name = presets.choose(budget) if args.preset == "auto" else args.preset
    preset = PRESETS[preset_name]
    sizing = presets.fit(preset_name, budget, seq_len=args.seq_len,
                         batch=args.batch, grad_accum=args.grad_accum)
    seq_len, batch, grad_accum = sizing["seq_len"], sizing["batch"], sizing["grad_accum"]
    tokens_per_step = sizing["tokens_per_step"]
    lr_muon = args.lr if args.lr is not None else preset["lr"]
    lr_adamw = args.lr_adamw if args.lr_adamw is not None else preset["lr_adamw"]

    dtype_tag = gpu.dtype_tag(info, args.dtype)
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype_tag]
    use_scaler = dtype_tag == "fp16"
    autocast_ctx = torch.autocast(device_type=device.type, dtype=amp_dtype,
                                  enabled=dtype_tag != "fp32")
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)

    dashboard = Dashboard(mode=args.tui)
    dashboard.start(f"{preset_name} · {args.out}",
                    f"{info.summary()} · vram<={budget:.1f} GB · {dtype_tag}")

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

    if args.bench:
        max_steps = 30
    elif args.epochs > 0:
        if args.synthetic:
            raise SystemExit("--epochs needs --data: it counts the tokens in data/")
        max_steps = presets.steps_for(len(train_arr), tokens_per_step, args.epochs)
        print(f"[train] --epochs {args.epochs:g} over {len(train_arr):,} tokens "
              f"-> {max_steps} steps")
    else:
        max_steps = args.max_steps
    eval_every = 0 if args.bench else args.eval_every
    save_every = 0 if args.bench else args.save_every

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
        cfg.tricks = state_has_tricks(resume_ckpt["model"])
        print(f"[train] resuming: {'tricks on' if cfg.tricks else 'plain baseline'} (from checkpoint)")
    model = Transformer(cfg).to(device)

    if args.compile:
        model = torch.compile(model)

    print(f"[train] device={device} dtype={dtype_tag} params={model.n_params()/1e6:.2f}M "
          f"(non-embedding {model.n_params(non_embedding=True)/1e6:.2f}M) "
          f"| tricks={'on' if cfg.tricks else 'off'}")
    print(f"[train] preset={preset_name} ({presets.describe(preset_name)}) "
          f"| budget {budget:.1f} GB")
    print(f"[train] batch={batch} x seq={seq_len} x accum={grad_accum} "
          f"= {tokens_per_step:,} tokens/step, {max_steps} steps "
          f"~ {tokens_per_step * max_steps/1e6:.0f}M tokens seen")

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
        saved_opts = ckpt.get("optim") or []
        if not optimizer_states_fit(saved_opts, optimizers):
            raise SystemExit(
                f"[train] {out}/ckpt.pt was saved with a different optimizer setup "
                f"({len(saved_opts)} optimizer state(s), {len(optimizers)} now).\n"
                "        resume with the same --optimizer and --no-tricks, or start a fresh run")
        for opt, state in zip(optimizers, saved_opts):
            opt.load_state_dict(state)
        step = ckpt["step"]
        best_val = ckpt.get("best_val", best_val)
        torch.set_rng_state(ckpt["rng"])
        print(f"[train] resumed from step {step} (best val {best_val:.4f})")

    val_batches = make_val_batches(val_arr, batch, seq_len, args.eval_batches, device)

    oom_rescues = 0
    t_start = time.time()
    tokens_done = 0
    step_start = step
    running = []
    last = dict(val_loss=None, val_bpb=None, ppl=None)

    with open(log_path, "a", newline="") as fh:
        writer = csv.writer(fh)
        if fh.tell() == 0:
            writer.writerow(["step", "train_loss", "val_loss", "val_bpb", "lr_scale", "tokens", "tok_per_s"])

        for step in range(step, max_steps):
            scale = lr_scale(step, args.warmup, max_steps, args.min_lr_ratio)
            # every param group keeps its own base lr, scaled by the same cosine factor
            k = 0
            for opt in optimizers:
                for g in opt.param_groups:
                    g["lr"] = base_lrs[k] * scale
                    k += 1

            while True:
                try:
                    for _ in range(grad_accum):
                        x, y = get_batch(train_arr, batch, seq_len, device)
                        with autocast_ctx:
                            loss, _ = model(x, y)
                        (loss / grad_accum).backward()
                        running.append(loss.item())
                        tokens_done += x.numel()
                        del x, y, loss

                    if args.grad_clip > 0:
                        for opt in optimizers:
                            scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    for opt in optimizers:
                        scaler.step(opt)
                    scaler.update()
                    for opt in optimizers:
                        opt.zero_grad(set_to_none=True)
                    break
                except torch.cuda.OutOfMemoryError:
                    # a partial accumulation has partial gradients: throw them away,
                    # shrink the micro-batch, and keep tokens/step constant
                    torch.cuda.empty_cache()
                    for opt in optimizers:
                        opt.zero_grad(set_to_none=True)
                    running.clear()
                    old = (batch, seq_len, grad_accum)
                    try:
                        batch, seq_len, grad_accum = presets.shrink(batch, seq_len, tokens_per_step)
                    except ValueError as exc:
                        raise SystemExit(
                            f"[train] {exc} under a {budget:.1f} GB budget: the model does not fit.\n"
                            f"        use a smaller --preset, or lower --vram so a smaller one is picked")
                    tokens_per_step = batch * seq_len * grad_accum
                    oom_rescues += 1
                    val_batches = make_val_batches(val_arr, batch, seq_len, args.eval_batches, device)
                    print(f"[train] out of VRAM: batch/seq/accum {old} -> "
                          f"{(batch, seq_len, grad_accum)}, still {tokens_per_step:,} tokens/step",
                          flush=True)

            elapsed = time.time() - t_start
            tps = tokens_done / max(elapsed, 1e-9)
            step_loss = sum(running) / max(1, len(running))
            if running:
                running.clear()
            peak_gb = torch.cuda.max_memory_allocated() / 2**30
            done = step + 1 - step_start
            eta = (max_steps - step - 1) * (elapsed / max(1, done))

            lr_now = base_lrs[0] * scale  # the actual Muon LR, not the schedule factor
            if dashboard.on:
                dashboard.update(dict(
                    step=step + 1, max_steps=max_steps, loss=step_loss, lr=lr_now,
                    tok_per_s=tps, peak_gb=peak_gb, tokens=tokens_done, eta=eta,
                    oom_rescues=oom_rescues, **last,
                ))
            elif (step + 1) % args.log_every == 0:
                print(f"step {step+1:>6}/{max_steps} | loss {step_loss:.4f} | "
                      f"lr {lr_now:.2e} (x{scale:.3f}) | "
                      f"{tps:,.0f} tok/s | {peak_gb:.2f} GB peak", flush=True)

            if eval_every and val_batches and (step + 1) % eval_every == 0:
                val_loss = evaluate_safe(model, val_batches, autocast_ctx)
                if val_loss is None:
                    print("  -> skipped eval: the validation batches do not fit in VRAM", flush=True)
                    continue
                val_bpb = val_loss / (bpt * math.log(2)) if bpt else float("nan")
                last = dict(val_loss=val_loss, val_bpb=val_bpb, ppl=math.exp(val_loss))
                print(f"  -> val loss {val_loss:.4f} | {val_bpb:.4f} bits/byte | ppl {math.exp(val_loss):.2f}",
                      flush=True)
                if dashboard.on:
                    dashboard.update(dict(
                        step=step + 1, max_steps=max_steps, loss=step_loss, lr=lr_now,
                        tok_per_s=tps, peak_gb=peak_gb, tokens=tokens_done, eta=eta,
                        oom_rescues=oom_rescues, **last,
                    ))
                writer.writerow([step + 1, f"{step_loss:.5f}", f"{val_loss:.5f}", f"{val_bpb:.5f}",
                                 f"{scale:.4f}", tokens_done, int(tps)])
                fh.flush()
                if val_loss < best_val:
                    best_val = val_loss
                    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
                    torch.save({"model": raw.state_dict(), "cfg": cfg.__dict__, "step": step + 1,
                                "val_loss": val_loss, "val_bpb": val_bpb, "meta": {"dtype": "uint16"}},
                               out / "best.pt")
                    torch.cuda.reset_peak_memory_stats()

            if save_every and (step + 1) % save_every == 0:
                raw = model._orig_mod if hasattr(model, "_orig_mod") else model
                torch.save({"model": raw.state_dict(), "optim": [o.state_dict() for o in optimizers],
                            "step": step + 1, "best_val": best_val, "cfg": cfg.__dict__,
                            "rng": torch.get_rng_state()}, out / "ckpt.pt")

    dashboard.close()

    elapsed = time.time() - t_start
    tps = tokens_done / max(elapsed, 1e-9)
    if args.bench:
        peak_gb = torch.cuda.max_memory_allocated() / 2**30
        print(f"[bench] {tps:,.0f} tok/s over {tokens_done:,} tokens in {fmt_time(elapsed)} | "
              f"{peak_gb:.2f} GB peak | batch {batch} x seq {seq_len} x accum {grad_accum} | "
              f"oom rescues {oom_rescues}")
        print(f"[bench] preset={preset_name} {presets.describe(preset_name)} "
              f"| budget {budget:.1f} GB of {info.total_gb:.1f} GB")
        return

    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    torch.save({"model": raw.state_dict(), "cfg": cfg.__dict__, "step": max_steps,
                "val_loss": best_val, "meta": {"dtype": "uint16"}}, out / "final.pt")
    print(f"[train] {tps:,.0f} tok/s average | oom rescues {oom_rescues} "
          f"| checkpoints in {out}/best.pt, {out}/final.pt")
    print(f"[train] sample: python sample.py --ckpt {out}/best.pt --prompt \"Once upon a time\"")


if __name__ == "__main__":
    main()
