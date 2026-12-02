"""Model presets and the VRAM budgeting maths.

Each preset is a model size plus the micro-batch that trains it on the VRAM it
says on the tin (`vram`, in GB). The rule that ties the family together is
`TOKENS_PER_STEP`: every preset advances by 32K tokens per optimiser step, so
the learning-rate schedule, the warmup and the "tokens seen" column mean the
same thing at 2 GB and at 24 GB, and a run can be rescale mid-flight when a
step runs out of memory without changing its shape.

    python presets.py      # the sizing table for 2..48 GB budgets
"""

from __future__ import annotations

# tokens advanced per optimiser step, held constant across every preset
TOKENS_PER_STEP = 32_768

# Ordered from the smallest card up; `choose` takes the last one whose `vram`
# fits the budget. `batch` is the micro-batch (per forward pass), `grad_accum`
# the number of forward passes per optimiser step.
PRESETS = {
    "tiny": dict(vram=2, dim=192, n_layers=4, n_heads=6, n_kv_heads=2,
                 ffn_hidden=512, seq_len=256, batch=8, grad_accum=16,
                 lr=0.02, lr_adamw=1e-3, params="1.8M"),
    "nano": dict(vram=3, dim=256, n_layers=6, n_heads=8, n_kv_heads=2,
                 ffn_hidden=704, seq_len=512, batch=8, grad_accum=8,
                 lr=0.02, lr_adamw=1e-3, params="4.5M"),
    "micro": dict(vram=4, dim=384, n_layers=8, n_heads=8, n_kv_heads=2,
                  ffn_hidden=1152, seq_len=512, batch=4, grad_accum=16,
                  lr=0.02, lr_adamw=1e-3, params="15M"),
    "small": dict(vram=6, dim=512, n_layers=10, n_heads=8, n_kv_heads=2,
                  ffn_hidden=1408, seq_len=512, batch=2, grad_accum=32,
                  lr=0.02, lr_adamw=8e-4, params="38M"),
    "base": dict(vram=12, dim=768, n_layers=12, n_heads=12, n_kv_heads=4,
                 ffn_hidden=2048, seq_len=512, batch=4, grad_accum=16,
                 lr=0.01, lr_adamw=6e-4, params="88M"),
    "large": dict(vram=24, dim=1024, n_layers=16, n_heads=16, n_kv_heads=8,
                  ffn_hidden=2816, seq_len=512, batch=2, grad_accum=32,
                  lr=0.01, lr_adamw=4e-4, params="220M"),
}


def choose(vram_gb: float) -> str:
    """The largest preset that fits a VRAM budget (at least `tiny`).

    A 100 MB tolerance because cards round down (a "4 GB" RTX 3050 reports 3.98
    GiB in some drivers), and losing a whole preset to rounding would be silly.
    """
    name = "tiny"
    for candidate, preset in PRESETS.items():
        if vram_gb + 0.1 >= preset["vram"]:
            name = candidate
    return name


def accum_for(batch: int, seq_len: int, tokens: int = TOKENS_PER_STEP) -> int:
    """Grad accumulation that keeps `tokens` per step for this micro-batch."""
    return max(1, -(-tokens // max(1, batch * seq_len)))


def fit(preset_name: str, vram_gb: float, seq_len: int | None = None,
        batch: int | None = None, grad_accum: int | None = None) -> dict:
    """Sizing for one preset under one VRAM budget.

    A budget larger than the preset needs grows the micro-batch (better GPU
    utilisation) and shrinks accumulation, so tokens/step stays constant. A
    budget smaller than the preset needs does *not* shrink it: the preset's own
    micro-batch is the sensible starting point, and a real out-of-memory step is
    handled by the trainer's rescue (which halves the batch for that run).
    Explicit `seq_len`, `batch` and `grad_accum` always win; an explicit batch
    still gets an accumulation that keeps the tokens/step constant.
    """
    preset = PRESETS[preset_name]
    seq = int(seq_len or preset["seq_len"])
    if batch is None:
        ratio = max(1.0, vram_gb / preset["vram"])
        batch = max(1, round(preset["batch"] * min(ratio, 4.0)))
    batch = int(batch)
    if grad_accum is None:
        grad_accum = accum_for(batch, seq)
    grad_accum = max(1, int(grad_accum))
    return dict(seq_len=seq, batch=batch, grad_accum=grad_accum,
                tokens_per_step=batch * seq * grad_accum)


def shrink(batch: int, seq_len: int, tokens_per_step: int) -> tuple[int, int, int]:
    """One OOM rescue step: halve the micro-batch, then the sequence length.

    Returns (batch, seq_len, grad_accum) with tokens/step preserved. Raises
    `ValueError` when there is nothing left to shrink, which means the model
    itself does not fit the budget.
    """
    if batch > 1:
        batch = max(1, batch // 2)
    elif seq_len > 64:
        seq_len = max(64, seq_len // 2)
    else:
        raise ValueError("out of VRAM at batch=1, seq_len=64")
    return batch, seq_len, accum_for(batch, seq_len, tokens_per_step)


def steps_for(train_tokens: int, tokens_per_step: int, epochs: float = 1.0) -> int:
    """Optimiser steps for N epochs over `train_tokens`.

    `train.py --epochs` uses this so a run is measured in passes over the data
    rather than in a hard-coded step count that means something different on
    every preset.
    """
    if tokens_per_step <= 0:
        raise ValueError("tokens_per_step must be positive")
    return max(1, int(round(epochs * train_tokens / tokens_per_step)))


def describe(preset_name: str) -> str:
    preset = PRESETS[preset_name]
    return (f"{preset['dim']}d x {preset['n_layers']}L ({preset['params']} params, "
            f"{preset['n_heads']} heads / {preset['n_kv_heads']} kv, "
            f"{preset['vram']} GB)")


if __name__ == "__main__":
    print(f"tokens/step is held at {TOKENS_PER_STEP:,} for every preset\n")
    header = f"{'budget':>7}  {'preset':<6} {'micro-batch':>12}  {'seq':>4}  {'accum':>5}  {'tok/step':>9}  model"
    print(header)
    print("-" * len(header))
    for gb in (2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 48):
        name = choose(gb)
        sizing = fit(name, gb)
        print(f"{gb:>4} GB  {name:<6} {sizing['batch']:>12}  {sizing['seq_len']:>4}  "
              f"{sizing['grad_accum']:>5}  {sizing['tokens_per_step']:>9,}  "
              f"{PRESETS[name]['params']} params")
