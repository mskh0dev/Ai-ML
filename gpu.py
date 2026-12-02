"""GPU discovery, VRAM budget and dtype selection.

This is the only module that talks to the hardware, so `train.py` stays about
training. `describe()` is a snapshot of one card (name, VRAM, compute capability,
bf16 support, which scaled_dot_product_attention backends are compiled in) and is
what the TUI header and the startup line show.

    python gpu.py            # every CUDA device this stack can see
    python gpu.py --index 1  # one device, in detail

Nothing here fails on a machine without CUDA: `available()` returns False and
`list_gpus()` returns an empty list. `require_cuda()` in model.py is what turns
that into the training refusal.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import torch


@dataclass
class GpuInfo:
    index: int
    name: str
    total_gb: float
    free_gb: float
    cc: str
    bf16: bool
    sdpa: str
    torch: str
    cuda: str

    def summary(self) -> str:
        """One line, for the startup print and the TUI header."""
        used = f"{self.free_gb:.1f} GB free of {self.total_gb:.1f} GB"
        return (f"GPU {self.index}: {self.name} ({used}, {self.cc}, "
                f"{'bf16' if self.bf16 else 'fp16 only'})")

    def detail(self) -> str:
        return "\n".join([
            f"  index          {self.index}",
            f"  name           {self.name}",
            f"  memory         {self.total_gb:.2f} GB total, {self.free_gb:.2f} GB free",
            f"  compute        {self.cc}",
            f"  bf16           {'yes' if self.bf16 else 'no (fp16 + GradScaler)'}",
            f"  attention      {self.sdpa}",
            f"  torch          {self.torch} (CUDA {self.cuda})",
        ])


def available() -> bool:
    return torch.cuda.is_available()


def count() -> int:
    return torch.cuda.device_count() if available() else 0


def _sdpa_backends() -> str:
    names = []
    for label, enabled in (
        ("flash", torch.backends.cuda.flash_sdp_enabled),
        ("mem-efficient", torch.backends.cuda.mem_efficient_sdp_enabled),
        ("math", torch.backends.cuda.math_sdp_enabled),
    ):
        try:
            if enabled():
                names.append(label)
        except Exception:
            pass
    return ", ".join(names) or "unknown"


def describe(index: int = 0) -> GpuInfo:
    """Everything this stack knows about one device."""
    props = torch.cuda.get_device_properties(index)
    try:
        free, total = torch.cuda.mem_get_info(index)
    except Exception:
        free = total = props.total_memory
    major, minor = torch.cuda.get_device_capability(index)
    return GpuInfo(
        index=index,
        name=props.name.strip(),
        total_gb=total / 2**30,
        free_gb=free / 2**30,
        cc=f"sm_{major}{minor}",
        bf16=bool(torch.cuda.is_bf16_supported()),
        sdpa=_sdpa_backends(),
        torch=torch.__version__,
        cuda=str(torch.version.cuda),
    )


def list_gpus() -> list[GpuInfo]:
    return [describe(i) for i in range(count())]


def pick_device(index: int | None = None) -> torch.device:
    """Select `cuda:<index>` (default 0) and make it the current device."""
    if not available():
        raise SystemExit("[gpu] no CUDA device: run train.py only on the GPU")
    idx = 0 if index is None else index
    if idx < 0 or idx >= count():
        raise SystemExit(f"[gpu] CUDA device {idx} does not exist (found {count()})")
    torch.cuda.set_device(idx)
    return torch.device(f"cuda:{idx}")


def vram_budget(info: GpuInfo, spec: str | float | None = "auto") -> float:
    """Turn `--vram auto|N` into a budget in GB.

    `auto` is the card's *total* VRAM, not its free memory. Windows/WDDM always
    reports less free memory than the card has (on a 4 GB laptop 3050: 3.2 GB),
    and the presets are already sized with room for the driver and the desktop --
    `micro` peaks under 1 GB of a 4 GB card. Budgeting from `free` would silently
    drop a 4 GB card to the 3x smaller `nano` preset. If something else really is
    holding VRAM, the trainer's out-of-memory rescue handles it.

    An explicit number lets you train under a lower ceiling on purpose.
    """
    if spec in (None, "", "auto"):
        return max(1.0, info.total_gb)
    try:
        budget = float(spec)
    except (TypeError, ValueError):
        raise SystemExit(f"[gpu] --vram must be 'auto' or a number of GB, got {spec!r}")
    if budget <= 0:
        raise SystemExit(f"[gpu] --vram must be positive, got {budget}")
    return budget


def dtype_tag(info: GpuInfo, choice: str = "auto") -> str:
    """`auto` -> bf16 where the card supports it, fp16 + GradScaler otherwise."""
    if choice != "auto":
        return choice
    return "bf16" if info.bf16 else "fp16"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", type=int, default=None, help="one device to describe")
    args = ap.parse_args()

    if not available():
        print(f"no CUDA device (torch {torch.__version__}, "
              f"CUDA runtime {torch.version.cuda or 'none'})")
        return
    devices = [describe(args.index)] if args.index is not None else list_gpus()
    for info in devices:
        print(info.summary())
    if len(devices) == 1:
        print(info.detail())


if __name__ == "__main__":
    main()
