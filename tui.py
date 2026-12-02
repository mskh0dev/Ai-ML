"""The trainer's live terminal dashboard, with no dependencies.

`Dashboard` draws a fixed-height box (progress, loss sparkline, val/BPB, tok/s,
peak VRAM, ETA) and redraws it in place with ANSI escapes. It turns itself off
when stdout is not a terminal, so piping a run to a file keeps the plain
line-per-log output and `log.csv`; `train.py --tui auto` is that default.

    python tui.py --demo        # animate a fake run, to check the layout

Only the standard library is used: `curses` is not on Windows without a wheel,
and `rich` would be a dependency for a box of text. ANSI virtual-terminal
processing is enabled explicitly on Windows 10+.
"""

from __future__ import annotations

import os
import shutil
import sys
import time

SPARK = "▁▂▃▄▅▆▇█"
SPARK_ASCII = ".:-=+*%@#"
BAR_FULL, BAR_EMPTY = "█", "░"
BAR_FULL_ASCII, BAR_EMPTY_ASCII = "#", "-"


def _enable_windows_vt() -> None:
    """Turn on ANSI escape handling for the Windows console (10+)."""
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:
        pass


def _is_tty(stream) -> bool:
    if os.environ.get("TERM") == "dumb" or os.environ.get("NO_COLOR") is not None:
        return False
    return bool(getattr(stream, "isatty", lambda: False)())


def _utf8(stream) -> bool:
    encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
    return encoding in ("utf8", "utf8mb4", "cp65001")


def fmt_time(seconds: float | None, short: bool = False) -> str:
    """HH:MM:SS, or HH:MM on a narrow terminal."""
    if seconds is None or seconds != seconds or seconds in (float("inf"), 0):
        return "--:--" if short else "--:--:--"
    seconds = int(max(0, seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if short:
        return f"{hours:02d}:{minutes:02d}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def spark(values, width: int, glyphs: str = SPARK) -> str:
    """A min..max sparkline of the last `width` values."""
    if width <= 0:
        return ""
    vals = list(values)[-width:]
    if not vals:
        return " " * width
    low, high = min(vals), max(vals)
    if high - low < 1e-12:
        return glyphs[len(glyphs) // 2] * len(vals)
    scale = (len(glyphs) - 1) / (high - low)
    return "".join(
        glyphs[min(len(glyphs) - 1, max(0, int((v - low) * scale + 0.5)))] for v in vals)


def bar(fraction: float, width: int, full: str = BAR_FULL, empty: str = BAR_EMPTY) -> str:
    width = max(1, width)
    filled = int(max(0.0, min(1.0, fraction)) * width)
    return full * filled + empty * (width - filled)


class Dashboard:
    """A fixed-height live panel. `update()` with the same keys every time."""

    def __init__(self, mode: str = "auto", stream=None) -> None:
        self.stream = stream or sys.stdout
        self.tty = _is_tty(self.stream)
        if mode == "auto":
            self.on = self.tty
        elif mode == "on":
            self.on = True
        elif mode == "off":
            self.on = False
        else:
            raise ValueError(f"unknown tui mode {mode!r}")
        self.unicode = _utf8(self.stream) or not self.tty
        self._drawn = 0
        self._title = ""
        self._subtitle = ""
        self.losses: list[float] = []
        if self.on and os.name == "nt":
            _enable_windows_vt()

    # -- content ---------------------------------------------------------------
    def start(self, title: str, subtitle: str = "") -> None:
        self._title, self._subtitle = title, subtitle

    def update(self, m: dict) -> None:
        if not self.on:
            return
        self.stream.write(self._render(m))
        self.stream.flush()

    def close(self) -> None:
        """Leave the final frame in place and move below it."""
        if not self.on:
            return
        self.stream.write("\n")
        self.stream.flush()

    # -- drawing ---------------------------------------------------------------
    def _width(self) -> int:
        columns = shutil.get_terminal_size(fallback=(80, 24)).columns
        # 40 is the narrowest layout that still shows a usable bar; very wide
        # terminals get a 110-column box instead of one line stretched to 300
        return max(40, min(110, columns - 1))

    def _render(self, m: dict) -> str:
        width = self._width()
        inner = width - 4
        full, empty = (BAR_FULL, BAR_EMPTY) if self.unicode else (BAR_FULL_ASCII, BAR_EMPTY_ASCII)
        glyphs = SPARK if self.unicode else SPARK_ASCII

        step, total = int(m.get("step", 0)), int(m.get("max_steps", 1))
        fraction = step / max(1, total)
        eta = fmt_time(m.get("eta"))

        if m.get("loss") is not None:
            self.losses.append(float(m["loss"]))
        loss_text = f"{m['loss']:.4f}" if m.get("loss") is not None else "----"
        val_text = f"{m['val_loss']:.4f}" if m.get("val_loss") is not None else "----"
        bpb_text = f"{m['val_bpb']:.4f}" if m.get("val_bpb") is not None else "----"
        ppl_text = f"{m['ppl']:,.1f}" if m.get("ppl") is not None else "----"
        lr_text = f"{m.get('lr', 0.0):.2e}"
        tps = f"{m.get('tok_per_s', 0):,.0f} tok/s"
        peak = f"{m.get('peak_gb', 0.0):.2f} GB peak"
        seen = f"{m.get('tokens', 0) / 1e6:,.1f}M tokens"
        rescues = m.get("oom_rescues", 0)
        oom_text = f"oom {rescues}" if rescues else "oom 0"
        # a 40-column terminal cannot show every field: keep the ones that
        # answer "is it learning and when will it end", drop the gracenotes
        compact = inner < 56
        if compact:
            tps, eta = f"{m.get('tok_per_s', 0) / 1000:.1f}k t/s", fmt_time(m.get("eta"), short=True)
            stats_line = f"  train {loss_text}  val {val_text}  bpb {bpb_text}"
            run_line = f"  lr {lr_text}  {tps}  eta {eta}"
        else:
            stats_line = (f"  train {loss_text}  val {val_text}  "
                          f"bpb {bpb_text}  ppl {ppl_text}")
            run_line = f"  lr {lr_text}  {tps}  {peak}  {seen}  {oom_text}  eta {eta}"

        step_label = f"  {step:>6}/{total:<6} "
        # keep the row inside the box: the bar absorbs whatever is left, and the
        # ETA lives on the stats row so a narrow terminal never cuts the bar
        bar_width = max(6, inner - len(step_label) - 7)
        progress = bar(fraction, bar_width, full, empty)

        spark_width = max(6, inner - 16)
        histogram = spark(self.losses, spark_width, glyphs)

        # a border row is 2 wider than the text rows it wraps, so this keeps
        # every line of the frame exactly the same length
        rule = inner + 2
        top = "+" + "-" * rule + "+" if not self.unicode else "┌" + "─" * rule + "┐"
        bottom = "+" + "-" * rule + "+" if not self.unicode else "└" + "─" * rule + "┘"
        sep = "|" if not self.unicode else "│"

        lines = [
            top,
            self._row(f"Ai-ML trainer  {self._title}", inner, sep),
            self._row(f"  {self._subtitle}", inner, sep),
            self._row(f"{step_label}{progress} {fraction * 100:5.1f}%", inner, sep),
            self._row(f"  loss {loss_text:<7} {histogram}", inner, sep),
            self._row(stats_line, inner, sep),
            self._row(run_line, inner, sep),
            bottom,
        ]
        frame = "\n".join(lines) + "\n"
        if self.tty:
            move = f"\x1b[{self._drawn}A" if self._drawn else ""
            frame = move + "".join("\x1b[2K" + line for line in frame.splitlines(keepends=True))
            # move up by exactly the number of lines this frame wrote: a fixed
            # constant that is one too large slides the box down the screen on
            # every redraw and leaves a trail of bottom borders
            self._drawn = len(lines)
        return frame

    @staticmethod
    def _row(text: str, inner: int, sep: str) -> str:
        if len(text) > inner:
            text = text[: max(0, inner - 1)] + "…"
        return f"{sep} {text:<{inner}} {sep}"


def demo() -> int:
    """Render a fake 600-step run so the layout can be checked without a GPU."""
    import math

    dash = Dashboard(mode="on", stream=sys.stdout)
    dash.start("demo", "RTX 3050 (4.0 GB, sm_86, bf16) | micro, batch 4 x seq 512 x accum 16")
    total = 600
    for step in range(0, total + 1, 25):
        loss = 8.3 * math.exp(-step / 140) + 3.1
        metrics = dict(
            step=step, max_steps=total, loss=loss, lr_scale=max(0.1, 1 - step / total),
            tok_per_s=9_500, peak_gb=3.62, tokens=step * 32_768,
            val_loss=loss + 0.05 if step and step % 100 == 0 else None,
            val_bpb=(loss + 0.05) / 1.4 if step and step % 100 == 0 else None,
            ppl=None, eta=(total - step) * 0.4, oom_rescues=1 if step >= 200 else 0,
        )
        metrics["ppl"] = math.exp(metrics["val_loss"]) if metrics["val_loss"] else None
        dash.update(metrics)
        time.sleep(0.01)
    dash.close()
    print("[tui] demo done")
    return 0


if __name__ == "__main__":
    if "--demo" in sys.argv:
        raise SystemExit(demo())
    print(__doc__)
