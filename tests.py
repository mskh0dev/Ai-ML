"""The CPU test suite. Nothing here needs a GPU.

    python tests.py            # everything (~1-2 minutes)
    python tests.py model      # only tests whose name contains "model"

It does not train: `train.py` and `posttrain.py` are GPU-only by design. What it
covers is everything else, including the parts that have broken silently before:
document boundaries in the token bins, the loss-logging path, checkpoint
compatibility, the dashboard's fixed-height redraw, and the optimizer grouping.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import torch

import gpu
import presets
import tui
from model import ModelConfig, Transformer, state_has_tricks
from train import _ADAMW_ONLY, build_param_groups, optimizer_states_fit

ROOT = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------
def tiny_config(**kw) -> ModelConfig:
    base = dict(vocab_size=256, n_layers=4, dim=64, n_heads=4, n_kv_heads=2,
                ffn_hidden=128, seq_len=64)
    base.update(kw)
    return ModelConfig(**base)


class FakeTTY:
    """A stream that looks like a terminal and records what was written."""

    encoding = "utf-8"

    def __init__(self) -> None:
        self.chunks: list[str] = []

    def write(self, s: str) -> None:
        self.chunks.append(s)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return True


def emulate_terminal(chunks: list[str]) -> dict[int, str]:
    """Apply move-up / erase-line / text / newline to a fake screen."""
    screen: dict[int, str] = {}
    row = 0
    for chunk in chunks:
        i = 0
        while i < len(chunk):
            move = re.match(r"\x1b\[(\d+)A", chunk[i:])
            if move:
                row -= int(move.group(1))
                i += move.end()
                continue
            if chunk.startswith("\x1b[2K", i):
                screen[row] = ""
                i += 4
                continue
            char = chunk[i]
            if char == "\n":
                row += 1
            else:
                screen[row] = screen.get(row, "") + char
            i += 1
    return screen


def run(*argv: str, cwd: Path = ROOT) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *argv], cwd=cwd, capture_output=True, text=True)


# ----------------------------------------------------------------------------------
# presets and budgets
# ----------------------------------------------------------------------------------
def test_presets_internally_consistent():
    for name, preset in presets.PRESETS.items():
        tokens = preset["batch"] * preset["seq_len"] * preset["grad_accum"]
        assert tokens == presets.TOKENS_PER_STEP, (name, tokens)
        sizing = presets.fit(name, preset["vram"])
        assert sizing["tokens_per_step"] == presets.TOKENS_PER_STEP, (name, sizing)


def test_preset_order_and_choice():
    ordered = list(presets.PRESETS.items())
    sizes = [p["vram"] for _, p in ordered]
    assert sizes == sorted(sizes), sizes
    assert presets.choose(0.5) == "tiny"
    assert presets.choose(1000) == "large"
    for budget in (2, 3, 4, 6, 8, 12, 24, 48, 96):
        name = presets.choose(budget)
        assert presets.PRESETS[name]["vram"] <= budget + 0.1, (budget, name)
    # rounding tolerance: a "4 GB" card can report 3.98 GiB
    assert presets.choose(3.98) == "micro"


def test_steps_for_epochs():
    assert presets.steps_for(175_000_000, 32768, 1) == 5341
    assert presets.steps_for(175_000_000, 32768, 2) == 10681
    assert presets.steps_for(1, 32768) == 1
    try:
        presets.steps_for(1000, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("zero tokens/step must be rejected")


def test_spare_vram_grows_the_batch():
    small = presets.fit("micro", 4)
    large = presets.fit("micro", 16)
    assert large["batch"] >= small["batch"]
    assert large["tokens_per_step"] == presets.TOKENS_PER_STEP
    # an explicit batch still gets accumulation that keeps tokens/step constant
    explicit = presets.fit("micro", 4, batch=8)
    assert explicit["grad_accum"] == presets.TOKENS_PER_STEP // (8 * explicit["seq_len"])


def test_shrink_preserves_tokens_per_step():
    batch, seq, accum = 4, 512, 16
    tokens = batch * seq * accum
    for _ in range(4):
        batch, seq, accum = presets.shrink(batch, seq, tokens)
        assert batch * seq * accum == tokens, (batch, seq, accum)
    try:
        presets.shrink(1, 64, tokens)
    except ValueError:
        pass
    else:
        raise AssertionError("shrink must give up at batch=1, seq=64")


def test_vram_budget_and_dtype():
    info = gpu.GpuInfo(0, "test", 8.0, 6.0, "sm_86", True, "flash", "2.15", "13.0")
    assert gpu.vram_budget(info, "auto") == 8.0  # total, not the 6.0 "free"
    assert gpu.vram_budget(info, "3") == 3.0
    assert gpu.dtype_tag(info) == "bf16"
    older = gpu.GpuInfo(0, "test", 8.0, 8.0, "sm_75", False, "math", "2.15", "12.0")
    assert gpu.dtype_tag(older) == "fp16"
    assert gpu.dtype_tag(info, "fp32") == "fp32"


# ----------------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------------
def test_model_forward_backward():
    torch.manual_seed(0)
    model = Transformer(tiny_config())
    idx = torch.randint(0, 256, (2, 32))
    loss, _ = model(idx, idx)
    assert torch.isfinite(loss), loss
    loss.backward()
    finite = 0
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite gradient in {name}"
            finite += 1
    assert finite > 0


def test_model_top_p():
    torch.manual_seed(0)
    model = Transformer(tiny_config())
    idx = torch.randint(0, 256, (1, 8))
    torch.manual_seed(1)
    plain = model.generate(idx, 8, temperature=1.0, top_k=None)
    torch.manual_seed(1)
    nucleus = model.generate(idx, 8, temperature=1.0, top_k=None, top_p=0.9)
    assert plain.shape == nucleus.shape == (1, 16)
    assert int(nucleus.min()) >= 0 and int(nucleus.max()) < 256


def test_model_generate():
    torch.manual_seed(0)
    model = Transformer(tiny_config())
    out = model.generate(torch.randint(0, 256, (2, 8)), max_new_tokens=4, top_k=8)
    assert out.shape == (2, 12), out.shape
    assert int(out.min()) >= 0 and int(out.max()) < 256, (out.min(), out.max())


def test_tricks_toggle():
    torch.manual_seed(0)
    on = Transformer(tiny_config())
    torch.manual_seed(0)
    off = Transformer(tiny_config(tricks=False))
    assert on.n_params() > off.n_params(), (on.n_params(), off.n_params())
    for model in (on, off):
        idx = torch.randint(0, 256, (1, 16))
        loss, _ = model(idx, idx)
        assert torch.isfinite(loss), (model.cfg.tricks, loss)


def test_state_has_tricks():
    assert state_has_tricks({"resid_lambdas": torch.zeros(1)})
    assert not state_has_tricks({"blocks.0.attn.q_proj.weight": torch.zeros(1)})


def test_n_params_excludes_every_embedding():
    model = Transformer(tiny_config())
    full, blocks = model.n_params(), model.n_params(non_embedding=True)
    embeds = model.tok_emb.weight.numel()
    embeds += sum(e.weight.numel() for e in model.value_embeds)
    assert full - blocks == embeds, (full, blocks, embeds)


def test_param_groups():
    model = Transformer(tiny_config())
    muon, decay, no_decay = build_param_groups(model)
    grouped = {id(p) for group in (muon, decay, no_decay) for p in group}
    trained = {id(p) for p in model.parameters() if p.requires_grad}
    assert grouped == trained, "every trained parameter must be in exactly one group"
    for p in muon:
        assert p.ndim == 2
    names = {name for name, _ in model.named_parameters()}
    assert any("value_embeds" in n for n in names)
    for name, p in model.named_parameters():
        if any(s in name for s in _ADAMW_ONLY) and p.requires_grad:
            assert not any(p is q for q in muon), name


def test_resume_optimizer_state_check():
    from model import Muon

    model = Transformer(tiny_config())
    muon, decay, no_decay = build_param_groups(model)
    optimizers = [Muon(muon, lr=0.02),
                  torch.optim.AdamW([{"params": decay}, {"params": no_decay}], lr=1e-3)]
    saved = [opt.state_dict() for opt in optimizers]
    assert optimizer_states_fit(saved, optimizers)

    # resuming the same checkpoint with --optimizer adamw: one optimizer, so the
    # saved Muon moments must not be loaded into an AdamW state
    adamw_only = [torch.optim.AdamW(
        [{"params": decay + muon, "weight_decay": 0.1}, {"params": no_decay}], lr=1e-3)]
    assert not optimizer_states_fit(saved, adamw_only)
    assert not optimizer_states_fit([], optimizers)


def test_muon_step_runs():
    torch.manual_seed(0)
    from model import Muon

    w = torch.nn.Parameter(torch.randn(32, 32))
    before = w.detach().clone()
    opt = Muon([w], lr=0.02)
    w.grad = torch.randn(32, 32)
    opt.step()
    assert torch.isfinite(w).all()
    assert not torch.equal(before, w.detach())


# ----------------------------------------------------------------------------------
# data pipeline
# ----------------------------------------------------------------------------------
def test_text_streaming_matches_split():
    import prepare_data

    tmp = Path(tempfile.mkdtemp())
    try:
        text = "alpha\n\n\n\nbeta\r\n\r\n gamma \n\n\n"
        path = tmp / "t.txt"
        path.write_text(text, newline="")
        # the reference behaviour is text-mode read().split(): text mode
        # translates \r\n, so the raw string is not the right expectation
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            expected = fh.read().split("\n\n")
        for chunk in (1, 2, 3, 1 << 20):
            assert list(prepare_data.iter_text_blocks(path, chunk_chars=chunk)) == expected
    finally:
        shutil.rmtree(tmp)


def test_data_pipeline_without_validation():
    tmp = Path(tempfile.mkdtemp())
    try:
        docs = [f"Doc {i} is long enough for the filter." for i in range(5)]
        (tmp / "c.txt").write_text("\n\n".join(docs))
        out = tmp / "data"
        result = run("prepare_data.py", "--input", str(tmp / "c.txt"), "--out", str(out),
                     "--tokenizer", "bytes", "--min-chars", "5", "--val-frac", "0")
        assert result.returncode == 0, result.stderr
        meta = json.loads((out / "meta.json").read_text())
        assert meta["documents"] == 5, meta
        assert meta["val_tokens"] == 0, meta
        assert "no validation tokens" in result.stdout, result.stdout
    finally:
        shutil.rmtree(tmp)


def test_data_pipeline_eos_per_document():
    tmp = Path(tempfile.mkdtemp())
    try:
        docs = [f"Document {i}. This is long enough to pass a small --min-chars filter." for i in range(6)]
        (tmp / "corpus.txt").write_text("\n\n".join(docs))
        out = tmp / "data"
        result = run("prepare_data.py", "--input", str(tmp / "corpus.txt"), "--out", str(out),
                     "--tokenizer", "bytes", "--min-chars", "5", "--val-frac", "0.2")
        assert result.returncode == 0, result.stderr
        meta = json.loads((out / "meta.json").read_text())
        train = np.fromfile(out / "train.bin", dtype=np.uint16)
        val = np.fromfile(out / "val.bin", dtype=np.uint16)
        eos = meta["eos_id"]
        assert int((train == eos).sum()) + int((val == eos).sum()) == meta["documents"]
        assert (train == eos).sum() == 4 and (val == eos).sum() == 2
        assert len(val) > 0, "the held-out split must not be empty"
        assert meta["tokenizer"] == "bytes" and meta["vocab_size"] == 257
    finally:
        shutil.rmtree(tmp)


def test_data_pipeline_chat_traces():
    tmp = Path(tempfile.mkdtemp())
    try:
        rows = [{"messages": [{"role": "user", "content": f"question {i}?"},
                              {"role": "assistant", "content": f"answer {i}."}]}
                for i in range(4)]
        (tmp / "chat.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        out = tmp / "data"
        result = run("prepare_data.py", "--input", str(tmp / "chat.jsonl"), "--out", str(out),
                     "--tokenizer", "bytes", "--val-frac", "0.25", "--min-chars", "5")
        assert result.returncode == 0, result.stderr
        meta = json.loads((out / "meta.json").read_text())
        train = np.fromfile(out / "train.bin", dtype=np.uint16)
        val = np.fromfile(out / "val.bin", dtype=np.uint16)
        eos = meta["eos_id"]
        assert int((train == eos).sum()) + int((val == eos).sum()) == meta["documents"] == 4
    finally:
        shutil.rmtree(tmp)


def test_document_rendering():
    import prepare_data

    row = {"tools": [{"type": "function", "function": {"name": "bash", "description": "run"}}],
           "messages": [{"role": "system", "content": "be nice"},
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "ok", "tool_calls": [{"id": "1"}]},
                        {"role": "tool", "name": "bash", "content": "output"}]}
    text = prepare_data.render_chat(row)
    assert "### Tools" in text and "- bash" in text
    assert "### System\nbe nice" in text and "### Assistant\nok" in text
    assert "### Tool (bash)\noutput" in text
    assert '{"id": "1"}' in text


# ----------------------------------------------------------------------------------
# dashboard
# ----------------------------------------------------------------------------------
def test_dashboard_frames():
    metrics = dict(step=3, max_steps=5300, loss=9.24, lr=5e-4, tok_per_s=12124, peak_gb=0.91,
                   tokens=98304, eta=14600, oom_rescues=1, val_loss=None, val_bpb=None, ppl=None)
    for columns in (40, 80, 120, 200):
        os.environ["COLUMNS"] = str(columns)
        stream = FakeTTY()
        dash = tui.Dashboard(mode="on", stream=stream)
        dash.start("micro", "GPU 0: test")
        for step in range(1, 4):
            dash.update({**metrics, "step": step})
        screen = emulate_terminal(stream.chunks)
        lines = [screen[k] for k in sorted(screen) if screen[k].strip()]
        assert len(lines) == 8, (columns, len(lines))
        assert len({len(line) for line in lines}) == 1, (columns, sorted({len(line) for line in lines}))
        assert sum(1 for line in lines if line.startswith("└")) == 1, columns
        assert not any("…" in line for line in lines if "%" in line), columns
        moves = re.findall(r"\x1b\[(\d+)A", "".join(stream.chunks))
        assert set(moves) == {"8"}, (columns, moves)
        # the ETA moved to the stats row so a narrow terminal keeps the bar
        assert any("eta" in line for line in lines), columns
    os.environ.pop("COLUMNS", None)


def test_dashboard_formats_time():
    assert tui.fmt_time(0) == "--:--:--"
    assert tui.fmt_time(None) == "--:--:--"
    assert tui.fmt_time(3661) == "01:01:01"
    assert tui.bar(0.5, 10) == "█" * 5 + "░" * 5


def test_dashboard_off_when_piped():
    stream = FakeTTY()
    dash = tui.Dashboard(mode="auto", stream=stream)
    assert dash.on, "auto must be on for a tty"
    dash = tui.Dashboard(mode="off", stream=stream)
    assert not dash.on
    dash.update({"step": 1})
    assert dash.stream.chunks == []


# ----------------------------------------------------------------------------------
# checkpoints
# ----------------------------------------------------------------------------------
def test_sample_loads_a_tricks_checkpoint():
    tmp = Path(tempfile.mkdtemp())
    try:
        torch.manual_seed(0)
        cfg = tiny_config()
        model = Transformer(cfg)
        ckpt = tmp / "best.pt"
        torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "val_loss": 1.0}, ckpt)
        result = run("sample.py", "--ckpt", str(ckpt), "--data", str(tmp / "nodata"),
                     "--prompt", "hi", "--tokens", "2", "--device", "cpu",
                     "--top-p", "0.9")
        assert result.returncode == 0, result.stderr + result.stdout
        assert "checkpoint val loss" in result.stdout
    finally:
        shutil.rmtree(tmp)


def test_sample_loads_a_plain_baseline_checkpoint():
    tmp = Path(tempfile.mkdtemp())
    try:
        torch.manual_seed(0)
        cfg = tiny_config(tricks=False)
        model = Transformer(cfg)
        ckpt = tmp / "old.pt"
        torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, ckpt)
        result = run("sample.py", "--ckpt", str(ckpt), "--data", str(tmp / "nodata"),
                     "--prompt", "hi", "--tokens", "2", "--device", "cpu")
        assert result.returncode == 0, result.stderr + result.stdout
    finally:
        shutil.rmtree(tmp)


# ----------------------------------------------------------------------------------
# post-training pieces
# ----------------------------------------------------------------------------------
def test_posttrain_best_direction():
    import posttrain

    assert posttrain.is_better("sft", 3.0, 4.0)
    assert not posttrain.is_better("sft", 5.0, 4.0)
    assert posttrain.is_better("dpo", 0.8, 0.5)
    assert not posttrain.is_better("dpo", 0.4, 0.5)


def test_posttrain_holdout():
    import posttrain

    rows = [{"i": i} for i in range(10)]
    val, train = posttrain.holdout(rows, 0.2)
    assert len(val) == 2 and len(train) == 8
    assert val[0]["i"] == 0 and train[0]["i"] == 2
    val, train = posttrain.holdout(rows, 0.0)
    assert val == [] and train == rows
    val, train = posttrain.holdout(rows[:3], 0.5)
    assert val == [] and train == rows[:3]


def test_posttrain_batching():
    import posttrain

    class Tok:
        eos = 256
        mode = "bytes"

        def encode(self, text: str):
            return list(text.encode("utf-8"))[:40]

    tok = Tok()
    sft = posttrain.build_sft({"prompt": "hi", "response": "hello there"}, tok, 16)
    ids, labels = sft
    assert len(ids) == len(labels) <= 16
    assert ids[-1] == tok.eos, "the response must end with EOS"
    assert any(v == -1 for v in labels), "the prompt tokens must be masked out"
    assert any(v != -1 for v in labels), "the response tokens must be trained on"

    chosen, rejected = posttrain.build_dpo(
        {"prompt": "q", "chosen": "good answer", "rejected": "bad"}, tok, 32)
    # the two sides may differ in length (collate pads them), but each side's
    # token and label arrays must line up, with the prompt masked
    for ids, labels in (chosen, rejected):
        assert len(ids) == len(labels)
        assert labels[0] == -1, "the prompt must be masked in DPO"
        assert ids[-1] == tok.eos
    assert chosen[0] != rejected[0], "chosen and rejected must differ"


# ----------------------------------------------------------------------------------
def main() -> int:
    wanted = sys.argv[1:]
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    if wanted:
        tests = [(n, f) for n, f in tests if any(w in n for w in wanted)]
    failures = 0
    for name, fn in tests:
        try:
            fn()
        except Exception:
            failures += 1
            print(f"FAIL {name}")
            traceback.print_exc()
        else:
            print(f"ok   {name}")
    total = len(tests)
    print(f"\n{total - failures}/{total} tests passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
