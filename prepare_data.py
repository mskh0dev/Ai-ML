"""Turn text or chat data into packed token files the trainer can memmap.

Plain text:
  python prepare_data.py --input corpus/ --out data --vocab-size 8192

The Fable-5.1 agent-trace dataset (messages + tools, read with pandas):
  python prepare_data.py --hf MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x \
      --hf-split 5k --out data --vocab-size 8192 --max-docs 2000

Writes:
  data/train.bin     uint16 token stream (uint32 if vocab > 65535)
  data/val.bin       held-out tokens, same dtype
  data/meta.json     vocab size, dtype, token counts, bytes/token
  data/tokenizer.json (byte-level BPE; omitted when the no-dependency fallback is used)

Chat rows (`{"messages": [...], "tools": [...]}`) are rendered to text as

  ### Tools
  - bash: Run a shell command
  ### System
  ...
  ### User
  ...
  ### Assistant
  ...
  ### Tool
  ...

so the tags are ordinary tokens the model learns, and every trace ends with EOS.
Validation is every Nth document, chosen deterministically, so one streaming pass
over the file is enough - important when the file is 0.5-2.5 GB or lives on the Hub.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EOS = "<|endoftext|>"
HF_TEMPLATE = "hf://datasets/{repo}/{split}/train.jsonl"
# this dataset ships two files: 5k/train.jsonl (lite) and 10k/train.jsonl (full)
SPLIT_ALIASES = {"5k": "5k", "lite": "5k", "full": "10k", "10k": "10k"}


# ----------------------------------------------------------------------------------
# input resolution
# ----------------------------------------------------------------------------------
def resolve_input(spec: str, split: str) -> str:
    """Accept a local path, a full hf:// URL, or a Hub repo id like org/name."""
    if spec.startswith("hf://"):
        return spec
    if not Path(spec).exists() and "/" in spec:
        sub = SPLIT_ALIASES.get(split.lower(), split)
        return HF_TEMPLATE.format(repo=spec, split=sub)
    return spec


def find_files(root: Path):
    if root.is_file():
        return [str(root)]
    exts = {".txt", ".md", ".jsonl", ".json", ".csv", ".py", ".html", ".xml", ".tex"}
    files = [str(p) for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() in exts]
    if not files:
        raise SystemExit(f"no text files found under {root}")
    return files


# ----------------------------------------------------------------------------------
# chat rendering
# ----------------------------------------------------------------------------------
def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                parts.append(str(part.get("text") or part.get("content") or ""))
            else:
                parts.append(str(part))
        return "\n".join(parts)
    return "" if content is None else str(content)


def render_tools(tools) -> str:
    """One line per tool: name + the first 240 chars of its description."""
    lines = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function")
        fn = fn if isinstance(fn, dict) else tool
        name = fn.get("name")
        if not name:
            continue
        desc = " ".join(str(fn.get("description", "")).split())[:240]
        lines.append(f"- {name}: {desc}" if desc else f"- {name}")
    return "### Tools\n" + "\n".join(lines) if lines else ""


def render_chat(row: dict, include_tools: bool = True) -> str:
    """Flatten one agent trace into a single training document."""
    parts = []
    if include_tools:
        tools = render_tools(row.get("tools"))
        if tools:
            parts.append(tools)
    for msg in row.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").capitalize()
        if msg.get("name"):
            role = f"{role} ({msg['name']})"
        body = _text_of(msg.get("content")).strip()
        # some variants keep the chain of thought in its own field
        for key in ("reasoning_content", "reasoning", "thinking"):
            val = msg.get(key)
            if isinstance(val, str) and val.strip():
                body = f"### Reasoning\n{val.strip()}\n\n{body}".strip()
                break
        calls = msg.get("tool_calls")
        if calls:
            body = (body + "\n" if body else "") + json.dumps(calls, ensure_ascii=False)
        if not body:
            continue
        parts.append(f"### {role}\n{body}")
    return "\n\n".join(parts)


# ----------------------------------------------------------------------------------
# streaming documents
# ----------------------------------------------------------------------------------
def iter_records(path: str, chunksize: int):
    """Rows of a .jsonl file, chunk by chunk, via pandas (works for hf:// URLs)."""
    import pandas as pd

    try:
        reader = pd.read_json(path, lines=True, chunksize=chunksize)
    except (ValueError, NotImplementedError):
        print("[data] pandas cannot stream this source - reading it in one go")
        reader = [pd.read_json(path, lines=True)]
    for chunk in reader:
        for rec in chunk.to_dict("records"):
            yield rec


def iter_text_blocks(path, chunk_chars: int = 1 << 20):
    """Yield blank-line separated blocks without loading the whole file.

    Exactly `open(path).read().split("\\n\\n")`, including the empty pieces a
    run of blank lines produces -- but one chunk at a time, so a 1 GB .txt does
    not have to fit in RAM before the documents can be encoded.
    """
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        pending = ""
        while True:
            chunk = fh.read(chunk_chars)
            if not chunk:
                break
            parts = (pending + chunk).split("\n\n")
            pending = parts.pop()
            yield from parts
    yield pending


def iter_docs(files, args):
    """Yield documents one at a time so nothing large is held in memory."""
    for path in files:
        name = str(path)
        suffix = ".jsonl" if name.startswith("hf://") else Path(name).suffix.lower()
        if suffix == ".jsonl":
            for rec in iter_records(name, args.pandas_chunksize):
                if not isinstance(rec, dict):
                    continue
                if args.chat or "messages" in rec:
                    doc = render_chat(rec, include_tools=not args.no_tools)
                else:
                    val = rec.get(args.jsonl_field)
                    doc = val if isinstance(val, str) else ""
                if len(doc.strip()) >= args.min_chars:
                    yield doc
        else:
            # blank-line separated blocks become document boundaries, so the model
            # sees a clean end-of-document signal instead of one giant blob
            for doc in iter_text_blocks(name):
                if len(doc.strip()) >= args.min_chars or (doc.strip() and args.min_chars == 0):
                    yield doc


# ----------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None, help="text file, folder, or hf:// URL")
    ap.add_argument("--hf", default=None, help="Hub repo id (or hf:// URL) - alternative to --input")
    ap.add_argument("--hf-split", default="5k", help="5k/lite or 10k/full")
    ap.add_argument("--out", default="data")
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--val-frac", type=float, default=0.02, help="~fraction of documents held out")
    ap.add_argument("--jsonl-field", default="text", help="text column for non-chat JSONL")
    ap.add_argument("--chat", action="store_true", help="render a `messages` list as a transcript")
    ap.add_argument("--no-tools", action="store_true", help="skip the tool schemas in chat rows")
    ap.add_argument("--max-docs", type=int, default=0, help="stop after N documents (0 = all)")
    ap.add_argument("--min-chars", type=int, default=200, help="drop documents shorter than this")
    ap.add_argument("--pandas-chunksize", type=int, default=256)
    ap.add_argument("--tok-sample-mb", type=float, default=32.0,
                    help="text used to learn BPE merges (rest is encoded, not sampled)")
    ap.add_argument("--tokenizer", choices=["auto", "bpe", "bytes"], default="auto")
    args = ap.parse_args()

    spec = args.hf or args.input
    if not spec:
        raise SystemExit("pass --input <path> or --hf <org/name>")
    source = resolve_input(spec, args.hf_split)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if source.startswith("hf://"):
        files = [source]
        print(f"[data] reading {source} with pandas")
    else:
        files = find_files(Path(source))
        print(f"[data] {len(files)} file(s) under {source}")

    # ---- tokenizer: buffer a sample, learn merges, then stream everything ----
    tok, mode = None, "bytes"
    docs = iter_docs(files, args)
    if args.tokenizer in ("auto", "bpe"):
        try:
            from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

            tok = Tokenizer(models.BPE())
            tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            tok.decoder = decoders.ByteLevel()
            trainer = trainers.BpeTrainer(
                vocab_size=args.vocab_size,
                special_tokens=[EOS],
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                show_progress=False,
            )
            limit = int(args.tok_sample_mb * 1_000_000)
            sample, sample_bytes = [], 0
            for doc in docs:
                sample.append(doc)
                sample_bytes += len(doc)
                if sample_bytes >= limit:
                    break
            if not sample:
                raise SystemExit("no documents found - check --input / --min-chars")
            tok.train_from_iterator(sample, trainer)
            tok.save(str(out / "tokenizer.json"))
            mode = "bpe"
            print(f"[data] BPE tokenizer trained on {sample_bytes/1e6:.1f} MB -> vocab={tok.get_vocab_size()}")
            docs = _chain(sample, docs)
        except ImportError:
            if args.tokenizer == "bpe":
                raise SystemExit("pip install tokenizers, or use --tokenizer bytes")
            print("[data] `tokenizers` not installed -> falling back to the bytes tokenizer")

    vocab_size = tok.get_vocab_size() if mode == "bpe" else 257
    eos_id = tok.token_to_id(EOS) if mode == "bpe" else 256
    dtype = np.uint16 if vocab_size <= 65535 else np.uint32

    def encode(batch):
        if mode == "bpe":
            return [enc.ids for enc in tok.encode_batch(batch, add_special_tokens=False)]
        return [list(d.encode("utf-8", errors="replace")) for d in batch]

    # ---- encode -------------------------------------------------------------
    # `--val-frac 0` means "train on everything": the first document must not
    # become a one-document validation split just because 0 % every == 0
    every = None if args.val_frac <= 0 else max(2, int(round(1.0 / args.val_frac)))
    stats = {"train": [0, 0], "val": [0, 0]}  # [tokens, bytes]
    handles = {"train": open(out / "train.bin", "wb"), "val": open(out / "val.bin", "wb")}
    batch, batch_bytes, idx = [], 0, 0

    eos_token = np.array([eos_id], dtype=dtype)

    def flush(batch, split):
        ids = encode(batch)
        # one EOS per *document*. A batch is only an encoding unit: appending a
        # single EOS after the batch welds up to 256 documents into one run-on
        # stream, so the model never learns where a trace ends.
        chunks = []
        for doc_ids in ids:
            chunks.append(np.asarray(doc_ids, dtype=np.int64).astype(dtype))
            chunks.append(eos_token)
        arr = np.concatenate(chunks)
        handles[split].write(arr.tobytes())
        stats[split][0] += int(arr.size)
        stats[split][1] += sum(len(d.encode("utf-8", errors="replace")) for d in batch)

    cur_split = None
    try:
        for doc in docs:
            split = "val" if every and idx % every == 0 else "train"
            # a batch is encoded in one go, so it must never straddle the split boundary
            if split != cur_split and batch:
                flush(batch, cur_split)
                batch, batch_bytes = [], 0
            cur_split = split
            batch.append(doc)
            batch_bytes += len(doc)
            idx += 1
            # flush by size rather than count: one huge trace would otherwise stall
            if batch_bytes > 4_000_000 or len(batch) >= 256:
                flush(batch, split)
                batch, batch_bytes = [], 0
            if idx % 200 == 0:
                print(f"[data] {idx} documents, {stats['train'][0] + stats['val'][0]:,} tokens", flush=True)
            if args.max_docs and idx >= args.max_docs:
                print(f"[data] reached --max-docs {args.max_docs}")
                break
        if batch:
            flush(batch, cur_split)
    finally:
        for fh in handles.values():
            fh.close()

    train_tokens, train_bytes = stats["train"]
    val_tokens, val_bytes = stats["val"]
    meta = {
        "vocab_size": int(vocab_size),
        "dtype": "uint16" if dtype is np.uint16 else "uint32",
        "tokenizer": mode,
        "eos_id": int(eos_id),
        "source": source,
        "documents": idx,
        "train_tokens": int(train_tokens),
        "val_tokens": int(val_tokens),
        "bytes_per_token": round(train_bytes / max(1, train_tokens), 4),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"[data] {idx} documents -> train {train_tokens:,} tokens | val {val_tokens:,} tokens")
    print(f"[data] {meta['bytes_per_token']} bytes/token ({mode} tokenizer, vocab {vocab_size})")
    if train_tokens < 200_000:
        print("[data] warning: under ~0.2M tokens the model will memorise rather than learn")
    if val_tokens == 0:
        print("[data] warning: no validation tokens - lower --min-chars or raise --max-docs")
    steps = train_tokens / 32768
    print(f"[data] one epoch at 32K tokens/step = {steps:,.0f} steps")
    print(f"[data] wrote {out}/train.bin, {out}/val.bin, {out}/meta.json")


def _chain(first, rest):
    yield from first
    yield from rest


if __name__ == "__main__":
    main()
