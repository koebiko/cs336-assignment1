"""Train the TinyStories tokenizer and record reproducible timing metadata."""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

from cs336_basics.bpe import save_bpe_files, train_bpe


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "TinyStoriesV2-GPT4-train.txt"
OUTPUT_DIR = ROOT / "outputs" / "tokenizer"
VOCAB_SIZE = 10_000
SPECIAL_TOKENS = ["<|endoftext|>"]
CHUNK_SIZE = 32 * 1024 * 1024
PRETOKEN_WORKERS = int(os.environ.get("PRETOKEN_WORKERS", "2"))
OUTPUT_STEM = f"tinystories-10k-indexed-str-parallel{PRETOKEN_WORKERS}-sweep"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    phase_times: dict[str, float] = {}

    run_started = time.perf_counter()
    train_started = time.perf_counter()
    vocab, merges = train_bpe(
        input_path=INPUT_PATH,
        vocab_size=VOCAB_SIZE,
        special_tokens=SPECIAL_TOKENS,
        chunk_size=CHUNK_SIZE,
        pretoken_workers=PRETOKEN_WORKERS,
        show_progress=True,
        on_phase_timing=lambda name, seconds: phase_times.__setitem__(name, seconds),
    )
    train_wall_seconds = time.perf_counter() - train_started

    vocab_path = OUTPUT_DIR / f"{OUTPUT_STEM}-vocab.json"
    merges_path = OUTPUT_DIR / f"{OUTPUT_STEM}-merges.json"
    save_started = time.perf_counter()
    save_bpe_files(vocab, merges, vocab_path, merges_path)
    save_seconds = time.perf_counter() - save_started
    total_wall_seconds = time.perf_counter() - run_started

    metadata = {
        "implementation": "indexed_occurrences_string_counter_parallel_pretoken",
        "input_path": str(INPUT_PATH.relative_to(ROOT)),
        "input_size_bytes": INPUT_PATH.stat().st_size,
        "vocab_size_target": VOCAB_SIZE,
        "vocab_size_actual": len(vocab),
        "merge_count": len(merges),
        "special_tokens": SPECIAL_TOKENS,
        "chunk_size_bytes": CHUNK_SIZE,
        "pretoken_workers": PRETOKEN_WORKERS,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "phase_times_seconds": phase_times,
        "train_bpe_wall_seconds": train_wall_seconds,
        "save_artifacts_seconds": save_seconds,
        "total_wall_seconds": total_wall_seconds,
        "vocab_path": str(vocab_path.relative_to(ROOT)),
        "merges_path": str(merges_path.relative_to(ROOT)),
    }
    metadata_path = OUTPUT_DIR / f"{OUTPUT_STEM}-metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"vocab_size={len(vocab)}, merge_count={len(merges)}")
    print(f"train_bpe_seconds={train_wall_seconds:.2f}")
    print(f"save_artifacts_seconds={save_seconds:.2f}")
    print(f"total_wall_seconds={total_wall_seconds:.2f}")
    print(f"metadata={metadata_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
