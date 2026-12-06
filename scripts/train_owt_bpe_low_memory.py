"""Train OWT 32K BPE with the list-based low-memory occurrence index."""

from __future__ import annotations

import json
import os
import platform
import time
from datetime import datetime
from pathlib import Path

from cs336_basics.bpe import save_bpe_files
from cs336_basics.bpe_low_memory import train_bpe


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "owt_train.txt"
OUTPUT_DIR = ROOT / "outputs" / "tokenizer"
VOCAB_SIZE = 32_000
SPECIAL_TOKENS = ["<|endoftext|>"]
CHUNK_SIZE = 32 * 1024 * 1024
PRETOKEN_WORKERS = int(os.environ.get("PRETOKEN_WORKERS", "2"))
OUTPUT_STEM = f"owt-32k-indexed-list-parallel{PRETOKEN_WORKERS}"


def main() -> None:
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(f"Missing training corpus: {INPUT_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    phase_times: dict[str, float] = {}
    log_path = OUTPUT_DIR / f"{OUTPUT_STEM}-training.log"

    with log_path.open("a", encoding="utf-8") as progress_log:
        def log_progress(message: str) -> None:
            progress_log.write(message + "\n")
            progress_log.flush()

        log_progress(
            f"\n=== run started {datetime.now().astimezone().isoformat(timespec='seconds')} "
            f"workers={PRETOKEN_WORKERS} input_bytes={INPUT_PATH.stat().st_size} ==="
        )

        def record_phase(name: str, seconds: float) -> None:
            phase_times[name] = seconds
            log_progress(f"[phase complete] {name}={seconds:.2f}s")

        run_started = time.perf_counter()
        try:
            vocab, merges = train_bpe(
                input_path=INPUT_PATH,
                vocab_size=VOCAB_SIZE,
                special_tokens=SPECIAL_TOKENS,
                chunk_size=CHUNK_SIZE,
                pretoken_workers=PRETOKEN_WORKERS,
                show_progress=True,
                on_progress=log_progress,
                on_phase_timing=record_phase,
            )
        except KeyboardInterrupt:
            log_progress("[run interrupted by KeyboardInterrupt]")
            raise
        except BaseException as error:
            log_progress(f"[run failed] {type(error).__name__}: {error}")
            raise
        train_wall_seconds = time.perf_counter() - run_started

        vocab_path = OUTPUT_DIR / f"{OUTPUT_STEM}-vocab.json"
        merges_path = OUTPUT_DIR / f"{OUTPUT_STEM}-merges.json"
        save_started = time.perf_counter()
        save_bpe_files(vocab, merges, vocab_path, merges_path)
        save_seconds = time.perf_counter() - save_started
        total_wall_seconds = time.perf_counter() - run_started

        metadata = {
            "implementation": "indexed_occurrences_list_swap_remove_parallel_pretoken",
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
            "training_log_path": str(log_path.relative_to(ROOT)),
        }
        metadata_path = OUTPUT_DIR / f"{OUTPUT_STEM}-metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        log_progress(f"[run complete] metadata={metadata_path.relative_to(ROOT)}")

    print(f"vocab_size={len(vocab)}, merge_count={len(merges)}")
    print(f"train_bpe_seconds={train_wall_seconds:.2f}")
    print(f"save_artifacts_seconds={save_seconds:.2f}")
    print(f"total_wall_seconds={total_wall_seconds:.2f}")
    print(f"metadata={metadata_path.relative_to(ROOT)}")
    print(f"training_log={log_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
