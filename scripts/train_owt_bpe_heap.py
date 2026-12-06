"""Train OWT 32K BPE with the compact arrays and a persistent indexed max-heap."""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil

from cs336_basics.memory_guard import MemoryGuardConfig, run_guarded


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "owt_train.txt"
OUTPUT_DIR = ROOT / "outputs" / "tokenizer"
VOCAB_SIZE = 32_000
SPECIAL_TOKENS = ["<|endoftext|>"]
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE_MIB", "32")) * 1024 * 1024
PRETOKEN_WORKERS = int(os.environ.get("PRETOKEN_WORKERS", "2"))
OUTPUT_STEM = f"owt-32k-indexed-compact-heap-parallel{PRETOKEN_WORKERS}"


def main() -> None:
    from cs336_basics.bpe import save_bpe_files
    from cs336_basics.bpe_compact_heap import train_bpe

    if not INPUT_PATH.is_file():
        raise FileNotFoundError(f"Missing training corpus: {INPUT_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    phase_times: dict[str, float] = {}
    phase_end_rss_bytes: dict[str, int] = {}
    storage_stats: dict = {}
    log_path = OUTPUT_DIR / f"{OUTPUT_STEM}-training.log"

    metrics_path = OUTPUT_DIR / f"{OUTPUT_STEM}-merge-metrics.jsonl"
    with log_path.open("a", encoding="utf-8") as progress_log, metrics_path.open("w", encoding="utf-8") as metrics_log:
        def log_progress(message: str) -> None:
            progress_log.write(message + "\n")
            progress_log.flush()

        log_progress(
            f"\n=== run started {datetime.now().astimezone().isoformat(timespec='seconds')} "
            f"workers={PRETOKEN_WORKERS} input_bytes={INPUT_PATH.stat().st_size} ==="
        )

        def record_phase(name: str, seconds: float) -> None:
            phase_times[name] = seconds
            phase_end_rss_bytes[name] = psutil.Process().memory_info().rss
            log_progress(f"[phase complete] {name}={seconds:.2f}s")

        def record_merge_metrics(metrics: dict) -> None:
            metrics_log.write(json.dumps(metrics) + "\n")
            if metrics["round"] % 100 == 0:
                metrics_log.flush()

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
                on_storage_stats=storage_stats.update,
                on_merge_metrics=record_merge_metrics,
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
        if sys.platform == "win32":
            peak_rss_bytes = psutil.Process().memory_info().peak_wset
        else:
            import resource

            peak_rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform != "darwin":
                peak_rss_bytes *= 1024

        metadata = {
            "implementation": "compact_arrays_indexed_max_heap_parallel_pretoken",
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
            "phase_end_rss_bytes": phase_end_rss_bytes,
            "parent_process_peak_rss_bytes": peak_rss_bytes,
            "compact_storage": storage_stats,
            "merge_metrics_path": str(metrics_path.relative_to(ROOT)),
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


def guarded_main() -> int:
    if os.environ.get("_CS336_BPE_GUARD_CHILD") == "1":
        main()
        return 0
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(f"Missing training corpus: {INPUT_PATH}")
    config = MemoryGuardConfig(
        min_available_mib=float(os.environ.get("BPE_MIN_AVAILABLE_MIB", "500")),
        check_interval_seconds=float(os.environ.get("BPE_MEMORY_CHECK_SECONDS", "0.5")),
    )
    child_env = dict(os.environ, _CS336_BPE_GUARD_CHILD="1")
    return run_guarded(
        [sys.executable, str(Path(__file__).resolve())],
        log_path=OUTPUT_DIR / f"{OUTPUT_STEM}-training.log",
        status_path=OUTPUT_DIR / f"{OUTPUT_STEM}-memory-guard.json",
        config=config,
        cwd=ROOT,
        env=child_env,
    )


if __name__ == "__main__":
    raise SystemExit(guarded_main())
