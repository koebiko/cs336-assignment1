"""Compare original compact, measured rebuild, and indexed-heap BPE on one sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def measure(args) -> dict:
    import psutil

    if args.variant == "compact":
        from cs336_basics.bpe_compact import train_bpe
    else:
        from cs336_basics.bpe_compact_heap import train_bpe

    process = psutil.Process()
    phases, storage = {}, {}
    log_path = args.output_dir / f"{args.variant}-training.log"
    rows_path = args.output_dir / f"{args.variant}-rounds.jsonl"
    with log_path.open("a", encoding="utf-8") as log, rows_path.open("w", encoding="utf-8") as rows:
        def progress(message):
            log.write(message + "\n")
            log.flush()
            print(f"[{args.variant}] {message}", flush=True)

        def phase(name, seconds):
            phases[name] = {"seconds": seconds, "rss_at_end_bytes": process.memory_info().rss}

        def metrics(row):
            rows.write(json.dumps(row) + "\n")
            if row["round"] % 100 == 0:
                rows.flush()

        options = {}
        if args.variant != "compact":
            options = {"pair_selection": args.variant, "on_merge_metrics": metrics}
        started_wall, started_cpu = time.perf_counter(), time.process_time()
        vocab, merges = train_bpe(
            input_path=args.input,
            vocab_size=args.vocab_size,
            special_tokens=["<|endoftext|>"],
            chunk_size=args.chunk_size_mib * 1024**2,
            pretoken_workers=1,
            on_phase_timing=phase,
            on_storage_stats=storage.update,
            on_progress=progress,
            **options,
        )
        elapsed_wall, elapsed_cpu = time.perf_counter() - started_wall, time.process_time() - started_cpu
    if sys.platform == "win32":
        peak_rss = process.memory_info().peak_wset
    else:
        import resource

        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak_rss *= 1024
    payload = {
        "vocab": [(index, token.hex()) for index, token in sorted(vocab.items())],
        "merges": [(left.hex(), right.hex()) for left, right in merges],
    }
    digest = hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
    result = {
        "variant": args.variant,
        "vocab_size": len(vocab),
        "merge_count": len(merges),
        "wall_seconds": elapsed_wall,
        "cpu_seconds": elapsed_cpu,
        "process_peak_rss_bytes": peak_rss,
        "phase_measurements": phases,
        "storage": storage,
        "artifacts_sha256": digest,
        "round_metrics_path": str(rows_path),
    }
    (args.output_dir / f"{args.variant}-result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{args.variant}: {elapsed_wall:.3f}s, {peak_rss / 1024**2:.2f} MiB", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "outputs/tokenizer/owt-prefix-32MiB.txt")
    parser.add_argument("--vocab-size", type=int, default=4000)
    parser.add_argument("--chunk-size-mib", type=int, default=4)
    parser.add_argument("--variants", nargs="+", choices=["compact", "rebuild", "indexed"], default=["compact", "rebuild", "indexed"])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--variant", choices=["compact", "rebuild", "indexed"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.chunk_size_mib <= 0:
        parser.error("--chunk-size-mib must be positive")
    args.input = args.input.resolve()
    if not args.input.is_file():
        parser.error(f"Missing sample: {args.input}")
    if args.output_dir is None:
        args.output_dir = ROOT / f"outputs/tokenizer/heap-benchmark-vocab{args.vocab_size}-chunk{args.chunk_size_mib}MiB"
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.variant:
        measure(args)
        return

    from cs336_basics.memory_guard import run_guarded

    results = []
    for variant in args.variants:
        command = [
            sys.executable, str(Path(__file__).resolve()),
            "--variant", variant, "--input", str(args.input),
            "--vocab-size", str(args.vocab_size), "--chunk-size-mib", str(args.chunk_size_mib),
            "--output-dir", str(args.output_dir),
        ]
        code = run_guarded(
            command, cwd=ROOT,
            log_path=args.output_dir / f"{variant}-training.log",
            status_path=args.output_dir / f"{variant}-memory-guard.json",
        )
        if code:
            raise SystemExit(code)
        results.append(json.loads((args.output_dir / f"{variant}-result.json").read_text()))
    identical = all(row["artifacts_sha256"] == results[0]["artifacts_sha256"] for row in results)
    summary = {
        "input_path": str(args.input), "input_size_bytes": args.input.stat().st_size,
        "vocab_size_target": args.vocab_size, "chunk_size_bytes": args.chunk_size_mib * 1024**2,
        "pretoken_workers": 1, "python_version": platform.python_version(), "platform": platform.platform(),
        "identical_vocab_and_merges": identical,
        "note": "compact is unchanged; rebuild/indexed both collect identical per-round P/D/E and timing metrics",
        "results": results,
    }
    path = args.output_dir / "comparison.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"identical_vocab_and_merges={identical}; report={path}")
    if not identical:
        raise SystemExit("Vocabulary or merge order mismatch")


if __name__ == "__main__":
    main()
