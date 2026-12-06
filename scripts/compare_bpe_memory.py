"""Compare BPE trainers in fresh processes on the same small corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def measure(implementation: str, input_path: Path, vocab_size: int, chunk_size: int) -> dict:
    import psutil

    if implementation == "set":
        from cs336_basics.bpe import train_bpe
    elif implementation == "list":
        from cs336_basics.bpe_low_memory import train_bpe
    else:
        from cs336_basics.bpe_compact import train_bpe

    process = psutil.Process()
    phases = {}
    storage_stats = {}

    def peak_rss() -> int:
        if sys.platform == "win32":
            return process.memory_info().peak_wset
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if sys.platform == "darwin" else peak * 1024

    def record_phase(name: str, seconds: float) -> None:
        phases[name] = {
            "seconds": seconds,
            "rss_at_end_bytes": process.memory_info().rss,
            "cumulative_peak_rss_bytes": peak_rss(),
        }

    started = time.perf_counter()
    extra = {"on_storage_stats": storage_stats.update} if implementation == "compact" else {}
    vocab, merges = train_bpe(
        input_path,
        vocab_size,
        ["<|endoftext|>"],
        pretoken_workers=1,
        chunk_size=chunk_size,
        on_phase_timing=record_phase,
        **extra,
    )
    elapsed = time.perf_counter() - started
    # OS high-water marks capture short peaks, including candidate snapshots.
    process_peak_rss = peak_rss()

    payload = {
        "vocab": [(index, token.hex()) for index, token in sorted(vocab.items())],
        "merges": [(left.hex(), right.hex()) for left, right in merges],
    }
    digest = hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
    return {
        "implementation": implementation,
        "vocab_size": len(vocab),
        "merge_count": len(merges),
        "train_seconds": elapsed,
        "process_peak_rss_bytes": process_peak_rss,
        "phase_measurements": phases,
        "compact_storage": storage_stats,
        "artifacts_sha256": digest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "tests/fixtures/tinystories_sample_5M.txt")
    parser.add_argument("--vocab-size", type=int, default=1000)
    parser.add_argument("--chunk-size-mib", type=int, default=32)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/tokenizer/bpe-list-memory-comparison.json")
    parser.add_argument("--implementations", nargs="+", choices=["set", "list", "compact"], default=["set", "list"])
    parser.add_argument("--implementation", choices=["set", "list", "compact"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.chunk_size_mib <= 0:
        parser.error("--chunk-size-mib must be positive")
    input_path = args.input.resolve()
    if args.implementation:
        print(json.dumps(measure(args.implementation, input_path, args.vocab_size, args.chunk_size_mib * 1024**2)))
        return

    results = []
    for implementation in args.implementations:
        completed = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--implementation", implementation,
                "--input", str(input_path),
                "--vocab-size", str(args.vocab_size),
                "--chunk-size-mib", str(args.chunk_size_mib),
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        result = json.loads(completed.stdout)
        results.append(result)
        print(
            f"{implementation}: {result['train_seconds']:.3f}s, "
            f"process_peak_rss={result['process_peak_rss_bytes'] / 1024**2:.2f}MiB",
            flush=True,
        )

    identical = all(result["artifacts_sha256"] == results[0]["artifacts_sha256"] for result in results)
    output = {
        "input_path": str(input_path),
        "input_size_bytes": input_path.stat().st_size,
        "vocab_size_target": args.vocab_size,
        "pretoken_workers": 1,
        "chunk_size_bytes": args.chunk_size_mib * 1024**2,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "metric": "OS process peak RSS; standalone process per implementation; includes imports",
        "identical_vocab_and_merges": identical,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"identical_vocab_and_merges={identical}; report={args.output.resolve()}")
    if not identical:
        raise SystemExit("Trainers produced different vocabularies or merge order")


if __name__ == "__main__":
    main()
