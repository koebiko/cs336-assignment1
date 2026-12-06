"""Sequential cache-capacity ablation on the existing 128MiB validation sample."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

from evaluate_tokenizers import OUT_DIR, ROOT


def main():
    source_dir = OUT_DIR / "encoding-batch-cache-128MiB"
    sample = source_dir / "owt_valid-prefix.txt"
    baseline_report = json.loads((source_dir / "comparison.json").read_text())
    expected = baseline_report["results"][0]
    digest = hashlib.sha256()
    with sample.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    assert sample.stat().st_size == 128 * 1024**2
    assert digest.hexdigest() == baseline_report["samples"][0]["sha256"]
    directory = OUT_DIR / "encoding-cache-capacity-128MiB"
    directory.mkdir(exist_ok=True)
    results = []
    for capacity, budget_mib in ((4096, 1), (32768, 8), (131072, 32)):
        output = directory / f"cache-{capacity}-budget{budget_mib}MiB.json"
        command = [sys.executable, str(Path(__file__).with_name("benchmark_tokenizer_batch.py")),
                   "--worker", "cache_without_pair_batch", "--tokenizer", "owt_32k",
                   "--input", str(sample), "--batch-bytes", "16384",
                   "--cache-capacity", str(capacity), "--cache-max-bytes", str(budget_mib * 1024**2),
                   "--output", str(output)]
        print(f"Starting empty cache: {capacity:,} entries / {budget_mib} MiB", flush=True)
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert process.stdout is not None and process.stderr is not None
        for line in process.stderr:
            print(line.rstrip(), flush=True)
        stdout = process.stdout.read()
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command, output=stdout)
        result = json.loads(stdout)
        assert result["ids_sha256_native_uint32"] == expected["ids_sha256_native_uint32"]
        assert result["token_count"] == expected["token_count"]
        stats = result["encoding_stats"]
        assert stats["pretokens"] == stats["cache_hits"] + stats["batch_duplicates"] + stats["unique_computations"]
        assert stats["cache_entries"] <= capacity
        assert stats["cache_accounted_bytes"] <= budget_mib * 1024**2
        results.append(result)
        print(json.dumps(result), flush=True)
    report = {
        "results": results,
        "sample": {"path": str(sample), "input_bytes": sample.stat().st_size, "sha256": digest.hexdigest()},
        "all_ids_match_previous_ablation": True,
        "note": "One sequential fresh process/empty tokenizer cache per capacity; same 16KiB batch and existing per-chain BPE encoder. No encoder algorithm changes. Timing includes streaming file read, encoding and ID digest; excludes tokenizer loading. Linux VmHWM includes loading. Filesystem cache is uncontrolled.",
    }
    (directory / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
