"""Diagnose encoder overhead without changing the encoding algorithm."""

import argparse
import codecs
from collections import Counter
import cProfile
import json
from pathlib import Path
import pstats
import time

from benchmark_tokenizer_batch import CacheWithoutPairBatch, worker
from evaluate_tokenizers import OUT_DIR, TOKENIZERS


def main():
    source = OUT_DIR / "encoding-batch-cache-128MiB" / "owt_valid-prefix.txt"
    directory = OUT_DIR / "encoding-profile"
    directory.mkdir(exist_ok=True)
    sample = directory / "owt-valid-16MiB.txt"
    with source.open("rb") as stream:
        text = codecs.getincrementaldecoder("utf-8")().decode(stream.read(16 * 1024**2), final=False)
    sample.write_bytes(text.encode("utf-8"))
    del text
    args = argparse.Namespace(worker="cache_without_pair_batch", tokenizer="owt_32k", input=sample,
                              output=None, batch_bytes=None)
    profile = cProfile.Profile()
    measured = profile.runcall(worker, args)
    profile.dump_stats(str(directory / "cache-dedup-16MiB.pstats"))
    stats = pstats.Stats(profile)
    functions = [
        {"file": file, "line": line, "function": name, "calls": value[1],
         "self_seconds": value[2], "cumulative_seconds": value[3]}
        for (file, line, name), value in stats.stats.items()
    ]
    functions.sort(key=lambda item: item["self_seconds"], reverse=True)
    print("Profile finished; counting global unique pre-tokens in the 128MiB sample...", flush=True)
    tokenizer = CacheWithoutPairBatch.from_files(*TOKENIZERS["owt_32k"], special_tokens=["<|endoftext|>"])
    started = time.perf_counter()
    with source.open(encoding="utf-8", newline="") as stream:
        counts = Counter(piece for piece in tokenizer._iter_complete_pretokens(stream) if isinstance(piece, str))
    elapsed = time.perf_counter() - started
    previous = json.loads((source.parent / "owt_32k-cache_without_pair_batch.json").read_text())
    assert sum(counts.values()) == previous["encoding_stats"]["pretokens"]
    report = {
        "profiled_sample_bytes": sample.stat().st_size,
        "profiled_run": measured,
        "profile_total_seconds": stats.total_tt,
        "top_self_time_functions": functions[:30],
        "global_unique_count_128MiB": len(counts),
        "pretoken_occurrences_128MiB": sum(counts.values()),
        "actual_bpe_computations_128MiB": previous["encoding_stats"]["unique_computations"],
        "bpe_computations_per_globally_unique_pretoken": previous["encoding_stats"]["unique_computations"] / len(counts),
        "global_count_seconds": elapsed,
        "note": "cProfile overhead changes runtime and generator timing distribution; use it for hotspot identification, not benchmark throughput. Global counting is a separate pass.",
    }
    (directory / "diagnosis.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
