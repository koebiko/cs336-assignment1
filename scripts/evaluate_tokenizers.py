"""Compare the trained TinyStories and OWT tokenizers on validation data."""

from __future__ import annotations

import argparse
from array import array
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterator

from cs336_basics.bpe import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "tokenizer"
SPECIAL = "<|endoftext|>"
TOKENIZERS = {
    "tinystories_10k": (
        OUT_DIR / "tinystories-10k-indexed-str-parallel4-sweep-vocab.json",
        OUT_DIR / "tinystories-10k-indexed-str-parallel4-sweep-merges.json",
    ),
    "owt_32k": (
        OUT_DIR / "owt-32k-indexed-compact-heap-parallel4-vocab.json",
        OUT_DIR / "owt-32k-indexed-compact-heap-parallel4-merges.json",
    ),
}
VALIDATION = {
    "tinystories_valid": ROOT / "data" / "TinyStoriesV2-GPT4-valid.txt",
    "owt_valid": ROOT / "data" / "owt_valid.txt",
}
PILE_BYTES_DECIMAL = 825_000_000_000


def load_tokenizer(name: str, *, encoder_mode: str = "per_pretoken", cache_capacity: int = 131072,
                   cache_max_bytes: int = 32 * 1024**2) -> Tokenizer:
    vocab, merges = TOKENIZERS[name]
    return Tokenizer.from_files(vocab, merges, special_tokens=[SPECIAL], pair_batching=encoder_mode == "batch",
                                cache_capacity=cache_capacity, cache_max_bytes=cache_max_bytes)


def documents(path: Path, limit: int) -> Iterator[str]:
    """Yield complete EOS-delimited documents, preserving each EOS marker."""
    pending = ""
    with path.open("r", encoding="utf-8", newline="") as stream:
        for line in stream:
            pieces = line.split(SPECIAL)
            for piece in pieces[:-1]:
                yield pending + piece + SPECIAL
                pending = ""
                limit -= 1
                if limit == 0:
                    return
            pending += pieces[-1]
    if pending and limit > 0:
        yield pending


def sample_metrics(tokenizer_name: str, dataset_name: str, docs: list[str], options: dict | None = None) -> dict:
    tokenizer = load_tokenizer(tokenizer_name, **(options or {}))
    input_bytes = sum(len(doc.encode("utf-8")) for doc in docs)
    token_count = 0
    roundtrip_ok = True
    streaming_matches = True
    for doc in docs:
        ids = tokenizer.encode(doc)
        token_count += len(ids)
        roundtrip_ok = roundtrip_ok and tokenizer.decode(ids) == doc
        chunks = (doc[index:index + 17] for index in range(0, len(doc), 17))
        streaming_matches = streaming_matches and list(tokenizer.encode_iterable(chunks)) == ids
    return {
        "tokenizer": tokenizer_name,
        "dataset": dataset_name,
        "documents": len(docs),
        "input_bytes_utf8": input_bytes,
        "token_count": token_count,
        "bytes_per_token": input_bytes / token_count if token_count else None,
        "tokens_per_byte": token_count / input_bytes if input_bytes else None,
        "roundtrip_exact": roundtrip_ok,
        "streaming_matches_encode": streaming_matches,
    }


def rss_peak_bytes() -> int:
    # ru_maxrss can retain a pre-exec peak from the Python launching process.
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="ascii").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def rss_current_bytes() -> int | None:
    """Read current resident bytes on Linux without adding a dependency."""
    statm = Path("/proc/self/statm")
    if not statm.exists():
        return None
    resident_pages = int(statm.read_text(encoding="ascii").split()[1])
    return resident_pages * os.sysconf("SC_PAGE_SIZE")


def token_entry(tokenizer: Tokenizer, token_id: int, count: int | None = None) -> dict:
    token = tokenizer.vocab[token_id]
    entry = {
        "id": token_id,
        "bytes": len(token),
        "hex": token.hex(),
        "text_repr": repr(token.decode("utf-8", errors="replace")),
    }
    if count is not None:
        entry["count"] = count
    return entry


def full_validation_worker(tokenizer_name: str, dataset_name: str, options: dict | None = None) -> dict:
    tokenizer = load_tokenizer(tokenizer_name, **(options or {}))
    path = VALIDATION[dataset_name]
    input_bytes = path.stat().st_size
    counts = array("Q", [0]) * (max(tokenizer.vocab, default=-1) + 1)
    rss_before_encode = rss_current_bytes()
    digest = hashlib.sha256()
    id_batch = array("I")
    start = time.perf_counter()
    with path.open("r", encoding="utf-8", newline="") as stream:
        token_count = 0
        next_progress = 10_000_000
        for token_id in tokenizer.encode_iterable(stream):
            counts[token_id] += 1
            token_count += 1
            id_batch.append(token_id)
            if len(id_batch) == 65536:
                digest.update(id_batch.tobytes())
                id_batch = array("I")
            if token_count >= next_progress:
                print(f"{dataset_name}: encoded {token_count:,} token IDs", file=sys.stderr, flush=True)
                next_progress += 10_000_000
    digest.update(id_batch.tobytes())
    elapsed = time.perf_counter() - start
    peak_rss = rss_peak_bytes()
    frequent_ids = sorted(
        (token_id for token_id, count in enumerate(counts) if count),
        key=lambda token_id: (-counts[token_id], token_id),
    )[:10]
    return {
        "tokenizer": tokenizer_name,
        "dataset": dataset_name,
        "input_bytes_on_disk": input_bytes,
        "token_count": token_count,
        "ids_sha256_native_uint32": digest.hexdigest(),
        "encoder_settings": {name: getattr(tokenizer, name) for name in (
            "pair_batching", "batch_size_bytes", "batch_max_items", "cache_capacity", "cache_max_bytes",
            "cache_max_pretoken_bytes",
        )},
        "bytes_per_token": input_bytes / token_count if token_count else None,
        "tokens_per_byte": token_count / input_bytes if input_bytes else None,
        "encode_seconds": elapsed,
        "throughput_bytes_per_second": input_bytes / elapsed,
        "throughput_mib_per_second": input_bytes / elapsed / (1024**2),
        "pile_825GB_decimal_estimate_seconds": PILE_BYTES_DECIMAL * elapsed / input_bytes,
        "top10_token_frequency_in_validation": [
            token_entry(tokenizer, token_id, counts[token_id]) for token_id in frequent_ids
        ],
        "rss_before_encode_bytes": rss_before_encode,
        "rss_after_encode_bytes": rss_current_bytes(),
        "process_peak_rss_bytes": peak_rss,
        "process_peak_rss_mib": peak_rss / (1024**2),
        "rss_peak_sample_phase": "Immediately after encoding, before frequency ranking/report construction",
        "encoding_stats": tokenizer.encoding_stats(),
        "rss_note": "Linux /proc/self/status VmHWM; includes this executable's imports/tokenizer loading, excludes pre-exec inherited high-water.",
    }


def run_worker(tokenizer_name: str, dataset_name: str, options: dict | None = None) -> dict:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-tokenizer",
        tokenizer_name,
        "--worker-dataset",
        dataset_name,
    ]
    for name, value in (options or {}).items():
        command.extend(["--" + name.replace("_", "-"), str(value)])
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stderr is not None
    for line in process.stderr:
        print(line.rstrip(), flush=True)
    assert process.stdout is not None
    stdout = process.stdout.read()
    return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command, output=stdout)
    return json.loads(stdout)


def longest_tokens() -> dict:
    result = {}
    for name in TOKENIZERS:
        tokenizer = load_tokenizer(name)
        longest_ids = sorted(tokenizer.vocab, key=lambda token_id: (-len(tokenizer.vocab[token_id]), token_id))[:10]
        result[name] = {
            "vocab_entries": len(tokenizer.vocab),
            "max_token_bytes": len(tokenizer.vocab[longest_ids[0]]),
            "top10_longest_tokens": [token_entry(tokenizer, token_id) for token_id in longest_ids],
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-tokenizer", choices=TOKENIZERS)
    parser.add_argument("--worker-dataset", choices=VALIDATION)
    parser.add_argument("--worker-output", type=Path)
    parser.add_argument("--output", type=Path, default=OUT_DIR / "tokenizer-validation-evaluation.json")
    parser.add_argument("--encoder-mode", choices=("per_pretoken", "batch"), default="per_pretoken")
    parser.add_argument("--cache-capacity", type=int, default=131072)
    parser.add_argument("--cache-max-bytes", type=int, default=32 * 1024**2)
    args = parser.parse_args()
    options = {"encoder_mode": args.encoder_mode, "cache_capacity": args.cache_capacity,
               "cache_max_bytes": args.cache_max_bytes}
    if args.worker_tokenizer and args.worker_dataset:
        result = full_validation_worker(args.worker_tokenizer, args.worker_dataset, options)
        if args.worker_output:
            args.worker_output.parent.mkdir(parents=True, exist_ok=True)
            args.worker_output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result))
        return

    ts_docs = list(documents(VALIDATION["tinystories_valid"], 10))
    owt_docs = list(documents(VALIDATION["owt_valid"], 10))
    sample_results = [
        sample_metrics("tinystories_10k", "tinystories_valid_first10", ts_docs, options),
        sample_metrics("owt_32k", "owt_valid_first10", owt_docs, options),
        sample_metrics("tinystories_10k", "owt_valid_first10_cross_domain", owt_docs, options),
        sample_metrics("owt_32k", "tinystories_valid_first10_cross_domain", ts_docs, options),
    ]

    full_results = []
    for tokenizer_name, dataset_name in (
        ("tinystories_10k", "tinystories_valid"),
        ("owt_32k", "owt_valid"),
        ("owt_32k", "tinystories_valid"),
        ("tinystories_10k", "owt_valid"),
    ):
        print(f"Encoding {dataset_name} with {tokenizer_name} in a fresh process...", flush=True)
        full_results.append(run_worker(tokenizer_name, dataset_name, options))

    report = {
        "configuration": options,
        "timing_note": "Sequential fresh process and empty tokenizer cache per full run. Encoding includes reading, token counts and ID hashing; tokenizer loading excluded. Linux VmHWM includes loading. Filesystem cache uncontrolled.",
        "longest_vocabulary_tokens": longest_tokens(),
        "first_10_document_compression": sample_results,
        "full_validation_encoding": full_results,
        "pile_extrapolation": {
            "assumed_input_bytes_decimal": PILE_BYTES_DECIMAL,
            "warning": "Linear extrapolation from validation throughput only; actual Pile throughput may differ by corpus and storage system.",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
