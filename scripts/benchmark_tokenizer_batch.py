"""Compare per-pretoken encoding, batch dispatch, and LRU caching."""

import argparse
from array import array
import codecs
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from cs336_basics.bpe import CompactTokenizer, Tokenizer
from evaluate_tokenizers import OUT_DIR, ROOT, TOKENIZERS, VALIDATION, rss_peak_bytes, rss_current_bytes


class CacheWithoutPairBatch(Tokenizer):
    def __init__(self, *args, **kwargs):
        kwargs["pair_batching"] = False
        super().__init__(*args, **kwargs)


VARIANTS = ("compact", "batch_no_lru", "cache_without_pair_batch", "batch_lru")


def worker(args):
    cls = CompactTokenizer if args.worker == "compact" else Tokenizer
    if args.worker == "cache_without_pair_batch":
        cls = CacheWithoutPairBatch
    options = {"cache_capacity": 0} if args.worker == "batch_no_lru" else {}
    if args.batch_bytes is not None and cls is not CompactTokenizer:
        options["batch_size_bytes"] = args.batch_bytes
    if cls is not CompactTokenizer:
        for name in ("cache_capacity", "cache_max_bytes"):
            value = getattr(args, name, None)
            if value is not None and not (name == "cache_capacity" and args.worker == "batch_no_lru"):
                options[name] = value
    tokenizer = cls.from_files(*TOKENIZERS[args.tokenizer], special_tokens=["<|endoftext|>"], **options)
    rss_before = rss_current_bytes()
    digest = hashlib.sha256()
    batch = array("I")
    count = 0
    next_progress = 10_000_000
    start = time.perf_counter()
    cpu_start = time.process_time()
    with args.input.open(encoding="utf-8", newline="") as stream:
        for token_id in tokenizer.encode_iterable(stream):
            batch.append(token_id)
            count += 1
            if len(batch) == 65536:
                digest.update(batch.tobytes())
                batch = array("I")
            if count >= next_progress:
                print(f"{args.worker}: encoded {count:,} IDs", file=sys.stderr, flush=True)
                next_progress += 10_000_000
    digest.update(batch.tobytes())
    elapsed = time.perf_counter() - start
    cpu_elapsed = time.process_time() - cpu_start
    result = {
        "variant": args.worker, "tokenizer": args.tokenizer,
        "input_path": str(args.input), "input_bytes": args.input.stat().st_size,
        "token_count": count, "ids_sha256_native_uint32": digest.hexdigest(),
        "seconds": elapsed, "mib_per_second": args.input.stat().st_size / elapsed / 1024**2,
        "cpu_seconds": cpu_elapsed,
        "rss_before_bytes": rss_before, "process_peak_vmhwm_bytes": rss_peak_bytes(),
        "rss_after_bytes": rss_current_bytes(),
    }
    if isinstance(tokenizer, Tokenizer):
        result["settings"] = {name: getattr(tokenizer, name) for name in (
            "batch_size_bytes", "batch_max_items", "cache_capacity", "cache_max_bytes", "cache_max_pretoken_bytes",
        )}
        result["encoding_stats"] = tokenizer.encoding_stats()
        if args.worker == "cache_without_pair_batch":
            result["encoding_stats"]["pair_dispatches"] = None
            result["encoding_stats"]["actual_merges"] = None
            result["counter_note"] = "Per-chain BPE merge operations are not instrumented in this variant."
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=VARIANTS)
    parser.add_argument("--tokenizer", choices=TOKENIZERS)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-bytes", type=int)
    parser.add_argument("--cache-capacity", type=int)
    parser.add_argument("--cache-max-bytes", type=int)
    parser.add_argument("--sample-mib", type=int, default=4)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args)), flush=True)
        return
    if args.sample_mib <= 0:
        parser.error("--sample-mib must be positive")
    directory = OUT_DIR / f"encoding-batch-cache-{args.sample_mib}MiB"
    directory.mkdir(exist_ok=True)
    results = []
    samples = []
    for name, source in (("tinystories_10k", "tinystories_valid"), ("owt_32k", "owt_valid")):
        if args.tokenizer and name != args.tokenizer:
            continue
        sample = directory / f"{source}-prefix.txt"
        decoder = codecs.getincrementaldecoder("utf-8")()
        remaining = args.sample_mib * 1024**2
        source_digest = hashlib.sha256()
        with VALIDATION[source].open("rb") as stream, sample.open("wb") as output:
            while remaining and (raw := stream.read(min(1024**2, remaining))):
                remaining -= len(raw)
                complete = decoder.decode(raw, final=False).encode("utf-8")
                output.write(complete)
                source_digest.update(complete)
        samples.append({"tokenizer": name, "source": str(VALIDATION[source]), "path": str(sample),
                        "input_bytes": sample.stat().st_size, "sha256": source_digest.hexdigest()})
        for variant in args.variants:
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", variant,
                       "--tokenizer", name, "--input", str(sample)]
            if args.batch_bytes is not None:
                command.extend(["--batch-bytes", str(args.batch_bytes)])
            for flag, value in (("--cache-capacity", args.cache_capacity), ("--cache-max-bytes", args.cache_max_bytes)):
                if value is not None:
                    command.extend([flag, str(value)])
            print(f"Starting {variant}: {name}, {sample.stat().st_size / 1024**2:.3f} MiB", flush=True)
            process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            assert process.stderr is not None and process.stdout is not None
            for line in process.stderr:
                print(line.rstrip(), flush=True)
            stdout = process.stdout.read()
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command, output=stdout)
            result = json.loads(stdout)
            results.append(result)
            (directory / f"{name}-{variant}.json").write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8",
            )
            print(json.dumps(result), flush=True)
        assert len({row["ids_sha256_native_uint32"] for row in results if row["tokenizer"] == name}) == 1
    report = {"results": results, "samples": samples, "variants": args.variants,
              "all_variants_produce_identical_ids": True,
              "note": "One sequential fresh process and initially empty tokenizer cache per variant; shared UTF-8 validation prefix; filesystem cache is uncontrolled. Timing includes file reading, encoding and ID digest, excludes tokenizer loading. Linux VmHWM includes loading. One trial per group."}
    (directory / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
