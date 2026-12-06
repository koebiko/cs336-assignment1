"""Isolate streaming and integer-link changes on identical UTF-8 prefixes."""

import argparse
from array import array
import codecs
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

from cs336_basics.bpe import CompactTokenizer, ReferenceTokenizer
from evaluate_tokenizers import OUT_DIR, ROOT, TOKENIZERS, VALIDATION


class IndicesOnly(CompactTokenizer):
    encode_iterable = ReferenceTokenizer.encode_iterable


class StreamingOnly(ReferenceTokenizer):
    encode_iterable = CompactTokenizer.encode_iterable


VARIANTS = {
    "reference": ReferenceTokenizer,
    "streaming_only": StreamingOnly,
    "indices_heapify_only": IndicesOnly,
    "combined": CompactTokenizer,
}


def worker(args):
    tokenizer = VARIANTS[args.worker].from_files(*TOKENIZERS[args.tokenizer], special_tokens=["<|endoftext|>"])
    digest = hashlib.sha256()
    batch = array("I")
    count = 0
    start = time.perf_counter()
    with args.input.open(encoding="utf-8", newline="") as stream:
        for token_id in tokenizer.encode_iterable(stream):
            batch.append(token_id)
            count += 1
            if len(batch) == 65536:
                digest.update(batch.tobytes())
                batch = array("I")
    digest.update(batch.tobytes())
    elapsed = time.perf_counter() - start
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
    return {
        "variant": args.worker, "tokenizer": args.tokenizer,
        "input_bytes": args.input.stat().st_size, "token_count": count,
        "ids_sha256_native_uint32": digest.hexdigest(), "seconds": elapsed,
        "mib_per_second": args.input.stat().st_size / elapsed / 1024**2,
        "process_vmhwm_bytes": int(status["VmHWM"].split()[0]) * 1024,
        "getrusage_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=VARIANTS)
    parser.add_argument("--tokenizer", choices=TOKENIZERS)
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args)))
        return
    directory = OUT_DIR / "encoding-optimization-4MiB"
    directory.mkdir(exist_ok=True)
    results = []
    for name, source in (("tinystories_10k", "tinystories_valid"), ("owt_32k", "owt_valid")):
        with VALIDATION[source].open("rb") as stream:
            prefix = codecs.getincrementaldecoder("utf-8")().decode(stream.read(4 * 1024**2), final=False)
        sample = directory / f"{source}-prefix.txt"
        sample.write_bytes(prefix.encode("utf-8"))
        for variant in VARIANTS:
            completed = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker", variant,
                 "--tokenizer", name, "--input", str(sample)],
                cwd=ROOT, capture_output=True, text=True, check=True,
            )
            result = json.loads(completed.stdout)
            results.append(result)
            print(json.dumps(result), flush=True)
        matching = {row["ids_sha256_native_uint32"] for row in results if row["tokenizer"] == name}
        assert len(matching) == 1, "Encoding variants produced different token IDs"
    report = {"results": results, "all_variants_produce_identical_ids": True,
              "note": "One fresh process per variant; identical 4MiB validation prefixes, no pre-token cache."}
    (directory / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
