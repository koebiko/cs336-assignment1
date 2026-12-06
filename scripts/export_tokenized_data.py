"""Export ordered, little-endian uint16 corpora with resumable EOS-aligned shards."""

from __future__ import annotations

import argparse
from array import array
import codecs
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from cs336_basics.bpe import _find_file_chunk_boundaries
from cs336_basics.memory_guard import MemoryGuardConfig, run_guarded
if __package__:
    from .evaluate_tokenizers import ROOT, OUT_DIR, TOKENIZERS, load_tokenizer, rss_peak_bytes
else:
    from evaluate_tokenizers import ROOT, OUT_DIR, TOKENIZERS, load_tokenizer, rss_peak_bytes


JOBS = {
    "tinystories-valid": ("tinystories_10k", "TinyStoriesV2-GPT4-valid.txt"),
    "owt-valid": ("owt_32k", "owt_valid.txt"),
    "tinystories-train": ("tinystories_10k", "TinyStoriesV2-GPT4-train.txt"),
    "owt-train": ("owt_32k", "owt_train.txt"),
}
ENCODER_OPTIONS = {"encoder_mode": "per_pretoken", "cache_capacity": 131072,
                   "cache_max_bytes": 32 * 1024**2}
SPECIAL = "<|endoftext|>"


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_signature(path: Path, tokenizer_name: str) -> dict:
    stat = path.stat()
    vocab, merges = TOKENIZERS[tokenizer_name]
    return {"input_path": str(path.relative_to(ROOT)), "input_bytes": stat.st_size,
            "input_mtime_ns": stat.st_mtime_ns, "tokenizer": tokenizer_name,
            "vocab_path": str(vocab.relative_to(ROOT)), "vocab_sha256": sha256_file(vocab),
            "merges_path": str(merges.relative_to(ROOT)), "merges_sha256": sha256_file(merges),
            "encoder_options": ENCODER_OPTIONS, "dtype": "<u2",
            "streaming_boundary_policy": "partial-contractions-retained-v2"}


def encode_shard(task: dict) -> dict:
    path, output = Path(task["input"]), Path(task["output"])
    metadata_path = output.with_suffix(".json")
    identity = {name: task[name] for name in ("signature", "start", "end")}
    if output.exists() and metadata_path.exists():
        cached = json.loads(metadata_path.read_text(encoding="utf-8"))
        if cached.get("identity") == identity and output.stat().st_size == cached["token_count"] * 2:
            if sha256_file(output) == cached["file_sha256"]:
                print(f"[{task['label']}] reusing verified shard", flush=True)
                return cached
    tokenizer = load_tokenizer(task["signature"]["tokenizer"], **ENCODER_OPTIONS)
    if min(tokenizer.vocab, default=0) < 0 or max(tokenizer.vocab, default=0) > 65535:
        raise ValueError("Vocabulary IDs do not fit uint16")
    special_id = tokenizer._special_to_id[SPECIAL]
    started = time.perf_counter()
    last_progress = started
    bytes_read = token_count = special_count = 0
    source_digest = hashlib.sha256()
    file_digest = hashlib.sha256()
    partial = output.with_suffix(".bin.partial")
    log_path = output.with_suffix(".log")
    buffer = array("H")
    assert buffer.itemsize == 2
    read_chunk_bytes = task.get("read_chunk_bytes", 1024**2)
    write_buffer_ids = task.get("write_buffer_ids", 1024**2)

    def report() -> None:
        elapsed = time.perf_counter() - started
        message = (f"[{task['label']} {elapsed:.0f}s] read {bytes_read / 1024**2:.1f}/"
                   f"{(task['end'] - task['start']) / 1024**2:.1f} MiB; "
                   f"IDs {token_count + len(buffer):,}")
        print(message, flush=True)
        with log_path.open("a", encoding="utf-8") as log:
            log.write(message + "\n")

    def chunks():
        nonlocal bytes_read, last_progress
        decoder = codecs.getincrementaldecoder("utf-8")()
        remaining = task["end"] - task["start"]
        with path.open("rb") as stream:
            stream.seek(task["start"])
            while remaining:
                raw = stream.read(min(read_chunk_bytes, remaining))
                if not raw:
                    raise EOFError("Input changed or ended before the assigned range")
                remaining -= len(raw)
                bytes_read += len(raw)
                source_digest.update(raw)
                yield decoder.decode(raw, final=False)
                if time.perf_counter() - last_progress >= 15:
                    report()
                    last_progress = time.perf_counter()
        tail = decoder.decode(b"", final=True)
        if tail:
            yield tail

    with partial.open("wb") as stream:
        def flush():
            nonlocal token_count, buffer
            if not buffer:
                return
            token_count += len(buffer)
            if sys.byteorder != "little":
                buffer.byteswap()
            raw = buffer.tobytes()
            stream.write(raw)
            file_digest.update(raw)
            buffer = array("H")

        for token_id in tokenizer.encode_iterable(chunks()):
            buffer.append(token_id)  # Also rejects IDs outside uint16 instead of wrapping.
            if token_id == special_id:
                special_count += 1
            if len(buffer) == write_buffer_ids:
                flush()
        flush()
        stream.flush()
        os.fsync(stream.fileno())
    assert partial.stat().st_size == token_count * 2
    partial.replace(output)
    result = {"identity": identity, "output": str(output), "token_count": token_count,
              "file_bytes": token_count * 2, "file_sha256": file_digest.hexdigest(),
              "source_range_sha256": source_digest.hexdigest(), "special_token_count": special_count,
              "encode_seconds": time.perf_counter() - started,
              "process_peak_vmhwm_bytes": rss_peak_bytes(), "encoding_stats": tokenizer.encoding_stats()}
    write_json(metadata_path, result)
    report()
    return result


def check_prefixes(source: Path, output: Path, shards: list[dict], tokenizer_name: str) -> list[dict]:
    tokenizer = load_tokenizer(tokenizer_name, **ENCODER_OPTIONS)
    checks = []
    offset = 0
    data = np.memmap(output, dtype="<u2", mode="r") if output.stat().st_size else np.empty(0, dtype="<u2")
    for shard in shards:
        start, end = shard["identity"]["start"], shard["identity"]["end"]
        with source.open("rb") as stream:
            stream.seek(start)
            raw = stream.read(min(1024**2, end - start))
        text = codecs.getincrementaldecoder("utf-8")().decode(raw, final=len(raw) == end - start)
        marker = text.find(SPECIAL, len(SPECIAL) if text.startswith(SPECIAL) else 0)
        if marker >= 0:
            text = text[:marker + len(SPECIAL)]
        elif len(raw) != end - start:
            checks.append({"token_offset": offset, "status": "skipped; no complete document within 1MiB"})
            offset += shard["token_count"]
            continue
        expected = tokenizer.encode(text)
        observed = data[offset:offset + len(expected)].tolist()
        if observed != expected or tokenizer.decode(observed) != text:
            raise AssertionError(f"ID/decode sample mismatch at token offset {offset}")
        checks.append({"token_offset": offset, "sample_ids": len(expected), "roundtrip_exact": True})
        offset += shard["token_count"]
    del data
    return checks


def export_job(name: str, directory: Path, workers: int) -> dict:
    tokenizer_name, filename = JOBS[name]
    source = ROOT / "data" / filename
    signature = source_signature(source, tokenizer_name)
    output, metadata_path = directory / f"{name}.bin", directory / f"{name}.json"
    if output.exists():
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if (metadata.get("signature") == signature and output.stat().st_size == metadata["token_count"] * 2
                    and sha256_file(output) == metadata["file_sha256"]):
                print(f"[{name}] verified existing export; skipping", flush=True)
                return metadata
        raise FileExistsError(f"Unverified existing output: {output}")
    started = time.perf_counter()
    boundaries = _find_file_chunk_boundaries(source, workers, [SPECIAL])
    parts_dir = directory / "parts" / name
    parts_dir.mkdir(parents=True, exist_ok=True)
    tasks = [{"input": str(source), "output": str(parts_dir / f"part-{i:03d}.bin"),
              "start": start, "end": end, "signature": signature, "label": f"{name} {i + 1}/{len(boundaries) - 1}"}
             for i, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])) if start < end]
    if not tasks:  # Empty corpus.
        tasks = [{"input": str(source), "output": str(parts_dir / "part-000.bin"),
                  "start": 0, "end": 0, "signature": signature, "label": f"{name} empty"}]
    print(f"[{name}] starting {len(tasks)} EOS-aligned ranges, {workers} workers", flush=True)
    shards = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
        for future in as_completed([executor.submit(encode_shard, task) for task in tasks]):
            shards.append(future.result())
            write_json(parts_dir / "progress.json", {"completed_shards": len(shards), "total_shards": len(tasks),
                                                     "token_count_completed": sum(s["token_count"] for s in shards)})
    shards.sort(key=lambda shard: shard["identity"]["start"])
    partial = output.with_suffix(".bin.partial")
    file_digest, id_digest = hashlib.sha256(), hashlib.sha256()
    count = sum(shard["token_count"] for shard in shards)
    if shutil.disk_usage(directory).free < count * 2 + 256 * 1024**2:
        raise OSError("Insufficient disk space to assemble the completed shards")
    print(f"[{name}] merging shards and hashing IDs", flush=True)
    with partial.open("wb") as stream:
        for shard in shards:
            shard_digest = hashlib.sha256()
            with Path(shard["output"]).open("rb") as part:
                for raw in iter(lambda: part.read(8 * 1024**2), b""):
                    stream.write(raw)
                    file_digest.update(raw)
                    shard_digest.update(raw)
                    id_digest.update(np.frombuffer(raw, dtype="<u2").astype("<u4").tobytes())
            assert shard_digest.hexdigest() == shard["file_sha256"]
        stream.flush()
        os.fsync(stream.fileno())
    assert partial.stat().st_size == count * 2
    # Full validation hashes were measured independently in a single process.
    validation = OUT_DIR / "tokenizer-validation-final-cache131k.json"
    if name.endswith("-valid") and validation.exists():
        report = json.loads(validation.read_text(encoding="utf-8"))
        dataset = "tinystories_valid" if name.startswith("tinystories") else "owt_valid"
        expected = next(r for r in report["full_validation_encoding"]
                        if r["dataset"] == dataset and r["tokenizer"] == tokenizer_name)
        assert count == expected["token_count"]
        assert id_digest.hexdigest() == expected["ids_sha256_native_uint32"]
    checks = check_prefixes(source, partial, shards, tokenizer_name)
    source_sha256 = sha256_file(source)
    assert source_signature(source, tokenizer_name) == signature
    metadata = {"status": "complete", "signature": signature, "input_sha256": source_sha256,
                "output": str(output.relative_to(ROOT)), "dtype": "<u2", "byte_order": "little",
                "token_count": count, "file_bytes": count * 2, "file_sha256": file_digest.hexdigest(),
                "ids_sha256_uint32le": id_digest.hexdigest(),
                "special_token": SPECIAL, "special_token_count": sum(s["special_token_count"] for s in shards),
                "text_policy": "Strict UTF-8; original newlines preserved; special tokens retained",
                "workers": workers, "ranges": len(shards), "sample_checks": checks,
                "total_seconds": time.perf_counter() - started,
                "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "shards": shards}
    write_json(metadata_path, metadata)
    partial.replace(output)
    print(f"[{name}] complete: {count:,} IDs, {count * 2 / 1024**3:.3f} GiB, "
          f"{metadata['total_seconds']:.1f}s", flush=True)
    # Remove only explicitly named, verified shard data after the final artifact is committed.
    for shard in shards:
        shard_path = Path(shard["output"]).resolve()
        if not shard_path.is_relative_to(parts_dir.resolve()):
            raise RuntimeError("Shard path escaped its output directory")
        shard_path.unlink()
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--jobs", nargs="+", choices=JOBS, default=list(JOBS))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "tokenized")
    parser.add_argument("--guard-child", action="store_true")
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.guard_child:
        command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--guard-child"]
        raise SystemExit(run_guarded(command, log_path=args.output_dir / "export-memory-guard.log",
                                    status_path=args.output_dir / "export-memory-guard.json",
                                    config=MemoryGuardConfig(min_available_mib=500), cwd=ROOT))
    manifest = {"status": "running", "dtype": "<u2", "requested_jobs": args.jobs, "files": {}}
    manifest_path = args.output_dir / "manifest.json"
    write_json(manifest_path, manifest)
    try:
        for name in args.jobs:
            # Reserve shards + final data using the measured compression ratio,
            # with 25% margin. Partial files remain recoverable on I/O failure.
            measured = json.loads((OUT_DIR / "tokenizer-validation-final-cache131k.json").read_text())
            tokenizer_name = JOBS[name][0]
            own_dataset = "tinystories_valid" if tokenizer_name == "tinystories_10k" else "owt_valid"
            ratio = next(r["bytes_per_token"] for r in measured["full_validation_encoding"]
                         if r["tokenizer"] == tokenizer_name and r["dataset"] == own_dataset)
            required = int(5 * (ROOT / "data" / JOBS[name][1]).stat().st_size / ratio) + 512 * 1024**2
            if shutil.disk_usage(args.output_dir).free < required:
                raise OSError(f"Insufficient disk headroom for {name}: require {required / 1024**3:.1f} GiB")
            manifest["files"][name] = export_job(name, args.output_dir, args.workers)
            write_json(manifest_path, manifest)
        manifest["status"] = "complete"
        write_json(manifest_path, manifest)
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(manifest_path, manifest)
        raise


if __name__ == "__main__":
    main()
