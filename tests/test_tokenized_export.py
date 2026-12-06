"""Verify endian layout, EOS-aligned shards, decoding and resume validation."""

import hashlib

import numpy as np
import pytest

from cs336_basics.bpe import ReferenceTokenizer, save_bpe_files, _find_file_chunk_boundaries
from scripts import export_tokenized_data as export


def fixture_tokenizer(tmp_path, monkeypatch):
    vocab = {i: bytes([i]) for i in range(256)}
    merges = [(b"a", b"b"), (b"ab", b"c"), (b"'", b"l"), (b"'l", b"l")]
    vocab.update({256: b"ab", 257: b"abc", 258: b"'l", 259: b"'ll"})
    vocab_path, merges_path = tmp_path / "vocab.json", tmp_path / "merges.json"
    save_bpe_files(vocab, merges, vocab_path, merges_path)
    monkeypatch.setitem(export.TOKENIZERS, "fixture", (vocab_path, merges_path))
    return ReferenceTokenizer(vocab, merges, [export.SPECIAL])


def test_export_shards_preserve_ids_endianness_utf8_and_resume(tmp_path, monkeypatch):
    reference = fixture_tokenizer(tmp_path, monkeypatch)
    text = ("we'll abc 牛🙃\r\n  abc\t" + export.SPECIAL + "\n") * 35
    source = tmp_path / "source.txt"
    source.write_bytes(text.encode("utf-8"))
    boundaries = _find_file_chunk_boundaries(source, 4, [export.SPECIAL])
    tasks = [{"input": str(source), "output": str(tmp_path / f"part-{i}.bin"),
              "start": start, "end": end, "signature": {"tokenizer": "fixture"},
              "label": f"fixture-{i}", "read_chunk_bytes": 4, "write_buffer_ids": 11}
             for i, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:]))]
    shards = [export.encode_shard(task) for task in tasks]
    combined = b"".join((tmp_path / f"part-{i}.bin").read_bytes() for i in range(len(tasks)))
    expected = reference.encode(text)
    assert np.frombuffer(combined, dtype="<u2").tolist() == expected
    assert reference.decode(np.frombuffer(combined, dtype="<u2").tolist()) == text
    assert len(combined) == len(expected) * 2
    assert sum(row["special_token_count"] for row in shards) == 35
    first = tmp_path / "part-0.bin"
    modified_time = first.stat().st_mtime_ns
    assert export.encode_shard(tasks[0]) == shards[0]
    assert first.stat().st_mtime_ns == modified_time
    first.write_bytes(first.read_bytes() + b"\x00\x00")
    recovered = export.encode_shard(tasks[0])
    assert recovered["file_sha256"] == shards[0]["file_sha256"]
    assert hashlib.sha256(first.read_bytes()).hexdigest() == recovered["file_sha256"]
    output = tmp_path / "combined.bin"
    output.write_bytes(combined)
    checks = export.check_prefixes(source, output, shards, "fixture")
    assert all(check["roundtrip_exact"] for check in checks)


def test_export_rejects_uint16_overflow(tmp_path, monkeypatch):
    vocab, merges = tmp_path / "wide-vocab.json", tmp_path / "wide-merges.json"
    save_bpe_files({65536: b"a"}, [], vocab, merges)
    monkeypatch.setitem(export.TOKENIZERS, "wide", (vocab, merges))
    source = tmp_path / "text.txt"
    source.write_text("a", encoding="utf-8")
    task = {"input": str(source), "output": str(tmp_path / "wide.bin"), "start": 0, "end": 1,
            "signature": {"tokenizer": "wide"}, "label": "wide"}
    with pytest.raises(ValueError, match="uint16"):
        export.encode_shard(task)
