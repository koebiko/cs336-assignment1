"""Run the pre-optimization TinyStories BPE trainer for timing comparison."""

from __future__ import annotations

import json
import platform
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from cs336_basics.bpe import (
    _PRETOKEN_PATTERN,
    _change_pair_count,
    _compile_special_pattern,
    _iter_complete_text_chunks,
    _iter_plain_segments,
    _read_text_chunks,
    _select_pair,
    save_bpe_files,
)


@dataclass(slots=True)
class _BaselineNode:
    token: bytes
    previous: _BaselineNode | None = None
    following: _BaselineNode | None = None


@dataclass(slots=True)
class _BaselineSequence:
    head: _BaselineNode | None
    frequency: int


def _count_pretokens_baseline(text: str, special_pattern) -> Counter[tuple[bytes, ...]]:
    counts: Counter[tuple[bytes, ...]] = Counter()
    for segment in _iter_plain_segments(text, special_pattern):
        for match in _PRETOKEN_PATTERN.finditer(segment):
            raw_bytes = match.group().encode("utf-8")
            counts[tuple(bytes((byte,)) for byte in raw_bytes)] += 1
    return counts


def _make_sequence_baseline(tokens: tuple[bytes, ...], frequency: int) -> _BaselineSequence:
    head: _BaselineNode | None = None
    tail: _BaselineNode | None = None
    for token in tokens:
        node = _BaselineNode(token=token, previous=tail)
        if tail is None:
            head = node
        else:
            tail.following = node
        tail = node
    return _BaselineSequence(head=head, frequency=frequency)


def _add_edge_count_baseline(
    pair_counts: Counter[tuple[bytes, bytes]],
    left: _BaselineNode | None,
    right: _BaselineNode | None,
    amount: int,
) -> None:
    if left is not None and right is not None:
        _change_pair_count(pair_counts, (left.token, right.token), amount)


def _merge_pair_in_sequence_baseline(
    sequence: _BaselineSequence,
    pair: tuple[bytes, bytes],
    pair_counts: Counter[tuple[bytes, bytes]],
) -> None:
    current = sequence.head
    weight = sequence.frequency

    while current is not None and current.following is not None:
        following = current.following
        if (current.token, following.token) != pair:
            current = following
            continue

        previous = current.previous
        after = following.following

        _add_edge_count_baseline(pair_counts, previous, current, -weight)
        _add_edge_count_baseline(pair_counts, current, following, -weight)
        _add_edge_count_baseline(pair_counts, following, after, -weight)

        current.token += following.token
        current.following = after
        if after is not None:
            after.previous = current

        _add_edge_count_baseline(pair_counts, previous, current, weight)
        _add_edge_count_baseline(pair_counts, current, after, weight)

        current = current.following


def train_bpe_baseline(
    input_path: Path,
    vocab_size: int,
    special_tokens: list[str],
    chunk_size: int,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]], dict[str, float]]:
    vocab: dict[int, bytes] = {byte: bytes((byte,)) for byte in range(256)}
    token_to_id = {token: token_id for token_id, token in vocab.items()}
    for special_token in special_tokens:
        token_bytes = special_token.encode("utf-8")
        if token_bytes not in token_to_id:
            token_id = len(vocab)
            vocab[token_id] = token_bytes
            token_to_id[token_bytes] = token_id
    if vocab_size < len(vocab):
        raise ValueError("vocab_size must be at least the initial vocabulary size")

    special_pattern = _compile_special_pattern(special_tokens)
    timings: dict[str, float] = {}
    training_started = time.perf_counter()

    stage_started = time.perf_counter()
    pretoken_counts: Counter[tuple[bytes, ...]] = Counter()
    input_size = input_path.stat().st_size
    last_progress = [time.monotonic()]

    def report_read_progress(bytes_read: int) -> None:
        now = time.monotonic()
        if now - last_progress[0] >= 5:
            print(
                f"[baseline] pre-token count: {bytes_read / 1024**2:.1f}/"
                f"{input_size / 1024**2:.1f} MiB read",
                flush=True,
            )
            last_progress[0] = now

    print(f"[baseline] counting pre-tokens in {input_size / 1024**2:.1f} MiB", flush=True)
    chunks = _read_text_chunks(input_path, chunk_size, report_read_progress)
    complete_chunks = _iter_complete_text_chunks(chunks, special_tokens, special_pattern)
    for complete_chunk in complete_chunks:
        pretoken_counts.update(_count_pretokens_baseline(complete_chunk, special_pattern))
    timings["pretoken_count_seconds"] = time.perf_counter() - stage_started
    print(f"[baseline] pre-token count done in {timings['pretoken_count_seconds']:.2f}s", flush=True)

    stage_started = time.perf_counter()
    print("[baseline] building pre-token sequences", flush=True)
    sequences = [
        _make_sequence_baseline(tokens, frequency)
        for tokens, frequency in pretoken_counts.items()
    ]
    timings["sequence_build_seconds"] = time.perf_counter() - stage_started
    print(f"[baseline] sequence build done in {timings['sequence_build_seconds']:.2f}s", flush=True)

    stage_started = time.perf_counter()
    print("[baseline] counting initial pairs", flush=True)
    pair_counts: Counter[tuple[bytes, bytes]] = Counter()
    for sequence in sequences:
        node = sequence.head
        while node is not None and node.following is not None:
            _change_pair_count(
                pair_counts,
                (node.token, node.following.token),
                sequence.frequency,
            )
            node = node.following
    timings["initial_pair_count_seconds"] = time.perf_counter() - stage_started
    print(f"[baseline] initial pair count done in {timings['initial_pair_count_seconds']:.2f}s", flush=True)

    stage_started = time.perf_counter()
    merges: list[tuple[bytes, bytes]] = []
    last_progress[0] = time.monotonic()
    while len(vocab) < vocab_size:
        pair = _select_pair(pair_counts)
        if pair is None:
            break
        for sequence in sequences:
            _merge_pair_in_sequence_baseline(sequence, pair, pair_counts)
        vocab[len(vocab)] = pair[0] + pair[1]
        merges.append(pair)
        now = time.monotonic()
        if now - last_progress[0] >= 5:
            print(f"[baseline] merging: vocab {len(vocab):,}/{vocab_size:,}", flush=True)
            last_progress[0] = now
    timings["merge_seconds"] = time.perf_counter() - stage_started
    print(f"[baseline] merge done in {timings['merge_seconds']:.2f}s", flush=True)
    timings["train_bpe_total_seconds"] = time.perf_counter() - training_started
    return vocab, merges, timings


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    input_path = root / "data" / "TinyStoriesV2-GPT4-train.txt"
    output_dir = root / "outputs" / "tokenizer"
    output_dir.mkdir(parents=True, exist_ok=True)

    vocab_size = 10_000
    special_tokens = ["<|endoftext|>"]
    chunk_size = 32 * 1024 * 1024
    output_stem = "tinystories-10k-baseline-rerun"
    run_started = time.perf_counter()

    vocab, merges, timings = train_bpe_baseline(
        input_path,
        vocab_size,
        special_tokens,
        chunk_size,
    )

    vocab_path = output_dir / f"{output_stem}-vocab.json"
    merges_path = output_dir / f"{output_stem}-merges.json"
    save_started = time.perf_counter()
    save_bpe_files(vocab, merges, vocab_path, merges_path)
    save_seconds = time.perf_counter() - save_started
    total_wall_seconds = time.perf_counter() - run_started

    metadata = {
        "implementation": "baseline_full_sequence_scan_tuple_keys",
        "input_path": str(input_path.relative_to(root)),
        "input_size_bytes": input_path.stat().st_size,
        "vocab_size_target": vocab_size,
        "vocab_size_actual": len(vocab),
        "merge_count": len(merges),
        "special_tokens": special_tokens,
        "chunk_size_bytes": chunk_size,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "phase_times_seconds": timings,
        "save_artifacts_seconds": save_seconds,
        "total_wall_seconds": total_wall_seconds,
        "vocab_path": str(vocab_path.relative_to(root)),
        "merges_path": str(merges_path.relative_to(root)),
    }
    metadata_path = output_dir / f"{output_stem}-metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"vocab_size={len(vocab)}, merge_count={len(merges)}")
    print(f"phase_times_seconds={json.dumps(timings, sort_keys=True)}")
    print(f"save_artifacts_seconds={save_seconds:.2f}")
    print(f"total_wall_seconds={total_wall_seconds:.2f}")
    print(f"metadata={metadata_path.relative_to(root)}")


if __name__ == "__main__":
    main()
