"""Byte-level BPE training used by Assignment 1."""

from __future__ import annotations

import heapq
import itertools
import json
import codecs
import time
import sys
from array import array
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import psutil
import regex


_PRETOKEN_PATTERN = regex.compile(
    r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)

_PROCESS_CPU_SAMPLES: dict[int, tuple[float, float, float]] = {}
_SWAP_IO_SAMPLE: tuple[float, int, int] | None = None


def _format_resource_snapshot() -> str:
    """Describe the trainer process tree and memory state for progress diagnostics."""
    global _SWAP_IO_SAMPLE

    try:
        parent = psutil.Process()
        processes = [parent, *parent.children(recursive=True)]
        process_stats: list[str] = []
        total_rss = 0
        current_pids: set[int] = set()
        sample_time = time.monotonic()
        for process in processes:
            try:
                rss = process.memory_info().rss
                total_rss += rss
                cpu_times = process.cpu_times()
                cpu_seconds = cpu_times.user + cpu_times.system
                create_time = process.create_time()
                current_pids.add(process.pid)
                previous_sample = _PROCESS_CPU_SAMPLES.get(process.pid)
                if previous_sample is None or previous_sample[2] != create_time:
                    cpu_label = "CPU预热"
                else:
                    previous_time, previous_cpu_seconds, _ = previous_sample
                    interval = max(sample_time - previous_time, 1e-9)
                    cpu_percent = max(0.0, (cpu_seconds - previous_cpu_seconds) / interval * 100)
                    cpu_label = f"{cpu_percent:.0f}%CPU"
                _PROCESS_CPU_SAMPLES[process.pid] = (sample_time, cpu_seconds, create_time)
                process_stats.append(f"{process.pid}:{cpu_label}/{rss / (1024**2):.0f}MiB")
            except psutil.Error:
                continue
        for stale_pid in _PROCESS_CPU_SAMPLES.keys() - current_pids:
            del _PROCESS_CPU_SAMPLES[stale_pid]

        memory = psutil.virtual_memory()
        swap = psutil.swap_memory()
        if hasattr(swap, "sin") and hasattr(swap, "sout"):
            if _SWAP_IO_SAMPLE is None:
                swap_io_label = "swap I/O预热"
            else:
                previous_time, previous_in, previous_out = _SWAP_IO_SAMPLE
                interval = max(sample_time - previous_time, 1e-9)
                swap_in_rate = max(0, swap.sin - previous_in) / interval / (1024**2)
                swap_out_rate = max(0, swap.sout - previous_out) / interval / (1024**2)
                swap_io_label = f"swap读入={swap_in_rate:.1f}MiB/s,写出={swap_out_rate:.1f}MiB/s"
            _SWAP_IO_SAMPLE = (sample_time, swap.sin, swap.sout)
        else:
            swap_io_label = "swap I/O速率不可用"
        return (
            f"进程树 RSS 合计≈{total_rss / (1024**3):.2f}GiB"
            f"（PID:CPU/RSS={', '.join(process_stats)}）；"
            f"WSL 可用内存={memory.available / (1024**3):.2f}/{memory.total / (1024**3):.2f}GiB；"
            f"swap占用={swap.used / (1024**3):.2f}/{swap.total / (1024**3):.2f}GiB；{swap_io_label}"
        )
    except psutil.Error as error:
        return f"资源快照不可用：{error}"


@dataclass(eq=False, slots=True)
class _Node:
    token: bytes
    previous: _Node | None = None
    following: _Node | None = None
    position: int = 0


@dataclass(eq=False, slots=True)
class _PretokenSequence:
    head: _Node | None
    frequency: int


def _compile_special_pattern(special_tokens: list[str]):
    if any(token == "" for token in special_tokens):
        raise ValueError("Special tokens must be non-empty strings")
    if not special_tokens:
        return None
    ordered_tokens = sorted(special_tokens, key=len, reverse=True)
    return regex.compile("|".join(regex.escape(token) for token in ordered_tokens))


def _iter_plain_segments(text: str, special_pattern) -> Iterator[str]:
    """Yield text between special tokens without materializing a split list."""
    if special_pattern is None:
        yield text
        return

    cursor = 0
    for match in special_pattern.finditer(text):
        if cursor < match.start():
            yield text[cursor : match.start()]
        cursor = match.end()
    if cursor < len(text):
        yield text[cursor:]


def _count_pretokens(text: str, special_pattern) -> Counter[str]:
    """Count string pre-tokens, treating special tokens as hard boundaries."""
    counts: Counter[str] = Counter()

    for segment in _iter_plain_segments(text, special_pattern):
        for match in _PRETOKEN_PATTERN.finditer(segment):
            counts[match.group()] += 1

    return counts


def _special_suffix_length(text: str, special_tokens: list[str]) -> int:
    """Length of the longest suffix that could continue into a special token."""
    suffix_length = 0
    for special_token in special_tokens:
        limit = min(len(text), len(special_token))
        for length in range(1, limit + 1):
            if length > suffix_length and text.endswith(special_token[:length]):
                suffix_length = length
    return suffix_length


def _split_trailing_pretoken(text: str, special_pattern) -> tuple[str, str]:
    """Keep the last pre-token so a following text chunk can extend it."""
    if not text:
        return "", ""

    tail_start = 0
    if special_pattern is not None:
        for match in special_pattern.finditer(text):
            tail_start = match.end()

    trailing_segment = text[tail_start:]
    last_match = None
    for match in _PRETOKEN_PATTERN.finditer(trailing_segment):
        last_match = match

    if last_match is None or last_match.end() != len(trailing_segment):
        return text, ""

    split_at = tail_start + last_match.start()
    return text[:split_at], text[split_at:]


def _iter_complete_text_chunks(
    chunks: Iterable[str],
    special_tokens: list[str],
    special_pattern,
) -> Iterator[str]:
    """Join chunk boundaries only where a pre-token or special token may continue."""
    pending = ""
    for chunk in chunks:
        combined = pending + chunk
        special_tail_length = _special_suffix_length(combined, special_tokens)
        if special_tail_length:
            processable = combined[:-special_tail_length]
            pending_special = combined[-special_tail_length:]
        else:
            processable = combined
            pending_special = ""

        complete_text, pending_pretoken = _split_trailing_pretoken(processable, special_pattern)
        pending = pending_pretoken + pending_special
        if complete_text:
            yield complete_text

    if pending:
        yield pending


def _read_text_chunks(
    input_path: str | Path,
    chunk_size: int,
    on_bytes_read: Callable[[int], None] | None = None,
) -> Iterator[str]:
    """Read byte chunks with universal-newline normalization and UTF-8 decoding."""
    decoder = codecs.getincrementaldecoder("utf-8")()
    pending_carriage_return = False
    total_bytes_read = 0
    with Path(input_path).open("rb") as corpus_file:
        while raw_chunk := corpus_file.read(chunk_size):
            total_bytes_read += len(raw_chunk)
            if on_bytes_read is not None:
                on_bytes_read(total_bytes_read)
            if pending_carriage_return:
                raw_chunk = b"\r" + raw_chunk
                pending_carriage_return = False

            if raw_chunk.endswith(b"\r"):
                raw_chunk = raw_chunk[:-1]
                pending_carriage_return = True

            normalized_chunk = raw_chunk.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            text_chunk = decoder.decode(normalized_chunk, final=False)
            if text_chunk:
                yield text_chunk

        if pending_carriage_return:
            text_chunk = decoder.decode(b"\n", final=False)
            if text_chunk:
                yield text_chunk

        final_text = decoder.decode(b"", final=True)
        if final_text:
            yield final_text


def _read_text_range_chunks(
    input_path: str | Path,
    start: int,
    end: int,
    chunk_size: int,
) -> Iterator[str]:
    """Stream-decode a byte range with the same newline handling as _read_text_chunks."""
    decoder = codecs.getincrementaldecoder("utf-8")()
    pending_carriage_return = False
    remaining = end - start
    with Path(input_path).open("rb") as corpus_file:
        corpus_file.seek(start)
        while remaining > 0:
            raw_chunk = corpus_file.read(min(chunk_size, remaining))
            if not raw_chunk:
                break
            remaining -= len(raw_chunk)

            if pending_carriage_return:
                raw_chunk = b"\r" + raw_chunk
                pending_carriage_return = False

            if raw_chunk.endswith(b"\r"):
                raw_chunk = raw_chunk[:-1]
                pending_carriage_return = True

            normalized_chunk = raw_chunk.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            text_chunk = decoder.decode(normalized_chunk, final=False)
            if text_chunk:
                yield text_chunk

        if pending_carriage_return:
            text_chunk = decoder.decode(b"\n", final=False)
            if text_chunk:
                yield text_chunk

        final_text = decoder.decode(b"", final=True)
        if final_text:
            yield final_text


def _find_next_special_boundary(
    corpus_file,
    start: int,
    file_size: int,
    special_token_bytes: tuple[bytes, ...],
) -> int:
    """Find the next special-token start at or after start, scanning with overlap."""
    if start >= file_size:
        return file_size

    overlap_size = max((len(token) for token in special_token_bytes), default=1) - 1
    scan_position = start
    overlap = b""
    corpus_file.seek(start)

    while raw_chunk := corpus_file.read(64 * 1024):
        window = overlap + raw_chunk
        window_start = scan_position - len(overlap)
        earliest_match: int | None = None

        for marker in special_token_bytes:
            match_start = window.find(marker)
            while match_start >= 0:
                absolute_start = window_start + match_start
                if absolute_start >= start:
                    if earliest_match is None or absolute_start < earliest_match:
                        earliest_match = absolute_start
                    break
                match_start = window.find(marker, match_start + 1)

        if earliest_match is not None:
            return earliest_match

        scan_position += len(raw_chunk)
        if overlap_size:
            overlap = window[-overlap_size:]

    return file_size


def _find_file_chunk_boundaries(
    input_path: str | Path,
    desired_num_chunks: int,
    special_tokens: list[str],
) -> list[int]:
    """Choose approximately even byte ranges whose internal boundaries start at specials."""
    file_size = Path(input_path).stat().st_size
    if desired_num_chunks <= 1 or file_size == 0:
        return [0, file_size]

    marker_bytes = tuple(dict.fromkeys(token.encode("utf-8") for token in special_tokens if token))
    if not marker_bytes:
        return [0, file_size]

    boundaries = [0]
    with Path(input_path).open("rb") as corpus_file:
        for chunk_index in range(1, desired_num_chunks):
            estimated_start = file_size * chunk_index // desired_num_chunks
            boundaries.append(
                _find_next_special_boundary(corpus_file, estimated_start, file_size, marker_bytes)
            )
    boundaries.append(file_size)
    return sorted(set(boundaries))


def _count_pretokens_in_file_range(
    task: tuple[str, int, int, int, tuple[str, ...]],
) -> Counter[str]:
    """Worker: stream-count pre-tokens in one special-boundary-aligned file range."""
    input_path, start, end, chunk_size, special_tokens = task
    special_token_list = list(special_tokens)
    special_pattern = _compile_special_pattern(special_token_list)
    text_chunks = _read_text_range_chunks(input_path, start, end, chunk_size)
    complete_chunks = _iter_complete_text_chunks(text_chunks, special_token_list, special_pattern)
    counts: Counter[str] = Counter()
    for complete_chunk in complete_chunks:
        counts.update(_count_pretokens(complete_chunk, special_pattern))
    return counts


def _make_sequence(pretoken: str, frequency: int) -> _PretokenSequence:
    head: _Node | None = None
    tail: _Node | None = None
    for position, byte in enumerate(pretoken.encode("utf-8")):
        node = _Node(token=bytes((byte,)), previous=tail, position=position)
        if tail is None:
            head = node
        else:
            tail.following = node
        tail = node
    return _PretokenSequence(head=head, frequency=frequency)


def _change_pair_count(pair_counts: Counter[tuple[bytes, bytes]], pair: tuple[bytes, bytes], amount: int) -> None:
    updated = pair_counts[pair] + amount
    if updated < 0:
        raise RuntimeError(f"Pair count became negative for {pair!r}")
    if updated == 0:
        pair_counts.pop(pair, None)
    else:
        pair_counts[pair] = updated


_OccurrenceIndex = dict[tuple[bytes, bytes], dict[_PretokenSequence, set[_Node]]]


def _change_edge_count(
    pair_counts: Counter[tuple[bytes, bytes]],
    occurrences: _OccurrenceIndex,
    sequence: _PretokenSequence,
    left: _Node | None,
    right: _Node | None,
    amount: int,
) -> None:
    if left is None or right is None:
        return

    pair = (left.token, right.token)
    _change_pair_count(pair_counts, pair, amount)

    if amount > 0:
        occurrences.setdefault(pair, {}).setdefault(sequence, set()).add(left)
        return

    sequences = occurrences.get(pair)
    if sequences is None:
        raise RuntimeError(f"Missing occurrence index for pair {pair!r}")
    left_nodes = sequences.get(sequence)
    if left_nodes is None or left not in left_nodes:
        raise RuntimeError(f"Missing occurrence for pair {pair!r}")
    left_nodes.remove(left)
    if not left_nodes:
        del sequences[sequence]
    if not sequences:
        del occurrences[pair]


def _select_pair(pair_counts: Counter[tuple[bytes, bytes]]) -> tuple[bytes, bytes] | None:
    """Build a max-heap ordered by frequency and then by pair lexicographic order."""
    if not pair_counts:
        return None

    heap = [(frequency, pair) for pair, frequency in pair_counts.items()]

    def sift_down(index: int) -> None:
        size = len(heap)
        while True:
            largest = index
            left = 2 * index + 1
            right = left + 1
            if left < size and heap[left] > heap[largest]:
                largest = left
            if right < size and heap[right] > heap[largest]:
                largest = right
            if largest == index:
                return
            heap[index], heap[largest] = heap[largest], heap[index]
            index = largest

    for index in range(len(heap) // 2 - 1, -1, -1):
        sift_down(index)

    return heap[0][1]


def _merge_pair_occurrences(
    pair: tuple[bytes, bytes],
    pair_counts: Counter[tuple[bytes, bytes]],
    occurrences: _OccurrenceIndex,
    on_progress: Callable[[str], None] | None = None,
) -> None:
    sequence_occurrences = occurrences.get(pair)
    if not sequence_occurrences:
        raise RuntimeError(f"Pair {pair!r} has a positive count but no indexed occurrences")

    # Snapshot the index before mutating it. Candidate node positions are stable
    # across merges, so sorting preserves the old left-to-right merge behavior.
    occurrence_groups = list(sequence_occurrences.items())
    last_progress_time = time.monotonic()
    for group_index, (sequence, left_nodes) in enumerate(occurrence_groups, start=1):
        now = time.monotonic()
        if on_progress is not None and now - last_progress_time >= 10:
            on_progress(
                f"合并 pair={pair!r}：开始整理出现组 {group_index:,}/{len(occurrence_groups):,}，"
                f"本组候选 {len(left_nodes):,} 个"
            )
            last_progress_time = now
        candidates = sorted(left_nodes, key=lambda node: node.position)
        weight = sequence.frequency

        for candidate_index, current in enumerate(candidates, start=1):
            now = time.monotonic()
            if on_progress is not None and now - last_progress_time >= 10:
                on_progress(
                    f"合并 pair={pair!r}：出现组 {group_index:,}/{len(occurrence_groups):,}，"
                    f"候选 {candidate_index:,}/{len(candidates):,}，节点位置 {current.position:,}"
                )
                last_progress_time = now
            following = current.following
            if following is None or following.previous is not current:
                continue
            if (current.token, following.token) != pair:
                continue

            previous = current.previous
            after = following.following

            _change_edge_count(pair_counts, occurrences, sequence, previous, current, -weight)
            _change_edge_count(pair_counts, occurrences, sequence, current, following, -weight)
            _change_edge_count(pair_counts, occurrences, sequence, following, after, -weight)

            current.token += following.token
            current.following = after
            if after is not None:
                after.previous = current

            _change_edge_count(pair_counts, occurrences, sequence, previous, current, weight)
            _change_edge_count(pair_counts, occurrences, sequence, current, after, weight)


def train_bpe(
    input_path: str | Path,
    vocab_size: int,
    special_tokens: list[str],
    *,
    chunk_size: int = 32 * 1024 * 1024,
    pretoken_workers: int = 1,
    show_progress: bool = False,
    on_progress: Callable[[str], None] | None = None,
    on_phase_timing: Callable[[str, float], None] | None = None,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Train byte-level BPE from a streamed UTF-8 corpus."""
    if vocab_size < 0:
        raise ValueError("vocab_size must be non-negative")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive number of bytes")
    if pretoken_workers <= 0:
        raise ValueError("pretoken_workers must be a positive integer")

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
    pretoken_counts: Counter[str] = Counter()
    training_started = time.monotonic()
    last_progress_time = training_started
    progress_enabled = show_progress or on_progress is not None
    input_size = Path(input_path).stat().st_size

    def report(message: str) -> None:
        nonlocal last_progress_time
        elapsed = time.monotonic() - training_started
        line = f"[train_bpe {elapsed:,.0f}s] {message}"
        if show_progress:
            print(line, flush=True)
        if on_progress is not None:
            on_progress(line)
        last_progress_time = time.monotonic()

    def report_read_progress(bytes_read: int) -> None:
        nonlocal last_progress_time
        now = time.monotonic()
        if progress_enabled and now - last_progress_time >= 5:
            elapsed = max(now - training_started, 1e-9)
            mib_read = bytes_read / (1024 * 1024)
            mib_total = input_size / (1024 * 1024)
            speed = mib_read / elapsed
            report(f"读取和预分词：{mib_read:.1f}/{mib_total:.1f} MiB，平均 {speed:.2f} MiB/s")

    pretoken_count_started = time.monotonic()
    if pretoken_workers > 1 and special_tokens:
        desired_num_chunks = pretoken_workers * 2
        boundaries = _find_file_chunk_boundaries(input_path, desired_num_chunks, special_tokens)
        tasks = [
            (str(input_path), start, end, chunk_size, tuple(special_tokens))
            for start, end in zip(boundaries[:-1], boundaries[1:])
            if start < end
        ]
        if len(tasks) > 1:
            report(
                f"开始并行统计 pre-token：{len(tasks)} 个文件范围，"
                f"{min(pretoken_workers, len(tasks))} 个 worker"
            )
            with ProcessPoolExecutor(max_workers=pretoken_workers) as executor:
                pending = {executor.submit(_count_pretokens_in_file_range, task) for task in tasks}
                completed_count = 0
                while pending:
                    completed, pending = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
                    if not completed:
                        report(
                            f"并行统计 pre-token 仍在运行：已完成 {completed_count}/{len(tasks)} 个范围；"
                            f"{_format_resource_snapshot()}"
                        )
                        continue
                    for future in completed:
                        pretoken_counts.update(future.result())
                        completed_count += 1
                        report(
                            f"并行统计 pre-token：已完成 {completed_count}/{len(tasks)} 个文件范围；"
                            f"{_format_resource_snapshot()}"
                        )
                    completed.clear()
        else:
            report("语料中没有足够的特殊词元边界，改用单进程统计 pre-token")
            text_chunks = _read_text_chunks(
                input_path,
                chunk_size,
                report_read_progress if progress_enabled else None,
            )
            complete_chunks = _iter_complete_text_chunks(text_chunks, special_tokens, special_pattern)
            processed_chunk_count = 0
            for complete_chunk in complete_chunks:
                pretoken_counts.update(_count_pretokens(complete_chunk, special_pattern))
                processed_chunk_count += 1
                now = time.monotonic()
                if progress_enabled and now - last_progress_time >= 5:
                    report(f"统计 pre-token：已处理 {processed_chunk_count:,} 个文本块")
    else:
        if pretoken_workers > 1:
            report("未提供特殊词元边界，改用单进程统计 pre-token")
        else:
            report(f"开始读取语料：{input_size / (1024 * 1024):.1f} MiB")
        text_chunks = _read_text_chunks(
            input_path,
            chunk_size,
            report_read_progress if progress_enabled else None,
        )
        complete_chunks = _iter_complete_text_chunks(text_chunks, special_tokens, special_pattern)
        processed_chunk_count = 0
        for complete_chunk in complete_chunks:
            pretoken_counts.update(_count_pretokens(complete_chunk, special_pattern))
            processed_chunk_count += 1
            now = time.monotonic()
            if progress_enabled and now - last_progress_time >= 5:
                report(f"统计 pre-token：已处理 {processed_chunk_count:,} 个文本块")
    if on_phase_timing is not None:
        on_phase_timing("pretoken_count_seconds", time.monotonic() - pretoken_count_started)
    report(f"语料统计完成：{len(pretoken_counts):,} 种不同的 pre-token 序列")

    report("开始构建 pre-token 链表")
    sequence_build_started = time.monotonic()
    sequences = []
    for index, (pretoken, frequency) in enumerate(pretoken_counts.items(), start=1):
        sequences.append(_make_sequence(pretoken, frequency))
        now = time.monotonic()
        if progress_enabled and index % 100_000 == 0 and now - last_progress_time >= 5:
            report(
                f"构建 pre-token 链表：{index:,}/{len(pretoken_counts):,}；"
                f"{_format_resource_snapshot()}"
            )
    del pretoken_counts
    if on_phase_timing is not None:
        on_phase_timing("sequence_build_seconds", time.monotonic() - sequence_build_started)

    report("开始统计相邻 pair 频次")
    pair_count_started = time.monotonic()
    pair_counts: Counter[tuple[bytes, bytes]] = Counter()
    occurrences: _OccurrenceIndex = {}
    pair_edges_processed = 0
    last_pair_heartbeat = pair_count_started
    last_pair_heartbeat_edges = 0
    for index, sequence in enumerate(sequences, start=1):
        node = sequence.head
        while node is not None and node.following is not None:
            current_position = node.position
            _change_edge_count(
                pair_counts,
                occurrences,
                sequence,
                node,
                node.following,
                sequence.frequency,
            )
            pair_edges_processed += 1
            node = node.following
            now = time.monotonic()
            if progress_enabled and now - last_pair_heartbeat >= 10:
                interval = max(now - last_pair_heartbeat, 1e-9)
                edge_rate = (pair_edges_processed - last_pair_heartbeat_edges) / interval
                report(
                    f"统计相邻 pair 心跳：已完成序列 {index:,}/{len(sequences):,}；"
                    f"累计边 {pair_edges_processed:,}，当前序列节点位置 {current_position:,}，"
                    f"近段速度 {edge_rate:,.0f} 边/秒；{_format_resource_snapshot()}"
                )
                last_pair_heartbeat = time.monotonic()
                last_pair_heartbeat_edges = pair_edges_processed
        now = time.monotonic()
        if progress_enabled and index % 100_000 == 0 and now - last_progress_time >= 5:
            report(
                f"统计相邻 pair：{index:,}/{len(sequences):,} 个序列；"
                f"累计边 {pair_edges_processed:,}；{_format_resource_snapshot()}"
            )
    if on_phase_timing is not None:
        on_phase_timing("initial_pair_index_seconds", time.monotonic() - pair_count_started)
    report(f"pair 统计完成：{len(pair_counts):,} 种 pair；开始合并")

    merges: list[tuple[bytes, bytes]] = []
    merge_started = time.monotonic()

    def report_merge_progress(message: str) -> None:
        report(f"合并过程心跳：{message}；{_format_resource_snapshot()}")

    merge_progress_callback = report_merge_progress if progress_enabled else None
    while len(vocab) < vocab_size:
        pair = _select_pair(pair_counts)
        if pair is None:
            break

        occurrence_groups = occurrences.get(pair, {})
        if progress_enabled and (not merges or time.monotonic() - last_progress_time >= 5):
            report(
                f"开始合并 pair={pair!r}，频次={pair_counts[pair]:,}，"
                f"出现组={len(occurrence_groups):,}；{_format_resource_snapshot()}"
            )
        _merge_pair_occurrences(
            pair,
            pair_counts,
            occurrences,
            on_progress=merge_progress_callback,
        )

        merged_token = pair[0] + pair[1]
        vocab[len(vocab)] = merged_token
        merges.append(pair)
        now = time.monotonic()
        if progress_enabled and now - last_progress_time >= 5:
            elapsed = max(now - training_started, 1e-9)
            report(
                f"合并中：词表 {len(vocab):,}/{vocab_size:,}，"
                f"已合并 {len(merges):,} 个，平均 {len(merges) / elapsed:.2f} 次/秒；"
                f"{_format_resource_snapshot()}"
            )
    if on_phase_timing is not None:
        on_phase_timing("merge_seconds", time.monotonic() - merge_started)

    elapsed = time.monotonic() - training_started
    if on_phase_timing is not None:
        on_phase_timing("train_bpe_total_seconds", elapsed)
    report(
        f"训练完成：词表 {len(vocab):,}，合并 {len(merges):,} 个，"
        f"总耗时 {elapsed / 60:.1f} 分钟"
    )

    return vocab, merges


def save_bpe_files(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    vocab_filepath: str | Path,
    merges_filepath: str | Path,
) -> None:
    """Save a BPE vocabulary and ordered merges as JSON using hexadecimal bytes."""
    serialized_vocab = {str(token_id): token.hex() for token_id, token in vocab.items()}
    serialized_merges = [[left.hex(), right.hex()] for left, right in merges]

    Path(vocab_filepath).write_text(
        json.dumps(serialized_vocab, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    Path(merges_filepath).write_text(
        json.dumps(serialized_merges, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


@dataclass(eq=False, slots=True)
class _EncodeNode:
    token: bytes
    previous: _EncodeNode | None = None
    following: _EncodeNode | None = None
    active: bool = True


class ReferenceTokenizer:
    """A byte-level BPE tokenizer built from a vocabulary and ordered merges."""

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ) -> None:
        self.vocab = dict(vocab)
        self.merges = list(merges)
        self.special_tokens = list(dict.fromkeys(special_tokens or []))

        self._token_to_id: dict[bytes, int] = {token: token_id for token_id, token in self.vocab.items()}
        self._special_to_id: dict[str, int] = {}
        for special_token in self.special_tokens:
            if special_token == "":
                raise ValueError("Special tokens must be non-empty strings")
            token_bytes = special_token.encode("utf-8")
            token_id = self._token_to_id.get(token_bytes)
            if token_id is None:
                token_id = max(self.vocab, default=-1) + 1
                self.vocab[token_id] = token_bytes
                self._token_to_id[token_bytes] = token_id
            self._special_to_id[special_token] = token_id

        self._merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        ordered_specials = sorted(self.special_tokens, key=len, reverse=True)
        if ordered_specials:
            self._special_pattern = regex.compile(
                "(" + "|".join(regex.escape(token) for token in ordered_specials) + ")"
            )
        else:
            self._special_pattern = None

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str | Path,
        merges_filepath: str | Path,
        special_tokens: list[str] | None = None,
        **kwargs: int,
    ) -> Tokenizer:
        """Load hexadecimal JSON vocabulary and merge files."""
        serialized_vocab = json.loads(Path(vocab_filepath).read_text(encoding="utf-8"))
        serialized_merges = json.loads(Path(merges_filepath).read_text(encoding="utf-8"))

        vocab = {int(token_id): bytes.fromhex(token_hex) for token_id, token_hex in serialized_vocab.items()}
        merges = [(bytes.fromhex(left), bytes.fromhex(right)) for left, right in serialized_merges]
        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens, **kwargs)

    def _push_candidate(
        self,
        heap: list[tuple[int, int, _EncodeNode, _EncodeNode]],
        sequence_number: itertools.count,
        left: _EncodeNode | None,
        right: _EncodeNode | None,
    ) -> None:
        if left is None or right is None:
            return
        rank = self._merge_ranks.get((left.token, right.token))
        if rank is not None:
            heapq.heappush(heap, (rank, next(sequence_number), left, right))

    def _encode_pretoken(self, pretoken: str) -> list[int]:
        byte_tokens = [bytes((byte,)) for byte in pretoken.encode("utf-8")]
        if not byte_tokens:
            return []

        nodes = [_EncodeNode(token) for token in byte_tokens]
        for left, right in zip(nodes, nodes[1:]):
            left.following = right
            right.previous = left
        head = nodes[0]

        heap: list[tuple[int, int, _EncodeNode, _EncodeNode]] = []
        sequence_number = itertools.count()
        for left, right in zip(nodes, nodes[1:]):
            self._push_candidate(heap, sequence_number, left, right)

        while heap:
            rank, _, left, right = heapq.heappop(heap)
            if not left.active or not right.active:
                continue
            if left.following is not right or right.previous is not left:
                continue
            if self._merge_ranks.get((left.token, right.token)) != rank:
                continue

            previous = left.previous
            following = right.following
            merged = _EncodeNode(
                token=left.token + right.token,
                previous=previous,
                following=following,
            )

            if previous is None:
                head = merged
            else:
                previous.following = merged
            if following is not None:
                following.previous = merged

            left.active = False
            right.active = False
            left.previous = None
            left.following = None
            right.previous = None
            right.following = None

            self._push_candidate(heap, sequence_number, previous, merged)
            self._push_candidate(heap, sequence_number, merged, following)

        token_ids: list[int] = []
        node: _EncodeNode | None = head
        while node is not None:
            token_ids.append(self._token_to_id[node.token])
            node = node.following
        return token_ids

    def _iter_encode_text(self, text: str) -> Iterator[int]:
        """Encode text whose right boundary is known to be complete."""
        if self._special_pattern is None:
            segments = [text]
        else:
            segments = regex.split(self._special_pattern, text)

        for segment in segments:
            special_id = self._special_to_id.get(segment)
            if special_id is not None:
                yield special_id
                continue

            for match in _PRETOKEN_PATTERN.finditer(segment):
                yield from self._encode_pretoken(match.group())

    def _special_suffix_length(self, text: str) -> int:
        """Return the longest suffix that could continue into a special token."""
        suffix_length = 0
        for special_token in self.special_tokens:
            limit = min(len(text), len(special_token))
            for length in range(1, limit + 1):
                if length > suffix_length and text.endswith(special_token[:length]):
                    suffix_length = length
        return suffix_length

    def _split_trailing_pretoken(self, text: str) -> tuple[str, str]:
        """Keep the final regex match, which may continue in the next input chunk."""
        if not text:
            return "", ""

        segments = [text] if self._special_pattern is None else regex.split(self._special_pattern, text)
        trailing_segment = segments[-1]
        if not trailing_segment:
            return text, ""

        matches = list(_PRETOKEN_PATTERN.finditer(trailing_segment))
        if not matches or matches[-1].end() != len(trailing_segment):
            return text, ""

        tail_start = len(text) - len(trailing_segment) + matches[-1].start()
        return text[:tail_start], text[tail_start:]

    def encode(self, text: str) -> list[int]:
        """Encode text into token IDs, preserving configured special tokens."""
        return list(self._iter_encode_text(text))

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Lazily encode text chunks while preserving whole-text tokenization."""
        pending = ""
        for chunk in iterable:
            combined = pending + chunk
            special_suffix_length = self._special_suffix_length(combined)
            if special_suffix_length:
                processable = combined[:-special_suffix_length]
                pending_special = combined[-special_suffix_length:]
            else:
                processable = combined
                pending_special = ""

            processable, pending_pretoken = self._split_trailing_pretoken(processable)
            pending = pending_pretoken + pending_special
            yield from self._iter_encode_text(processable)

        if pending:
            yield from self._iter_encode_text(pending)


    def decode(self, ids: list[int]) -> str:
        """Decode token IDs by concatenating their bytes and decoding UTF-8."""
        byte_chunks: list[bytes] = []
        for token_id in ids:
            try:
                byte_chunks.append(self.vocab[token_id])
            except KeyError as error:
                raise KeyError(f"Unknown token ID: {token_id}") from error
        return b"".join(byte_chunks).decode("utf-8", errors="replace")


class CompactTokenizer(ReferenceTokenizer):
    """BPE encoder using integer symbols and local index links, without a cache."""

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ) -> None:
        super().__init__(vocab, merges, special_tokens)
        # Integer transitions replace the reference encoder's byte-pair rank table.
        del self._merge_ranks
        # Internal symbols also cover merge intermediates absent from the final vocab.
        self._symbols = [bytes((byte,)) for byte in range(256)]
        symbol_ids = {token: index for index, token in enumerate(self._symbols)}

        def symbol(token: bytes) -> int:
            symbol_id = symbol_ids.get(token)
            if symbol_id is None:
                symbol_id = len(self._symbols)
                symbol_ids[token] = symbol_id
                vocab_id = self._token_to_id.get(token)
                self._symbols.append(token if vocab_id is None else self.vocab[vocab_id])
            return symbol_id

        self._transitions: dict[tuple[int, int], tuple[int, int]] = {}
        for rank, (left, right) in enumerate(self.merges):
            self._transitions[(symbol(left), symbol(right))] = (rank, symbol(left + right))
        self._symbol_vocab_ids = [self._token_to_id.get(token) for token in self._symbols]

    def _encode_pretoken(self, pretoken: str) -> list[int]:
        tokens = list(pretoken.encode("utf-8"))
        size = len(tokens)
        if not size:
            return []
        previous = list(range(-1, size - 1))
        following = list(range(1, size)) + [-1]
        transitions = self._transitions
        heap: list[tuple[int, int, int, int]] = []
        sequence_number = itertools.count()
        for left in range(size - 1):
            rule = transitions.get((tokens[left], tokens[left + 1]))
            if rule is not None:
                heap.append((rule[0], next(sequence_number), left, left + 1))
        heapq.heapify(heap)

        def push(left: int, right: int) -> None:
            if left < 0 or right < 0:
                return
            rule = transitions.get((tokens[left], tokens[right]))
            if rule is not None:
                heapq.heappush(heap, (rule[0], next(sequence_number), left, right))

        while heap:
            rank, _, left, right = heapq.heappop(heap)
            if following[left] != right or previous[right] != left:
                continue
            rule = transitions.get((tokens[left], tokens[right]))
            if rule is None or rule[0] != rank:
                continue
            before, after = previous[left], following[right]
            tokens[left] = rule[1]
            following[left] = after
            if after >= 0:
                previous[after] = left
            previous[right] = following[right] = -2
            push(before, left)
            push(left, after)

        result = []
        current = 0
        while current >= 0:
            token_id = self._symbol_vocab_ids[tokens[current]]
            if token_id is None:
                raise KeyError(self._symbols[tokens[current]])
            result.append(token_id)
            current = following[current]
        return result

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Scan each ordinary segment once, retaining its uncertain trailing token."""
        pending = ""
        for chunk in iterable:
            combined = pending + chunk
            suffix_length = self._special_suffix_length(combined)
            if suffix_length:
                processable = combined[:-suffix_length]
                pending_special = combined[-suffix_length:]
            else:
                processable, pending_special = combined, ""
            cursor = 0
            if self._special_pattern is not None:
                for special in self._special_pattern.finditer(processable):
                    for match in _PRETOKEN_PATTERN.finditer(processable[cursor:special.start()]):
                        yield from self._encode_pretoken(match.group())
                    yield self._special_to_id[special.group()]
                    cursor = special.end()

            trailing = processable[cursor:]
            pending = ""
            for match in _PRETOKEN_PATTERN.finditer(trailing):
                if match.end() == len(trailing):
                    pending = match.group()
                else:
                    yield from self._encode_pretoken(match.group())
            pending += pending_special
        if pending:
            yield from self._iter_encode_text(pending)

class Tokenizer(CompactTokenizer):
    """Encode closed batches of unique pre-tokens with a bounded, instance-local LRU."""

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
        *,
        batch_size_bytes: int = 16 * 1024,
        batch_max_items: int = 4096,
        cache_capacity: int = 4096,
        cache_max_bytes: int = 1024 * 1024,
        cache_max_pretoken_bytes: int = 256,
        pair_batching: bool = True,
    ) -> None:
        limits = (batch_size_bytes, batch_max_items, cache_capacity, cache_max_bytes, cache_max_pretoken_bytes)
        if any(not isinstance(value, int) for value in limits):
            raise TypeError("Batch and cache limits must be integers")
        if batch_size_bytes <= 0 or batch_max_items <= 0 or min(limits[2:]) < 0:
            raise ValueError("Batch limits must be positive and cache limits non-negative")
        if not isinstance(pair_batching, bool):
            raise TypeError("pair_batching must be a bool")
        super().__init__(vocab, merges, special_tokens)
        self.batch_size_bytes = batch_size_bytes
        self.batch_max_items = batch_max_items
        self.cache_capacity = cache_capacity
        self.cache_max_bytes = cache_max_bytes
        self.cache_max_pretoken_bytes = cache_max_pretoken_bytes
        self.pair_batching = pair_batching
        self._cache: OrderedDict[str, tuple[int, ...]] = OrderedDict()
        self._cache_bytes = 0
        # Batch a rule only when all consumers of its result have a later rank.
        # Arbitrary/non-topological merge lists retain the reference execution order.
        consumers: dict[int, int] = {}
        for (left, right), (rank, _) in self._transitions.items():
            for symbol in (left, right):
                consumers[symbol] = min(consumers.get(symbol, rank), rank)
        self._batch_rank_monotone = all(
            consumers.get(merged, len(self.merges)) > rank
            for rank, merged in self._transitions.values()
        )
        self.reset_encoding_stats()

    def reset_encoding_stats(self) -> None:
        """Reset cumulative counters without clearing the cache."""
        self._encoding_stats = dict.fromkeys(
            ("pretokens", "cache_hits", "cache_misses", "batch_duplicates", "unique_computations",
             "batches", "pair_dispatches", "actual_merges", "cache_evictions", "cache_skips",
             "fallback_batches", "max_batch_input_bytes", "max_batch_items", "max_batch_unique"), 0,
        )

    def clear_cache(self) -> None:
        self._cache.clear()
        self._cache_bytes = 0

    def encoding_stats(self) -> dict:
        stats = dict(self._encoding_stats)
        stats.update(
            cache_entries=len(self._cache),
            cache_accounted_bytes=self._cache_bytes,
            cache_hit_rate=stats["cache_hits"] / max(1, stats["pretokens"]),
            batch_dedup_rate=stats["batch_duplicates"] / max(1, stats["cache_misses"]),
            batch_rank_monotone=self._batch_rank_monotone,
            pair_batching=self.pair_batching,
        )
        if not self.pair_batching:
            stats["pair_dispatches"] = stats["actual_merges"] = None
        return stats

    @staticmethod
    def _cache_cost(key: str, ids: tuple[int, ...]) -> int:
        # IDs refer to existing vocab integers. Include tuple/string storage and an
        # allowance for OrderedDict indexing; this is accounting, not an RSS claim.
        return sys.getsizeof(key) + sys.getsizeof(ids) + 128

    def _remember(self, key: str, ids: tuple[int, ...], byte_length: int) -> None:
        cost = self._cache_cost(key, ids)
        if (not self.cache_capacity or byte_length > self.cache_max_pretoken_bytes
                or cost > self.cache_max_bytes):
            self._encoding_stats["cache_skips"] += 1
            return
        old = self._cache.pop(key, None)
        if old is not None:
            self._cache_bytes -= self._cache_cost(key, old)
        while self._cache and (
            len(self._cache) >= self.cache_capacity or self._cache_bytes + cost > self.cache_max_bytes
        ):
            previous_key, previous_ids = self._cache.popitem(last=False)
            self._cache_bytes -= self._cache_cost(previous_key, previous_ids)
            self._encoding_stats["cache_evictions"] += 1
        self._cache[key] = ids
        self._cache_bytes += cost

    def _iter_pieces(self, text: str) -> Iterator[str | int]:
        cursor = 0
        if self._special_pattern is not None:
            for special in self._special_pattern.finditer(text):
                for match in _PRETOKEN_PATTERN.finditer(text[cursor:special.start()]):
                    yield match.group()
                yield self._special_to_id[special.group()]
                cursor = special.end()
        for match in _PRETOKEN_PATTERN.finditer(text[cursor:]):
            yield match.group()

    def _iter_complete_pretokens(self, iterable: Iterable[str]) -> Iterator[str | int]:
        pending = ""
        for chunk in iterable:
            combined = pending + chunk
            suffix = self._special_suffix_length(combined)
            # A partial contraction can span two regex matches: "we'l" currently
            # matches "we", "'", "l", but the next "l" changes it to "we", "'ll".
            # Retaining only the last regex match would already emit the apostrophe.
            if combined.endswith(("'l", "'v", "'r")):
                suffix = max(suffix, 2)
            elif combined.endswith("'"):
                suffix = max(suffix, 1)
            processable = combined[:-suffix] if suffix else combined
            pending_special = combined[-suffix:] if suffix else ""
            cursor = 0
            if self._special_pattern is not None:
                for special in self._special_pattern.finditer(processable):
                    for match in _PRETOKEN_PATTERN.finditer(processable[cursor:special.start()]):
                        yield match.group()
                    yield self._special_to_id[special.group()]
                    cursor = special.end()
            trailing = processable[cursor:]
            pending = ""
            for match in _PRETOKEN_PATTERN.finditer(trailing):
                if match.end() == len(trailing):
                    pending = match.group()
                else:
                    yield match.group()
            pending += pending_special
        if pending:
            yield from self._iter_pieces(pending)

    def _encode_unique_batch(self, data: list[bytes]) -> list[tuple[int, ...]]:
        if not data:
            return []
        if not self.pair_batching:
            return [tuple(CompactTokenizer._encode_pretoken(self, raw.decode("utf-8"))) for raw in data]
        if not self._batch_rank_monotone:
            self._encoding_stats["fallback_batches"] += 1
            return [tuple(super(Tokenizer, self)._encode_pretoken(raw.decode("utf-8"))) for raw in data]
        size = sum(map(len, data))
        tokens = array("I")
        previous = array("i", [-1]) * size
        following = array("i", [-1]) * size
        occ_previous = array("i", [-1]) * size
        occ_following = array("i", [-1]) * size
        edge_rank = array("i", [-1]) * size
        starts = []
        for raw in data:
            start, end = len(tokens), len(tokens) + len(raw)
            starts.append(start)
            tokens.extend(raw)
            previous[start:end] = array("i", range(start - 1, end - 1))
            following[start:end] = array("i", range(start + 1, end + 1))
            previous[start], following[end - 1] = -1, -1

        transitions = self._transitions
        heads: dict[int, int] = {}
        scheduled: set[int] = set()
        heap: list[tuple[int, int, int, int]] = []
        initializing = True

        def add_edge(left: int) -> None:
            if left < 0 or following[left] < 0:
                return
            right = following[left]
            left_symbol, right_symbol = tokens[left], tokens[right]
            rule = transitions.get((left_symbol, right_symbol))
            if rule is None:
                return
            rank, merged = rule
            head = heads.get(rank, -1)
            edge_rank[left] = rank
            occ_previous[left], occ_following[left] = -1, head
            if head >= 0:
                occ_previous[head] = left
            heads[rank] = left
            if rank not in scheduled:
                scheduled.add(rank)
                item = (rank, left_symbol, right_symbol, merged)
                if initializing:
                    heap.append(item)
                else:
                    heapq.heappush(heap, item)

        def remove_edge(left: int) -> None:
            if left < 0 or edge_rank[left] < 0:
                return
            rank = edge_rank[left]
            before, after = occ_previous[left], occ_following[left]
            if before < 0:
                if after < 0:
                    del heads[rank]
                else:
                    heads[rank] = after
            else:
                occ_following[before] = after
            if after >= 0:
                occ_previous[after] = before
            edge_rank[left] = occ_previous[left] = occ_following[left] = -1

        for left in range(size):
            add_edge(left)
        heapq.heapify(heap)
        initializing = False
        dispatches = merges = 0
        while heap:
            rank, left_symbol, right_symbol, merged = heapq.heappop(heap)
            scheduled.remove(rank)
            current = heads.get(rank, -1)
            if current < 0:
                continue  # A unique queued pair may have lost all its occurrences.
            dispatches += 1
            candidates = []
            while current >= 0:
                candidates.append(current)
                current = occ_following[current]
            candidates.sort()  # Original left-to-right order within each independent chain.
            for left in candidates:
                right = following[left]
                if right < 0 or previous[right] != left:
                    continue
                if tokens[left] != left_symbol or tokens[right] != right_symbol:
                    continue
                before, after = previous[left], following[right]
                remove_edge(before)
                remove_edge(left)
                remove_edge(right)
                tokens[left], following[left] = merged, after
                if after >= 0:
                    previous[after] = left
                previous[right] = following[right] = -2
                add_edge(before)
                add_edge(left)
                merges += 1
        self._encoding_stats["pair_dispatches"] += dispatches
        self._encoding_stats["actual_merges"] += merges
        results = []
        for current in starts:
            ids = []
            while current >= 0:
                token_id = self._symbol_vocab_ids[tokens[current]]
                if token_id is None:
                    raise KeyError(self._symbols[tokens[current]])
                ids.append(token_id)
                current = following[current]
            results.append(tuple(ids))
        return results

    def _finish_batch(
        self, slots: list[tuple[int, ...] | int], keys: list[str], data: list[bytes], input_bytes: int,
    ) -> Iterator[int]:
        stats = self._encoding_stats
        stats["batches"] += 1
        stats["unique_computations"] += len(keys)
        for name, value in (("max_batch_input_bytes", input_bytes), ("max_batch_items", len(slots)),
                            ("max_batch_unique", len(keys))):
            stats[name] = max(stats[name], value)
        results = self._encode_unique_batch(data)
        for key, ids, raw in zip(keys, results, data):
            self._remember(key, ids, len(raw))
        # Keep strong references even when subsequent inserts evict cached entries.
        for slot in slots:
            yield from results[slot] if isinstance(slot, int) else slot

    def _encode_pieces(self, pieces: Iterable[str | int]) -> Iterator[int]:
        slots: list[tuple[int, ...] | int] = []
        keys: list[str] = []
        data: list[bytes] = []
        pending: dict[str, int] = {}
        input_bytes = 0
        for piece in pieces:
            raw = piece.encode("utf-8") if isinstance(piece, str) else self.vocab[piece]
            if slots and input_bytes + len(raw) > self.batch_size_bytes:
                yield from self._finish_batch(slots, keys, data, input_bytes)
                slots, keys, data, pending, input_bytes = [], [], [], {}, 0
            input_bytes += len(raw)
            if isinstance(piece, int):
                slots.append((piece,))
            else:
                self._encoding_stats["pretokens"] += 1
                cached = self._cache.get(piece)
                if cached is not None:
                    self._encoding_stats["cache_hits"] += 1
                    self._cache.move_to_end(piece)
                    slots.append(cached)
                else:
                    self._encoding_stats["cache_misses"] += 1
                    index = pending.get(piece)
                    if index is None:
                        index = len(keys)
                        pending[piece] = index
                        keys.append(piece)
                        data.append(raw)
                    else:
                        self._encoding_stats["batch_duplicates"] += 1
                    slots.append(index)
            # Count hits and duplicates toward both limits. A single oversized
            # pre-token is handled alone because its boundary cannot be truncated.
            if input_bytes >= self.batch_size_bytes or len(slots) >= self.batch_max_items:
                yield from self._finish_batch(slots, keys, data, input_bytes)
                slots, keys, data, pending, input_bytes = [], [], [], {}, 0
        if slots:
            yield from self._finish_batch(slots, keys, data, input_bytes)

    def encode(self, text: str) -> list[int]:
        return list(self._encode_pieces(self._iter_pieces(text)))

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        yield from self._encode_pieces(self._iter_complete_pretokens(iterable))

