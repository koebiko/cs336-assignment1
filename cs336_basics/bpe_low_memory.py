"""BPE trainer with list occurrences and swap removal.

The original set-based trainer stays in bpe.py. This variant shares its input
pipeline and pair selection, and sorts candidate snapshots by original position.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

from .bpe import (
    _change_pair_count,
    _compile_special_pattern,
    _count_pretokens,
    _count_pretokens_in_file_range,
    _find_file_chunk_boundaries,
    _format_resource_snapshot,
    _iter_complete_text_chunks,
    _read_text_chunks,
    _select_pair,
)


@dataclass(eq=False, slots=True)
class _Node:
    token: bytes
    previous: _Node | None = None
    following: _Node | None = None
    position: int = 0
    # A node has at most one outgoing edge, hence one occurrence-list slot.
    occurrence_index: int = -1


@dataclass(eq=False, slots=True)
class _PretokenSequence:
    head: _Node | None
    frequency: int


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


_OccurrenceIndex = dict[tuple[bytes, bytes], dict[_PretokenSequence, list[_Node]]]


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
    if amount > 0:
        if left.occurrence_index != -1:
            raise RuntimeError(f"Outgoing edge already indexed for pair {pair!r}")
        left_nodes = occurrences.setdefault(pair, {}).setdefault(sequence, [])
        left.occurrence_index = len(left_nodes)
        left_nodes.append(left)
        _change_pair_count(pair_counts, pair, amount)
        return

    sequences = occurrences.get(pair)
    if sequences is None:
        raise RuntimeError(f"Missing occurrence index for pair {pair!r}")
    left_nodes = sequences.get(sequence)
    index = left.occurrence_index
    if left_nodes is None or not 0 <= index < len(left_nodes) or left_nodes[index] is not left:
        raise RuntimeError(f"Missing occurrence for pair {pair!r}")

    _change_pair_count(pair_counts, pair, amount)
    last = left_nodes.pop()
    if index < len(left_nodes):
        left_nodes[index] = last
        last.occurrence_index = index
    left.occurrence_index = -1
    if not left_nodes:
        del sequences[sequence]
    if not sequences:
        del occurrences[pair]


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
    """Train BPE using list occurrence groups with constant-time removal."""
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
