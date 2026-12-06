"""BPE training with packed node arrays and intrusive pair occurrence lists.

Node IDs retain their original text order. Merges reuse the left node, and
candidate IDs are sorted before merging, including overlapping occurrences.
"""

from __future__ import annotations

import time
from array import array
from collections import Counter
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

from .bpe import (
    _compile_special_pattern,
    _count_pretokens,
    _count_pretokens_in_file_range,
    _find_file_chunk_boundaries,
    _format_resource_snapshot,
    _iter_complete_text_chunks,
    _read_text_chunks,
)

_TOKEN_MASK = (1 << 32) - 1
_DEAD = -2


class _CompactSequences:
    def __init__(self, node_count: int, sequence_count: int, vocab_size: int):
        if vocab_size > 1 << 32 or sequence_count > 1 << 32:
            raise ValueError("Compact token and sequence IDs must fit in 32 bits")
        # Signed indices reserve -1 for missing links and -2 for removed nodes.
        self.index_code = "i" if node_count <= (1 << 31) - 1 else "q"
        self.token_code = "H" if vocab_size <= 1 << 16 else "I"
        self.tokens = array(self.token_code, [0]) * node_count
        self.previous = array(self.index_code, [-1]) * node_count
        self.following = array(self.index_code, [-1]) * node_count
        self.sequence_ids = array("I", [0]) * node_count
        # These are links among occurrences of one pair, independent of text links.
        self.occ_previous = array(self.index_code, [-1]) * node_count
        self.occ_following = array(self.index_code, [-1]) * node_count
        self.offsets = array(self.index_code, [0])
        self.frequencies = array("Q")
        self.pair_counts: dict[int, int] = {}
        self.pair_heads: dict[int, int] = {}

    def append_sequence(self, data: bytes, frequency: int) -> None:
        if not data:
            return
        sequence_id = len(self.frequencies)
        start = self.offsets[-1]
        end = start + len(data)
        self.tokens[start:end] = array(self.token_code, iter(data))
        self.previous[start:end] = array(self.index_code, range(start - 1, end - 1))
        self.following[start:end] = array(self.index_code, range(start + 1, end + 1))
        self.previous[start] = -1
        self.following[end - 1] = -1
        self.sequence_ids[start:end] = array("I", [sequence_id]) * len(data)
        self.offsets.append(end)
        self.frequencies.append(frequency)

    def storage_stats(self) -> dict:
        buffers = {
            name: getattr(self, name).itemsize * len(getattr(self, name))
            for name in (
                "tokens", "previous", "following", "sequence_ids",
                "occ_previous", "occ_following", "offsets", "frequencies",
            )
        }
        return {
            "node_count": len(self.tokens),
            "sequence_count": len(self.frequencies),
            "initial_edge_count": len(self.tokens) - len(self.frequencies),
            "token_itemsize": self.tokens.itemsize,
            "index_itemsize": self.previous.itemsize,
            "array_payload_bytes": sum(buffers.values()),
            "array_payload_bytes_by_field": buffers,
        }

    def _pair_key(self, left: int, right: int) -> int:
        return (self.tokens[left] << 32) | self.tokens[right]

    def add_edge(self, left: int, right: int, weight: int) -> None:
        if left < 0 or right < 0:
            return
        key = self._pair_key(left, right)
        head = self.pair_heads.get(key, -1)
        self.occ_previous[left] = -1
        self.occ_following[left] = head
        if head >= 0:
            self.occ_previous[head] = left
        self.pair_heads[key] = left
        self.pair_counts[key] = self.pair_counts.get(key, 0) + weight

    def remove_edge(self, left: int, right: int, weight: int) -> None:
        if left < 0 or right < 0:
            return
        key = self._pair_key(left, right)
        before = self.occ_previous[left]
        after = self.occ_following[left]
        if before < 0:
            if self.pair_heads.get(key) != left:
                raise RuntimeError(f"Missing indexed edge at node {left}")
            if after < 0:
                del self.pair_heads[key]
            else:
                self.pair_heads[key] = after
        else:
            self.occ_following[before] = after
        if after >= 0:
            self.occ_previous[after] = before
        self.occ_previous[left] = self.occ_following[left] = -1

        remaining = self.pair_counts[key] - weight
        if remaining < 0:
            raise RuntimeError(f"Negative pair frequency for packed pair {key}")
        if remaining:
            self.pair_counts[key] = remaining
        else:
            del self.pair_counts[key]

    def select_pair(self, vocab: dict[int, bytes]) -> int | None:
        if not self.pair_counts:
            return None
        # Preserve the original max-heap selection and the byte lexicographic tie break.
        # Token IDs reflect creation order, which is not byte lexicographic order.
        heap = [
            (frequency, vocab[key >> 32], vocab[key & _TOKEN_MASK], key)
            for key, frequency in self.pair_counts.items()
        ]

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
        return heap[0][3]

    def merge_pair(
        self,
        key: int,
        merged_id: int,
        on_progress: Callable[[str], None] | None = None,
    ) -> None:
        # Snapshot only this pair's occurrences. A NumPy view sorts the packed
        # integers in place, avoiding a Python int/list object per candidate.
        candidates = array(self.index_code)
        current = self.pair_heads[key]
        last_progress = time.monotonic()
        while current >= 0:
            candidates.append(current)
            current = self.occ_following[current]
            if on_progress is not None and time.monotonic() - last_progress >= 10:
                on_progress(f"收集 pair 候选：{len(candidates):,} 个")
                last_progress = time.monotonic()
        dtype = np.int32 if candidates.itemsize == 4 else np.int64
        np.frombuffer(candidates, dtype=dtype).sort(kind="quicksort")
        left_id = key >> 32
        right_id = key & _TOKEN_MASK

        for candidate_index, current in enumerate(candidates, start=1):
            following = self.following[current]
            if following < 0 or self.previous[following] != current:
                continue
            if self.tokens[current] != left_id or self.tokens[following] != right_id:
                continue
            previous = self.previous[current]
            after = self.following[following]
            weight = self.frequencies[self.sequence_ids[current]]

            self.remove_edge(previous, current, weight)
            self.remove_edge(current, following, weight)
            self.remove_edge(following, after, weight)

            self.tokens[current] = merged_id
            self.following[current] = after
            if after >= 0:
                self.previous[after] = current
            self.previous[following] = self.following[following] = _DEAD

            self.add_edge(previous, current, weight)
            self.add_edge(current, after, weight)
            if on_progress is not None and time.monotonic() - last_progress >= 10:
                on_progress(f"合并 pair 候选：{candidate_index:,}/{len(candidates):,}")
                last_progress = time.monotonic()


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
    on_storage_stats: Callable[[dict], None] | None = None,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Train exact BPE with packed nodes and eagerly maintained occurrence chains."""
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

    report("开始构建紧凑数组")
    sequence_build_started = time.monotonic()
    node_count = sum(len(pretoken.encode("utf-8")) for pretoken in pretoken_counts)
    index_bytes = 4 if node_count <= (1 << 31) - 1 else 8
    token_bytes = 2 if vocab_size <= 1 << 16 else 4
    expected_payload = (
        node_count * (token_bytes + 4 * index_bytes + 4)
        + len(pretoken_counts) * (index_bytes + 8) + index_bytes
    )
    report(
        f"准备分配：{node_count:,} 个节点，{node_count - len(pretoken_counts):,} 条初始边，"
        f"预计数组有效数据 {expected_payload / 1024**2:.2f} MiB"
    )
    state = _CompactSequences(node_count, len(pretoken_counts), vocab_size)
    report(
        f"数组节点 {node_count:,}，初始边 {node_count - len(pretoken_counts):,}；"
        f"token={state.tokens.itemsize} 字节，节点索引={state.previous.itemsize} 字节"
    )
    for index, (pretoken, frequency) in enumerate(pretoken_counts.items(), start=1):
        state.append_sequence(pretoken.encode("utf-8"), frequency)
        if progress_enabled and index % 100_000 == 0 and time.monotonic() - last_progress_time >= 5:
            report(
                f"构建紧凑数组：{index:,}/{len(pretoken_counts):,}；"
                f"{_format_resource_snapshot()}"
            )
    del pretoken_counts
    storage_stats = state.storage_stats()
    if on_storage_stats is not None:
        on_storage_stats(storage_stats)
    if on_phase_timing is not None:
        on_phase_timing("sequence_build_seconds", time.monotonic() - sequence_build_started)
    report(f"数组有效数据大小：{storage_stats['array_payload_bytes'] / 1024**2:.2f} MiB")

    report("开始统计相邻 pair 频次和数组 occurrence 链")
    pair_count_started = time.monotonic()
    pair_edges_processed = 0
    last_pair_heartbeat = pair_count_started
    last_pair_heartbeat_edges = 0
    for sequence_id, weight in enumerate(state.frequencies):
        start = state.offsets[sequence_id]
        end = state.offsets[sequence_id + 1]
        for current in range(start, end - 1):
            state.add_edge(current, current + 1, weight)
            pair_edges_processed += 1
            if progress_enabled and time.monotonic() - last_pair_heartbeat >= 10:
                now = time.monotonic()
                interval = max(now - last_pair_heartbeat, 1e-9)
                edge_rate = (pair_edges_processed - last_pair_heartbeat_edges) / interval
                report(
                    f"统计相邻 pair：序列 {sequence_id + 1:,}/{len(state.frequencies):,}，"
                    f"累计边 {pair_edges_processed:,}/{storage_stats['initial_edge_count']:,}，"
                    f"近段速度 {edge_rate:,.0f} 边/秒；{_format_resource_snapshot()}"
                )
                last_pair_heartbeat = time.monotonic()
                last_pair_heartbeat_edges = pair_edges_processed
    if on_phase_timing is not None:
        on_phase_timing("initial_pair_index_seconds", time.monotonic() - pair_count_started)
    report(f"pair 统计完成：{len(state.pair_counts):,} 种 pair；开始合并")

    merges: list[tuple[bytes, bytes]] = []
    merge_started = time.monotonic()

    def report_merge_progress(message: str) -> None:
        report(f"合并过程心跳：{message}；{_format_resource_snapshot()}")

    merge_progress_callback = report_merge_progress if progress_enabled else None
    while len(vocab) < vocab_size:
        key = state.select_pair(vocab)
        if key is None:
            break
        pair = (vocab[key >> 32], vocab[key & _TOKEN_MASK])
        if progress_enabled and (not merges or time.monotonic() - last_progress_time >= 5):
            report(
                f"开始合并 pair={pair!r}，频次={state.pair_counts[key]:,}；"
                f"{_format_resource_snapshot()}"
            )
        merged_bytes = pair[0] + pair[1]
        # Different merge paths can produce equal bytes. Their occurrences must
        # share one internal token ID, as the original byte-keyed trainer does.
        merged_id = token_to_id.setdefault(merged_bytes, len(vocab))
        state.merge_pair(key, merged_id, merge_progress_callback)
        vocab[len(vocab)] = merged_bytes
        merges.append(pair)
        if progress_enabled and time.monotonic() - last_progress_time >= 5:
            elapsed = max(time.monotonic() - training_started, 1e-9)
            report(
                f"合并中：词表 {len(vocab):,}/{vocab_size:,}，已合并 {len(merges):,} 个，"
                f"平均 {len(merges) / elapsed:.2f} 次/秒；{_format_resource_snapshot()}"
            )
    if on_phase_timing is not None:
        on_phase_timing("merge_seconds", time.monotonic() - merge_started)
    if on_storage_stats is not None:
        on_storage_stats({**storage_stats, "final_pair_types": len(state.pair_counts)})
    elapsed = time.monotonic() - training_started
    if on_phase_timing is not None:
        on_phase_timing("train_bpe_total_seconds", elapsed)
    report(f"训练完成：词表 {len(vocab):,}，合并 {len(merges):,} 个，总耗时 {elapsed / 60:.1f} 分钟")
    return vocab, merges
