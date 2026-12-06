"""Compact BPE with a persistent indexed max-heap and per-round measurements."""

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
from .bpe_compact import _DEAD, _TOKEN_MASK, _CompactSequences as _BaseCompactSequences


class _IndexedMaxHeap:
    """One live entry per pair; update/remove by its current physical heap index."""

    def __init__(self, vocab: dict[int, bytes]):
        self.vocab = vocab
        self.items: list[tuple[int, bytes, bytes, int]] = []
        self.positions: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self.items)

    def _item(self, key: int, frequency: int) -> tuple[int, bytes, bytes, int]:
        return frequency, self.vocab[key >> 32], self.vocab[key & _TOKEN_MASK], key

    def _swap(self, a: int, b: int) -> None:
        items = self.items
        items[a], items[b] = items[b], items[a]
        self.positions[items[a][3]] = a
        self.positions[items[b][3]] = b

    def _up(self, index: int) -> None:
        while index:
            parent = (index - 1) // 2
            if self.items[parent] >= self.items[index]:
                break
            self._swap(parent, index)
            index = parent

    def _down(self, index: int) -> None:
        items = self.items
        while True:
            left = 2 * index + 1
            if left >= len(items):
                return
            right = left + 1
            largest = right if right < len(items) and items[right] > items[left] else left
            if items[index] >= items[largest]:
                return
            self._swap(index, largest)
            index = largest

    def build(self, counts: dict[int, int]) -> None:
        self.items = [self._item(key, frequency) for key, frequency in counts.items()]
        self.positions = {item[3]: index for index, item in enumerate(self.items)}
        for index in range(len(self.items) // 2 - 1, -1, -1):
            self._down(index)

    def peek(self) -> int | None:
        return self.items[0][3] if self.items else None

    def update(self, key: int, frequency: int) -> None:
        index = self.positions.get(key)
        if frequency == 0:
            if index is None:
                return
            last = self.items.pop()
            del self.positions[key]
            if index < len(self.items):
                self.items[index] = last
                self.positions[last[3]] = index
                if index and self.items[index] > self.items[(index - 1) // 2]:
                    self._up(index)
                else:
                    self._down(index)
            return
        item = self._item(key, frequency)
        if index is None:
            self.positions[key] = len(self.items)
            self.items.append(item)
            self._up(len(self.items) - 1)
        else:
            old = self.items[index]
            self.items[index] = item
            if item > old:
                self._up(index)
            elif item < old:
                self._down(index)


class _CompactSequences(_BaseCompactSequences):
    def __init__(self, node_count, sequence_count, vocab_size, pair_selection, on_merge_metrics):
        super().__init__(node_count, sequence_count, vocab_size)
        self.pair_selection = pair_selection
        self.on_merge_metrics = on_merge_metrics
        self.heap: _IndexedMaxHeap | None = None
        # None during initial indexing; each round then remembers pre-change counts.
        self.touched_before: dict[int, int] | None = None
        self.active_edges = 0
        self.rounds = 0
        self.last_metrics: dict = {}
        self.totals = dict.fromkeys([
            "select_seconds", "collect_seconds", "sort_seconds", "local_merge_seconds",
            "heap_update_seconds", "P_before", "D_touched", "D_changed", "actual_merges", "candidate_count",
        ], 0)
        self.max_p = 0
        self.max_d = 0

    def storage_stats(self) -> dict:
        return {**super().storage_stats(), "merge_metrics_summary": self.metrics_summary()}

    def metrics_summary(self) -> dict:
        return {
            "strategy": self.pair_selection,
            "rounds": self.rounds,
            "totals": dict(self.totals),
            "max_P": self.max_p,
            "max_D": self.max_d,
            "mean_P": self.totals["P_before"] / max(1, self.rounds),
            "mean_D": self.totals["D_touched"] / max(1, self.rounds),
            "active_edges": self.active_edges,
            "heap_entries": len(self.heap) if self.heap is not None else None,
        }

    def select_pair(self, vocab: dict[int, bytes]) -> int | None:
        started = time.perf_counter()
        if self.pair_selection == "rebuild":
            key = super().select_pair(vocab)
        else:
            if self.heap is None:
                self.heap = _IndexedMaxHeap(vocab)
                self.heap.build(self.pair_counts)
            key = self.heap.peek()
        elapsed = time.perf_counter() - started
        if key is not None:
            self.last_metrics = {
                "round": self.rounds + 1,
                "P_before": len(self.pair_counts),
                "weighted_frequency": self.pair_counts[key],
                "select_seconds": elapsed,
            }
        return key

    def finish_round(self, vocab: dict[int, bytes]) -> None:
        started = time.perf_counter()
        changed = 0
        for key, before in self.touched_before.items():
            frequency = self.pair_counts.get(key, 0)
            if frequency != before:
                changed += 1
                if self.heap is not None:
                    self.heap.update(key, frequency)
        self.last_metrics.update(
            P_after=len(self.pair_counts),
            D_touched=len(self.touched_before),
            D_changed=changed,
            heap_update_seconds=time.perf_counter() - started,
            active_edges=self.active_edges,
        )
        self.touched_before = None
        self.rounds += 1
        self.max_p = max(self.max_p, self.last_metrics["P_before"])
        self.max_d = max(self.max_d, self.last_metrics["D_touched"])
        for name in self.totals:
            self.totals[name] += self.last_metrics[name]
        if self.on_merge_metrics is not None:
            self.on_merge_metrics(dict(self.last_metrics))

    def add_edge(self, left: int, right: int, weight: int) -> None:
        if left < 0 or right < 0:
            return
        key = self._pair_key(left, right)
        if self.touched_before is not None:
            self.touched_before.setdefault(key, self.pair_counts.get(key, 0))
        self.active_edges += 1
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
        if self.touched_before is not None:
            self.touched_before.setdefault(key, self.pair_counts[key])
        self.active_edges -= 1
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


    def merge_pair(
        self,
        key: int,
        merged_id: int,
        on_progress: Callable[[str], None] | None = None,
    ) -> None:
        # Snapshot only this pair's occurrences. A NumPy view sorts the packed
        # integers in place, avoiding a Python int/list object per candidate.
        self.touched_before = {}
        started = time.perf_counter()
        candidates = array(self.index_code)
        current = self.pair_heads[key]
        last_progress = time.monotonic()
        while current >= 0:
            candidates.append(current)
            current = self.occ_following[current]
            if on_progress is not None and time.monotonic() - last_progress >= 10:
                on_progress(f"收集 pair 候选：{len(candidates):,} 个")
                last_progress = time.monotonic()
        self.last_metrics["collect_seconds"] = time.perf_counter() - started
        started = time.perf_counter()
        dtype = np.int32 if candidates.itemsize == 4 else np.int64
        np.frombuffer(candidates, dtype=dtype).sort(kind="quicksort")
        self.last_metrics["sort_seconds"] = time.perf_counter() - started
        self.last_metrics["candidate_count"] = len(candidates)
        started = time.perf_counter()
        actual_merges = 0
        left_id = key >> 32
        right_id = key & _TOKEN_MASK

        for candidate_index, current in enumerate(candidates, start=1):
            following = self.following[current]
            if following < 0 or self.previous[following] != current:
                continue
            if self.tokens[current] != left_id or self.tokens[following] != right_id:
                continue
            actual_merges += 1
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

        self.last_metrics["local_merge_seconds"] = time.perf_counter() - started
        self.last_metrics["actual_merges"] = actual_merges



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
    pair_selection: str = "indexed",
    on_merge_metrics: Callable[[dict], None] | None = None,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Train exact BPE with packed nodes and eagerly maintained occurrence chains."""
    if pair_selection not in {"indexed", "rebuild"}:
        raise ValueError("pair_selection must be indexed or rebuild")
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
    state = _CompactSequences(node_count, len(pretoken_counts), vocab_size, pair_selection, on_merge_metrics)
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
                f"合并 {len(merges) + 1:,}：pair={pair!r}，频次={state.pair_counts[key]:,}，P={len(state.pair_counts):,}；"
                f"{_format_resource_snapshot()}"
            )
        merged_bytes = pair[0] + pair[1]
        # Different merge paths can produce equal bytes. Their occurrences must
        # share one internal token ID, as the original byte-keyed trainer does.
        merged_id = token_to_id.setdefault(merged_bytes, len(vocab))
        state.merge_pair(key, merged_id, merge_progress_callback)
        vocab[len(vocab)] = merged_bytes
        merges.append(pair)
        state.finish_round(vocab)
        if progress_enabled and time.monotonic() - last_progress_time >= 5:
            elapsed = max(time.monotonic() - training_started, 1e-9)
            report(
                f"合并中：词表 {len(vocab):,}/{vocab_size:,}，已合并 {len(merges):,} 个，"
                f"P={len(state.pair_counts):,}，D={state.last_metrics['D_touched']:,}，E={state.active_edges:,}；"
                f"平均 {len(merges) / elapsed:.2f} 次/秒；{_format_resource_snapshot()}"
            )
    if on_phase_timing is not None:
        on_phase_timing("merge_seconds", time.monotonic() - merge_started)
    if on_storage_stats is not None:
        on_storage_stats({**state.storage_stats(), "final_pair_types": len(state.pair_counts)})
    elapsed = time.monotonic() - training_started
    if on_phase_timing is not None:
        on_phase_timing("train_bpe_total_seconds", elapsed)
    report(f"训练完成：词表 {len(vocab):,}，合并 {len(merges):,} 个，总耗时 {elapsed / 60:.1f} 分钟")
    return vocab, merges

