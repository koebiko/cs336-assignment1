import json
import random

import pytest

from cs336_basics.bpe_compact import train_bpe as train_rebuild


def _key(left, right):
    return (left << 32) | right


def test_indexed_heap_matches_oracle_through_frequency_changes_and_deletions():
    from cs336_basics.bpe_compact_heap import _IndexedMaxHeap

    # IDs deliberately disagree with byte lexicographic order.
    vocab = {0: b"z", 1: b"a", 2: b"b", 3: b"aa"}
    counts = {_key(0, 1): 5, _key(1, 0): 5, _key(2, 3): 2}
    heap = _IndexedMaxHeap(vocab)
    heap.build(counts)
    rng = random.Random(336)
    keys = [_key(left, right) for left in vocab for right in vocab]
    for _ in range(1500):
        key = rng.choice(keys)
        count = rng.randrange(40)
        if count:
            counts[key] = count
        else:
            counts.pop(key, None)
        heap.update(key, count)
        expected = max(counts, key=lambda k: (counts[k], vocab[k >> 32], vocab[k & 0xFFFFFFFF])) if counts else None
        assert heap.peek() == expected
        # No stale entries should accumulate when one key is updated repeatedly.
        assert len(heap) == len(counts)
    for key in list(counts):
        heap.update(key, 0)
    assert heap.peek() is None
    assert len(heap) == 0


@pytest.mark.parametrize("strategy", ["indexed", "rebuild"])
@pytest.mark.parametrize("seed", [336, 42])
def test_heap_trainer_preserves_merge_order_and_reports_work(tmp_path, strategy, seed):
    from cs336_basics.bpe_compact_heap import train_bpe

    rng = random.Random(seed)
    words = ["".join(rng.choices("abcde", k=rng.randint(2, 25))) for _ in range(80)]
    text = "<|endoftext|>".join(" ".join(rng.choices(words, k=60)) for _ in range(8))
    text += " aaaaaaa abababa 中文中文 🐂🐂牛"
    path = tmp_path / "corpus.txt"
    path.write_bytes(text.encode("utf-8"))
    kwargs = dict(input_path=path, vocab_size=550, special_tokens=["<|endoftext|>"], chunk_size=31)
    rows = []
    stats = {}
    result = train_bpe(**kwargs, pair_selection=strategy, on_merge_metrics=rows.append, on_storage_stats=stats.update)
    assert result == train_rebuild(**kwargs)
    assert len(rows) == len(result[1])
    assert sum(row["actual_merges"] for row in rows) == stats["initial_edge_count"] - rows[-1]["active_edges"]
    for row in rows:
        assert row["candidate_count"] >= row["actual_merges"]
        assert row["weighted_frequency"] >= row["actual_merges"]
        assert 0 < row["D_touched"] <= 5 * row["actual_merges"]
        assert row["select_seconds"] >= 0
        assert row["collect_seconds"] >= 0
        assert row["sort_seconds"] >= 0
        assert row["local_merge_seconds"] >= 0
        assert row["heap_update_seconds"] >= 0


@pytest.mark.parametrize("text,vocab_size", [("", 300), ("x", 300), ("aaaaaaa aaaaa abababa", 65537)])
def test_indexed_trainer_handles_exhaustion_and_wide_token_storage(tmp_path, text, vocab_size):
    from cs336_basics.bpe_compact_heap import train_bpe

    path = tmp_path / "corpus.txt"
    path.write_bytes(text.encode())
    kwargs = dict(input_path=path, vocab_size=vocab_size, special_tokens=[])
    assert train_bpe(**kwargs) == train_rebuild(**kwargs)


def test_heap_runner_saves_per_round_metrics_and_reloadable_artifacts(tmp_path, monkeypatch):
    from cs336_basics.bpe import Tokenizer
    from scripts import train_owt_bpe_heap as runner

    text = "aaaaaaa 中文<|endoftext|>abababa"
    path = tmp_path / "corpus.txt"
    path.write_bytes(text.encode())
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "INPUT_PATH", path)
    monkeypatch.setattr(runner, "OUTPUT_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(runner, "OUTPUT_STEM", "heap-smoke")
    monkeypatch.setattr(runner, "VOCAB_SIZE", 300)
    monkeypatch.setattr(runner, "PRETOKEN_WORKERS", 1)
    runner.main()

    output = tmp_path / "artifacts"
    metadata = json.loads((output / "heap-smoke-metadata.json").read_text())
    rows = [json.loads(line) for line in (output / "heap-smoke-merge-metrics.jsonl").read_text().splitlines()]
    assert len(rows) == metadata["merge_count"]
    summary = metadata["compact_storage"]["merge_metrics_summary"]
    assert summary["rounds"] == len(rows)
    assert summary["heap_entries"] == metadata["compact_storage"]["final_pair_types"]
    tokenizer = Tokenizer.from_files(
        output / "heap-smoke-vocab.json", output / "heap-smoke-merges.json", ["<|endoftext|>"],
    )
    assert tokenizer.decode(tokenizer.encode(text)) == text
