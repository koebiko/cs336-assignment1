import json
import random

import pytest

from cs336_basics.bpe import train_bpe as train_set
from cs336_basics.bpe_compact import train_bpe as train_compact


@pytest.mark.parametrize(
    "text",
    [
        "",
        "x",
        "aaaaa aaaa aaaaaaa aaabaaa aaaaa",
        "abababab ababab aba bab bababa abababab",
        "cat cat cat cattle catalog can can candle cat",
        "牛🐂牛 中文 中文 牛🐂牛 café café café",
        "before<|endoftext|>after before<|endoftext|>after",
        "a" * 601 + " " + "a" * 600 + "b " + "ab" * 301,
    ],
    ids=["empty", "one-byte", "overlap", "alternating", "weighted", "utf8", "special-boundary", "long-pretoken"],
)
def test_compact_trainer_matches_set(tmp_path, text):
    path = tmp_path / "corpus.txt"
    path.write_bytes(text.encode("utf-8"))
    kwargs = dict(input_path=path, vocab_size=300, special_tokens=["<|endoftext|>"], chunk_size=7)
    assert train_compact(**kwargs) == train_set(**kwargs)


@pytest.mark.parametrize("seed", [336, 42, 2026])
def test_compact_trainer_matches_after_many_updates(tmp_path, seed):
    rng = random.Random(seed)
    words = ["".join(rng.choices("abcde", k=rng.randint(2, 30))) for _ in range(100)]
    text = "<|endoftext|>".join(" ".join(rng.choices(words, k=50)) for _ in range(12))
    path = tmp_path / "corpus.txt"
    path.write_bytes(text.encode("utf-8"))
    kwargs = dict(input_path=path, vocab_size=600, special_tokens=["<|endoftext|>"], chunk_size=31)
    assert train_compact(**kwargs) == train_set(**kwargs)


def test_compact_trainer_with_parallel_pretokenization(tmp_path):
    text = "<|endoftext|>".join(["ababab aaaa 中文", "aaaabbbb 中文 abab", "tie tie ties"] * 8)
    path = tmp_path / "corpus.txt"
    path.write_bytes(text.encode("utf-8"))
    kwargs = dict(input_path=path, vocab_size=300, special_tokens=["<|endoftext|>"], chunk_size=7)
    assert train_compact(**kwargs, pretoken_workers=2) == train_set(**kwargs)


def test_compact_trainer_supports_larger_token_ids(tmp_path):
    path = tmp_path / "corpus.txt"
    path.write_bytes(b"abracadabra abracadabra aaaaaa")
    kwargs = dict(input_path=path, vocab_size=65537, special_tokens=[])
    assert train_compact(**kwargs) == train_set(**kwargs)


def test_compact_runner_saves_reloadable_artifacts_and_memory_stats(tmp_path, monkeypatch):
    from cs336_basics.bpe import Tokenizer
    from scripts import train_owt_bpe_compact as runner

    text = "aaaaa 中文<|endoftext|>ababab"
    path = tmp_path / "corpus.txt"
    path.write_bytes(text.encode("utf-8"))
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "INPUT_PATH", path)
    monkeypatch.setattr(runner, "OUTPUT_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(runner, "OUTPUT_STEM", "compact-smoke")
    monkeypatch.setattr(runner, "VOCAB_SIZE", 300)
    monkeypatch.setattr(runner, "PRETOKEN_WORKERS", 1)
    runner.main()

    output = tmp_path / "artifacts"
    metadata = json.loads((output / "compact-smoke-metadata.json").read_text())
    tokenizer = Tokenizer.from_files(
        output / "compact-smoke-vocab.json", output / "compact-smoke-merges.json", ["<|endoftext|>"],
    )
    assert tokenizer.decode(tokenizer.encode(text)) == text
    assert metadata["compact_storage"]["array_payload_bytes"] > 0
    assert metadata["parent_process_peak_rss_bytes"] > 0
    assert metadata["phase_end_rss_bytes"]["initial_pair_index_seconds"] > 0
    assert "[run complete]" in (output / "compact-smoke-training.log").read_text()
