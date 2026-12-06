import random

import pytest

from cs336_basics.bpe import train_bpe as train_set
from cs336_basics.bpe_low_memory import train_bpe as train_list


@pytest.mark.parametrize(
    "text",
    [
        "aaaaa aaaa aaaaaaa aaabaaa aaaaa",
        "abababab ababab aba bab bababa abababab",
        "cat cat cat cattle catalog can can candle cat",
        "牛🐂牛 中文 中文 牛🐂牛 café café café",
        "before<|endoftext|>after before<|endoftext|>after",
        "a" * 601 + " " + "a" * 600 + "b " + "ab" * 301,
    ],
    ids=["overlap", "alternating", "weighted", "utf8", "special-boundary", "large-occurrence-group"],
)
def test_list_trainer_matches_set_trainer(tmp_path, text):
    path = tmp_path / "corpus.txt"
    path.write_bytes(text.encode("utf-8"))
    kwargs = dict(input_path=path, vocab_size=300, special_tokens=["<|endoftext|>"], chunk_size=7)
    assert train_list(**kwargs) == train_set(**kwargs)


def test_list_trainer_matches_set_after_many_local_updates(tmp_path):
    rng = random.Random(336)
    words = ["".join(rng.choices("abcde", k=rng.randint(2, 30))) for _ in range(100)]
    text = "<|endoftext|>".join(" ".join(rng.choices(words, k=50)) for _ in range(12))
    path = tmp_path / "corpus.txt"
    path.write_bytes(text.encode("utf-8"))
    kwargs = dict(input_path=path, vocab_size=400, special_tokens=["<|endoftext|>"], chunk_size=31)
    assert train_list(**kwargs) == train_set(**kwargs)
