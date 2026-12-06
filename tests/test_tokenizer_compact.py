"""Differential coverage for integer links and single-pass streaming boundaries."""

import random

import pytest

from cs336_basics.bpe import ReferenceTokenizer, Tokenizer
from scripts.profile_encode_memory import load_gpt2_fixture_tokenizer
from tests.common import FIXTURES_PATH


@pytest.mark.parametrize("seed", [0, 11, 29])
def test_compact_matches_reference_and_whole_text_across_chunks(seed):
    tokenizer = load_gpt2_fixture_tokenizer()
    special = ["<|endoftext|>"]
    compact = Tokenizer(tokenizer.vocab, tokenizer.merges, special)
    reference = ReferenceTokenizer(tokenizer.vocab, tokenizer.merges, special)
    text = (FIXTURES_PATH / "tinystories_sample_5M.txt").read_text(encoding="utf-8")[:12000]
    text += "\n牛🙃 café  \r\n<|endoftext|>aaaaaaa 're\t  fin<|endoftext|>"
    expected = reference.encode(text)
    assert compact.encode(text) == expected
    rng = random.Random(seed)
    chunks = []
    offset = 0
    while offset < len(text):
        length = rng.randint(1, 47)
        chunks.extend(["", text[offset:offset + length]])
        offset += length
    assert list(compact.encode_iterable(chunks)) == expected
    assert list(compact.encode_iterable(chunks)) == list(reference.encode_iterable(chunks))


def test_compact_invalidates_mutated_nodes_and_handles_duplicate_rules():
    vocab = {i: bytes([i]) for i in range(256)}
    merges = [(b"a", b"a"), (b"aa", b"a"), (b"aa", b"aa"), (b"a", b"b"), (b"aa", b"b"), (b"a", b"a")]
    for left, right in merges:
        vocab[len(vocab)] = left + right
    reference, compact = ReferenceTokenizer(vocab, merges), Tokenizer(vocab, merges)
    rng = random.Random(42)
    for _ in range(200):
        text = "".join(rng.choices("aab ", k=80))
        assert compact.encode(text) == reference.encode(text)


def test_compact_allows_merge_intermediate_missing_from_vocab():
    vocab = {i: bytes([i]) for i in range(256)}
    vocab[256] = b"abc"
    tokenizer = Tokenizer(vocab, [(b"a", b"b"), (b"ab", b"c")])
    assert tokenizer.encode("abc") == [256]
    with pytest.raises(KeyError):
        tokenizer.encode("ab")
