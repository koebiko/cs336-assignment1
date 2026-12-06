"""Batch/cache correctness, bounded lookahead, and output pinning under eviction."""

import random

import pytest

from cs336_basics.bpe import ReferenceTokenizer, Tokenizer, save_bpe_files


def make_tokenizer(**options):
    vocab = {i: bytes([i]) for i in range(256)}
    merges = [(b"a", b"b"), (b"a", b"a"), (b"ab", b"c"), (b"aa", b"aa"), (b" ", b"b")]
    for left, right in merges:
        vocab[len(vocab)] = left + right
    return Tokenizer(vocab, merges, ["<|endoftext|>"], **options)


@pytest.mark.parametrize("capacity", [0, 2, 128])
@pytest.mark.parametrize("batch_bytes", [7, 128])
@pytest.mark.parametrize("pair_batching", [True, False])
def test_batch_cache_matches_reference_across_random_chunks(capacity, batch_bytes, pair_batching):
    tokenizer = make_tokenizer(cache_capacity=capacity, batch_size_bytes=batch_bytes, batch_max_items=11,
                               pair_batching=pair_batching)
    reference = ReferenceTokenizer(tokenizer.vocab, tokenizer.merges, tokenizer.special_tokens)
    text = " abc aaaa ababa 牛🙃\r\n<|endoftext|> a b \t abc " * 12
    expected = reference.encode(text)
    rng = random.Random(18)
    chunks = []
    cursor = 0
    while cursor < len(text):
        step = rng.randint(1, 15)
        chunks.extend(["", text[cursor:cursor + step]])
        cursor += step
    assert tokenizer.encode(text) == expected
    assert list(tokenizer.encode_iterable(chunks)) == expected
    assert tokenizer.decode(expected) == text
    stats = tokenizer.encoding_stats()
    assert stats["fallback_batches"] == 0
    assert stats["max_batch_items"] <= 11
    assert stats["cache_entries"] <= capacity
    assert stats["cache_accounted_bytes"] <= tokenizer.cache_max_bytes


def test_batch_deduplicates_and_later_calls_hit_cache():
    tokenizer = make_tokenizer()
    result = tokenizer.encode(" ab ab ab")
    stats = tokenizer.encoding_stats()
    assert result[:len(result) // 3] * 3 == result
    assert stats["pretokens"] == 3
    assert stats["batch_duplicates"] == 2
    assert stats["unique_computations"] == 1
    assert stats["actual_merges"] == 1
    assert stats["pair_dispatches"] == 1
    assert tokenizer.encode(" ab") * 3 == result
    assert tokenizer.encoding_stats()["cache_hits"] == 1
    assert tokenizer.encoding_stats()["unique_computations"] == 1


def test_one_pair_dispatch_merges_occurrences_in_different_chains():
    tokenizer = make_tokenizer()
    reference = ReferenceTokenizer(tokenizer.vocab, tokenizer.merges)
    assert tokenizer.encode("ab abc") == reference.encode("ab abc")
    stats = tokenizer.encoding_stats()
    assert stats["unique_computations"] == 2
    assert stats["pair_dispatches"] == 2  # (a,b) once across both chains, then (ab,c).
    assert stats["actual_merges"] == 3


def test_cache_hits_refresh_lru_recency():
    tokenizer = make_tokenizer(cache_capacity=2)
    for text in (" a", " b", " a", " c"):
        tokenizer.encode(text)
    assert list(tokenizer._cache) == [" a", " c"]


def test_special_only_input_respects_batch_item_limit():
    tokenizer = make_tokenizer(batch_max_items=2)
    marker = "<|endoftext|>"
    expected = [tokenizer._special_to_id[marker]] * 20
    assert list(tokenizer.encode_iterable([marker] * 20)) == expected
    stats = tokenizer.encoding_stats()
    assert stats["max_batch_items"] == 2
    assert stats["batches"] == 10
    assert stats["cache_entries"] == 0


def test_cached_slots_remain_valid_when_evicted_during_batch():
    tokenizer = make_tokenizer(cache_capacity=1)
    tokenizer.encode(" a")
    tokenizer.reset_encoding_stats()
    text = " a b a c d"
    expected = ReferenceTokenizer(tokenizer.vocab, tokenizer.merges).encode(text)
    assert tokenizer.encode(text) == expected
    stats = tokenizer.encoding_stats()
    assert stats["cache_hits"] == 2
    assert stats["cache_evictions"] >= 1
    assert stats["cache_entries"] == 1
    assert next(iter(tokenizer._cache)) == " d"


def test_all_cache_hits_still_flush_without_consuming_unbounded_input():
    tokenizer = make_tokenizer(batch_max_items=3)
    tokenizer.encode(" ab")
    reads = []

    def chunks():
        for index in range(10000):
            reads.append(index)
            yield " ab"

    iterator = tokenizer.encode_iterable(chunks())
    first = next(iterator)
    assert first == ord(" ")
    assert len(reads) <= 5
    assert tokenizer.encoding_stats()["cache_hits"] == 3
    iterator.close()


def test_chain_boundaries_and_long_uncacheable_pretoken():
    tokenizer = make_tokenizer(batch_size_bytes=8, cache_max_pretoken_bytes=4)
    text = "a b " + "a" * 101
    reference = ReferenceTokenizer(tokenizer.vocab, tokenizer.merges)
    assert tokenizer.encode(text) == reference.encode(text)
    assert tokenizer.encoding_stats()["cache_skips"] >= 1
    assert all(len(key.encode("utf-8")) <= 4 for key in tokenizer._cache)
    assert tokenizer.encoding_stats()["max_batch_input_bytes"] == 102


def test_nonmonotone_rules_keep_reference_execution_order():
    vocab = {i: bytes([i]) for i in range(256)}
    vocab.update({256: b"aa", 257: b"aaa", 258: b"aaaa"})
    merges = [(b"aa", b"a"), (b"aa", b"aa"), (b"a", b"a")]
    tokenizer = Tokenizer(vocab, merges)
    expected = ReferenceTokenizer(vocab, merges).encode("aaaa aaaa")
    assert not tokenizer._batch_rank_monotone
    assert tokenizer.encode("aaaa aaaa") == expected
    assert tokenizer.encoding_stats()["fallback_batches"] == 1


def test_cache_budget_and_loading_options(tmp_path):
    tokenizer = make_tokenizer(cache_max_bytes=300)
    tokenizer.encode(" a b c d e f g")
    assert tokenizer.encoding_stats()["cache_accounted_bytes"] <= 300
    vocab_path, merges_path = tmp_path / "vocab.json", tmp_path / "merges.json"
    save_bpe_files(tokenizer.vocab, tokenizer.merges, vocab_path, merges_path)
    loaded = Tokenizer.from_files(vocab_path, merges_path, batch_max_items=1, cache_capacity=0)
    assert loaded.encode(" abc") == tokenizer.encode(" abc")
    assert loaded.encoding_stats()["max_batch_items"] == 1
    assert loaded.encoding_stats()["cache_entries"] == 0
    tokenizer.clear_cache()
    assert tokenizer.encoding_stats()["cache_entries"] == 0
    assert tokenizer.encoding_stats()["cache_accounted_bytes"] == 0


@pytest.mark.parametrize("pair_batching", [True, False])
def test_partial_contractions_at_every_chunk_boundary(pair_batching):
    vocab = {i: bytes([i]) for i in range(256)}
    merges = [(b"'", b"l"), (b"'l", b"l"), (b"'", b"v"), (b"'v", b"e"),
              (b"'", b"r"), (b"'r", b"e")]
    for left, right in merges:
        vocab[len(vocab)] = left + right
    tokenizer = Tokenizer(vocab, merges, ["<|endoftext|>"], pair_batching=pair_batching)
    reference = ReferenceTokenizer(tokenizer.vocab, merges, tokenizer.special_tokens)
    text = "we'll they've you're isn't I'd I'm can't 'l 'r 'v <|endoftext|>we'll"
    expected = reference.encode(text)
    for split in range(len(text) + 1):
        assert list(tokenizer.encode_iterable([text[:split], text[split:]])) == expected
    assert list(tokenizer.encode_iterable(iter(text))) == expected
