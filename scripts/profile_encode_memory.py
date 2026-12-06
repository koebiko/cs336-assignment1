"""Measure Python allocations made by one Tokenizer.encode call."""

from __future__ import annotations

import argparse
import json
import time
import tracemalloc
from pathlib import Path

from cs336_basics.bpe import Tokenizer
from tests.common import FIXTURES_PATH, gpt2_bytes_to_unicode


def load_gpt2_fixture_tokenizer() -> Tokenizer:
    byte_decoder = {character: byte for byte, character in gpt2_bytes_to_unicode().items()}

    with (FIXTURES_PATH / "gpt2_vocab.json").open(encoding="utf-8") as vocab_file:
        encoded_vocab = json.load(vocab_file)
    vocab = {
        int(token_id): bytes(byte_decoder[character] for character in encoded_token)
        for encoded_token, token_id in encoded_vocab.items()
    }

    merges: list[tuple[bytes, bytes]] = []
    with (FIXTURES_PATH / "gpt2_merges.txt").open(encoding="utf-8") as merges_file:
        for line in merges_file:
            parts = line.rstrip().split(" ")
            if len(parts) == 2:
                merges.append(
                    (
                        bytes(byte_decoder[character] for character in parts[0]),
                        bytes(byte_decoder[character] for character in parts[1]),
                    )
                )

    return Tokenizer(vocab=vocab, merges=merges)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("encode", "encode_iterable"),
        default="encode_iterable",
        help="measure whole-string encoding or lazy iterable encoding",
    )
    parser.add_argument(
        "--text",
        type=Path,
        default=FIXTURES_PATH / "tinystories_sample_5M.txt",
        help="UTF-8 text file to encode (defaults to the assignment's 5 MB sample)",
    )
    args = parser.parse_args()

    tokenizer = load_gpt2_fixture_tokenizer()
    text = args.text.read_text(encoding="utf-8") if args.mode == "encode" else None
    tracemalloc.start()
    start = time.perf_counter()
    if args.mode == "encode":
        assert text is not None
        token_count = len(tokenizer.encode(text))
    else:
        with args.text.open(encoding="utf-8") as text_file:
            token_count = sum(1 for _ in tokenizer.encode_iterable(text_file))
    elapsed = time.perf_counter() - start
    current_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"Input: {args.text}")
    print(f"Mode: {args.mode}")
    print(f"Input size: {args.text.stat().st_size / (1024**2):.2f} MiB")
    print(f"Token IDs: {token_count}")
    print(f"Encode time: {elapsed:.2f} s")
    print(f"Python allocation peak during encode: {peak_bytes / (1024**2):.2f} MiB")
    print(f"Python allocations still live after encode: {current_bytes / (1024**2):.2f} MiB")


if __name__ == "__main__":
    main()
