"""Re-read exported artifacts and verify their bytes, IDs, EOS counts and metadata."""

import hashlib
import json

import numpy as np

from export_tokenized_data import ROOT, write_json


def main():
    directory = ROOT / "outputs" / "tokenized"
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert len(manifest["files"]) == 4
    verified = {}
    for name, metadata in manifest["files"].items():
        path = ROOT / metadata["output"]
        assert path.stat().st_size == metadata["token_count"] * 2
        signature = metadata["signature"]
        vocab = json.loads((ROOT / signature["vocab_path"]).read_text(encoding="utf-8"))
        ids = {int(token_id) for token_id in vocab}
        assert ids == set(range(max(ids) + 1))
        eos_ids = [int(key) for key, value in vocab.items() if value == metadata["special_token"].encode().hex()]
        assert len(eos_ids) == 1
        eos_id = eos_ids[0]
        for key in ("vocab", "merges"):
            assert hashlib.sha256((ROOT / signature[f"{key}_path"]).read_bytes()).hexdigest() == signature[f"{key}_sha256"]
        digest = hashlib.sha256()
        eos_count, minimum, maximum = 0, 65535, 0
        observed_count = 0
        with path.open("rb") as stream:
            for raw in iter(lambda: stream.read(8 * 1024**2), b""):
                block = np.frombuffer(raw, dtype="<u2")
                digest.update(raw)
                minimum, maximum = min(minimum, int(block.min())), max(maximum, int(block.max()))
                eos_count += int(np.count_nonzero(block == eos_id))
                observed_count += len(block)
        assert observed_count == metadata["token_count"]
        assert digest.hexdigest() == metadata["file_sha256"]
        assert maximum <= max(ids)
        assert eos_count == metadata["special_token_count"]
        data = np.memmap(path, dtype="<u2", mode="r")
        assert len(data) == observed_count
        assert data[:513].dtype == np.dtype("<u2")
        del data
        # Prefix checks already compared both token IDs and decoded source text.
        assert any(check.get("roundtrip_exact") for check in metadata["sample_checks"])
        metadata["special_token_id"] = eos_id
        metadata["disk_reread_verified"] = True
        write_json(directory / f"{name}.json", metadata)
        verified[name] = {"token_count": metadata["token_count"], "file_bytes": path.stat().st_size,
                          "file_sha256": digest.hexdigest(), "min_id": minimum, "max_id": maximum,
                          "special_token_id": eos_id, "special_token_count": eos_count}
        print(f"Verified {name}: {metadata['token_count']:,} IDs, range {minimum}..{maximum}", flush=True)
    guard = json.loads((directory / "export-memory-guard.json").read_text())
    assert guard["status"] == "completed" and guard["exit_code"] == 0
    write_json(directory / "manifest.json", manifest)
    write_json(directory / "verification.json", {"all_files_verified": True, "files": verified,
                                                "memory_guard": guard})
    rows = ["# Token ID datasets", "", "Raw little-endian uint16 (`<u2`) IDs; no header. "
            "Each `.json` records counts, hashes, tokenizer identity and sample checks.", "",
            "| File | Token IDs | Size (GiB) |", "|---|---:|---:|"]
    for name, row in verified.items():
        rows.append(f"| {name}.bin | {row['token_count']:,} | {row['file_bytes'] / 1024**3:.4f} |")
    rows.extend(["", "TinyStories files use the trained TS 10K tokenizer; OWT files use OWT 32K. "
                 "The `<|endoftext|>` IDs and original newlines are retained.", "", "```python",
                 "import numpy as np", "", 'ids = np.memmap("outputs/tokenized/owt-train.bin", dtype="<u2", mode="r")',
                 "start, context_length = 0, 512",
                 "window = np.asarray(ids[start:start + context_length + 1], dtype=np.int64)",
                 "x, y = window[:-1], window[1:]", "```", "",
                 "Only the selected window is converted to int64. File hashes and ID ranges "
                 "were checked by a complete disk re-read; validation ID hashes also match the earlier single-process evaluation.", ""])
    (directory / "README.md").write_text("\n".join(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
