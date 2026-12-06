"""Complete the reverse-domain comparison using the existing evaluation protocol."""

import json

from evaluate_tokenizers import OUT_DIR, VALIDATION, documents, run_worker, sample_metrics


if __name__ == "__main__":
    report = {
        "first10_documents": sample_metrics(
            "owt_32k", "tinystories_valid_first10_cross_domain",
            list(documents(VALIDATION["tinystories_valid"], 10)),
        ),
        "full_validation": run_worker("owt_32k", "tinystories_valid"),
    }
    path = OUT_DIR / "tinystories-owt32k-cross-domain.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
