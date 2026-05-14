from pathlib import Path

import pandas as pd

THRESHOLD = 0.75
PREDICTIONS_PATH = "predictions.csv"

OUTPUT_DIR = Path("outputs/tier1")
SUMMARY_PATH = OUTPUT_DIR / "threshold_summary.txt"
BUCKETS_PATH = OUTPUT_DIR / "threshold_buckets.csv"
LABEL_COUNTS_PATH = OUTPUT_DIR / "threshold_label_counts.csv"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PREDICTIONS_PATH)

    if "predicted_probability" not in df.columns:
        raise ValueError("predictions.csv must contain a predicted_probability column.")

    total = len(df)

    df["confidence_bucket"] = df["predicted_probability"].apply(
        lambda prob: "trusted" if prob >= THRESHOLD else "needs_human_review"
    )

    trusted = df[df["confidence_bucket"] == "trusted"]
    needs_review = df[df["confidence_bucket"] == "needs_human_review"]

    trusted_count = len(trusted)
    review_count = len(needs_review)

    trusted_fraction = trusted_count / total
    review_fraction = review_count / total

    confidence_summary = df["predicted_probability"].describe()

    label_counts = (
        df.groupby(["confidence_bucket", "predicted_label"])
        .size()
        .reset_index(name="count")
        .sort_values(["confidence_bucket", "count"], ascending=[True, False])
    )

    summary_text = f"""Threshold: {THRESHOLD}
Total rows: {total}

Trusted: {trusted_count} ({trusted_fraction:.1%})
Needs human review: {review_count} ({review_fraction:.1%})

Confidence summary:
{confidence_summary}

Trusted bucket by label:
{trusted["predicted_label"].value_counts()}

Needs-review bucket by label:
{needs_review["predicted_label"].value_counts()}
"""

    SUMMARY_PATH.write_text(summary_text, encoding="utf-8")
    df.to_csv(BUCKETS_PATH, index=False)
    label_counts.to_csv(LABEL_COUNTS_PATH, index=False)

    print(summary_text)
    print(f"Wrote {SUMMARY_PATH}")
    print(f"Wrote {BUCKETS_PATH}")
    print(f"Wrote {LABEL_COUNTS_PATH}")


if __name__ == "__main__":
    main()