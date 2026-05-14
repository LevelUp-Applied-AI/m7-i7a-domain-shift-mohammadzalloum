"""
Tier 2: Side-by-side comparison with a public sentiment model.

This script compares:
1. Your Lab 7A app-review sentiment classifier predictions from predictions.csv
2. A public Hugging Face sentiment classifier applied to the same tech-news corpus

Outputs are saved under:
outputs/tier2/
- public_predictions.csv
- model_comparison_results.csv
- comparison_summary.txt

The public model defaults to:
cardiffnlp/twitter-roberta-base-sentiment-latest
"""

import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from apply import load_classifier, predict


# Load .env if present, so environment overrides can work consistently.
load_dotenv()


PUBLIC_MODEL_ID = os.environ.get(
    "PUBLIC_MODEL_ID",
    "cardiffnlp/twitter-roberta-base-sentiment-latest",
)

CORPUS_PATH = os.environ.get("CORPUS_PATH", "data/tech_news_articles.csv")
APP_PREDICTIONS_PATH = os.environ.get("APP_PREDICTIONS_PATH", "predictions.csv")

OUTPUT_DIR = Path(os.environ.get("TIER2_OUTPUT_DIR", "outputs/tier2"))

PUBLIC_PREDICTIONS_PATH = Path(
    os.environ.get(
        "PUBLIC_PREDICTIONS_PATH",
        str(OUTPUT_DIR / "public_predictions.csv"),
    )
)

COMPARISON_OUTPUT_PATH = Path(
    os.environ.get(
        "COMPARISON_OUTPUT_PATH",
        str(OUTPUT_DIR / "model_comparison_results.csv"),
    )
)

SUMMARY_OUTPUT_PATH = Path(
    os.environ.get(
        "SUMMARY_OUTPUT_PATH",
        str(OUTPUT_DIR / "comparison_summary.txt"),
    )
)


def write_csv(df: pd.DataFrame, output_path: str | Path) -> None:
    """Create the output directory if needed, then write a CSV file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def normalize_label(label: str) -> str:
    """
    Normalize sentiment labels so both models can be compared fairly.

    Your model likely uses:
        negative / neutral / positive

    The public Cardiff model uses:
        Negative / Neutral / Positive

    This function maps both forms to lowercase:
        negative / neutral / positive
    """
    normalized = str(label).strip().lower()

    label_map = {
        "negative": "negative",
        "neutral": "neutral",
        "positive": "positive",
    }

    if normalized not in label_map:
        raise ValueError(
            f"Unsupported label '{label}'. "
            "Expected negative, neutral, or positive after normalization."
        )

    return label_map[normalized]


def apply_public_model(
    corpus_path: str,
    public_model_id: str,
    output_path: str | Path,
) -> pd.DataFrame:
    """
    Apply the public sentiment model to every article in the corpus.

    Returns the public predictions DataFrame and writes it to CSV.
    """
    print(f"Loading public model: {public_model_id}")
    model, tokenizer = load_classifier(public_model_id)

    df = pd.read_csv(corpus_path)

    required_columns = {"article_id", "text"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Corpus is missing required columns: {sorted(missing_columns)}")

    rows = []

    for i, row in df.iterrows():
        article_id = row["article_id"]
        text = "" if pd.isna(row["text"]) else str(row["text"])

        label, probability = predict(text, model, tokenizer)
        normalized_label = normalize_label(label)

        rows.append(
            {
                "article_id": article_id,
                "text_excerpt": text[:200],
                "public_model_label": normalized_label,
                "public_model_probability": probability,
            }
        )

        # Simple progress message every 100 rows.
        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1} articles...")

    public_df = pd.DataFrame(
        rows,
        columns=[
            "article_id",
            "text_excerpt",
            "public_model_label",
            "public_model_probability",
        ],
    )

    write_csv(public_df, output_path)
    print(f"Wrote {output_path}")

    return public_df


def compare_predictions(
    app_predictions_path: str,
    public_predictions_df: pd.DataFrame,
    output_path: str | Path,
) -> pd.DataFrame:
    """
    Compare your model's predictions with the public model's predictions.

    Writes article-level comparison results to CSV.
    """
    app_df = pd.read_csv(app_predictions_path)

    required_columns = {
        "article_id",
        "text_excerpt",
        "predicted_label",
        "predicted_probability",
    }
    missing_columns = required_columns - set(app_df.columns)
    if missing_columns:
        raise ValueError(
            f"App predictions file is missing required columns: {sorted(missing_columns)}"
        )

    # Rename your model's columns so the comparison file is clear.
    app_df = app_df.rename(
        columns={
            "predicted_label": "app_model_label",
            "predicted_probability": "app_model_probability",
        }
    )

    # Normalize your model's labels too, just in case capitalization differs.
    app_df["app_model_label"] = app_df["app_model_label"].apply(normalize_label)

    comparison_df = app_df.merge(
        public_predictions_df[
            [
                "article_id",
                "public_model_label",
                "public_model_probability",
            ]
        ],
        on="article_id",
        how="inner",
    )

    comparison_df["agree"] = (
        comparison_df["app_model_label"] == comparison_df["public_model_label"]
    )

    comparison_df = comparison_df[
        [
            "article_id",
            "text_excerpt",
            "app_model_label",
            "app_model_probability",
            "public_model_label",
            "public_model_probability",
            "agree",
        ]
    ]

    write_csv(comparison_df, output_path)
    print(f"Wrote {output_path}")

    return comparison_df


def print_summary(comparison_df: pd.DataFrame) -> None:
    """
    Print useful Tier 2 summary statistics and save them to outputs/tier2.
    """
    total = len(comparison_df)
    agree_count = int(comparison_df["agree"].sum())
    disagree_count = total - agree_count

    agreement_rate = agree_count / total
    disagreement_rate = disagree_count / total

    app_distribution = comparison_df["app_model_label"].value_counts()
    public_distribution = comparison_df["public_model_label"].value_counts()

    agreement_table = pd.crosstab(
        comparison_df["app_model_label"],
        comparison_df["public_model_label"],
        rownames=["app_model"],
        colnames=["public_model"],
    )

    disagreement_examples = comparison_df[~comparison_df["agree"]].copy()
    disagreement_examples["combined_confidence"] = (
        disagreement_examples["app_model_probability"]
        + disagreement_examples["public_model_probability"]
    ) / 2

    high_confidence_disagreements = disagreement_examples.sort_values(
        "combined_confidence",
        ascending=False,
    )[
        [
            "article_id",
            "text_excerpt",
            "app_model_label",
            "app_model_probability",
            "public_model_label",
            "public_model_probability",
        ]
    ].head(10)

    summary_text = f"""=== Tier 2 Summary ===
Total compared articles: {total}
Agree: {agree_count} ({agreement_rate:.1%})
Disagree: {disagree_count} ({disagreement_rate:.1%})

Your app-review model label distribution:
{app_distribution}

Public model label distribution:
{public_distribution}

Agreement table:
{agreement_table}

High-confidence disagreements to inspect:
{high_confidence_disagreements.to_string(index=False)}
"""

    print()
    print(summary_text)

    SUMMARY_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUTPUT_PATH.write_text(summary_text, encoding="utf-8")
    print(f"Wrote {SUMMARY_OUTPUT_PATH}")


def main() -> None:
    public_df = apply_public_model(
        corpus_path=CORPUS_PATH,
        public_model_id=PUBLIC_MODEL_ID,
        output_path=PUBLIC_PREDICTIONS_PATH,
    )

    comparison_df = compare_predictions(
        app_predictions_path=APP_PREDICTIONS_PATH,
        public_predictions_df=public_df,
        output_path=COMPARISON_OUTPUT_PATH,
    )

    print_summary(comparison_df)


if __name__ == "__main__":
    main()