# Module 7 Week A — Domain-Shift Analysis

This repository contains the Module 7 Week A integration task for applying a fine-tuned app-review sentiment classifier to a different domain: tech and entertainment news. The goal is not only to generate predictions, but also to analyze how well a model trained on app-review language transfers to longer, journalistic news prose.

## Hugging Face Model

The fine-tuned model used for the main run is hosted on Hugging Face Hub:

```text
https://huggingface.co/MohammadZalloum/m7-app-review-sentiment
```

The local `.env` file should use the repo id format, not the full URL:

```env
MODEL_HUB_ID=MohammadZalloum/m7-app-review-sentiment
```

The `.env` file is intentionally gitignored and should not be committed.

## Project Overview

In the previous Lab 7A work, a DistilBERT sequence-classification model was fine-tuned on app-review sentiment data with three labels:

- `negative`
- `neutral`
- `positive`

This integration task applies that same model to a tech / entertainment news corpus with 1,033 articles. Because the training domain and target domain are different, the main engineering question is whether the model generalizes reliably or shows domain-shift failure modes.

## Repository Structure

```text
.
├── data/
│   ├── tech_news_articles.csv
│   └── tech_news_articles_smoke.csv
├── outputs/
│   ├── tier1/
│   │   ├── threshold_buckets.csv
│   │   ├── threshold_label_counts.csv
│   │   └── threshold_summary.txt
│   ├── tier2/
│   │   ├── comparison_summary.txt
│   │   ├── model_comparison_results.csv
│   │   ├── model-comparison.md
│   │   └── public_predictions.csv
│   └── tier3/
│       └── inspections/
│           └── inspect_NEWS_0545.html
├── tests/
├── apply.py
├── compare_public_model.py
├── domain-shift-analysis.md
├── inspect.py
├── Makefile
├── predictions.csv
├── README.md
├── requirements.txt
├── setup.sh
└── tier1_threshold.py
```

## Setup

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a local environment file:

```bash
cp .env.example .env
```

Edit `.env` and set:

```env
MODEL_HUB_ID=MohammadZalloum/m7-app-review-sentiment
```

## Main Workflow

### 1. Run the smoke test

The smoke run uses a small 5-row fixture and a public substitute model. This verifies that the pipeline works without running the full corpus.

```bash
make smoke
```

Expected output:

```text
predictions_smoke.csv
```

This file is a CI/local smoke artifact and is not the real submission output.

### 2. Run the full prediction pipeline

The full run loads the fine-tuned Hugging Face model from `MODEL_HUB_ID` and applies it to all 1,033 news articles.

```bash
make apply
```

Expected output:

```text
predictions.csv
```

The output CSV has four columns:

| Column | Description |
|---|---|
| `article_id` | Article identifier from the news corpus |
| `text_excerpt` | First 200 characters of the article text |
| `predicted_label` | Model prediction: `negative`, `neutral`, or `positive` |
| `predicted_probability` | Probability assigned to the predicted label |

## Main Prediction Results

The app-review classifier produced the following label distribution on the 1,033 tech / entertainment news articles:

| Label | Count |
|---|---:|
| negative | 493 |
| neutral | 335 |
| positive | 205 |

Confidence summary:

| Metric | Value |
|---|---:|
| Mean predicted probability | 0.6345 |
| Median predicted probability | 0.6100 |
| Minimum predicted probability | 0.3499 |
| 75th percentile | 0.7707 |
| Maximum predicted probability | 0.9513 |

These results suggest that the model frequently maps news articles to `negative`, which is a key domain-shift pattern discussed in `domain-shift-analysis.md`.

## Challenge Tier 1 — Confidence Thresholding

Tier 1 adds an operational confidence threshold for deciding which predictions are trusted and which should be routed to human review.

Run:

```bash
python tier1_threshold.py
```

Outputs are saved under:

```text
outputs/tier1/
```

Tier 1 uses this threshold:

```text
predicted_probability >= 0.75 → trusted
predicted_probability < 0.75  → needs_human_review
```

Results:

| Bucket | Count | Fraction |
|---|---:|---:|
| Trusted | 294 | 28.5% |
| Needs human review | 739 | 71.5% |

The trusted bucket contains 235 negative predictions and 59 positive predictions. No neutral predictions reached the 0.75 trusted threshold, which suggests the model is less confident on neutral news-style prose.

## Challenge Tier 2 — Public Model Comparison

Tier 2 compares the app-review classifier against a public Twitter sentiment model:

```text
cardiffnlp/twitter-roberta-base-sentiment-latest
```

Run:

```bash
python compare_public_model.py
```

Outputs are saved under:

```text
outputs/tier2/
```

Generated files:

| File | Description |
|---|---|
| `public_predictions.csv` | Public model predictions on the same 1,033 articles |
| `model_comparison_results.csv` | Article-level comparison between both models |
| `comparison_summary.txt` | Summary statistics and high-confidence disagreements |
| `model-comparison.md` | Written comparison memo |

Overall agreement:

| Metric | Value |
|---|---:|
| Total articles | 1033 |
| Agreements | 458 |
| Disagreements | 575 |
| Agreement rate | 44.3% |
| Disagreement rate | 55.7% |

Prediction distributions:

| Label | App-review model | Public Twitter-RoBERTa model |
|---|---:|---:|
| negative | 493 | 130 |
| neutral | 335 | 625 |
| positive | 205 | 278 |

The largest disagreement pattern is `app_model = negative` and `public_model = neutral`, which occurred for 339 articles. This suggests the app-review model may confuse negative events in news articles with negative sentiment.

## Challenge Tier 3 — Inspection UI

Tier 3 adds an inspection script for one article at a time. It prints the top class probabilities and writes an HTML token-attention visualization.

Run:

```bash
python inspect.py NEWS_0545
```

Default output:

```text
outputs/tier3/inspections/inspect_NEWS_0545.html
```

The inspection report includes:

- Article ID
- Top class probabilities
- Article excerpt
- Token-level attention visualization

Example result for `NEWS_0545`:

| Rank | Label | Probability |
|---:|---|---:|
| 1 | negative | 0.9138 |
| 2 | neutral | 0.0733 |
| 3 | positive | 0.0129 |

The attention view is an inspection aid, not a causal explanation of the prediction.

## Analysis Deliverables

The main written analysis is in:

```text
domain-shift-analysis.md
```

The Tier 2 comparison memo is in:

```text
outputs/tier2/model-comparison.md
```

Key engineering conclusion: this model should not be shipped directly for production tech / entertainment news sentiment classification without news-domain validation, calibration, and human review for uncertain or high-impact predictions.

## Testing

Run the test suite:

```bash
pytest tests/ -v
```

Recommended local verification before submission:

```bash
make smoke
make apply
python tier1_threshold.py
python compare_public_model.py
python inspect.py NEWS_0545
pytest tests/ -v
```

Check generated files:

```bash
find outputs -maxdepth 4 -type f | sort
```

Expected organized outputs include:

```text
outputs/tier1/threshold_buckets.csv
outputs/tier1/threshold_label_counts.csv
outputs/tier1/threshold_summary.txt
outputs/tier2/comparison_summary.txt
outputs/tier2/model_comparison_results.csv
outputs/tier2/model-comparison.md
outputs/tier2/public_predictions.csv
outputs/tier3/inspections/inspect_NEWS_0545.html
```

## Reproducibility Notes

- The model is loaded from Hugging Face Hub at runtime.
- No model weight files are committed to this repository.
- `predictions.csv` is the real submission output and should be committed.
- `predictions_smoke.csv` is a local smoke artifact and is gitignored.
- `.env` is local-only and must not be committed.

## Submission Checklist

Before opening the pull request:

```bash
git status --short
pytest tests/ -v
```

Commit the important files:

```bash
git add apply.py compare_public_model.py inspect.py tier1_threshold.py
git add domain-shift-analysis.md README.md .gitignore .env.example
git add predictions.csv outputs/
git commit -m "Complete domain-shift analysis integration task"
```

Do not commit:

```text
.env
.venv/
__pycache__/
predictions_smoke.csv
```
