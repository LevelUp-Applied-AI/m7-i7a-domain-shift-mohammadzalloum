"""
Module 7 Week A — Integration Task: Domain-Shift Analysis.

Load a fine-tuned classifier from Hugging Face Hub and apply it to a corpus
of tech / entertainment / digital-culture news articles. The model id is read
from the environment (MODEL_HUB_ID), so the same code runs against your real
model locally and a substitute public model in CI.

The model you trained in Lab 7A is an app-review sentiment classifier
(negative / neutral / positive). The news corpus is prose, not consumer
reviews — the gap between the two is the domain shift you analyze.

Reads label names from model.config.id2label — do NOT hard-code class names.
"""

import os

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv  # python-dotenv; provided in requirements.txt
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_classifier(model_hub_id: str):
    """
    Load model and tokenizer from a Hugging Face Hub repo id.

    Args:
        model_hub_id: Hugging Face model repo id, for example:
            "MohammadZalloum/m7-app-review-sentiment"

    Returns:
        A tuple of (model, tokenizer).
    """
    if not model_hub_id or not model_hub_id.strip():
        raise ValueError("model_hub_id must be a non-empty Hugging Face Hub repo id.")

    model_hub_id = model_hub_id.strip()

    # Load the fine-tuned sequence-classification model from Hugging Face Hub.
    model = AutoModelForSequenceClassification.from_pretrained(model_hub_id)

    # Load the matching tokenizer from the same Hugging Face Hub repo.
    tokenizer = AutoTokenizer.from_pretrained(model_hub_id)

    # Put the model in evaluation mode because we are doing inference, not training.
    model.eval()

    return model, tokenizer


def predict(text: str, model, tokenizer):
    """
    Predict label and probability for a single string.

    Read the label name from model.config.id2label — do not hard-code.

    Returns (predicted_label_name, predicted_probability).
    """
    # Make the function robust if text is None or not already a string.
    text = "" if text is None else str(text)

    # Tokenize the input text into PyTorch tensors.
    # truncation=True cuts long articles to the model's max input size we choose here.
    # max_length=128 matches the assignment requirement.
    inputs = tokenizer(
        text,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    )

    # Move inputs to the same device as the model.
    # This keeps the function working if the model is later moved to GPU.
    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}

    # We are doing inference, not training, so we disable gradient tracking.
    with torch.no_grad():
        outputs = model(**inputs)

    # The model returns raw scores called logits, not probabilities.
    logits = outputs.logits

    # Convert logits to probabilities. The last dimension is the class dimension.
    probabilities = torch.softmax(logits, dim=-1)

    # Pick the class with the highest probability.
    predicted_index = int(torch.argmax(probabilities, dim=-1).item())

    # Get the confidence/probability of the predicted class.
    predicted_probability = float(probabilities[0, predicted_index].item())

    # Convert the class index into the model's label name.
    # Do not hard-code labels like ["negative", "neutral", "positive"].
    predicted_label = model.config.id2label[predicted_index]

    return predicted_label, predicted_probability


def apply_to_corpus(csv_path: str, model_hub_id: str, output_path: str) -> None:
    """
    Read corpus CSV (columns: article_id, text, category_keyword, source),
    predict for every row using the `text` column as model input,
    write predictions to output_path.

    Output columns: article_id, text_excerpt, predicted_label, predicted_probability.
    text_excerpt is the first 200 characters of the article text.
    """
    # Load the model and tokenizer once.
    # Loading inside the loop would be extremely slow.
    model, tokenizer = load_classifier(model_hub_id)

    # Read the input corpus.
    df = pd.read_csv(csv_path)

    # Validate that the required input columns exist.
    required_columns = {"article_id", "text"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Input CSV is missing required columns: {sorted(missing_columns)}")

    results = []

    # Iterate over each article and run prediction on the text column.
    for _, row in df.iterrows():
        article_id = row["article_id"]

        # Handle missing text safely, then convert to string.
        article_text = "" if pd.isna(row["text"]) else str(row["text"])

        predicted_label, predicted_probability = predict(article_text, model, tokenizer)

        results.append(
            {
                "article_id": article_id,
                "text_excerpt": article_text[:200],
                "predicted_label": predicted_label,
                "predicted_probability": predicted_probability,
            }
        )

    # Build the output DataFrame with the exact required column order.
    output_df = pd.DataFrame(
        results,
        columns=[
            "article_id",
            "text_excerpt",
            "predicted_label",
            "predicted_probability",
        ],
    )

    # If output_path includes a directory, create it before writing.
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # Write the predictions CSV without the pandas index column.
    output_df.to_csv(output_path, index=False)


def main() -> None:
    """Read env vars; orchestrate."""
    load_dotenv()  # loads .env if present

    model_hub_id = os.environ.get("MODEL_HUB_ID")
    if not model_hub_id:
        raise SystemExit(
            "MODEL_HUB_ID is not set. Either set it in your environment or copy "
            ".env.example to .env and fill in your Hugging Face Hub model id."
        )

    corpus_path = os.environ.get("CORPUS_PATH", "data/tech_news_articles.csv")
    output_path = os.environ.get("OUTPUT_PATH", "predictions.csv")

    apply_to_corpus(corpus_path, model_hub_id, output_path)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
