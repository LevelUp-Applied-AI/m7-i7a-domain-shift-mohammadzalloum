"""
Tier 3: Inspect one article prediction.

Usage:
    python inspect.py NEWS_0545

This script:
1. Loads one article by article_id from the corpus.
2. Loads the fine-tuned sentiment model from MODEL_HUB_ID.
3. Prints the prediction and top-3 class probabilities.
4. Writes an HTML token-attention visualization.

Default output:
    outputs/tier3/inspections/inspect_<article_id>.html
"""

# IMPORTANT:
# This file is named inspect.py because the assignment asks for that name.
# But Python also has a standard-library module named "inspect".
# Libraries like numpy, pandas, torch, and typing_extensions import that
# standard module. If they accidentally import this file instead, circular
# imports happen.
#
# Fix:
# If this file is imported as module name "inspect", we load Python's real
# standard-library inspect.py and expose that instead. If this file is run as
# a script, __name__ is "__main__", so the Tier 3 script runs normally.
import importlib.util
import os
import sys
import sysconfig

if __name__ == "inspect":
    stdlib_inspect_path = os.path.join(sysconfig.get_path("stdlib"), "inspect.py")
    spec = importlib.util.spec_from_file_location("inspect", stdlib_inspect_path)

    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load standard-library inspect from {stdlib_inspect_path}")

    stdlib_inspect = importlib.util.module_from_spec(spec)
    sys.modules["inspect"] = stdlib_inspect
    spec.loader.exec_module(stdlib_inspect)

    globals().update(stdlib_inspect.__dict__)

else:
    import argparse
    import html
    import re
    from pathlib import Path

    import pandas as pd
    import torch
    from dotenv import load_dotenv
    from transformers import AutoModelForSequenceClassification, AutoTokenizer


    DEFAULT_INSPECTION_OUTPUT_DIR = "outputs/tier3/inspections"


    def parse_args():
        """Parse command-line arguments."""
        parser = argparse.ArgumentParser(
            description="Inspect one article prediction and create an attention HTML view."
        )

        parser.add_argument(
            "article_id",
            help="Article ID to inspect, for example: NEWS_0545",
        )

        parser.add_argument(
            "--corpus-path",
            default=os.environ.get("CORPUS_PATH", "data/tech_news_articles.csv"),
            help="Path to the tech-news corpus CSV.",
        )

        parser.add_argument(
            "--model-id",
            default=os.environ.get("MODEL_HUB_ID"),
            help="Hugging Face Hub model id. Defaults to MODEL_HUB_ID from .env.",
        )

        parser.add_argument(
            "--output",
            default=None,
            help=(
                "Optional output HTML path. "
                "Defaults to outputs/tier3/inspections/inspect_<article_id>.html."
            ),
        )

        parser.add_argument(
            "--max-length",
            type=int,
            default=128,
            help="Maximum token length used for inspection.",
        )

        return parser.parse_args()


    def safe_filename(value: str) -> str:
        """
        Convert an article id into a safe filename piece.

        Example:
            NEWS_0545 -> NEWS_0545
        """
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


    def default_output_path(article_id: str) -> Path:
        """
        Build the default organized output path for the HTML inspection report.

        Example:
            outputs/tier3/inspections/inspect_NEWS_0545.html
        """
        output_dir = Path(
            os.environ.get("INSPECTION_OUTPUT_DIR", DEFAULT_INSPECTION_OUTPUT_DIR)
        )

        return output_dir / f"inspect_{safe_filename(article_id)}.html"


    def load_article(corpus_path: str, article_id: str) -> tuple[str, pd.Series]:
        """
        Load one article from the corpus by article_id.

        Returns:
            (article_text, row)
        """
        df = pd.read_csv(corpus_path)

        required_columns = {"article_id", "text"}
        missing_columns = required_columns - set(df.columns)
        if missing_columns:
            raise ValueError(f"Corpus is missing required columns: {sorted(missing_columns)}")

        matches = df[df["article_id"].astype(str) == str(article_id)]

        if matches.empty:
            examples = ", ".join(df["article_id"].astype(str).head(5).tolist())
            raise SystemExit(
                f"Article ID '{article_id}' was not found in {corpus_path}.\n"
                f"Example article IDs: {examples}"
            )

        row = matches.iloc[0]
        text = "" if pd.isna(row["text"]) else str(row["text"])

        return text, row


    def load_model_and_tokenizer(model_hub_id: str):
        """
        Load model and tokenizer from Hugging Face Hub.

        We try attn_implementation='eager' because some Transformer attention
        implementations do not return attention weights unless eager attention is used.
        """
        if not model_hub_id or not model_hub_id.strip():
            raise SystemExit(
                "MODEL_HUB_ID is not set. Add it to .env or pass --model-id."
            )

        model_hub_id = model_hub_id.strip()

        try:
            model = AutoModelForSequenceClassification.from_pretrained(
                model_hub_id,
                attn_implementation="eager",
            )
        except TypeError:
            # Fallback for models/versions that do not accept attn_implementation.
            model = AutoModelForSequenceClassification.from_pretrained(model_hub_id)

        tokenizer = AutoTokenizer.from_pretrained(model_hub_id)

        model.eval()

        return model, tokenizer


    def token_to_display_text(token: str) -> str:
        """
        Make tokenizer tokens a little easier to read in HTML.

        DistilBERT/BERT may use:
            ##ing

        RoBERTa may use:
            Ġword

        We keep the token identity mostly intact, but improve spacing.
        """
        token = str(token)

        if token.startswith("##"):
            return token[2:]

        token = token.replace("Ġ", " ")
        token = token.replace("▁", " ")

        return token


    def inspect_prediction(text: str, model, tokenizer, max_length: int):
        """
        Run the model on one text and return prediction details plus attention scores.
        """
        inputs = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

        device = next(model.parameters()).device
        inputs = {name: value.to(device) for name, value in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs, output_attentions=True)

        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=-1)[0]

        top_k = min(3, probabilities.numel())
        top_probs, top_indices = torch.topk(probabilities, k=top_k)

        top_predictions = []
        for prob, idx in zip(top_probs, top_indices):
            label_index = int(idx.item())
            label_name = model.config.id2label[label_index]
            top_predictions.append(
                {
                    "label": label_name,
                    "probability": float(prob.item()),
                }
            )

        if not outputs.attentions:
            raise RuntimeError(
                "The model did not return attention weights. "
                "Try updating transformers or using a model that supports attentions."
            )

        # outputs.attentions is a tuple:
        # one item per layer.
        #
        # Each item shape is usually:
        # [batch_size, num_heads, sequence_length, sequence_length]
        final_layer_attention = outputs.attentions[-1][0]

        # Average across attention heads:
        # [num_heads, seq_len, seq_len] -> [seq_len, seq_len]
        average_attention = final_layer_attention.mean(dim=0)

        # Use the first token's attention to all tokens.
        # For BERT/DistilBERT this is usually [CLS].
        cls_attention = average_attention[0].detach().cpu()

        input_ids = inputs["input_ids"][0].detach().cpu().tolist()
        tokens = tokenizer.convert_ids_to_tokens(input_ids)

        # Normalize attention scores into 0..1 for display.
        min_score = float(cls_attention.min().item())
        max_score = float(cls_attention.max().item())

        if max_score > min_score:
            normalized_scores = [
                float((score.item() - min_score) / (max_score - min_score))
                for score in cls_attention
            ]
        else:
            normalized_scores = [0.0 for _ in cls_attention]

        return {
            "top_predictions": top_predictions,
            "tokens": tokens,
            "attention_scores": normalized_scores,
        }


    def build_html_report(
        article_id: str,
        text: str,
        top_predictions: list[dict],
        tokens: list[str],
        attention_scores: list[float],
        max_length: int,
    ) -> str:
        """
        Build an HTML report with prediction info and token attention coloring.
        """
        top_rows = []
        for rank, item in enumerate(top_predictions, start=1):
            top_rows.append(
                "<tr>"
                f"<td>{rank}</td>"
                f"<td>{html.escape(str(item['label']))}</td>"
                f"<td>{item['probability']:.4f}</td>"
                "</tr>"
            )

        token_spans = []
        for token, score in zip(tokens, attention_scores):
            display_token = token_to_display_text(token)
            escaped_token = html.escape(display_token)
            escaped_title = html.escape(f"{token} | attention={score:.4f}")

            # Higher score -> stronger highlight.
            opacity = 0.12 + (0.78 * score)

            token_spans.append(
                f'<span class="token" '
                f'style="background-color: rgba(255, 193, 7, {opacity:.3f});" '
                f'title="{escaped_title}">{escaped_token}</span>'
            )

        excerpt = text[:1000]

        return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Inspection Report - {html.escape(article_id)}</title>
  <style>
    body {{
      font-family: Arial, sans-serif;
      line-height: 1.5;
      margin: 32px;
      max-width: 1100px;
    }}
    h1, h2 {{
      margin-bottom: 8px;
    }}
    table {{
      border-collapse: collapse;
      margin: 16px 0;
      min-width: 360px;
    }}
    th, td {{
      border: 1px solid #ccc;
      padding: 8px 10px;
      text-align: left;
    }}
    th {{
      background: #f5f5f5;
    }}
    .box {{
      border: 1px solid #ddd;
      padding: 16px;
      border-radius: 8px;
      background: #fafafa;
      margin: 16px 0;
    }}
    .tokens {{
      font-family: monospace;
      font-size: 15px;
      line-height: 2.1;
      word-wrap: break-word;
    }}
    .token {{
      display: inline-block;
      padding: 2px 4px;
      margin: 2px;
      border-radius: 4px;
    }}
    .note {{
      color: #555;
      font-size: 14px;
    }}
  </style>
</head>
<body>
  <h1>Inspection Report: {html.escape(article_id)}</h1>

  <div class="box">
    <h2>Top class probabilities</h2>
    <table>
      <thead>
        <tr>
          <th>Rank</th>
          <th>Label</th>
          <th>Probability</th>
        </tr>
      </thead>
      <tbody>
        {''.join(top_rows)}
      </tbody>
    </table>
  </div>

  <div class="box">
    <h2>Article excerpt</h2>
    <p>{html.escape(excerpt)}</p>
  </div>

  <div class="box">
    <h2>Token attention visualization</h2>
    <p class="note">
      Tokens are highlighted using final-layer average attention from the first token
      to each token. Darker highlight means higher relative attention within this
      truncated input. This is an inspection aid, not a causal proof of the model's decision.
    </p>
    <p class="note">
      Max inspected length: {max_length} tokens.
    </p>
    <div class="tokens">
      {''.join(token_spans)}
    </div>
  </div>
</body>
</html>
"""


    def write_html_report(output_path: str | Path, html_content: str) -> None:
        """Create the output directory if needed, then write HTML content to disk."""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(html_content, encoding="utf-8")


    def main() -> None:
        load_dotenv()

        args = parse_args()

        article_text, _ = load_article(
            corpus_path=args.corpus_path,
            article_id=args.article_id,
        )

        model, tokenizer = load_model_and_tokenizer(args.model_id)

        inspection = inspect_prediction(
            text=article_text,
            model=model,
            tokenizer=tokenizer,
            max_length=args.max_length,
        )

        top_predictions = inspection["top_predictions"]

        output_path = Path(args.output) if args.output else default_output_path(args.article_id)

        html_report = build_html_report(
            article_id=args.article_id,
            text=article_text,
            top_predictions=top_predictions,
            tokens=inspection["tokens"],
            attention_scores=inspection["attention_scores"],
            max_length=args.max_length,
        )

        write_html_report(output_path, html_report)

        print(f"Article ID: {args.article_id}")
        print()
        print("Top class probabilities:")
        for rank, item in enumerate(top_predictions, start=1):
            print(f"{rank}. {item['label']}: {item['probability']:.4f}")

        print()
        print(f"Wrote attention visualization: {output_path}")


    if __name__ == "__main__":
        main()