# Module 7 Week A — Integration Task: Domain-Shift Analysis

Apply your fine-tuned classifier (from Lab 7A, hosted on Hugging Face Hub) to the tech / entertainment news corpus and analyze the domain-shift behavior.

Full instructions: see the **Integration Task 7A guide** linked in TalentLMS.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env       # then edit MODEL_HUB_ID
make smoke                 # CI substitute model on 5-row fixture
make apply                 # your real model on full 1,033-row tech-news corpus
```

## Model and Reproducibility

- **Hugging Face Hub model URL:** https://huggingface.co/mohammadzalloum/m7-app-review-sentiment
- **Reproducibility command:**

```bash
pip install -r requirements.txt
cp .env.example .env
# edit .env so it contains:
# MODEL_HUB_ID=mohammadzalloum/m7-app-review-sentiment
make apply
```

The model used for the submitted run is a DistilBERT sequence classifier fine-tuned in Lab 7A on app-review sentiment. That training domain is short, first-person product feedback, where sentiment words often describe a user's direct experience with an app: crashes, usability, subscriptions, features, support, and satisfaction. The labels are negative, neutral, and positive, and `apply.py` reads the label names from the model configuration rather than hard-coding them.

This integration task applies that app-review classifier to tech, entertainment, and digital-culture news articles. The goal is not to prove that an app-review model is the right model for news; it is to measure the transfer gap. News prose often reports events without endorsing them, mixes factual context with quoted emotional language, and contains topics such as arrests, lawsuits, awards, box-office records, file sharing, celebrity coverage, and platform policy disputes. Running the classifier on this corpus shows where the learned sentiment signal transfers and where it becomes poorly calibrated under domain shift.

The submitted `predictions.csv` was generated from the full `data/tech_news_articles.csv` corpus with 1,033 rows. The output contains `article_id`, a 200-character `text_excerpt`, the model's `predicted_label`, and the `predicted_probability` for that chosen label. The accompanying `domain-shift-analysis.md` summarizes the prediction distribution, confidence distribution, five selected qualitative examples, and an engineering judgment about whether this model should be shipped for news-domain sentiment classification.

## Submission

Open a PR from `integration-7a-domain-shift` into `main`. Paste the PR URL into TalentLMS → Module 7 → Integration Task 7A.

---

## License

This repository is provided for educational use only. See [LICENSE](LICENSE) for terms.

You may clone and modify this repository for personal learning and practice, and reference code you wrote here in your professional portfolio. Redistribution outside this course is not permitted.
