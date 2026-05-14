# Domain-Shift Analysis: App-Review Sentiment Classifier on Tech / Entertainment News

## Prediction distribution

The app-review sentiment classifier was applied to 1,033 tech / entertainment news articles. The model predicted `negative` most often, followed by `neutral`, then `positive`.

| Label | Count |
|---|---:|
| positive | 205 |
| neutral | 335 |
| negative | 493 |

This distribution suggests a noticeable skew toward `negative` predictions. Because the model was fine-tuned on app reviews, it may be treating news language about arrests, investigations, disputes, blocked platforms, lawsuits, layoffs, or other negative events as if it were negative user sentiment. In the news domain, however, a negative event is not always the same thing as a negative sentiment judgment; many articles are written in a factual or neutral reporting style.

## Confidence distribution

The predicted probabilities are mostly moderate rather than extremely high. The mean predicted probability is **0.6345**, and the median is **0.6100**. Only **55 of 1,033 articles** have predicted probability greater than **0.9**, which is **5.3%** of the corpus. Meanwhile, **497 of 1,033 articles** have predicted probability below **0.6**, which is **48.1%** of the corpus.

| Statistic | Value |
|---|---:|
| Mean predicted probability | 0.6345 |
| Median predicted probability | 0.6100 |
| Minimum predicted probability | 0.3499 |
| 25th percentile | 0.4945 |
| 75th percentile | 0.7707 |
| Maximum predicted probability | 0.9513 |
| Probability > 0.9 | 55 articles (5.3%) |
| Probability < 0.6 | 497 articles (48.1%) |

This confidence pattern is consistent with domain shift. The model can still produce predictions, but almost half of the corpus falls below 0.6 confidence, which suggests that the classifier often sees news prose as less familiar than the app-review language it was trained on. At the same time, some high-confidence predictions are suspicious, which creates a calibration concern: high confidence does not necessarily mean the prediction is reliable in the news domain.

## Confidence calibration threshold

For an operational confidence threshold, I would use **0.75** to separate predictions into two buckets:

| Bucket | Rule | Count | Fraction |
|---|---|---:|---:|
| Trusted | `predicted_probability >= 0.75` | 294 | 28.5% |
| Needs human review | `predicted_probability < 0.75` | 739 | 71.5% |

I chose 0.75 because it is close to the upper quartile of the confidence distribution: the 75th percentile is about **0.7707**. This makes the threshold conservative. It keeps only the higher-confidence portion of the corpus in the trusted bucket and routes most predictions to human review. That is appropriate because the model was trained on app-review sentiment but is being applied to tech / entertainment news articles.

This threshold should not be interpreted as proof that predictions above 0.75 are correct. Without human-labeled tech-news sentiment data, this is a confidence-filtering policy rather than a fully validated calibration policy. One important pattern is that the trusted bucket contains **235 negative** and **59 positive** predictions, but **0 neutral** predictions. That suggests the model is much less confident when predicting neutral news-style prose, so neutral predictions should especially be reviewed before any production use.

## Five qualitative examples

### Example 1: NEWS_0545

- **Excerpt:** “This Twitter thing has been coming on like gangbusters. The messaging site has been around for a couple of years, but its popularity seems to have exploded just recently...”
- **Predicted label:** negative
- **Predicted probability:** 0.9138
- **Interpretation:** This prediction is suspicious and likely wrong. The excerpt describes Twitter’s rapid growth and popularity, which sounds positive or at least neutral. The model may be reacting to informal phrases or unfamiliar news-style wording rather than actual sentiment. This is a strong example of over-confident domain-shift failure: the classifier gives a high-confidence negative prediction on text that does not read like a negative app review.

### Example 2: NEWS_0046

- **Excerpt:** “Investigators searched the Las Vegas home and office of Michael Jackson's personal physician, Dr. Conrad Murray...”
- **Predicted label:** negative
- **Predicted probability:** 0.8722
- **Interpretation:** This prediction is understandable but risky. The article contains negative-event language such as an investigation and search, so the model’s negative prediction is not random. However, the article is written as factual news reporting, not as a negative opinion or review. This exposes a major domain-shift pattern: the model may confuse negative events with negative sentiment.

### Example 3: NEWS_0858

- **Excerpt:** “With its launch of iPhoto 09, Apple has begun showing some reasons why it's worth enduring the hassle of geotagging your photos...”
- **Predicted label:** neutral
- **Predicted probability:** 0.7386
- **Interpretation:** This prediction is plausible but somewhat conservative. The phrase “worth enduring the hassle” has a positive product-evaluation tone, but the article is still written as product news rather than a direct app review. The model predicts neutral with moderately high confidence, which shows that product-news language can sit between neutral reporting and positive evaluation. This is a boundary case where the original app-review training domain only partially transfers.

### Example 4: NEWS_0576

- **Excerpt:** “There’s no doubt that the deadly attack on India's financial capital last month was planned inside Pakistan...”
- **Predicted label:** neutral
- **Predicted probability:** 0.3499
- **Interpretation:** This is a low-confidence prediction and should be routed to human review. The text contains strongly negative real-world content, but the article’s tone is factual and political/news-oriented. The model’s low confidence suggests it is unsure whether to treat this as negative sentiment or neutral reporting. This example supports the need for confidence thresholding because low-confidence predictions are likely to be unstable under domain shift.

### Example 5: NEWS_0468

- **Excerpt:** “Actress Cameron Diaz talks candidly about love, guys, friends, family and charting her own course. Sunny days and a smiling Diaz...”
- **Predicted label:** positive
- **Predicted probability:** 0.9128
- **Interpretation:** This prediction seems reasonable. The excerpt has clearly positive lifestyle and celebrity-profile language, so the model can generalize better here than on hard-news articles. This example shows that the classifier does not fail everywhere in the new domain. It works better when the news article contains review-like or affective language that resembles sentiment-bearing text.

## Engineering judgment

I would not ship this model directly to production for tech / entertainment news sentiment classification. The model is operationally usable in the sense that it produces labels and probabilities for every article, but the results show meaningful domain-shift risk. It predicts `negative` for 493 of 1,033 articles, and several qualitative examples suggest that it may confuse negative events with negative sentiment. The confidence distribution also raises calibration concerns: almost half of the articles have probability below 0.6, while some high-confidence predictions are still suspicious. In a production news setting, false negative-sentiment alerts could incorrectly flag neutral reporting as negative public reaction, while false positives or false neutrals could distort trend analysis. A safer engineering approach would be to use a conservative confidence threshold such as 0.75, send lower-confidence or high-impact articles to human review, collect a labeled tech-news validation set, measure calibration directly, and fine-tune or recalibrate the model on news-domain sentiment data before deployment.
