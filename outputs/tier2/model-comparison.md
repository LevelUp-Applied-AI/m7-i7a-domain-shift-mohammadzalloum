# Model Comparison: App-Review Classifier vs Public Twitter-RoBERTa Sentiment Model

## Models compared

This comparison evaluates two sentiment classifiers on the same 1,033 tech / entertainment news articles.

| Model | Training domain | Labels |
|---|---|---|
| App-review DistilBERT classifier | App reviews | negative / neutral / positive |
| `cardiffnlp/twitter-roberta-base-sentiment-latest` | Tweets | negative / neutral / positive |

The goal is not to treat the public model as ground truth. It is also trained on a different domain from news articles. Instead, this comparison is used as a diagnostic tool for domain shift. If the two models disagree often, especially in systematic ways, that suggests the sentiment task is unstable when transferred across domains.

## Overall agreement

| Metric | Value |
|---|---:|
| Total articles | 1033 |
| Agreements | 458 |
| Disagreements | 575 |
| Agreement rate | 44.3% |
| Disagreement rate | 55.7% |

The two models agree on fewer than half of the articles. This low agreement rate suggests that the app-review classifier and the public Twitter sentiment model interpret news prose very differently. That is expected under domain shift because neither model was trained directly on tech / entertainment news articles.

## Prediction distributions

| Label | App-review model | Public Twitter-RoBERTa model |
|---|---:|---:|
| negative | 493 | 130 |
| neutral | 335 | 625 |
| positive | 205 | 278 |

The app-review model predicts `negative` much more often than the public model. In contrast, the public model predicts `neutral` for most of the corpus. This is an important domain-shift pattern: the app-review model appears to treat negative event language in news articles as negative sentiment, while the public model more often treats the same prose as neutral reporting.

## Agreement table

| App model \ Public model | negative | neutral | positive |
|---|---:|---:|---:|
| negative | 109 | 339 | 45 |
| neutral | 19 | 216 | 100 |
| positive | 2 | 70 | 133 |

The largest disagreement group is `app_model = negative` and `public_model = neutral`, with 339 articles. This suggests that the app-review model is especially sensitive to news words associated with legal issues, investigations, arrests, charges, conflict, or other negative events. In many of these cases, the public model’s neutral prediction appears more reasonable because the article is written as factual reporting rather than as an opinionated review.

## Qualitative disagreement examples

### Example 1: NEWS_0046

- Excerpt: LAS VEGAS, Nevada (CNN) -- Investigators searched the Las Vegas home and office of Michael Jackson's personal physician, Dr. Conrad Murray...
- App-review model: negative, 0.8722
- Public model: neutral, 0.9545
- Interpretation: The app-review model likely reacts to words such as “investigators,” “searched,” and the legal context as negative sentiment. The public model’s neutral prediction looks more reasonable if the task is to classify the tone of the article, because the text is mostly factual news reporting rather than a negative opinion.

### Example 2: NEWS_0107

- Excerpt: Former Atlanta Falcons quarterback Michael Vick left a federal prison in Leavenworth, Kansas...
- App-review model: negative, 0.8872
- Public model: neutral, 0.9308
- Interpretation: This is another example where the app-review model maps event negativity to sentiment negativity. The article describes prison and legal history, so the event is negative, but the journalistic tone is neutral. The public model is more reasonable here.

### Example 3: NEWS_0545

- Excerpt: This Twitter thing has been coming on like gangbusters. The messaging site has been around for a couple of years, but its popularity seems to have exploded...
- App-review model: negative, 0.9138
- Public model: positive, 0.8705
- Interpretation: This is a clear suspicious prediction from the app-review model. The excerpt describes Twitter’s popularity growing quickly, which sounds positive or at least optimistic. The public model’s positive prediction looks more reasonable. This example shows that the app-review model can fail even when the text contains positive technology adoption language.

### Example 4: NEWS_0858

- Excerpt: With its launch of iPhoto 09, Apple has begun showing some reasons why it's worth enduring the hassle of geotagging your photos...
- App-review model: neutral, 0.7386
- Public model: positive, 0.8232
- Interpretation: The public model detects the positive framing around Apple showing why a feature is “worth” the hassle. The app-review model is more cautious and predicts neutral. In this case, both predictions are plausible, but the public model may better capture the positive product-news tone.

### Example 5: NEWS_0570

- Excerpt: CNN Chief International Correspondent Christiane Amanpour has broadcast from some of the world's most challenging locations...
- App-review model: positive, 0.7903
- Public model: neutral, 0.8689
- Interpretation: The app-review model may be reacting to prestige or achievement language, such as “Chief International Correspondent” and documentary coverage, as positive sentiment. The public model’s neutral label is more reasonable if the article is mainly informational or link-based rather than evaluative.

## Engineering judgment

I would not treat either model as production-ready for tech / entertainment news sentiment classification without labeled news-domain validation. The app-review model is useful for showing how a model trained on consumer reviews behaves under domain shift, but its high number of negative predictions suggests it may confuse negative events with negative sentiment. The public Twitter-RoBERTa model is a useful comparison baseline, but it is also trained on a different domain and should not be treated as ground truth. The next engineering step would be to label a small validation set of tech / entertainment news articles, measure accuracy and calibration directly, and then fine-tune or calibrate a model for this news-specific sentiment task.