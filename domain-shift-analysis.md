# Domain-Shift Analysis: App-Review Sentiment Classifier on Tech / Entertainment News

## Prediction distribution

The model predicted `negative` for almost half of the 1,033 tech and entertainment news articles. That is a useful first domain-shift signal: a classifier trained on app reviews appears to treat many conflict-heavy or problem-oriented news leads as negative sentiment, even when the article is mainly factual reporting.

| Label | Count |
|---|---:|
| positive | 205 |
| neutral | 335 |
| negative | 493 |

## Confidence distribution

The mean predicted probability was 0.634 and the median was 0.610. Confidence ranged from 0.350 to 0.951, with a standard deviation of 0.159. Only 5.3% of rows had probability above 0.9, while 48.1% were below 0.6. By label, `negative` predictions were the most confident on average at 0.714, `positive` averaged 0.642, and `neutral` averaged only 0.514. That pattern suggests the model has a strong learned response to negative lexical cues, but it is much less certain when news prose is descriptive, mixed, or not written like a direct product review.

## Five qualitative examples

### Example 1

`NEWS_0520` was predicted `negative` with probability 0.950. The excerpt begins: "Apple is the exclusive gatekeeper to its iPhone App Store, able to reject apps at will ... Some would-be iPhone developers, rejected by Apple, are turning to an unauthorized app store called Cydia." This prediction is reasonable if the goal is tone detection, because the lead contains rejection, restriction, and conflict. It is also a domain-shift warning: in a news setting, the article is about platform governance and developer behavior, not a user's negative review of an app.

### Example 2

`NEWS_0713` was predicted `negative` with probability 0.948. The article covers the Golden Raspberry Awards and opens with words such as "disaster," "monstrosity," "worst film achievements," and movies that "tanked." This is one of the cleaner transfers. The model is probably using negative evaluation language in a way that matches the article's subject. Even here, however, the sentiment is aimed at films and awards-show commentary, not at a product experience.

### Example 3

`NEWS_0762` was predicted `positive` with probability 0.371. The article reports that Vera Lynn became the oldest living artist to have a number one album. The positive label is plausible because the event is celebratory, but the low probability is important. The article is written in neutral journalistic style, so the model does not see the dense praise or first-person satisfaction cues it learned from app reviews.

### Example 4

`NEWS_0576` was predicted `neutral` with probability 0.350. The article discusses the Mumbai attacks and official comments about planning inside Pakistan. This is suspicious: the content is severe and negative in real-world impact, but the model is nearly tied across classes. The failure mode is not just wrong sentiment; it is poor calibration on hard news where emotional valence is carried by events and facts rather than review-style adjectives.

### Example 5

`NEWS_0541` was predicted `neutral` with probability 0.370. The article reports that "Fast & Furious" dramatically exceeded box-office expectations, grossing $72.5 million and setting records. A human reader would likely mark the business outcome as positive for the film and studio, but the model hedges. This exposes a domain-specific meaning gap: numbers, records, and industry outcomes can imply positive sentiment without using the kinds of praise words common in app reviews.

## Engineering judgment

I would not ship this model as an automatic sentiment classifier for tech or entertainment news. The output distribution is heavily skewed toward `negative`, nearly half the corpus falls below 0.6 confidence, and the qualitative examples show that confidence is tied to app-review-like lexical cues rather than reliable understanding of reported events. In production, this would create misleading labels for factual articles about lawsuits, platform policy, box-office performance, deaths, awards, and scandals. A cautious use would be an internal triage signal only: for example, accept predictions above a high threshold such as 0.9 for manual review queues, and send the rest to a domain-trained model or a human reviewer. Even that threshold would cover only about 5.3% of this corpus, so the practical answer is to fine-tune or calibrate on labeled news-domain data before using the model for user-facing classification.
