# Indonesian Tweet Likes Prediction

Predicting the number of likes on Indonesian tweets with a **soft-hurdle LightGBM model** and **fine-tuned IndoBERTweet** features.

**ADIKARA 2026 Data Mining Competition — Finalist** · Leaderboard RMSLE **1.32590**

[![Python](https://img.shields.io/badge/Python-3-blue)](#reproducing-the-results)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.6.0-green)](#5-soft-hurdle-model)
[![IndoBERTweet](https://img.shields.io/badge/IndoBERTweet-fine--tuned-orange)](#4-indobertweet-as-a-feature-generator)
[![Checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-checkpoints-yellow)](https://huggingface.co/AshWasHereandThere/adikara-2026-likes-v3)

Team **fortis fortuna adihidayat**: Annisa Wardah Sibarani, Callista Azizah Putri, Nadya Aliyya Azahra

---

## Highlights

- **The real problem is "zero or not".** 25.7% of tweets have 0 likes and no tweet has 1–87 likes. Under RMSLE, 97.1% of the final error comes from uncertainty about zero status, not from the size of the like count.
- **Soft hurdle beats hard decisions.** Combining P(zero) and the non-zero magnitude as an expected value reaches **1.3315** CV RMSLE, versus **1.5356** for the best hard threshold and **1.3445** for direct regression. The gain over direct regression is significant (95% CI 0.0096–0.0167).
- **A tempting feature was a trap.** `client_device` improved CV from 1.3355 to 1.3000, but adversarial validation and a simulation showed it would hurt on the test set (1.3649). It was dropped.
- **IndoBERTweet adds real signal.** Fine-tuned per fold and used only as a feature generator, it lowers RMSLE by **0.0072** (about 9.3× seed noise, 95% CI 0.0028–0.0117).
- **Validation you can trust.** The first submission scored 1.3403 in CV and 1.34127 on the leaderboard, a gap of only 0.0010.
- **Fully reproducible.** A public 69-file checkpoint regenerates the exact submission (identical MD5, 0 of 5,969 rows different) without retraining.

---

## The problem

| | |
|---|---|
| Task | Predict the number of likes for each tweet in the test set |
| Data | `train.csv` (26,188 tweets with likes) and `test.csv` (5,969 tweets without likes) |
| Columns | `id`, `username`, `post_date`, `text`, `media_type`, `client_device`, `likes` |
| Accounts | 7 named brand accounts and thousands of anonymised accounts |
| Metric | RMSLE (lower is better) |
| Rules | Integer, non-negative predictions; no external data; no AutoML; no generative AI producing predictions |

$$
\mathrm{RMSLE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}\big(\log(1+\hat y_i)-\log(1+y_i)\big)^2}
$$

### Why zero status dominates

RMSLE measures error on the `log1p` scale, where 0 sits far below every non-zero value:

| Likes | log(1 + likes) |
|---|---|
| 0 | 0.00 |
| 88 | 4.49 |
| 180 | 5.20 |
| 700 | 6.55 |

Predicting 180 for a tweet that actually has 0 likes costs a squared error of about **27**. Predicting 250 for a tweet with 180 likes costs about **0.1**.

Two reference points frame the problem:

- A single constant for every tweet scores **2.335**.
- Knowing zero status perfectly, with a constant for the non-zero magnitude, scores **0.336**.

Almost all of the room for improvement lies in telling zero from non-zero.

---

## Results at a glance

| Submission | What changed | CV RMSLE (rounded) | Leaderboard RMSLE |
|---|---|---|---|
| 1 | Soft hurdle LightGBM, no IndoBERTweet | 1.3403 | 1.34127 |
| 2 | + IndoBERTweet features | 1.3342 | 1.32715 |
| 3 | + 15-seed averaging | see note | **1.32590** |

Note: the 15-seed average was checked in a separate CV run, where it improved RMSLE before rounding from 1.33022 to 1.33003 and helped in 4 of 5 folds.

---

## Pipeline

```mermaid
flowchart LR
    A["Raw data<br/>26,188 train / 5,969 test"] --> B["EDA and cleaning<br/>25,740 train rows"]
    B --> C["Stratified 5-fold split<br/>shared by every component"]
    C --> D["104 leakage-safe features"]
    D --> E["Soft hurdle LightGBM"]
    E --> F["Calibration and blend"]
    F --> G["15-seed average<br/>integer rounding"]
    G --> H["submission.csv"]
```

---

## 1. Data cleaning

All columns were first read as text so that the original formats and injected noise stayed visible. Every action below is based on evidence in the data.

| Finding | Evidence | Action |
|---|---|---|
| Mixed like formats (`"126 likes"`, `"0 pts"`, `"98.0"`) | 522 non-numeric rows | Number extracted from text |
| Negative likes (−1, −99) | 25 rows | Treated as missing, dropped |
| Likes above 15,000 | 18 rows; the rest peak around 700 | Label treated as unknown |
| Artificial duplicates | 48 groups × 8 rows; absent from test | 384 rows dropped |
| Empty text | 39 rows, train only | Dropped |
| Three date formats | ISO, dd/mm/yyyy, epoch; 15 rows in 1970 | Parsed; 1970 rows filled from id order |
| Typos in media and device | `foto`, `vidio`, `Andorid`, stray spaces and tabs | Normalised |
| Inconsistent brand handles | 21 spellings for 7 accounts | Lower-cased |
| Repeated spam prefix | 303 train rows (1.16%), 62 test rows; all 0 likes | Prefix removed, kept as a feature |
| Reversed text | 104 train rows, 25 test rows | Reversed back |
| HTML entities (`&amp;`) | 506 train rows, 107 test rows | Unescaped |

After cleaning, 25,740 training rows remain. The 17 rows labelled above 1,000 likes are excluded from training and scoring, so evaluation uses 25,723 rows. Train and test are concatenated so that label-free features share one definition.

---

## 2. Validation

### Cross-validation

- **5-fold, stratified** by zero status × account type (brand vs anonymous), seed 42. Each fold keeps about 25.7% zeros.
- **No time-based split.** The zero rate varies strongly by year (49.2% in 2026), so the most recent period does not represent the test set.
- **One split for everything.** LightGBM, the TF-IDF linear models and IndoBERTweet all use the same folds, so every output for a row comes from a model that never saw that row's label.
- **No early stopping.** Tree counts were fixed after early experiments, so the validation fold is never used to pick a model.

### The `client_device` trap

| Check | Result |
|---|---|
| Zero-like tweets in train | 74.9% Android; non-zero tweets split evenly between Android and iOS |
| Device mix in test | 70.0% Android, 20.6% iOS for all account types |
| CV with the device feature | Improves from 1.3355 to **1.3000** |
| Device shuffled to the test mix | Worsens to **1.3649** |
| Adversarial validation AUC | 0.595 with all features → **0.495** without `client_device` |

Without the device column, train and test cannot be told apart, so `client_device` is the only thing that differs between them. The model without it also gives nearly the same mean P(zero) to Android (0.2615) and iOS (0.2585) on test. The feature was dropped.

### Significance testing

Differences between models are tested with a **paired bootstrap** on out-of-fold predictions: 5,000 resamples of tweets and 2,000 resamples of accounts, because tweets from one account are correlated. A difference counts as significant when its 95% CI excludes zero.

---

## 3. Features (104)

| Group | Count | Examples |
|---|---|---|
| Base and time | 38 | Media type, hour and day (WIB), posted at second :00 (scheduled), text length, mentions, hashtags, links, capital letters, spam flag, customer-service keywords |
| Account timeline | 17 | Gap to the previous and next tweet, tweets in the last 1 minute to 7 days, burst size and position, number of twin texts |
| Timeline neighbour labels | 29 | Zero rate and mean log-likes of the 2–30 nearest labelled tweets on the same account, plus time-weighted versions |
| Twin-text labels | 6 | Zero rate and mean log-likes of tweets with identical text, within and across accounts |
| Text neighbours (kNN) | 9 | Label statistics of the 30 most similar tweets by cosine similarity on character TF-IDF |
| Linear text models | 2 | Logistic regression (P(zero)) and Ridge (log-likes) on word and character TF-IDF plus account identity |
| IndoBERTweet | 2 | `bert_z` (zero logit) and `bert_ly` (magnitude estimate), out-of-fold |
| Account | 1 | Account identity as a category (accounts with at least 20 tweets) |

TF-IDF uses word 1–2-grams and character 2–5-grams. The character representation is also used to find the 30 most similar tweets, without using labels.

### Keeping label-based features leak-free

For each validation fold *k*:

1. Hide the labels of every row in fold *k* and in the test set.
2. Compute neighbour-label features only from the labels that remain, so no row ever uses its own label.
3. Train the linear text models on the visible rows. Their predictions for those rows are nested out-of-fold (stacked generalisation), and predictions for fold *k* come from models that never saw its labels.
4. Train LightGBM on the other four folds and score fold *k*.

For the final model, test features are computed from all training labels.

### Why the timeline matters

On brand accounts, tweets posted 1–60 seconds from another tweet (mostly back-to-back customer-service replies) have 0 likes **74.9%** of the time. Tweets more than an hour apart have 0 likes only **10.9%** of the time. Scheduled brand content posted exactly at second :00 has 0 likes in just **6.2%** of cases.

---

## 4. IndoBERTweet as a feature generator

[`indolem/indobertweet-base-uncased`](https://huggingface.co/indolem/indobertweet-base-uncased) (Apache-2.0) is fine-tuned to predict whether a tweet gets 0 likes. **It never produces the final prediction.** It only contributes two feature columns to LightGBM.

- **Input:** the brand handle (or `anon`) followed by the cleaned text, with mentions replaced by `@USER` and links by `HTTPURL`, as in IndoBERTweet pretraining.
- **Head:** mean pooling over non-padding tokens, then a linear layer with two outputs:
  - `bert_z`: zero-status logit, trained with binary cross-entropy.
  - `bert_ly`: standardised log-likes, trained with squared error on non-zero tweets only (loss weight 0.5).
- **Training:** one model per fold, 3 epochs, learning rate 3×10⁻⁵ with 6% warmup, batch 32, max length 96 tokens, AdamW, mixed precision on a T4 GPU, seed 42 + *i* for fold *i*.
- **Outputs:** out-of-fold for training rows; the mean of the five fold models for test rows.

Because GPU fine-tuning is not fully deterministic, the five fine-tuned models are saved as checkpoints. Features are always recomputed from those checkpoints in float32 and rounded to three decimals.

---

## 5. Soft hurdle model

For RMSLE, the best prediction on the log scale is the expected value of `log(1 + y)`. That expectation splits exactly into two parts:

$$
\mathbb{E}[\log(1+y)] = (1-p)\cdot\mu
$$

where *p* is the probability of zero likes and *μ* is the mean `log(1 + y)` for non-zero tweets.

```mermaid
flowchart TB
    X["104 features"] --> C1["LightGBM classifier"]
    X --> C2["LightGBM extra-trees classifier"]
    X --> R["LightGBM regressor<br/>non-zero rows only"]
    X --> D["LightGBM direct regressor<br/>all rows"]
    C1 --> P["p = P(zero)<br/>averaged on the logit scale"]
    C2 --> P
    R --> M["mu = mean log1p(likes)<br/>given likes above zero"]
    P --> H["Soft hurdle<br/>(1 - p) x mu"]
    M --> H
    H --> B["Blend<br/>92% hurdle + 8% direct"]
    D --> B
    B --> O["Round in log space<br/>integer likes"]
```

### Components and hyperparameters

| Component | Main settings |
|---|---|
| Main classifier | `binary`, learning rate 0.03, 380 trees, 31 leaves, min 30 samples per leaf, subsample 0.8, colsample 0.6, L2 λ = 5 |
| Extra-trees classifier | Same as the main classifier, `extra_trees=True`, 700 trees, colsample 0.8 |
| Non-zero regressor | `regression`, same settings as the main classifier, non-zero rows only |
| Direct regressor | Same as the non-zero regressor, 400 trees, all rows |
| All components | `deterministic=True`, 2 threads, one-hot for categories with up to 8 values, fixed seeds |

Hyperparameters were chosen from a few early CV runs and then locked. An automated search of 33 trials did not beat seed noise.

### Calibration and blend

$$
\tilde p = \sigma\big(a\cdot\mathrm{logit}(p)+b\big), \qquad
\hat y_{\log} = w\,(1-\tilde p)\,s\,\mu + (1-w)\,d
$$

The four parameters are fitted with Nelder–Mead on about 25,000 out-of-fold predictions:

| a | b | s | w |
|---|---|---|---|
| 0.9177 | 0.0309 | 1.0072 | 0.9242 |

### Final prediction

The final models are trained on all training data with 15 seeds (42–56), and test predictions are averaged. Each prediction *v* is rounded to ⌊v⌋ or ⌈v⌉, whichever is closer on the `log1p` scale where the error is measured, then clipped to 0–1,000. The final predictions have a median of 128 likes, a mean of 125.5 and a maximum of 501.

---

## 6. Results

### Cross-validation by fold

| Fold | n | AUC (zero) | Log loss (zero) | RMSE (magnitude) | RMSLE hurdle | RMSLE direct |
|---|---|---|---|---|---|---|
| 0 | 5,145 | 0.9502 | 0.2389 | 0.2589 | 1.3454 | 1.3622 |
| 1 | 5,146 | 0.9478 | 0.2423 | 0.2603 | 1.3519 | 1.3629 |
| 2 | 5,146 | 0.9516 | 0.2341 | 0.2604 | 1.3272 | 1.3389 |
| 3 | 5,141 | 0.9500 | 0.2361 | 0.2582 | 1.3342 | 1.3482 |
| 4 | 5,145 | 0.9562 | 0.2247 | 0.2617 | 1.3028 | 1.3096 |
| **All** | **25,723** | **0.9511** | **0.2352** | **0.2626** | **1.3324** | **1.3445** |

The hurdle model beats direct regression in every fold. The standard deviation across folds is 0.0191, so much smaller differences need a paired test rather than a raw comparison.

### Model variants

| Variant | Log loss (zero) | RMSLE |
|---|---|---|
| Direct regression on log(1 + likes) | – | 1.3445 |
| Hurdle, main classifier only | 0.2365 | 1.3355 |
| Hurdle, two classifiers | 0.2352 | 1.3324 |
| Hurdle + calibration + blend | 0.2352 | 1.3315 |
| Same, calibration scored out-of-fold | 0.2352 | 1.3321 |
| Same, rounded to integers (reference) | 0.2352 | **1.3342** |

Scoring calibration out-of-fold costs only 0.0006, so the calibration does not overfit. After rounding both models, direct regression reaches 1.3474 and the hurdle wins by **0.0131** (95% CI 0.0096–0.0167 by tweet, 0.0075–0.0172 by account).

### Soft hurdle vs hard threshold

A hard threshold predicts 0 whenever P(zero) exceeds a cut-off and the full magnitude otherwise.

| Threshold | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|---|---|---|
| RMSLE | 1.6405 | 1.5794 | 1.5359 | **1.5356** | 1.5512 | 1.6031 | 1.7273 |

Every threshold is worse than direct regression (1.3445) and far worse than the soft hurdle (1.3315). For a tweet with P(zero) ≈ 0.5, predicting either 0 or ~180 risks a squared error near 27, while the expected value sits in between. This only works if P(zero) is well calibrated, and it is: 0.507 predicted vs 0.523 observed in the middle bin, Brier score 0.0686.

### IndoBERTweet ablation (same folds)

| Model | AUC (zero) | Log loss (zero) | RMSLE | RMSLE (rounded) |
|---|---|---|---|---|
| Without IndoBERTweet | 0.9499 | 0.2371 | 1.3383 | 1.3414 |
| With IndoBERTweet (used) | 0.9511 | 0.2352 | 1.3315 | 1.3342 |
| Difference | +0.0012 | −0.0019 | −0.0068 | **−0.0072** |

- Seed noise (range over 3 seeds without IndoBERTweet) is 0.0008, so the gain is about 9.3× noise.
- The 95% CI is 0.0028–0.0117 by tweet and 0.0022–0.0120 by account, with P(gain ≤ 0) of only 0.1–0.2%.
- The gain appears in 4 of 5 folds.
- Most of the gain comes from brand accounts (38.1%) and active anonymous accounts (25.9% and 32.6%); accounts with only one or two tweets gain little (3.8%).

On its own, IndoBERTweet reaches AUC 0.9212 for zero status, on par with the TF-IDF linear model (0.9192). Their rank correlation is 0.82, so the two carry partly different information.

### Feature importance (mean |SHAP| on validation folds)

| Model | Top features |
|---|---|
| Zero classifier | `bert_z` 18.1%, linear text model 14.3%, `bert_ly` 7.4% |
| Magnitude regressor | Media type 28.2%, `bert_ly` 18.8%, linear text model 7.4% |

Timeline and text-neighbour features also rank in the top ten for both models.

### Error analysis

| Component or segment | n | Zero rate | MSE | Share of error |
|---|---|---|---|---|
| Final prediction | 25,723 | 25.7% | 1.7728 | 100% |
| If zero status were known (magnitude only) | – | – | 0.0512 | 2.9% |
| Zero-status uncertainty | – | – | 1.7217 | **97.1%** |
| Brand accounts | 10,883 | 42.8% | 1.972 | 47.1% |
| Anonymous, 1–2 tweets | 9,122 | 5.7% | 1.014 | 20.3% |
| Anonymous, 3–20 tweets | 2,511 | 15.1% | 2.141 | 11.8% |
| Anonymous, more than 20 tweets | 2,904 | 26.3% | 3.272 | 20.8% |
| Spam-prefixed tweets | 303 | 100% | 0.032 | 0.0% |

To cut RMSLE by 0.003, zero-status error would need to drop by about 0.5%, while magnitude error would need to drop by about 16%.

Some misses cannot be resolved from the available columns:

| Account | Text (excerpt) | Actual | Predicted | P(zero) |
|---|---|---|---|---|
| @nusabelanjaid | "Haii kak Pelanggan, maaf ya udh membuat km kecewa terkait masalah yang dialami ..." | 0 | 0 | 0.94 |
| @nusabelanjaid | Exactly the same text as above | 121 | 0 | 0.96 |
| @cinenusantara | "Tiket SCREAM 7 buat 25 Februari telah dijual di c-tix loh! ..." | 0 | 269 | 0.01 |
| Anonymous | "Solusi perawatan wajah murah dan alami patut dicoba idntimes.com/..." | 191 | 0 | 0.96 |

The spam feature also transfers to the test set. A classifier trained without spam rows gives a mean P(zero) of 0.457 on test spam rows, close to the 0.447 seen in train and far above ordinary anonymous tweets (0.117). The model itself assigns P(zero) ≈ 0.98 to spam rows, so no hand-written rule is needed.

---

## Reproducing the results

### Checkpoints

All trained artefacts are public on Hugging Face, and no login or API key is needed to download them:
**[AshWasHereandThere/adikara-2026-likes-v3](https://huggingface.co/AshWasHereandThere/adikara-2026-likes-v3)**

The repository holds 69 files:

- `bert_fold0..4.pt`: fine-tuned IndoBERTweet weights, one per fold.
- `clf`, `clf2`, `reg` and `dir` `_seed*.txt`: LightGBM models for every seed.
- `run_info.json`: configuration, calibration parameters, library versions, feature fingerprints and the submission MD5.
- `oof.csv` and `bert_oof.csv`: out-of-fold predictions.

### Running the notebook

The notebook was built for Google Colab.

1. Open `notebooks/adikara2026_tweet_likes.ipynb` in Colab and choose **Runtime → Change runtime type → T4 GPU**.
2. Put `train.csv`, `test.csv` and `sample_submission.csv` from the organisers in one folder and set `DATA_DIR` in Section 1.
3. Choose `RUN_MODE` and run all cells.

| `RUN_MODE` | What happens | Approx. time | Output |
|---|---|---|---|
| `"inference"` | Downloads all checkpoints and produces the submission. No fine-tuning and no retraining. | ~10 min on T4; also runs on CPU, more slowly | `<DATA_DIR>/outputs_inference/submission.csv` |
| `"train"` | Fine-tunes IndoBERTweet per fold, runs cross-validation, trains the final LightGBM models and uploads the checkpoints. Folds whose checkpoints already exist are not fine-tuned again. | ~70 min on T4 from scratch | `<DATA_DIR>/outputs_final_v3/submission.csv` |

In `train` mode, set `HF_REPO` to your own Hugging Face repository (token read from the Colab secret `HF_TOKEN`), or set `HF_UPLOAD = False`.

### Verification

Inference mode compares its run with the training record in `run_info.json` and prints the result:

- 104 of 104 test features recomputed identically.
- Submission MD5 identical to the training run.
- 0 of 5,969 rows different.

### Key configuration

| Setting | Value |
|---|---|
| `SEED` / `N_FOLDS` / `N_THREADS` | 42 / 5 / 2 |
| `FINAL_SEEDS` | 42–56 (15 seeds) |
| `MODEL_NAME` | `indolem/indobertweet-base-uncased` |
| `MAX_LEN` / `EPOCHS` / `BATCH` | 96 / 3 / 32 |
| `LR` / `WARMUP` / `W_REG` | 3e-5 / 0.06 / 0.5 |
| `ROUND_TO_INT` / `USE_SPAM_RULE` | True / False |

### Dependencies

`numpy`, `pandas`, `scipy`, `scikit-learn` 1.6.1, `lightgbm` 4.6.0, `matplotlib`, `torch`, `transformers`, `huggingface_hub`. The exact versions of every run are printed in Section 1 and stored in `run_info.json`.

---

## Repository structure

```
.
├── notebooks/
│   └── adikara2026_tweet_likes.ipynb   # full pipeline: EDA, cleaning, features, CV, final model, audit
├── docs/
│   ├── paper_id.pdf                    # competition paper (Indonesian)
│   └── slides.pdf                      # final-round presentation
├── LICENSE
└── README.md
```

The dataset is not included (see [Data and license](#data-and-license)). The notebook, paper and slides are written in Indonesian.

---

## What did not work

These were tried and dropped because they did not improve CV:

- CatBoost.
- SVD components of TF-IDF.
- Daily burst statistics.
- Cross-account neighbour labels.
- Two-stage soft labels, which even worsened log loss from 0.2369 to 0.2422 because first-stage predictions leaked labels indirectly.

---

## Limitations

- CV scores use a single seed, and part of the CV–leaderboard gap is likely sampling variation in the test set.
- GPU fine-tuning is not fully deterministic, so identical results are guaranteed through the checkpoints, not through retraining.
- The data has no follower counts or early engagement. Identical replies can end with 0 or 121 likes.
- Timeline features look at tweets both before and after the one being predicted. That is valid here, because test tweets are interleaved in time with training tweets, but a real-time system would have to use past tweets only.
- According to the organisers, the dataset's patterns are specific to the competition and do not fully represent real X data.

---

## Practical insight

For brand accounts, scheduled content rarely gets zero likes, while back-to-back customer-service replies often do. Separating customer-service accounts from content accounts would make engagement metrics reflect content performance more honestly.

---

## Compliance with competition rules

- No AutoML platforms or automated feature-engineering tools. Every feature is written by hand in the notebook.
- No external data. Only the organisers' `train.csv` and `test.csv` are used.
- IndoBERTweet is a public pretrained encoder fine-tuned inside the pipeline. It is not generative AI, and no generative model produces prediction values.
- Every prediction comes from model inference, with no manual edits, and all randomness uses fixed seeds.

---

## References

- J. Mullahy. Specification and testing of some modified count data models. *Journal of Econometrics*, 33(3), 1986.
- G. Ke et al. LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*, 2017.
- F. Koto, J. H. Lau, T. Baldwin. IndoBERTweet: A pretrained language model for Indonesian Twitter with effective domain-specific vocabulary initialization. *EMNLP*, 2021.
- J. M. Rožanec et al. Dealing with zero-inflated data: Achieving SOTA with a two-fold machine learning approach. arXiv:2310.08088, 2023.
- S. Kaufman, S. Rosset, C. Perlich, O. Stitelman. Leakage in data mining: Formulation, detection, and avoidance. *ACM TKDD*, 6(4), 2012.
- D. H. Wolpert. Stacked generalization. *Neural Networks*, 5(2), 1992.
- S. M. Lundberg, S.-I. Lee. A unified approach to interpreting model predictions. *NeurIPS*, 2017.

The full reference list is in the paper (`docs/paper_id.pdf`).

---

## Data and license

The dataset belongs to the ADIKARA 2026 organisers and is not redistributed here. To run the notebook, use the competition files.

The code in this repository is released under the MIT License (see `LICENSE`). IndoBERTweet is distributed by its authors under the Apache-2.0 license.
