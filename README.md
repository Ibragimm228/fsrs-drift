# fsrs-drift: user-level drift correction for spaced-repetition models

**Finding.** Per-card memory models (FSRS) ignore a signal: how the *user* is doing right now across *all* cards. A two-hyperparameter online correction on top of FSRS-7 cuts mean LogLoss by **7.85%** on **9,974 held-out users** in the open [srs-benchmark](https://github.com/open-spaced-repetition/srs-benchmark) (Anki, `anki-revlogs-10k`). It beats GRU, LSTM and RWKV-Curve on held-out LogLoss, but not RWKV-Instant.

## Method

For each user, walk all test reviews in chronological order (across cards). Keep one scalar state `s`:

```
p_t   = sigmoid(logit(p_fsrs_t) + g * s)       # predict
s     = (1 - a) * s + a * (y_t - p_fsrs_t)     # then observe y_t and update
```

`a = 0.08`, `g = 4`, tuned once on users 1–25 and frozen. No retraining of FSRS; it works on exported predictions of any model.

**Strict-lag variant:** the state is frozen within a day, so a prediction only uses outcomes from earlier days (`a = 0.02`, `g = 2`).

**Legality:** this follows the benchmark's own MOVING-AVG protocol (predict → observe → update, one chronological stream per user). In the audited exports, each card appears at most once per test day, so same-day information comes only from *other* cards already answered.

## Results (9,974 held-out users, IDs 26–10,000)

Metrics are per-user means: LogLoss ↓ / RMSE(bins) ↓ / AUC ↑. Published baselines use the same users and match local test-review counts for every user. AUC uses the 9,913 users with a defined value for all models.

| Model | Params | LogLoss | RMSE(bins) | AUC |
|---|---:|---:|---:|---:|
| FSRS-6 | 21 | 0.3460 | 0.0653 | 0.7034 |
| FSRS-7 recency | 34 | 0.3369 | 0.0593 | 0.7220 |
| MOVING-AVG | 0 | 0.3369 | 0.0591 | 0.7000 |
| GRU | 503 | 0.3327 | 0.0549 | 0.7323 |
| LSTM | 8869 | 0.3331 | 0.0538 | 0.7329 |
| RWKV-Curve | 2.8M | 0.3192 | 0.0540 | 0.7683 |
| RWKV-Instant | 2.8M | **0.2773** | **0.0250** | **0.8329** |
| FSRS-7 recency + strict-lag EMA | 34+2 | 0.3313 | 0.0551 | 0.7315 |
| FSRS-7 recency + EMA | 34+2 | 0.3104 | 0.0423 | 0.7691 |

**Paired against the local FSRS-7 recency run:** EMA ΔLogLoss **−0.02646** (99% BCa CI [−0.02782, −0.02529]); **9,507/9,974** users improved (95.32%). Strict-lag ΔLogLoss **−0.00555** [−0.00595, −0.00522]; **9,037/9,974** improved (90.61%).

[Full results](results/full10k.json) include the held-out metrics and the descriptive table for all 9,999 scorable users, including the 25 tuning users.

**Transfer to FSRS-6, no retuning** (users 26–75): LogLoss 0.3606 → 0.3203, all 50 users improved.

![Calibration on held-out users 26–200](results/calibration.png)

## Where the gain comes from (early held-out subsets)

- It grows with position in the day: −0.003 on the first review (slightly worse), +0.010 (reviews 2–10), +0.017 (11–50), +0.022 (51+).
- Reviews with a large state (|s| ≥ 0.2) are 6.6% of the data but 72.8% of the improvement: bad (or good) streaks within a session.
- Within-day shuffle keeps about two thirds of the gain (0.3246 vs 0.3112 true order, 0.3497 none), so both "how well today is going" and within-session order matter.

## Leakage checks

- Test counts match the published runs for all 9,999 scorable users. In the initial audit (users 1–50), no reviews were duplicated across folds, `day_offset` was non-decreasing, and no card appeared more than once per day.
- Replaying MOVING-AVG with the pre-test warm-up rows restored reproduced the published LogLoss to six decimals on users 26–50.
- Unit test: changing the current or future labels never changes past predictions.
- Metric code reproduces upstream `utils.evaluate` in 48/48 comparisons.

## Limitations

- User 4371 is excluded: the pinned benchmark's day-resolution preprocessing leaves no eligible reviews for that user, who is also absent from the published equalized FSRS-7 results.
- This is a gain in **predicting the outcome of a review**, not yet in scheduling. Intervals are chosen days in advance, when today's state is unknown; only the strict-lag part is available then. The full version matters for in-session decisions: card ordering, fatigue detection, "stop for today", load balancing.
- Hyperparameters are global; per-user tuning was not tried.

## Reproduce

See [REPRODUCE.md](REPRODUCE.md) (srs-benchmark commit `57c0b07`, dataset revision pinned). Tests: `pytest`.
