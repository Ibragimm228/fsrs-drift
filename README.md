# fsrs-drift: user-level drift correction for spaced-repetition models

**Finding.** Per-card memory models (FSRS) ignore a strong, cheap signal: how the *user* is doing right now across *all* cards. A 2-hyperparameter online correction on top of FSRS-7 cuts held-out LogLoss by **8.6%** (575 held-out users) on the open [srs-benchmark](https://github.com/open-spaced-repetition/srs-benchmark) (Anki, `anki-revlogs-10k`), moving a 34-parameter model past GRU, LSTM and the 2.7M-parameter RWKV-Curve. It does not beat RWKV-Instant.

## Method

For each user, walk all test reviews in chronological order (across cards). Keep one scalar state `s`:

```
p_t   = sigmoid(logit(p_fsrs_t) + g * s)       # predict
s     = (1 - a) * s + a * (y_t - p_fsrs_t)     # then observe y_t and update
```

`a = 0.08`, `g = 4`, tuned once on users 1–25 and frozen. No retraining of FSRS; it works on exported predictions of any model.

**Strict-lag variant:** the state is frozen within a day, so a prediction only uses outcomes from earlier days (`a = 0.02`, `g = 2`).

**Legality:** this follows the benchmark's own MOVING-AVG protocol (predict → observe → update, one chronological stream per user). Each card appears at most once per day in the test set, so same-day information comes only from *other* cards already answered.

## Results (held-out users 26–200)

Metrics are per-user means: LogLoss ↓ / RMSE(bins) ↓ / AUC ↑. Baselines are the benchmark's published per-user results for the same users and identical test reviews.

| Model | Params | LogLoss | RMSE(bins) | AUC |
|---|---:|---:|---:|---:|
| FSRS-6 | 21 | 0.3530 | 0.0667 | 0.6993 |
| FSRS-7 recency | 34 | 0.3422 | 0.0586 | 0.7221 |
| MOVING-AVG | 0 | 0.3374 | 0.0580 | 0.7033 |
| GRU | 503 | 0.3383 | 0.0555 | 0.7323 |
| LSTM | 8869 | 0.3384 | 0.0539 | 0.7292 |
| RWKV-Curve | 2.7M | 0.3224 | 0.0548 | 0.7673 |
| RWKV-Instant | 2.7M | **0.2776** | **0.0250** | **0.8335** |
| FSRS-7 recency + strict-lag EMA | 34+2 | 0.3355 | 0.0538 | 0.7329 |
| **FSRS-7 recency + EMA** | 34+2 | **0.3111** | 0.0408 | 0.7722 |

Users 51–200 (fully frozen replication): ΔLogLoss = −0.0299, 99% BCa CI [−0.0442, −0.0212]; 140/150 users improved. Strict-lag: −0.0065 [−0.0102, −0.0044], 131/150.

**Scale-up, users 201–600 (frozen, never seen):** LogLoss 0.3566 → 0.3264, ΔLogLoss −0.0302 [−0.0401, −0.0237], 381/400 users improved; strict-lag −0.0068 [−0.0102, −0.0050], 364/400.

**All held-out users 26–600 (575):** LogLoss 0.3522 → 0.3218, ΔLogLoss −0.0305 [−0.0381, −0.0248], 546/575 improved; RMSE(bins) 0.0611 → 0.0431; AUC 0.721 → 0.770.

**Transfer to FSRS-6, no retuning** (users 26–75): LogLoss 0.3606 → 0.3204, all 50 users improved.

![calibration](results/calibration.png)

## Where the gain comes from

- It grows with position in the day: −0.003 on the first review (slightly worse), +0.010 (reviews 2–10), +0.017 (11–50), +0.022 (51+).
- Reviews with a large state (|s| ≥ 0.2) are 6.6% of the data but 72.8% of the improvement: bad (or good) streaks within a session.
- Within-day shuffle keeps about two thirds of the gain (0.3246 vs 0.3112 true order, 0.3497 none), so both "how well today is going" and within-session order matter.

## Leakage checks

- No duplicate reviews across folds; test counts match the published runs for every user.
- `day_offset` is non-decreasing along the review order; each card at most once per day.
- Replaying MOVING-AVG from the exports reproduces the published value to 6 decimals.
- Unit test: changing the current or future labels never changes past predictions.
- Metric code reproduces upstream `utils.evaluate` in 48/48 comparisons.

## Limitations

- 600 of the 10k users; the full 10k run (~80 CPU-hours) is the next step.
- This is a gain in **predicting the outcome of a review**, not yet in scheduling. Intervals are chosen days in advance, when today's state is unknown; only the strict-lag part is available then. The full version matters for in-session decisions: card ordering, fatigue detection, "stop for today", load balancing.
- Hyperparameters are global; per-user tuning was not tried.

## Reproduce

See [REPRODUCE.md](REPRODUCE.md) (srs-benchmark commit `57c0b07`, dataset revision pinned). Tests: `pytest`.
