# Does online residual correction transfer beyond Anki?

**It lowers student-mean LogLoss on all five baselines after dev tuning, but the gains are small once the baseline already models student history.** On history-aware logistic models, the relative reduction was **0.43% on ASSISTments** and **0.03% on EdNet**, versus 8.69% and 3.04% on the respective item/skill-only models. On Duolingo HLR the reduction was 3.26%.

## Held-out students

LogLoss is averaged equally over students. Correction cells show **ΔLogLoss [paired 99% BCa CI]; share strictly improved**. Negative is better. Each row uses the same students and outcomes before and after correction. Only the dev students chose the EMA parameters.

| Dataset / baseline | Test students | Base LogLoss | Tuned EMA | Tuned strict lag |
|---|---:|---:|---|---|
| Duolingo / HLR | 5,802 | .57660 | −.01878 [−.02113, −.01674]; 62.8% | −.00913 [−.01061, −.00786]; 50.9% |
| ASSISTments / item + skill LR | 1,687 | .62329 | −.05418 [−.06432, −.04504]; 57.9% | −.02397 [−.03001, −.01891]; 47.9% |
| ASSISTments / history-aware LR | 1,687 | .55715 | −.00241 [−.00344, −.00142]; 48.3% | −.00004 [−.00080, +.00069]; 39.7% |
| EdNet / item + skill LR | 4,791 | .66405 | −.02016 [−.02256, −.01789]; 46.8% | −.00480 [−.00590, −.00377]; 20.2% |
| EdNet / history-aware LR | 4,791 | .63552 | −.00018 [−.00029, −.00007]; 37.6% | −.00043 [−.00063, −.00023]; 20.4% |

The original Anki EMA settings, with no retuning, reduced student-mean LogLoss on Duolingo HLR by 2.69%. They had no clear benefit on the ASSISTments history-aware model (Δ −.00028, 99% CI [−.00214, +.00153]) and **worsened** the EdNet history-aware model (Δ +.00863, 99% CI [+.00754, +.00967]). Tuning for LogLoss also **lowered student-mean AUC** on every baseline. Fewer than half of students improved on either history-aware comparison; ties, including students with only one eligible batch, count as neither wins nor losses.

[Full results](crossdata.json) include per-student means and pooled LogLoss, AUC, and RMSE; split sizes, audit counts, and settings; and the frozen Anki controls. In particular, a student-weighted average is not interchangeable with the pooled metric (the tuned history-aware EMA pooled ΔLogLoss was −.00556 on ASSISTments and −.00246 on EdNet).

## Data coverage

| Dataset | Students scored across all splits | Rows used | Source download size |
|---|---:|---:|---:|
| Duolingo HLR (1/8 student sample) | 14,503 | 1,630,717 traces / 2,988,051 binary attempts | 379.0 MB gzip |
| ASSISTments 2009–2010 (corrected Skill Builder) | 4,217 | 346,860 | 64.4 MB CSV |
| EdNet KT1 (12,000 files sampled) | 11,977 | 1,502,927 | 1.20 GB ZIP plus answer/skill metadata |
| ASSISTments 2012–2013 | Not evaluated | — | 576.4 MB ZIP |
| Junyi 2015 | Not evaluated | — | 1.30 GB RAR |

All five had account-free sources or mirrors. Junyi's mirror served an archive response; its full archive was not downloaded. After deduplication and exclusion there were no duplicate interaction keys or backward timestamp transitions. Duolingo collapsed 18 exact duplicates and excluded 42 conflicting rows; EdNet collapsed 21 exact duplicates and excluded 23,295 conflicting rows (~1.5% of candidate rows) and 487 blank answers. Strict lag uses a one-hour gap on Duolingo and EdNet, and contiguous assignment blocks on ASSISTments because the file has no wall-clock timestamps.

This is evidence for a residual signal beyond Anki, not for a universal drop-in gain or state-of-the-art knowledge tracing. See [reproduction and protocol](../crossdata/README.md) for the student split, baseline definitions, batching, downloads, and checksums.
