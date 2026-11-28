# Cross-dataset replication

Run from the repository root in the project's Python environment. The sources
below are accessible without an account. Keep the archives local; do not
redistribute them. See the source pages for their usage and citation terms.

```sh
mkdir -p crossdata/data
curl -fL 'https://dataverse.harvard.edu/api/access/datafile/3091087' -o crossdata/data/duolingo.csv.gz
curl -fL 'https://drive.usercontent.google.com/download?id=1NNXHFRxcArrU0ZJSb9BIL56vmUt5FhlE&export=download&confirm=t' -o crossdata/data/assist2009.csv
curl -fL 'https://drive.usercontent.google.com/download?id=1AmGcOs5U31wIIqvthn9ARqJMrMTFTcaw&export=download&confirm=t' -o crossdata/data/ednet.zip
curl -fL 'https://drive.usercontent.google.com/download?id=117aYJAWG3GU48suS66NPaB82HwFj6xWS&export=download&confirm=t' -o crossdata/data/ednet-contents.zip
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m crossdata.benchmark
```

| File | SHA-256 |
|---|---|
| `duolingo.csv.gz` | `26cf9b33f2e9b2e8aa9a8f262a017b30699ca2f625c56a12ce699d4ea7076873` |
| `assist2009.csv` | `162ef8d2d28bcbfea6591a282994062bd8d5eaa00636544292a0d268dca6e5da` |
| `ednet.zip` | `0d13933f90201c5101c7fe8659e44474fa049e3fb93181a8ba6fb3e63267b535` |
| `ednet-contents.zip` | `aa910a0436d9dbac0ba232f55e27b37ad8d39da285fcf15f1c1eb5d064be98e7` |

The student split is 50% fit, 10% dev, 40% test (seed 42). Thus 20% of the
students not used for fitting are used for calibration tuning, and the other
80% are held out. The default runner scores all three datasets; you can pass
`duolingo`, `assist2009`, or `ednet` and `--output` to run them separately.
The reported run used Python 3.12.16, NumPy 2.5.1, pandas 3.0.5,
SciPy 1.18.0, and scikit-learn 1.9.0.

- **Duolingo:** Reimplementation of Settles and Meeder's [HLR](https://aclanthology.org/P16-1174/), including the lexeme feature and half-life loss, on a deterministic 1/8 student sample. This is a student-split evaluation, not a reproduction of the paper's temporal split or reported metrics. The correction sees one fractional residual per trace. Metrics count the observed binary attempts at the shared trace probability, without reconstructing an order inside a trace. All traces sharing a timestamp are predicted before any of those outcomes are incorporated.
- **ASSISTments:** Use the [publisher's collapsed-skill file](https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010) and the documented chronological `order_id`. This file has no wall-clock timestamps; strict lag uses contiguous assignment blocks as a proxy, not actual sessions.
- **EdNet:** Sample 12,000 sorted archive member IDs with seed 42. Use question answer keys and tag sets from the public contents archive. Exclude blank answers. Freeze both student-history features and the correction within a submitted bundle (`solving_id`), merging batches with overlapping timestamps or tied boundaries.

Identical records in the evaluation fields are collapsed. For Duolingo and
EdNet, remaining conflicting records with the same interaction key are all
excluded rather than guessing which outcome or ordering is valid. The keys are
`(student, timestamp, language, lexeme_id)` and
`(student, solving_id, question_id)`, respectively.

For ASSISTments and EdNet, the IRT-style logistic model uses item and skill
difficulty with no student identifier. The PFA-style model adds log-counts of
prior correct and wrong answers over all items and within the current skill or
tag combination. These are history-aware logistic baselines, not tuned
state-of-the-art knowledge tracing models.

The EMA adds a multiple of the pre-observation state to each base logit.
Within an unordered batch of size \(k\), every prediction uses the same state.
Once its outcomes are observable, the batch updates the EMA with the mean
residual and retention \((1-\alpha)^k\), equivalent to averaging over all
possible within-batch update orders. For strict lag, the prediction state is
additionally frozen within a session. Duolingo and EdNet start a new session
when the timestamp gap between prediction batches exceeds one hour.

For each base model and correction, select alpha and gain on dev students
using student-mean LogLoss, including gain zero as an option. In addition to
the tuned evaluation, the JSON reports the original Anki settings without
retuning. For macro AUC, students without both labels are excluded; its
denominator is reported. The BCa intervals resample whole paired test students,
not attempts, and are per comparison, not adjusted for multiple comparisons.
