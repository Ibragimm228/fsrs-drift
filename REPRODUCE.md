# Reproduction commands

Use Python 3.12 and srs-benchmark commit
`57c0b0700c8a63cc7b68ffb9c8270271db8fd021`. Obtain access to the gated
`open-spaced-repetition/anki-revlogs-10k` dataset through Hugging Face and
authenticate locally. Do not copy credentials into the project.

```sh
git clone https://github.com/open-spaced-repetition/srs-benchmark.git
git -C srs-benchmark checkout 57c0b0700c8a63cc7b68ffb9c8270271db8fd021
uv python install 3.12
uv sync --project srs-benchmark --locked --python 3.12

patterns=(revlogs/user_id={1..200}/data.parquet)
hf download open-spaced-repetition/anki-revlogs-10k --repo-type dataset \
  --revision 75299740cff05894ef42d7ad990666691efdd2da \
  --include "${patterns[@]}" --local-dir anki-revlogs-10k
```

Run the commands in Bash. Generate fresh results **outside** the benchmark checkout. The harness
otherwise skips users already present in its published `result/` files.
The user ranges below refer to local Hive partitions, not to all accounts
in the dataset.

```sh
repo="$(realpath srs-benchmark)"
data="$(realpath anki-revlogs-10k)"
work="$(realpath -m drift-reproduction)"
mkdir -p "$work"/{pilot,scale,fsrs6}/data/revlogs
mkdir -p "$work/fsrs6-secs"
ln -s "$work/fsrs6/data" "$work/fsrs6-secs/data"
for u in $(seq 1 50); do
  ln -s "$data/revlogs/user_id=$u" "$work/pilot/data/revlogs/user_id=$u"
done
for u in $(seq 51 200); do
  ln -s "$data/revlogs/user_id=$u" "$work/scale/data/revlogs/user_id=$u"
done
for u in $(seq 26 75); do
  ln -s "$data/revlogs/user_id=$u" "$work/fsrs6/data/revlogs/user_id=$u"
done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd "$work/pilot" && uv run --project "$repo" --python 3.12 --no-sync "$repo/script.py" \
  --data data --algo FSRS-7 --short --secs --equalize_test_with_non_secs --recency \
  --file --max-user-id 50 --processes 3)
(cd "$work/scale" && uv run --project "$repo" --python 3.12 --no-sync "$repo/script.py" \
  --data data --algo FSRS-7 --short --secs --equalize_test_with_non_secs --recency \
  --file --max-user-id 200 --processes 4)
(cd "$work/fsrs6" && uv run --project "$repo" --python 3.12 --no-sync "$repo/script.py" \
  --data data --algo FSRS-6 --short --file --max-user-id 75 --processes 4)
(cd "$work/fsrs6-secs" && uv run --project "$repo" --python 3.12 --no-sync "$repo/script.py" \
  --data data --algo FSRS-6 --short --secs --equalize_test_with_non_secs \
  --file --max-user-id 75 --processes 4)
```

From this project directory, with `work` set to the absolute reproduction
directory above:

```sh
model=FSRS-7-short-secs-recency-equalize_test_with_non_secs
uv run --python 3.12 fsrs-drift "$work/pilot/evaluation/$model" \
  "$work/scale/evaluation/$model" --first-user 26 --last-user 200
uv run --python 3.12 fsrs-drift "$work/fsrs6/evaluation/FSRS-6-short" \
  --first-user 26 --last-user 75 --method ema
uv run --python 3.12 fsrs-drift \
  "$work/fsrs6-secs/evaluation/FSRS-6-short-secs-equalize_test_with_non_secs" \
  --first-user 26 --last-user 75 --method ema
uv run --python 3.12 --extra dev pytest
```

Frozen settings are defaults in the scorer. Users 1–25 were used for
selection; exclude them to report held-out performance. For FSRS-6,
`--short` preserves the published day-resolution protocol (no
`--equalize_test_with_non_secs` because it requires `--secs`). Standard
FSRS-6 test folds are concatenated in order without explicit flag columns.
The separate FSRS-6 fractional-interval run uses fold flags and scores the
same test rows as the day-resolution run.
The scorer operates in `review_th` order and carries state across folds.
Raw TSVs, checkpoints, and credentials should remain outside this repo.
