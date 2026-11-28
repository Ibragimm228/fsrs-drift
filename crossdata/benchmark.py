import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import bootstrap

from crossdata.data_loaders import SEED, SOURCES, assist2009, duolingo, ednet
from crossdata.models import hlr, logistic
from fsrs_drift import FROZEN

LOADERS = {"duolingo": duolingo, "assist2009": assist2009, "ednet": ednet}
DISPLAY = {"duolingo": "Duolingo HLR", "assist2009": "ASSISTments 2009–2010", "ednet": "EdNet KT1"}
ALPHAS = (0.02, 0.08, 0.2, 0.5)
GAINS = (0.5, 1.0, 2.0, 4.0)
ROOT = Path(__file__).resolve().parents[1]


def split_by_student(students):
    users = np.random.default_rng(SEED).permutation(pd.unique(students))
    if len(users) < 10:
        raise ValueError("need at least ten students for train/dev/test")
    train, dev, test = np.split(users, [len(users) // 2, 3 * len(users) // 5])
    assignments = {uid: label for label, part in zip(("train", "dev", "test"), (train, dev, test))
                   for uid in part}
    return students.map(assignments).to_numpy()


def starts(keys):
    return np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]


def states(p, y, students, batches, sessions, alpha):
    cut = starts(batches)
    lengths = np.diff(np.r_[cut, len(p)])
    retention = (1 - alpha) ** lengths
    residual = np.add.reduceat(y - p, cut) / lengths
    normal, strict = np.empty_like(residual), np.empty_like(residual)
    previous, previous_session = None, None
    state, frozen = 0.0, 0.0
    for i, (uid, session, r, factor) in enumerate(
        zip(students[cut], sessions[cut], residual, retention)
    ):
        if uid != previous:
            state = 0.0
        if uid != previous or session != previous_session:
            frozen = state
        normal[i], strict[i] = state, frozen
        state = factor * state + (1 - factor) * r
        previous, previous_session = uid, session
    return np.repeat(normal, lengths), np.repeat(strict, lengths)


def inputs(frame):
    return tuple(frame[c].to_numpy() for c in ("y", "student", "batch", "session"))


def bernoulli_loss(p, y):
    return -y * np.log(p) - (1 - y) * np.log1p(-p)


def correction(base, state, gain):
    return np.clip(expit(logit(base) + gain * state), 1e-12, 1 - 1e-12)


def tune(frame, p):
    y, students, batches, sessions = inputs(frame)
    cut = starts(students)
    weight = frame.n.to_numpy()
    denom = np.add.reduceat(weight, cut)

    def objective(pred):
        return (np.add.reduceat(weight * bernoulli_loss(pred, y), cut) / denom).mean()

    baseline = objective(p)
    best = [(float(baseline), ALPHAS[0], 0.0)] * 2
    for alpha in ALPHAS:
        for k, state in enumerate(states(p, y, students, batches, sessions, alpha)):
            for gain in GAINS:
                objective_value = objective(correction(p, state, gain))
                if objective_value < best[k][0]:
                    best[k] = (float(objective_value), alpha, gain)
    return best


def auc(p, positive, negative, students):
    order = np.lexsort((p, students))
    p, positive, negative, students = p[order], positive[order], negative[order], students[order]
    first = np.r_[0, np.flatnonzero((p[1:] != p[:-1]) | (students[1:] != students[:-1])) + 1]
    positive = np.add.reduceat(positive, first)
    negative = np.add.reduceat(negative, first)
    group = students[first]
    cut = starts(group)
    cumulative = np.cumsum(negative, dtype=float)
    preceding = np.r_[0, cumulative[:-1]]
    offset = np.repeat(preceding[cut], np.diff(np.r_[cut, len(group)]))
    numerator = np.add.reduceat(positive * (preceding - offset + negative / 2), cut)
    denominator = np.add.reduceat(positive, cut) * np.add.reduceat(negative, cut)
    return np.divide(numerator, denominator, out=np.full(len(cut), np.nan), where=denominator > 0)


def evaluate(frame, p):
    y, student, _, _ = inputs(frame)
    n = frame.n.to_numpy()
    positive = np.rint(n * y).astype("int64")
    negative = n - positive
    losses = bernoulli_loss(p, y) * n
    sq = positive * (1 - p) ** 2 + negative * p**2
    cut = starts(student)
    den = np.add.reduceat(n, cut)
    logloss = np.add.reduceat(losses, cut) / den
    per_student_auc = auc(p, positive, negative, student)
    return {
        "student_mean": {
            "LogLoss": float(logloss.mean()),
            "AUC": float(np.nanmean(per_student_auc)),
            "RMSE": float(np.sqrt(np.add.reduceat(sq, cut) / den).mean()),
        },
        "pooled": {
            "LogLoss": float(losses.sum() / n.sum()),
            "AUC": float(auc(p, positive, negative, np.zeros(len(p), dtype=int))[0]),
            "RMSE": float(np.sqrt(sq.sum() / n.sum())),
        },
        "students_with_auc": int(np.isfinite(per_student_auc).sum()),
    }, logloss


def comparison(frame, p, state, alpha, gain, base_loss, dev_logloss=None):
    summary, loss = evaluate(frame, correction(p, state, gain) if gain else p)
    delta = loss - base_loss
    if np.all(delta == delta[0]):
        lo = hi = delta[0]
    else:
        ci = bootstrap(
            (delta,), np.mean, confidence_level=0.99, n_resamples=9999,
            batch=32, method="BCa", random_state=SEED,
        ).confidence_interval
        lo, hi = ci.low, ci.high
    return summary | {
        "alpha": alpha, "gain": gain, "dev_student_mean_logloss": dev_logloss,
        "delta_student_mean_logloss": float(delta.mean()),
        "bca_99_ci": [float(lo), float(hi)],
        "share_students_improved": float(np.mean(delta < 0)),
        "students_improved": int(np.count_nonzero(delta < 0)),
    }


def evaluate_base(frame, split, base):
    dev, test = split == "dev", split == "test"
    base = np.clip(base, 1e-12, 1 - 1e-12)
    frame_test, p = frame.loc[test], base[test]
    summary, base_loss = evaluate(frame_test, p)
    selected = tune(frame.loc[dev], base[dev])
    output = {"base": summary}
    for k, method in enumerate(("ema", "strict-lag")):
        objective, alpha, gain = selected[k]
        output[method] = comparison(
            frame_test, p, states(p, *inputs(frame_test), alpha)[k], alpha, gain, base_loss, objective,
        )
        alpha, gain = FROZEN[method]
        output[f"{method}_anki_frozen"] = comparison(
            frame_test, p, states(p, *inputs(frame_test), alpha)[k], alpha, gain, base_loss,
        )
    return output


def experiment(name):
    frame, audit = LOADERS[name]()
    split = split_by_student(frame.student)
    groups = {}
    for part in ("train", "dev", "test"):
        subset = frame.loc[split == part]
        groups[part] = {
            "students": int(subset.student.nunique()),
            "rows": len(subset),
            "outcomes": int(subset.n.sum()),
            "students_with_multiple_sessions": int(subset.groupby("student").session.nunique().gt(1).sum()),
        }
    print(f"{name}: {groups} {audit}", flush=True)
    models = [("HLR", hlr(frame, split))] if name == "duolingo" else logistic(frame, split)
    results = {}
    for model, base in models:
        results[model] = evaluate_base(frame, split, base)
        print(f"{name}: finished {model}", flush=True)
    return {"splits": groups, "audit": audit, "models": results}


def main():
    parser = argparse.ArgumentParser(description="Run cross-dataset online calibration comparisons")
    parser.add_argument("datasets", nargs="*", choices=tuple(LOADERS))
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "crossdata.json")
    args = parser.parse_args()
    output = {
        "seed": SEED, "split": "50% train, 10% dev, 40% test, disjoint students",
        "tuning": {"alpha_grid": ALPHAS, "gain_grid": (0.0, *GAINS), "objective": "student-mean LogLoss"},
        "bootstrap": {"unit": "paired test student", "method": "BCa", "confidence": 0.99, "resamples": 9999},
        "sources": {key: {"url": url, "bytes": size, "use": use} for key, (url, size, use) in SOURCES.items()},
        "datasets": {},
    }
    for name in args.datasets or LOADERS:
        output["datasets"][DISPLAY[name]] = experiment(name)
        args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
