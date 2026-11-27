import argparse
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score

METRICS = ("LogLoss", "RMSE(bins)", "AUC")
FROZEN = {"ema": (0.08, 4.0), "strict-lag": (0.02, 2.0), "sgd": (0.15, 0.01)}
REQUIRED = {"review_th", "day_offset", "p", "y", "elapsed_days", "i", "rmse_bins_lapse"}


def _residual_states(p, y, alpha):
    return np.r_[0.0, lfilter([alpha], [1.0, alpha - 1.0], y - p)]


def correct(p, y, method, *, days=None, settings=None):
    """Return prequential predictions for one user's chronologically ordered rows."""
    p, y = np.asarray(p, float), np.asarray(y)
    if p.ndim != 1 or p.shape != y.shape:
        raise ValueError("p and y must be same-length 1-D arrays")
    if method == "base":
        return p.copy()
    if method not in FROZEN:
        raise ValueError(f"unknown method: {method}")
    first, second = FROZEN[method] if settings is None else settings
    if method == "strict-lag":
        days = np.asarray(days)
        if days.shape != p.shape or np.any(days[1:] < days[:-1]):
            raise ValueError(
                "strict-lag requires one non-decreasing day_offset per row"
            )
    if not len(p):
        return p.copy()
    if method in {"ema", "strict-lag"}:
        if not 0 < first <= 1:
            raise ValueError("EMA alpha must be in (0, 1]")
        if not second:
            return p.copy()
        state = _residual_states(p, y, first)
        if method == "ema":
            prior = state[:-1]
        else:
            cuts = np.r_[0, np.flatnonzero(days[1:] != days[:-1]) + 1, len(days)]
            prior = np.repeat(state[cuts[:-1]], np.diff(cuts))
        return expit(logit(p) + second * prior)

    eta, shrink = first, second
    if eta == 0:
        return p.copy()
    slope = bias = 0.0
    logits = logit(p).tolist()
    result = np.empty_like(p)
    decay = 1.0 - eta * shrink
    for i, (base, outcome) in enumerate(zip(logits, y.tolist(), strict=True)):
        x = max(-1.0, min(1.0, base / 4.0))
        z = base + slope * x + bias
        q = expit(z) if not math.isfinite(z) else 1.0 / (1.0 + math.exp(-max(-35.0, z)))
        result[i] = q
        error = outcome - q
        bias = decay * bias + eta * error
        slope = decay * slope + eta * error * x
    return result


def load_export(path):
    """Read the benchmark columns needed for replay; ignore optional fold flags."""
    frame = pd.read_csv(
        path,
        sep="\t",
        usecols=lambda c: c in REQUIRED or c == "weights",
        float_precision="round_trip",
    )
    missing = REQUIRED - set(frame)
    if missing:
        raise ValueError(f"{path}: missing {', '.join(sorted(missing))}")
    review, day = frame.review_th, frame.day_offset
    if (
        frame.empty
        or review.isna().any()
        or not review.is_unique
        or not review.is_monotonic_increasing
        or day.isna().any()
        or not day.is_monotonic_increasing
    ):
        raise ValueError(
            f"{path}: expected nonempty, unique reviews in chronological order"
        )
    if not frame.p.between(0, 1).all() or not frame.y.isin([0, 1]).all():
        raise ValueError(f"{path}: invalid probabilities or labels")
    return frame


def _log_bucket(column, scale, ratio, decimals, *, floor=None, allow_zero=False):
    def key(value):
        if allow_zero and value == 0:
            return 0
        if floor is not None:
            value = max(value, floor)
        return round(
            scale * np.power(ratio, np.floor(np.log(value) / np.log(ratio))), decimals
        )

    return column.map({val: key(val) for val in column.unique()})


def rmse_bins(frame, predictions):
    bins = pd.DataFrame(
        {
            "interval": _log_bucket(frame.elapsed_days, 2.48, 3.62, 2, floor=1e-6),
            "count": _log_bucket(frame.i, 1.99, 1.89, 0),
            "lapses": _log_bucket(
                frame.rmse_bins_lapse, 1.65, 1.73, 0, allow_zero=True
            ),
            "y": frame.y,
            "p": predictions,
            "weight": frame.get("weights", 1),
        }
    )
    aggregated = bins.groupby(["interval", "count", "lapses"]).agg(
        {"y": "mean", "p": "mean", "weight": "sum"}
    )
    return np.sqrt(
        np.average((aggregated.y - aggregated.p) ** 2, weights=aggregated.weight)
    )


def metrics(frame, predictions):
    """Match the benchmark's three headline per-user metrics, including rounding."""
    y = frame.y.to_numpy()
    auc = roc_auc_score(y, predictions) if np.unique(y).size > 1 else None
    return {
        "LogLoss": round(float(log_loss(y, predictions, labels=[0, 1])), 6),
        "RMSE(bins)": round(float(rmse_bins(frame, predictions)), 6),
        "AUC": None if auc is None else round(float(auc), 6),
    }


def run(paths, first_user, last_user, methods):
    scored = {}
    for directory in paths:
        for path in sorted(directory.glob("*.tsv")):
            if not path.stem.isdecimal():
                continue
            uid = int(path.stem)
            if not first_user <= uid <= last_user:
                continue
            if uid in scored:
                raise ValueError(f"duplicate export for user {uid}")
            frame = load_export(path)
            scored[uid] = {
                method: metrics(
                    frame,
                    correct(frame.p, frame.y, method, days=frame.day_offset),
                )
                for method in ("base", *methods)
            }
    if not scored:
        raise ValueError("no matching user exports")
    output = {
        "users": len(scored),
        "settings": {m: FROZEN[m] for m in methods},
        "paired": {},
    }
    for method in methods:
        output["paired"][method] = {}
        for name in METRICS:
            pairs = [
                (r["base"][name], r[method][name])
                for r in scored.values()
                if r["base"][name] is not None and r[method][name] is not None
            ]
            if not pairs:
                output["paired"][method][name] = {"n": 0}
                continue
            output["paired"][method][name] = {
                "n": len(pairs),
                "base": mean(a for a, _ in pairs),
                "corrected": mean(b for _, b in pairs),
                "delta": mean(b - a for a, b in pairs),
                "improved": sum((b > a if name == "AUC" else b < a) for a, b in pairs),
            }
    return output


def main():
    parser = argparse.ArgumentParser(
        description="Replay user-level drift on evaluation TSVs"
    )
    parser.add_argument(
        "exports", type=Path, nargs="+", help="directories of <user_id>.tsv files"
    )
    parser.add_argument("--first-user", type=int, default=1)
    parser.add_argument("--last-user", type=int, default=10_000)
    parser.add_argument(
        "--method", action="append", choices=FROZEN, help="default: all methods"
    )
    args = parser.parse_args()
    output = run(args.exports, args.first_user, args.last_user, args.method or FROZEN)
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
