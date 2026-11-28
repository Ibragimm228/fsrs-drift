import math

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder


def history(frame):
    cols = []
    for groups in (["student"], ["student", "skill"]):
        grouped = frame.groupby([*groups, "batch"], sort=False).y.agg(["sum", "size"])
        grouped["wrong"] = grouped["size"] - grouped["sum"]
        outcomes = grouped[["sum", "wrong"]]
        counts = outcomes.groupby(level=list(range(len(groups))), sort=False).cumsum() - outcomes
        idx = pd.MultiIndex.from_frame(frame[[*groups, "batch"]])
        cols.append(counts.reindex(idx).to_numpy())
    return np.log1p(np.column_stack(cols))


def logistic(frame, split):
    train = split == "train"
    encoder = OneHotEncoder(handle_unknown="ignore")
    encoder.fit(frame.loc[train, ["item", "skill"]])
    difficulty = encoder.transform(frame[["item", "skill"]])
    enhanced = sparse.hstack([difficulty, sparse.csr_matrix(history(frame))], format="csr")
    for name, values in (("IRT-style LR", difficulty), ("PFA-style LR", enhanced)):
        model = LogisticRegression(
            C=1.0, solver="liblinear", intercept_scaling=10, max_iter=400, tol=1e-5,
        )
        model.fit(values[train], frame.y.to_numpy()[train])
        if model.n_iter_.max() >= model.max_iter:
            raise ValueError(f"{name} did not converge")
        yield name, model.predict_proba(values)[:, 1]


def hlr(frame, split):
    # Settles & Meeder's released HLR: squared recall/half-life losses and per-feature SGD.
    right = np.sqrt(1 + frame.prior_right.to_numpy())
    wrong = np.sqrt(1 + frame.prior_wrong.to_numpy())
    days = frame.delta.to_numpy() / 86400
    recall = np.clip(frame.y.to_numpy(), 0.0001, 0.9999)
    half_life = np.clip(-days / np.log2(recall), 1 / 96, 274)
    items, _ = pd.factorize(frame.item)
    rng = np.random.default_rng(42)
    order = rng.permutation(np.flatnonzero(split == "train"))
    weights = np.zeros(items.max() + 4).tolist()
    counts = [0] * len(weights)
    ln2 = math.log(2)
    low, high = math.log2(1 / 96), math.log2(274)
    for i in order:
        target, day = float(recall[i]), float(days[i])
        features = ((0, 1.0), (1, float(right[i])), (2, float(wrong[i])), (3 + int(items[i]), 1.0))
        dp = sum(weights[k] * x for k, x in features)
        h = 2 ** min(high, max(low, dp))
        p = min(0.9999, max(0.0001, 2 ** (-day / h)))
        dlp = 2 * (p - target) * ln2 ** 2 * p * day / h
        dlh = 2 * (h - float(half_life[i])) * ln2 * h
        for k, x in features:
            rate = 0.001 / (1 + target) / math.sqrt(1 + counts[k])
            weights[k] -= rate * (dlp + 0.01 * dlh) * x
            weights[k] -= rate * 0.1 * weights[k]
            counts[k] += 1
    weights = np.asarray(weights)
    dp = weights[0] + weights[1] * right + weights[2] * wrong + weights[3 + items]
    h = np.exp2(np.clip(dp, low, high))
    return np.clip(np.exp2(-days / h), 0.0001, 0.9999)
