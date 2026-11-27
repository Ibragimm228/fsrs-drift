from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fsrs_drift import FROZEN, correct, load_export, metrics, rmse_bins, run


@pytest.fixture
def frame():
    return pd.DataFrame(
        {
            "review_th": np.arange(5),
            "day_offset": [0, 0, 1, 1, 2],
            "p": [0.7, 0.8, 0.7, 0.6, 0.8],
            "y": [0, 1, 1, 0, 1],
            "elapsed_days": [2, 2, 9, 9, 15],
            "i": [2, 2, 3, 3, 5],
            "rmse_bins_lapse": [0, 0, 1, 1, 2],
        }
    )


@pytest.mark.parametrize("method", FROZEN)
def test_current_and_future_labels_do_not_change_predictions_through_current(
    frame, method
):
    p, y, days = frame.p, frame.y, frame.day_offset
    expected = correct(p, y, method, days=days)
    for t in range(len(y)):
        other = y.copy()
        other.iloc[t:] = 1 - other.iloc[t:]
        np.testing.assert_array_equal(
            correct(p, other, method, days=days)[: t + 1], expected[: t + 1]
        )
    assert expected[0] == pytest.approx(p.iloc[0])


def test_strict_lag_freezes_for_the_entire_day(frame):
    changed = frame.y.copy()
    changed.iloc[0] = 1
    q = correct(frame.p, frame.y, "strict-lag", days=frame.day_offset)
    r = correct(frame.p, changed, "strict-lag", days=frame.day_offset)
    np.testing.assert_array_equal(q[:2], r[:2])
    assert r[2] > q[2]


def test_binned_rmse_uses_unweighted_bin_means_and_weighted_bin_errors(frame):
    frame["weights"] = [1, 3, 1, 1, 2]
    expected = np.sqrt((4 * 0.25**2 + 2 * 0.15**2 + 2 * 0.2**2) / 8)
    assert rmse_bins(frame, frame.p) == pytest.approx(expected)
    assert metrics(frame.assign(y=1), frame.p)["AUC"] is None


def test_run_and_reject_out_of_order_file(frame, tmp_path: Path):
    path = tmp_path / "1.tsv"
    frame.to_csv(path, sep="\t", index=False)
    results = run([tmp_path], 1, 1, FROZEN)
    assert results["users"] == results["paired"]["ema"]["LogLoss"]["n"] == 1
    frame.iloc[::-1].to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="chronological"):
        load_export(path)
    with pytest.raises(ValueError, match="no matching"):
        run([tmp_path], 2, 3, ["ema"])


@pytest.mark.parametrize("method", FROZEN)
def test_empty_correction_is_empty(method):
    assert correct([], [], method, days=[]).size == 0
