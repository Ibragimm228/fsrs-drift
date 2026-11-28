import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss, roc_auc_score

from crossdata.benchmark import correction, evaluate, split_by_student, states
from crossdata.data_loaders import prepare
from crossdata.models import history
from fsrs_drift import correct


def test_singleton_batches_match_anki():
    p = np.array([0.6, 0.7, 0.4, 0.35, 0.75])
    y = np.array([1, 0, 0, 1, 1])
    sessions = np.array([1, 1, 2, 3, 3])
    normal, strict = states(p, y, np.ones(5), np.arange(5), sessions, 0.08)
    for kind, state in (("ema", normal), ("strict-lag", strict)):
        np.testing.assert_allclose(
            correction(p, state, 4.0), correct(p, y, kind, days=sessions, settings=(0.08, 4.0)),
        )


def test_labels_cannot_change_predictions_in_same_batch_or_previous_rows():
    p = np.full(6, 0.6)
    y = np.array([1, 0, 0, 1, 1, 1])
    changed = y.copy()
    changed[1:] = 1 - changed[1:]
    keys = np.array([1, 1, 1, 1, 1, 2]), np.array([1, 2, 2, 3, 4, 5]), np.array([1, 1, 1, 1, 2, 3])
    before, strict = states(p, y, *keys, 0.2)
    after, changed_strict = states(p, changed, *keys, 0.2)
    np.testing.assert_array_equal(before[:3], after[:3])
    np.testing.assert_array_equal(strict[:4], changed_strict[:4])
    assert before[3] != after[3]
    assert before[5] == after[5] == 0

    frame = pd.DataFrame({"student": keys[0], "batch": keys[1], "skill": ["a", "b", "b", "b", "a", "a"]})
    np.testing.assert_array_equal(history(frame.assign(y=y))[:3], history(frame.assign(y=changed))[:3])
    assert history(frame.assign(y=y))[3, 3] != history(frame.assign(y=changed))[3, 3]


def test_preparation_orders_and_removes_only_exact_duplicates():
    frame = pd.DataFrame({"student": [0, 0, 0, 0], "time": [3800, 3, 3, 7], "y": [1, 0, 0, 1]})
    prepared, audit = prepare(frame, ["student", "time"], gap=3600)
    assert list(prepared.time) == [3, 7, 3800]
    assert list(prepared.session) == [1, 1, 2]
    assert audit["removed_exact_duplicates"] == 1
    with pytest.raises(ValueError, match="conflicting"):
        prepare(frame.assign(y=[1, 0, 1, 1]), ["student", "time"], gap=3600)
    with pytest.raises(ValueError, match="empty"):
        prepare(frame.iloc[:0], ["student", "time"], gap=3600)


def test_grouped_duolingo_metrics_equal_expanded_binary_outcomes():
    frame = pd.DataFrame({
        "student": [1, 1, 2], "y": [0.5, 0.0, 1.0],
        "n": [2, 1, 1], "batch": [1, 1, 2], "session": [1, 1, 2],
    })
    p = np.array([0.7, 0.2, 0.7])
    result, _ = evaluate(frame, p)
    binary, predicted = np.array([1, 0, 0, 1]), p[[0, 0, 1, 2]]
    assert result["pooled"]["LogLoss"] == pytest.approx(log_loss(binary, predicted))
    assert result["pooled"]["AUC"] == pytest.approx(roc_auc_score(binary, predicted))
    assert result["pooled"]["RMSE"] == pytest.approx(np.sqrt(np.mean((binary - predicted) ** 2)))
    assert result["students_with_auc"] == 1


def test_overlapping_bundles_and_tied_timestamps_share_prediction_state():
    frame = pd.DataFrame({
        "student": [1, 1, 1, 1, 1, 1, 2],
        "time": [0, 1, 2, 2, 3, 4, 0],
        "bundle": [1, 2, 1, 3, 4, 5, 1],
        "item": [1, 1, 2, 1, 1, 1, 1],
    })
    prepared, audit = prepare(frame, ["student", "bundle", "item"], gap=3600)
    assert prepared.batch.tolist() == [1, 1, 1, 1, 2, 3, 4]
    assert audit["prediction_batches"] == 4


def test_split_is_disjoint_and_reproducible():
    students = pd.Series(np.repeat(np.arange(30), 2))
    split = split_by_student(students)
    assert len(set(students[split == "train"])) == 15
    assert len(set(students[split == "dev"])) == 3
    assert len(set(students[split == "test"])) == 12
    np.testing.assert_array_equal(split, split_by_student(students))
