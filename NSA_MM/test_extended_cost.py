import numpy as np
import pytest

from economic_cost import evaluate_cost
from extended_cost import evaluate_extended_cost


def test_known_confusion_matrix_all_components():
    # TN=2, FP=2, FN=3, TP=3 (n=10)
    y_true = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    y_pred = [0, 0, 1, 1, 0, 0, 0, 1, 1, 1]
    r = evaluate_extended_cost(
        y_true, y_pred, c_fp=5.0, c_fn=20.0, c_tp=2.0, n_detectors=4, c_detector=3.0
    )
    assert (r["tn"], r["fp"], r["fn"], r["tp"]) == (2, 2, 3, 3)
    assert r["fp_cost"] == pytest.approx(10.0)
    assert r["fn_cost"] == pytest.approx(60.0)
    assert r["tp_cost"] == pytest.approx(6.0)
    assert r["operating_cost"] == pytest.approx(12.0)
    assert r["total_cost"] == pytest.approx(88.0)
    assert r["cost_per_sample"] == pytest.approx(8.8)


def test_equivalence_to_original_model_when_extras_are_zero():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, 200)
    y_pred = rng.integers(0, 2, 200)
    base = evaluate_cost(y_true, y_pred, c_fp=3.0, c_fn=7.0)
    ext = evaluate_extended_cost(y_true, y_pred, c_fp=3.0, c_fn=7.0)

    for key in ("tn", "fp", "fn", "tp", "fp_cost", "fn_cost", "total_cost", "cost_per_sample"):
        assert ext[key] == pytest.approx(base[key])
    assert ext["tp_cost"] == 0.0
    assert ext["operating_cost"] == 0.0


def test_perfect_classification_with_response_and_operating_costs():
    y = [0, 1, 1, 0, 1]  # 3 attacks, 2 normals, all detected
    r = evaluate_extended_cost(y, y, c_fp=4.0, c_fn=9.0, c_tp=1.5,
                               n_detectors=2, c_detector=10.0)
    assert r["fp"] == 0 and r["fn"] == 0
    assert r["tp"] == 3 and r["tn"] == 2
    assert r["fp_cost"] == 0.0 and r["fn_cost"] == 0.0
    assert r["tp_cost"] == pytest.approx(4.5)        # 1.5 * 3 TPs, counted once
    assert r["operating_cost"] == pytest.approx(20.0)  # charged once, not per sample
    assert r["total_cost"] == pytest.approx(24.5)
    assert r["cost_per_sample"] == pytest.approx(24.5 / 5)


def test_operating_cost_not_multiplied_by_samples():
    y = [0, 0, 0, 0]
    r = evaluate_extended_cost(y, y, c_fp=1.0, c_fn=1.0, n_detectors=3, c_detector=2.0)
    assert r["operating_cost"] == pytest.approx(6.0)
    assert r["total_cost"] == pytest.approx(6.0)
    assert r["cost_per_sample"] == pytest.approx(1.5)


def test_zero_detectors_gives_zero_operating_cost():
    y_true = [0, 1, 1]
    y_pred = [1, 1, 0]
    r = evaluate_extended_cost(
        y_true, y_pred, c_fp=2.0, c_fn=5.0, c_tp=3.0, n_detectors=0, c_detector=100.0
    )
    assert r["operating_cost"] == 0.0
    assert r["tp_cost"] == pytest.approx(3.0)
    assert r["total_cost"] == pytest.approx(2.0 + 5.0 + 3.0)


def test_response_cost_not_double_counted():
    # Single TP: total must include tp_cost exactly once.
    r = evaluate_extended_cost([1], [1], c_fp=1.0, c_fn=1.0, c_tp=7.0)
    assert r["tp_cost"] == pytest.approx(7.0)
    assert r["total_cost"] == pytest.approx(7.0)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"c_tp": -1.0}, "c_tp"),
        ({"c_tp": np.nan}, "c_tp"),
        ({"c_tp": np.inf}, "c_tp"),
        ({"c_tp": "1"}, "c_tp"),
        ({"c_tp": True}, "c_tp"),
        ({"c_detector": -0.5}, "c_detector"),
        ({"c_detector": np.inf}, "c_detector"),
        ({"c_detector": None}, "c_detector"),
        ({"n_detectors": -1}, "n_detectors"),
        ({"n_detectors": 2.5}, "n_detectors"),
        ({"n_detectors": 2.0}, "n_detectors"),
        ({"n_detectors": True}, "n_detectors"),
        ({"n_detectors": "3"}, "n_detectors"),
    ],
)
def test_invalid_extended_parameters_raise(kwargs, message):
    with pytest.raises(ValueError, match=message):
        evaluate_extended_cost([0, 1], [0, 1], c_fp=1.0, c_fn=1.0, **kwargs)


def test_invalid_basic_inputs_still_rejected():
    with pytest.raises(ValueError, match="equal length"):
        evaluate_extended_cost([0, 1], [0], c_fp=1.0, c_fn=1.0)
    with pytest.raises(ValueError, match="binary"):
        evaluate_extended_cost([0, 2], [0, 1], c_fp=1.0, c_fn=1.0)
    with pytest.raises(ValueError, match="non-negative"):
        evaluate_extended_cost([0, 1], [0, 1], c_fp=-1.0, c_fn=1.0)
