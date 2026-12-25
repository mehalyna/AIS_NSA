import numpy as np
import pytest

from economic_cost import evaluate_cost


def test_known_confusion_matrix_unequal_counts_and_costs():
    # 4 normal, 6 attack samples
    y_true = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    y_pred = [0, 0, 1, 1, 0, 0, 0, 1, 1, 1]
    # TN=2, FP=2, FN=3, TP=3
    result = evaluate_cost(y_true, y_pred, c_fp=5.0, c_fn=20.0)

    assert result["tn"] == 2
    assert result["fp"] == 2
    assert result["fn"] == 3
    assert result["tp"] == 3
    assert result["fp_cost"] == pytest.approx(10.0)
    assert result["fn_cost"] == pytest.approx(60.0)
    assert result["total_cost"] == pytest.approx(70.0)
    assert result["cost_per_sample"] == pytest.approx(7.0)


def test_perfect_classification_has_zero_cost():
    y = np.array([0, 1, 1, 0, 1, 0])
    result = evaluate_cost(y, y.copy(), c_fp=3.0, c_fn=9.0)

    assert result["fp"] == 0
    assert result["fn"] == 0
    assert result["tn"] == 3
    assert result["tp"] == 3
    assert result["total_cost"] == 0.0
    assert result["cost_per_sample"] == 0.0


def test_all_normal_predictions():
    y_true = [0, 0, 1, 1, 1]
    y_pred = [0, 0, 0, 0, 0]
    result = evaluate_cost(y_true, y_pred, c_fp=2.0, c_fn=4.0)

    assert result["tn"] == 2
    assert result["fn"] == 3
    assert result["fp"] == 0
    assert result["tp"] == 0
    assert result["fp_cost"] == 0.0
    assert result["fn_cost"] == pytest.approx(12.0)
    assert result["cost_per_sample"] == pytest.approx(12.0 / 5)


def test_all_attack_predictions():
    y_true = [0, 0, 0, 1, 1]
    y_pred = [1, 1, 1, 1, 1]
    result = evaluate_cost(y_true, y_pred, c_fp=2.0, c_fn=4.0)

    assert result["fp"] == 3
    assert result["tp"] == 2
    assert result["fn"] == 0
    assert result["tn"] == 0
    assert result["fp_cost"] == pytest.approx(6.0)
    assert result["fn_cost"] == 0.0
    assert result["cost_per_sample"] == pytest.approx(6.0 / 5)


def test_zero_costs_yield_zero_total_despite_errors():
    y_true = [0, 1, 0, 1]
    y_pred = [1, 0, 0, 1]
    result = evaluate_cost(y_true, y_pred, c_fp=0.0, c_fn=0.0)

    assert result["fp"] == 1
    assert result["fn"] == 1
    assert result["fp_cost"] == 0.0
    assert result["fn_cost"] == 0.0
    assert result["total_cost"] == 0.0
    assert result["cost_per_sample"] == 0.0


def test_result_contains_exactly_expected_keys():
    result = evaluate_cost([0, 1], [0, 1], c_fp=1.0, c_fn=1.0)
    assert set(result) == {
        "tn", "fp", "fn", "tp",
        "fp_cost", "fn_cost", "total_cost", "cost_per_sample",
    }


@pytest.mark.parametrize(
    "y_true, y_pred, c_fp, c_fn, message",
    [
        ([], [], 1.0, 1.0, "must not be empty"),
        ([0, 1], [0], 1.0, 1.0, "equal length"),
        ([0, 2], [0, 1], 1.0, 1.0, "binary labels"),
        ([0, 1], [0, -1], 1.0, 1.0, "binary labels"),
        ([0, np.nan], [0, 1], 1.0, 1.0, "binary labels"),
        ([0, 1], ["a", "b"], 1.0, 1.0, "numeric"),
        ([[0, 1]], [[0, 1]], 1.0, 1.0, "1-D"),
        ([0, 1], [0, 1], -1.0, 1.0, "non-negative"),
        ([0, 1], [0, 1], 1.0, -0.5, "non-negative"),
        ([0, 1], [0, 1], np.nan, 1.0, "finite"),
        ([0, 1], [0, 1], 1.0, np.inf, "finite"),
        ([0, 1], [0, 1], "5", 1.0, "real number"),
        ([0, 1], [0, 1], True, 1.0, "real number"),
    ],
)
def test_invalid_inputs_raise_value_error(y_true, y_pred, c_fp, c_fn, message):
    with pytest.raises(ValueError, match=message):
        evaluate_cost(y_true, y_pred, c_fp, c_fn)
