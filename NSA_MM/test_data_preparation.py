from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_preparation import prepare_data

REPO_CSV = Path(__file__).resolve().parent.parent / "UNSW_NB15.csv"


def _make_csv(path, n_normal=60, n_attack=40, seed=0, bom=True):
    rng = np.random.default_rng(seed)
    n = n_normal + n_attack
    labels = np.array([0] * n_normal + [1] * n_attack)
    rng.shuffle(labels)
    df = pd.DataFrame(
        {
            "id": np.arange(1, n + 1),
            "f_a": rng.normal(10.0, 2.0, n) + labels * 3.0,
            "f_b": rng.normal(-5.0, 1.0, n),
            "f_c": rng.integers(0, 100, n).astype(float),
            "proto": rng.choice(["tcp", "udp"], n),
            "attack_cat": np.where(labels == 1, "Exploits", "Normal"),
            "label": labels,
        }
    )
    encoding = "utf-8-sig" if bom else "utf-8"
    df.to_csv(path, index=False, encoding=encoding)
    return path


@pytest.fixture
def synthetic_csv(tmp_path):
    return _make_csv(tmp_path / "synthetic.csv")


def test_split_sizes_and_stratification(synthetic_csv):
    out = prepare_data(synthetic_csv)
    n_total = 100

    assert len(out["y_train"]) == 60
    assert len(out["y_val"]) == 20
    assert len(out["y_test"]) == 20
    assert len(out["y_train"]) + len(out["y_val"]) + len(out["y_test"]) == n_total

    # Class proportions are preserved in each split (60 normal / 40 attack overall).
    for y in (out["y_train"], out["y_val"], out["y_test"]):
        assert np.sum(y == 0) / len(y) == pytest.approx(0.6)
        assert np.sum(y == 1) / len(y) == pytest.approx(0.4)

    assert out["X_train"].shape == (60, 3)
    assert out["X_val"].shape == (20, 3)
    assert out["X_test"].shape == (20, 3)


def test_reproducibility_same_seed(synthetic_csv):
    a = prepare_data(synthetic_csv, random_state=7)
    b = prepare_data(synthetic_csv, random_state=7)
    for key in ("X_train", "X_val", "X_test", "X_self_train"):
        np.testing.assert_array_equal(a[key], b[key])
    for key in ("y_train", "y_val", "y_test"):
        np.testing.assert_array_equal(a[key], b[key])


def test_different_seed_changes_split(synthetic_csv):
    a = prepare_data(synthetic_csv, random_state=1)
    b = prepare_data(synthetic_csv, random_state=2)
    assert not np.array_equal(a["X_test"], b["X_test"])


def test_feature_exclusion(synthetic_csv):
    out = prepare_data(synthetic_csv)
    assert out["feature_names"] == ["f_a", "f_b", "f_c"]
    for excluded in ("id", "label", "attack_cat", "proto"):
        assert excluded not in out["feature_names"]


def test_x_self_train_contains_only_normal_training_samples(synthetic_csv):
    out = prepare_data(synthetic_csv)
    n_normal_train = int(np.sum(out["y_train"] == 0))
    assert out["X_self_train"].shape == (n_normal_train, 3)

    # Rebuild the expected normal-train rows from the scaled training matrix.
    expected = out["X_train"][out["y_train"] == 0]
    np.testing.assert_array_equal(out["X_self_train"], expected)


def test_scaler_fitted_only_on_normal_training_samples(synthetic_csv):
    out = prepare_data(synthetic_csv)
    scaler = out["scaler"]

    # Refit an independent scaler on the raw normal-train rows and compare.
    raw = pd.read_csv(synthetic_csv, encoding="utf-8-sig")
    X_raw = raw[out["feature_names"]].to_numpy(dtype=float)
    y_raw = raw["label"].to_numpy()

    from sklearn.model_selection import train_test_split

    X_train_raw, _, y_train_raw, _ = train_test_split(
        X_raw, y_raw, test_size=0.4, stratify=y_raw, random_state=42
    )
    normal_raw = X_train_raw[y_train_raw == 0]

    np.testing.assert_allclose(scaler.mean_, normal_raw.mean(axis=0))
    np.testing.assert_allclose(scaler.scale_, normal_raw.std(axis=0))

    # Fitting on all training rows (including attacks) would give different stats.
    assert not np.allclose(scaler.mean_, X_train_raw.mean(axis=0))


def test_standardized_normal_train_has_zero_mean(synthetic_csv):
    out = prepare_data(synthetic_csv)
    np.testing.assert_allclose(out["X_self_train"].mean(axis=0), 0.0, atol=1e-9)


def test_bom_and_plain_utf8_are_both_accepted(tmp_path):
    bom_path = _make_csv(tmp_path / "bom.csv", bom=True)
    plain_path = _make_csv(tmp_path / "plain.csv", bom=False)
    a = prepare_data(bom_path)
    b = prepare_data(plain_path)
    assert a["feature_names"] == b["feature_names"]


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        prepare_data(tmp_path / "does_not_exist.csv")


def test_missing_target_raises(tmp_path):
    df = pd.DataFrame({"f": [1.0, 2.0], "attack_cat": ["a", "b"]})
    path = tmp_path / "no_label.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="label"):
        prepare_data(path)


@pytest.mark.parametrize(
    "bad_label",
    [
        [0, 1, 2, 0, 1, 0, 1, 0, 1, 0],
        [0, 1, np.nan, 0, 1, 0, 1, 0, 1, 0],
        ["normal", "attack", "normal", "attack", "normal", "attack",
         "normal", "attack", "normal", "attack"],
    ],
)
def test_invalid_labels_raise(tmp_path, bad_label):
    df = pd.DataFrame(
        {"f": np.arange(10, dtype=float), "label": bad_label}
    )
    path = tmp_path / "bad_label.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="label"):
        prepare_data(path)


def test_non_finite_features_raise(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "f": rng.normal(size=20),
            "label": [0, 1] * 10,
        }
    )
    df.loc[3, "f"] = np.inf
    path = tmp_path / "inf.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="non-finite"):
        prepare_data(path)


def test_no_numeric_features_raises(tmp_path):
    df = pd.DataFrame(
        {"proto": ["tcp", "udp"] * 10, "label": [0, 1] * 10}
    )
    path = tmp_path / "no_numeric.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="No numeric feature"):
        prepare_data(path)


def test_no_normal_training_samples_raises(tmp_path):
    # All attacks: stratification cannot yield normal training rows.
    df = pd.DataFrame({"f": np.arange(20, dtype=float), "label": [1] * 20})
    path = tmp_path / "all_attack.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError):
        prepare_data(path)


def test_smoke_actual_repository_dataset():
    assert REPO_CSV.exists(), f"Dataset not found at {REPO_CSV}"
    out = prepare_data(REPO_CSV)

    n_total = len(out["y_train"]) + len(out["y_val"]) + len(out["y_test"])
    assert n_total > 0
    assert out["X_train"].shape[1] == len(out["feature_names"])
    assert set(np.unique(out["y_train"])) <= {0, 1}
    assert np.all(np.isfinite(out["X_train"]))
    assert len(out["X_self_train"]) == int(np.sum(out["y_train"] == 0))
    for excluded in ("id", "label", "attack_cat"):
        assert excluded not in out["feature_names"]
