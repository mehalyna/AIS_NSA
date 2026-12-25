import numpy as np
import pytest
from sklearn.covariance import LedoitWolf

from distance_detector import DistanceDetector


def _normal_data(n=200, d=4, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d))
    cov = A @ A.T + d * np.eye(d)
    return rng.multivariate_normal(np.zeros(d), cov, size=n)


def test_known_euclidean_distances():
    det = DistanceDetector(metric="euclidean", n_detectors=2, random_state=0)
    X_train = np.array([[0.0, 0.0], [10.0, 10.0]])
    det.fit(X_train)
    # Force known centers so the expected values are exact.
    det.centers_ = np.array([[0.0, 0.0], [3.0, 4.0]])

    X = np.array([[0.0, 0.0], [3.0, 0.0], [6.0, 8.0]])
    scores = det.score_samples(X)
    # Distances to nearest center: 0, min(3, 5)=3, min(10, 5)=5
    np.testing.assert_allclose(scores, [0.0, 3.0, 5.0])


def test_mahalanobis_matches_reference_calculation():
    X = _normal_data(n=300, d=3, seed=1)
    det = DistanceDetector(metric="mahalanobis", n_detectors=10, random_state=3)
    det.fit(X)

    lw = LedoitWolf().fit(X)
    P = np.linalg.inv(lw.covariance_)
    rng = np.random.default_rng(5)
    Q = rng.normal(size=(15, 3)) * 2.0

    expected = []
    for q in Q:
        best = np.inf
        for c in det.centers_:
            diff = q - c
            best = min(best, np.sqrt(diff @ P @ diff))
        expected.append(best)

    np.testing.assert_allclose(det.score_samples(Q), expected, rtol=1e-8, atol=1e-10)


def test_mahalanobis_precision_is_ledoitwolf_precision():
    X = _normal_data(n=150, d=3, seed=2)
    det = DistanceDetector(metric="mahalanobis", n_detectors=5).fit(X)
    expected = LedoitWolf().fit(X).precision_
    np.testing.assert_allclose(det.precision_, expected)


def test_euclidean_has_no_precision_matrix():
    X = _normal_data(n=50, d=2)
    det = DistanceDetector(metric="euclidean", n_detectors=5).fit(X)
    assert det.precision_ is None


def test_identical_centers_across_metrics():
    X = _normal_data(n=120, d=4, seed=4)
    eu = DistanceDetector(metric="euclidean", n_detectors=12, random_state=9).fit(X)
    ma = DistanceDetector(metric="mahalanobis", n_detectors=12, random_state=9).fit(X)
    np.testing.assert_array_equal(eu.centers_, ma.centers_)


def test_centers_are_unique_training_rows():
    X = _normal_data(n=60, d=3, seed=6)
    det = DistanceDetector(metric="euclidean", n_detectors=20, random_state=1).fit(X)
    assert det.centers_.shape == (20, 3)
    # Sampling without replacement: every center is a distinct training row.
    assert len({tuple(row) for row in det.centers_}) == 20
    for c in det.centers_:
        assert np.any(np.all(np.isclose(X, c), axis=1))


def test_reproducibility_same_seed():
    X = _normal_data(n=100, d=3, seed=7)
    for metric in ("euclidean", "mahalanobis"):
        a = DistanceDetector(metric=metric, n_detectors=10, random_state=42).fit(X)
        b = DistanceDetector(metric=metric, n_detectors=10, random_state=42).fit(X)
        np.testing.assert_array_equal(a.centers_, b.centers_)
        Q = _normal_data(n=20, d=3, seed=8)
        np.testing.assert_array_equal(a.score_samples(Q), b.score_samples(Q))


def test_different_seed_changes_centers():
    X = _normal_data(n=100, d=3, seed=7)
    a = DistanceDetector(metric="euclidean", n_detectors=10, random_state=1).fit(X)
    b = DistanceDetector(metric="euclidean", n_detectors=10, random_state=2).fit(X)
    assert not np.array_equal(a.centers_, b.centers_)


def test_predict_threshold_and_label_semantics():
    det = DistanceDetector(metric="euclidean", n_detectors=1, random_state=0)
    det.fit(np.array([[0.0, 0.0], [1.0, 1.0]]))
    det.centers_ = np.array([[0.0, 0.0]])

    X = np.array([[0.0, 0.0], [3.0, 4.0], [0.0, 5.0]])  # scores: 0, 5, 5
    # Strictly greater than radius -> attack (1).
    np.testing.assert_array_equal(det.predict(X, radius=5.0), [0, 0, 0])
    np.testing.assert_array_equal(det.predict(X, radius=4.999), [0, 1, 1])
    np.testing.assert_array_equal(det.predict(X, radius=0.0), [0, 1, 1])


def test_predict_returns_integer_labels():
    X = _normal_data(n=40, d=2, seed=10)
    det = DistanceDetector(metric="euclidean", n_detectors=5).fit(X)
    labels = det.predict(X, radius=1.0)
    assert set(np.unique(labels)) <= {0, 1}


def test_singular_covariance_duplicate_columns_still_fits():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(100, 2))
    X = np.column_stack([base, base[:, 0]])  # perfectly collinear feature
    det = DistanceDetector(metric="mahalanobis", n_detectors=5).fit(X)
    scores = det.score_samples(X[:10])
    assert np.all(np.isfinite(scores))


def test_singular_covariance_constant_features_raises():
    X = np.ones((50, 3))
    with pytest.raises(ValueError, match="singular"):
        DistanceDetector(metric="mahalanobis", n_detectors=5).fit(X)


def test_score_before_fit_raises():
    det = DistanceDetector(metric="euclidean")
    with pytest.raises(RuntimeError, match="not fitted"):
        det.score_samples(np.zeros((2, 2)))
    with pytest.raises(RuntimeError, match="not fitted"):
        det.predict(np.zeros((2, 2)), radius=1.0)


def test_batched_scores_match_unbatched(monkeypatch):
    import distance_detector as dd

    X = _normal_data(n=80, d=3, seed=11)
    det = DistanceDetector(metric="mahalanobis", n_detectors=7).fit(X)
    Q = _normal_data(n=50, d=3, seed=12)
    full = det.score_samples(Q)
    monkeypatch.setattr(dd, "_BATCH_SIZE", 7)
    batched = det.score_samples(Q)
    np.testing.assert_allclose(batched, full)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"metric": "cosine"},
        {"metric": None},
        {"n_detectors": 0},
        {"n_detectors": -3},
        {"n_detectors": 2.5},
        {"n_detectors": True},
        {"random_state": "seed"},
    ],
)
def test_invalid_constructor_parameters(kwargs):
    with pytest.raises(ValueError):
        DistanceDetector(**kwargs)


def test_fit_invalid_inputs():
    det = DistanceDetector(metric="euclidean", n_detectors=5)
    with pytest.raises(ValueError, match="2-D"):
        det.fit(np.zeros(10))
    with pytest.raises(ValueError, match="empty"):
        det.fit(np.zeros((0, 3)))
    with pytest.raises(ValueError, match="non-finite"):
        bad = np.zeros((10, 2))
        bad[0, 0] = np.nan
        det.fit(bad)
    with pytest.raises(ValueError, match="cannot exceed"):
        det.fit(np.zeros((3, 2)) + np.arange(3)[:, None])


def test_score_invalid_inputs():
    det = DistanceDetector(metric="euclidean", n_detectors=2).fit(
        _normal_data(n=20, d=3)
    )
    with pytest.raises(ValueError, match="2-D"):
        det.score_samples(np.zeros(3))
    with pytest.raises(ValueError, match="features"):
        det.score_samples(np.zeros((4, 2)))
    with pytest.raises(ValueError, match="non-finite"):
        det.score_samples(np.array([[np.inf, 0.0, 0.0]]))


@pytest.mark.parametrize("radius", [-1.0, np.nan, np.inf, "1.0", True])
def test_predict_invalid_radius(radius):
    det = DistanceDetector(metric="euclidean", n_detectors=2).fit(
        _normal_data(n=20, d=2)
    )
    with pytest.raises(ValueError, match="radius"):
        det.predict(np.zeros((2, 2)), radius=radius)
