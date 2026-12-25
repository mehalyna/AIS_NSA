"""Unified distance-based anomaly detector.

Detector centers are sampled without replacement from normal training samples.
The anomaly score of a sample is its minimum distance to any center. A sample
is predicted as attack (1) when its score exceeds the radius, otherwise normal (0).
"""

import numbers

import numpy as np
from sklearn.covariance import LedoitWolf

SUPPORTED_METRICS = ("euclidean", "mahalanobis")
_BATCH_SIZE = 4096


class DistanceDetector:
    """Distance-to-centers anomaly detector.

    Parameters
    ----------
    metric : {"euclidean", "mahalanobis"}, default "mahalanobis"
        Distance used to compare samples with detector centers.
    n_detectors : int, default 50
        Number of centers sampled from the normal training data.
    random_state : int, default 42
        Seed for center selection.

    Attributes
    ----------
    centers_ : ndarray of shape (n_detectors, n_features)
        Selected detector centers (set by ``fit``).
    precision_ : ndarray of shape (n_features, n_features) or None
        LedoitWolf precision matrix for Mahalanobis; None for Euclidean.
    """

    def __init__(self, metric="mahalanobis", n_detectors=50, random_state=42):
        if metric not in SUPPORTED_METRICS:
            raise ValueError(
                f"metric must be one of {SUPPORTED_METRICS}, got {metric!r}"
            )
        if (
            isinstance(n_detectors, bool)
            or not isinstance(n_detectors, numbers.Integral)
            or n_detectors < 1
        ):
            raise ValueError("n_detectors must be a positive integer")
        if isinstance(random_state, bool) or not isinstance(
            random_state, numbers.Integral
        ):
            raise ValueError("random_state must be an integer")

        self.metric = metric
        self.n_detectors = int(n_detectors)
        self.random_state = int(random_state)

        self.centers_ = None
        self.precision_ = None
        self.n_features_ = None

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _check_matrix(X, name):
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2:
            raise ValueError(f"{name} must be 2-D, got {arr.ndim}-D")
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"{name} must not be empty")
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} contains non-finite values (NaN or inf)")
        return arr

    def _check_fitted(self):
        if self.centers_ is None:
            raise RuntimeError("DistanceDetector is not fitted; call fit first")

    def _batch_distances(self, X):
        """Return the minimum distance from each row of X to any center."""
        centers = self.centers_
        n = X.shape[0]
        scores = np.empty(n, dtype=float)
        for start in range(0, n, _BATCH_SIZE):
            batch = X[start:start + _BATCH_SIZE]
            diff = batch[:, None, :] - centers[None, :, :]  # (b, k, d)
            if self.metric == "euclidean":
                sq = np.einsum("bkd,bkd->bk", diff, diff)
            else:
                tmp = diff @ self.precision_
                sq = np.einsum("bkd,bkd->bk", tmp, diff)
            np.maximum(sq, 0.0, out=sq)  # guard against tiny negative values
            scores[start:start + _BATCH_SIZE] = np.sqrt(sq.min(axis=1))
        return scores

    # --------------------------------------------------------------------- API
    def fit(self, X_self_train):
        """Select centers from normal training samples.

        Parameters
        ----------
        X_self_train : array-like of shape (n_samples, n_features)
            Normal-only training samples. Must not include validation or test data.
        """
        X = self._check_matrix(X_self_train, "X_self_train")
        n_samples, n_features = X.shape
        if self.n_detectors > n_samples:
            raise ValueError(
                f"n_detectors ({self.n_detectors}) cannot exceed the number "
                f"of training samples ({n_samples})"
            )

        rng = np.random.default_rng(self.random_state)
        idx = rng.choice(n_samples, size=self.n_detectors, replace=False)
        centers = X[idx].copy()

        precision = None
        if self.metric == "mahalanobis":
            lw = LedoitWolf().fit(X)
            covariance = np.asarray(lw.covariance_, dtype=float)
            if (
                not np.isfinite(covariance).all()
                or np.linalg.matrix_rank(covariance) < n_features
            ):
                raise ValueError(
                    "Covariance estimate is singular; "
                    "Mahalanobis distance is undefined for this input"
                )
            precision = np.asarray(lw.precision_, dtype=float)

        self.centers_ = centers
        self.precision_ = precision
        self.n_features_ = n_features
        return self

    def score_samples(self, X):
        """Return the minimum distance from each sample to any center."""
        self._check_fitted()
        arr = self._check_matrix(X, "X")
        if arr.shape[1] != self.n_features_:
            raise ValueError(
                f"X has {arr.shape[1]} features, but the detector was fitted "
                f"with {self.n_features_}"
            )
        return self._batch_distances(arr)

    def predict(self, X, radius):
        """Predict 1 (attack) if score > radius, otherwise 0 (normal)."""
        if isinstance(radius, bool) or not isinstance(radius, numbers.Real):
            raise ValueError("radius must be a real number")
        radius = float(radius)
        if not np.isfinite(radius) or radius < 0:
            raise ValueError("radius must be finite and non-negative")
        scores = self.score_samples(X)
        return (scores > radius).astype(int)
