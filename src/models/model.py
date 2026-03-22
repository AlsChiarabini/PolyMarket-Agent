"""Ensemble prediction model with calibration correction."""

import datetime
import hashlib
import json
import logging
import pickle
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.calibration import calibration_curve
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold

logger = logging.getLogger(__name__)


class PolymarketModel:
    """
    Calibration-correcting ensemble:
    - Two base classifiers (RF + GBM) predict P(YES)
    - Isotonic regression corrects systematic miscalibration
    - Ensemble weights optimized on Brier score
    - Uncertainty from sub-model disagreement
    """

    def __init__(self):
        self.rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=4,
            max_features="sqrt",
            min_samples_leaf=20,
            min_samples_split=15,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        self.gbm = GradientBoostingClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.7,
            max_features="sqrt",
            min_samples_leaf=15,
            random_state=42,
        )
        self.isotonic = None  # fitted after base models
        self.w_rf = 0.5
        self.version = None
        self.feature_names = None
        self._fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: list[str] = None):
        """Train base models + isotonic calibration."""
        logger.info("Training model on %d samples, %d features", X.shape[0], X.shape[1])

        min_class_count = min(int(y.sum()), int(len(y) - y.sum()))
        if min_class_count < 2:
            logger.warning("Only %d samples of minority class — model may be unreliable", min_class_count)

        # Fit base models on all data
        self.rf.fit(X, y)
        self.gbm.fit(X, y)

        # Optimize ensemble weight
        self._optimize_weights(X, y)

        # Cross-validated isotonic calibration to correct systematic bias
        self._fit_isotonic_cv(X, y)

        self.feature_names = feature_names
        self.version = self._compute_version(feature_names)
        self._fitted = True

        logger.info("Model trained. w_rf=%.3f, version=%s", self.w_rf, self.version)

    def _optimize_weights(self, X: np.ndarray, y: np.ndarray):
        """Find Brier-optimal weight for RF vs GBM."""
        p_rf = self._get_positive_proba(self.rf, X)
        p_gbm = self._get_positive_proba(self.gbm, X)

        def brier(w):
            p = w * p_rf + (1 - w) * p_gbm
            return np.mean((p - y) ** 2)

        result = minimize_scalar(brier, bounds=(0.0, 1.0), method="bounded")
        self.w_rf = result.x
        logger.info("Optimized w_rf=%.3f (Brier=%.4f)", self.w_rf, result.fun)

    def _fit_isotonic_cv(self, X: np.ndarray, y: np.ndarray):
        """
        Fit isotonic regression using cross-validated predictions
        to avoid overfitting the calibration to training data.
        """
        n = len(y)
        if n < 20:
            self.isotonic = None
            return

        min_class = min(int(y.sum()), int(n - y.sum()))
        n_folds = max(2, min(5, min_class))

        cv_preds = np.zeros(n)
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

        for train_idx, val_idx in skf.split(X, y):
            rf_tmp = RandomForestClassifier(**self.rf.get_params())
            gbm_tmp = GradientBoostingClassifier(**self.gbm.get_params())
            rf_tmp.fit(X[train_idx], y[train_idx])
            gbm_tmp.fit(X[train_idx], y[train_idx])

            p_rf = self._get_positive_proba(rf_tmp, X[val_idx])
            p_gbm = self._get_positive_proba(gbm_tmp, X[val_idx])
            cv_preds[val_idx] = self.w_rf * p_rf + (1 - self.w_rf) * p_gbm

        self.isotonic = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
        self.isotonic.fit(cv_preds, y)
        logger.info("Isotonic calibration fitted on %d CV predictions", n)

    @staticmethod
    def _get_positive_proba(model, X: np.ndarray) -> np.ndarray:
        """Extract P(class=1) handling models that saw only one class."""
        proba = model.predict_proba(X)
        if proba.shape[1] == 1:
            if hasattr(model, "classes_"):
                if model.classes_[0] == 1:
                    return proba[:, 0]
                else:
                    return 1 - proba[:, 0]
            return proba[:, 0]
        return proba[:, 1]

    def predict_with_uncertainty(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns (calibrated_probability, uncertainty).
        Uncertainty = half the absolute disagreement between RF and GBM.
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted yet")

        p_rf = self._get_positive_proba(self.rf, X)
        p_gbm = self._get_positive_proba(self.gbm, X)

        p_raw = self.w_rf * p_rf + (1 - self.w_rf) * p_gbm

        # Apply isotonic calibration if available
        if self.isotonic is not None:
            p_cal = self.isotonic.predict(p_raw)
        else:
            p_cal = p_raw

        p_std = np.abs(p_rf - p_gbm) / 2.0

        # Clip to valid range
        p_cal = np.clip(p_cal, 0.01, 0.99)
        p_std = np.clip(p_std, 0.001, 0.5)

        return p_cal, p_std

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Convenience: returns only calibrated probability."""
        p_mean, _ = self.predict_with_uncertainty(X)
        return p_mean

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        """Compute evaluation metrics on a test set."""
        p_mean, p_std = self.predict_with_uncertainty(X)

        brier = float(np.mean((p_mean - y) ** 2))
        log_loss_val = float(-np.mean(y * np.log(p_mean + 1e-8) + (1 - y) * np.log(1 - p_mean + 1e-8)))
        mean_uncertainty = float(np.mean(p_std))

        # Compare to baseline (using market price as probability)
        # market_price is feature index 0
        if X.shape[1] > 0:
            market_prices = X[:, 0]
            baseline_brier = float(np.mean((market_prices - y) ** 2))
        else:
            baseline_brier = None

        try:
            fraction_pos, mean_pred = calibration_curve(y, p_mean, n_bins=10)
            cal_error = float(np.mean(np.abs(fraction_pos - mean_pred)))
        except ValueError:
            cal_error = None

        return {
            "brier_score": round(brier, 4),
            "baseline_brier": round(baseline_brier, 4) if baseline_brier is not None else None,
            "brier_skill": round(1 - brier / (baseline_brier + 1e-8), 4) if baseline_brier else None,
            "log_loss": round(log_loss_val, 4),
            "calibration_error": round(cal_error, 4) if cal_error else None,
            "mean_uncertainty": round(mean_uncertainty, 4),
            "n_samples": len(y),
        }

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "rf": self.rf,
                "gbm": self.gbm,
                "isotonic": self.isotonic,
                "w_rf": self.w_rf,
                "version": self.version,
                "feature_names": self.feature_names,
            }, f)
        logger.info("Model saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "PolymarketModel":
        with open(path, "rb") as f:
            data = pickle.load(f)
        model = cls()
        model.rf = data["rf"]
        model.gbm = data["gbm"]
        model.isotonic = data.get("isotonic")
        model.w_rf = data["w_rf"]
        model.version = data["version"]
        model.feature_names = data["feature_names"]
        model._fitted = True
        return model

    def _compute_version(self, feature_names: list[str] = None) -> str:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        feat_str = json.dumps(feature_names or [], sort_keys=True)
        h = hashlib.md5(feat_str.encode()).hexdigest()[:8]
        return f"v_{ts}_{h}"
