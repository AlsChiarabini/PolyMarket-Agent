"""Tests for the prediction model."""

import numpy as np
import pytest

from src.models.model import PolymarketModel


@pytest.fixture
def trained_model():
    """Create a model trained on synthetic data."""
    np.random.seed(42)
    n = 200
    X = np.random.randn(n, 5)
    # Labels correlated with first feature
    y = (X[:, 0] + np.random.randn(n) * 0.5 > 0).astype(int)
    model = PolymarketModel()
    model.fit(X, y, feature_names=["f1", "f2", "f3", "f4", "f5"])
    return model, X, y


class TestPolymarketModel:

    def test_fit_sets_version(self, trained_model):
        model, X, y = trained_model
        assert model.version is not None
        assert model._fitted is True

    def test_predict_with_uncertainty_shapes(self, trained_model):
        model, X, y = trained_model
        probs, stds = model.predict_with_uncertainty(X[:10])
        assert probs.shape == (10,)
        assert stds.shape == (10,)

    def test_probabilities_in_valid_range(self, trained_model):
        model, X, y = trained_model
        probs, stds = model.predict_with_uncertainty(X)
        assert np.all(probs >= 0.01)
        assert np.all(probs <= 0.99)
        assert np.all(stds >= 0.001)
        assert np.all(stds <= 0.5)

    def test_predict_proba_matches_mean(self, trained_model):
        model, X, y = trained_model
        probs_simple = model.predict_proba(X[:5])
        probs_unc, _ = model.predict_with_uncertainty(X[:5])
        np.testing.assert_array_almost_equal(probs_simple, probs_unc)

    def test_optimized_weights_in_range(self, trained_model):
        model, X, y = trained_model
        assert 0 <= model.w_rf <= 1

    def test_evaluate_returns_metrics(self, trained_model):
        model, X, y = trained_model
        metrics = model.evaluate(X, y)
        assert "brier_score" in metrics
        assert "log_loss" in metrics
        assert metrics["brier_score"] >= 0
        assert metrics["brier_score"] <= 1

    def test_not_fitted_raises(self):
        model = PolymarketModel()
        with pytest.raises(RuntimeError):
            model.predict_with_uncertainty(np.array([[1, 2, 3]]))

    def test_save_load_roundtrip(self, trained_model, tmp_path):
        model, X, y = trained_model
        path = tmp_path / "model.pkl"
        model.save(path)

        loaded = PolymarketModel.load(path)
        p1, s1 = model.predict_with_uncertainty(X[:5])
        p2, s2 = loaded.predict_with_uncertainty(X[:5])
        np.testing.assert_array_almost_equal(p1, p2)
        np.testing.assert_array_almost_equal(s1, s2)
        assert loaded.version == model.version
