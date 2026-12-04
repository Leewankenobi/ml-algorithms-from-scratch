"""Sanity checks: the from-scratch models should agree with NumPy / scikit-learn reference results."""

import numpy as np
import pytest
from sklearn import metrics
from sklearn.linear_model import LogisticRegression as SkLogisticRegression

from mlscratch import (
    ForwardSelection,
    LogisticRegression,
    NonLinearLogisticRegression,
    RegressionModelGradientDescent,
    RegressionModelNormalEquation,
    ROCAnalysis,
    map_feature,
    polynomial_features,
)

rng = np.random.default_rng(0)


def test_polynomial_features():
    X = np.array([[2.0, 3.0]])
    assert polynomial_features(X, 2).tolist() == [[2, 3, 4, 9]]
    assert polynomial_features(np.array([1.0, 2.0]), 3).shape == (2, 3)


def test_map_feature_degree_2():
    out = map_feature([2.0], [3.0], 2)
    assert out.tolist() == [[2, 3, 4, 6, 9]]  # x1, x2, x1^2, x1*x2, x2^2


def test_normal_equation_matches_least_squares():
    x = rng.uniform(-2, 2, 200)
    y = 1 - 2 * x + 0.5 * x ** 3 + rng.normal(0, 0.1, 200)
    model = RegressionModelNormalEquation(degree=3).fit(x, y)
    expected = np.linalg.lstsq(np.vander(x, 4, increasing=True), y, rcond=None)[0]
    np.testing.assert_allclose(model.beta.flatten(), expected, rtol=1e-8)
    assert model.evaluate(x, y) == pytest.approx(np.mean((model.predict(x) - y) ** 2))


def test_gradient_descent_converges_to_normal_equation():
    X = rng.normal(size=(300, 2))
    y = 3 + X @ np.array([1.5, -2.0]) + rng.normal(0, 0.1, 300)
    gd = RegressionModelGradientDescent(degree=1, learning_rate=0.1, num_iterations=2000).fit(X, y)
    ne = RegressionModelNormalEquation(degree=1).fit(X, y)
    np.testing.assert_allclose(gd.beta, ne.beta, atol=1e-6)
    assert len(gd.cost_history) == 2000
    assert gd.cost_history[-1] <= gd.cost_history[0]


def test_logistic_regression_matches_sklearn_unregularised():
    X = rng.normal(size=(400, 2))
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 0.8, 400) > 0).astype(int)
    ours = LogisticRegression(learning_rate=0.5, num_iterations=20000).fit(X, y)
    ref = SkLogisticRegression(C=np.inf).fit(X, y)
    expected = np.r_[ref.intercept_, ref.coef_.flatten()]
    np.testing.assert_allclose(ours.beta.flatten(), expected, atol=1e-3)
    assert ours.evaluate(X, y) == pytest.approx(ref.score(X, y))


def test_nonlinear_logistic_separates_a_circle():
    X = rng.uniform(-1, 1, size=(400, 2))
    y = (X[:, 0] ** 2 + X[:, 1] ** 2 < 0.5).astype(int)
    linear = LogisticRegression(learning_rate=1, num_iterations=3000).fit(X, y)
    curved = NonLinearLogisticRegression(degree=2, learning_rate=1, num_iterations=3000).fit(X, y)
    assert curved.evaluate(X, y) > 0.95 > linear.evaluate(X, y)


def test_nonlinear_logistic_rejects_wrong_feature_count():
    with pytest.raises(ValueError):
        NonLinearLogisticRegression().fit(np.zeros((5, 3)), np.zeros(5))


def test_roc_metrics_match_sklearn():
    y_true = rng.integers(0, 2, 100)
    y_pred = rng.integers(0, 2, 100)
    roc = ROCAnalysis(y_pred, y_true)
    tn, fp, fn, tp = metrics.confusion_matrix(y_true, y_pred).ravel()
    assert (roc.tp, roc.tn, roc.fp, roc.fn) == (tp, tn, fp, fn)
    assert roc.tp_rate() == pytest.approx(metrics.recall_score(y_true, y_pred))
    assert roc.precision() == pytest.approx(metrics.precision_score(y_true, y_pred))
    assert roc.fp_rate() == pytest.approx(fp / (fp + tn))
    assert roc.f_score() == pytest.approx(metrics.f1_score(y_true, y_pred))
    assert roc.f_score(beta=2) == pytest.approx(metrics.fbeta_score(y_true, y_pred, beta=2))


def test_roc_handles_no_positive_predictions():
    roc = ROCAnalysis([0, 0, 0], [0, 1, 0])
    assert roc.precision() == 0.0 and roc.f_score() == 0.0


def test_forward_selection_finds_the_informative_features():
    n = 400
    X = rng.normal(size=(n, 6))
    y = (2 * X[:, 1] - 1.5 * X[:, 4] + rng.normal(0, 0.5, n) > 0).astype(int)
    fs = ForwardSelection(X, y, LogisticRegression(learning_rate=0.5, num_iterations=500)).fit()
    assert {1, 4} <= set(fs.selected_features)
    assert fs.predict(X).shape == (n,)
