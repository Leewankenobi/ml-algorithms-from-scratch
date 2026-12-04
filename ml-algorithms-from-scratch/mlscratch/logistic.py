"""Binary logistic regression trained with gradient descent.

* ``LogisticRegression``: linear decision boundary, any number of features.
* ``NonLinearLogisticRegression``: maps two features to all polynomial terms
  up to a given degree, which gives curved decision boundaries.

Labels must be 0 or 1. ``predict`` returns probabilities of class 1;
``evaluate`` returns accuracy at a 0.5 threshold.
"""

import numpy as np

from .base import MachineLearningModel
from .regression import add_bias

EPSILON = 1e-15  # keeps log() away from 0 in the cost function


def sigmoid(z):
    """Logistic function 1 / (1 + e^-z), clipped to avoid overflow in exp."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def map_feature(X1, X2, degree):
    """Map two features to every polynomial term X1^(d-i) * X2^i for d = 1..degree.

    For degree 2 the columns are [X1, X2, X1^2, X1*X2, X2^2].

    Parameters:
        X1 (array-like): First feature.
        X2 (array-like): Second feature.
        degree (int): Highest total degree.

    Returns:
        np.ndarray: Shape (n_samples, n_terms).
    """
    X1 = np.asarray(X1, dtype=float).flatten()
    X2 = np.asarray(X2, dtype=float).flatten()
    columns = [X1 ** (d - i) * X2 ** i for d in range(1, degree + 1) for i in range(d + 1)]
    return np.column_stack(columns)


class LogisticRegression(MachineLearningModel):
    """Logistic regression with a linear decision boundary.

    Parameters:
        learning_rate (float): Step size for gradient descent.
        num_iterations (int): Number of gradient descent steps.
    """

    def __init__(self, learning_rate=0.01, num_iterations=1000):
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.beta = None
        self.cost_history = []

    def _design_matrix(self, X):
        return add_bias(np.asarray(X, dtype=float))

    def fit(self, X, y):
        """Run gradient descent starting from beta = 0.

        The cross-entropy cost after every iteration is appended to ``cost_history``.
        """
        Xe = self._design_matrix(X)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        n = Xe.shape[0]

        self.beta = np.zeros((Xe.shape[1], 1))
        self.cost_history = []
        for _ in range(self.num_iterations):
            gradient = Xe.T @ (sigmoid(Xe @ self.beta) - y) / n
            self.beta -= self.learning_rate * gradient
            self.cost_history.append(self._cost_function(Xe, y))
        return self

    def predict(self, X):
        """Probability that each sample belongs to class 1.

        Returns:
            np.ndarray: Probabilities, shape (n_samples,).
        """
        return sigmoid(self._design_matrix(X) @ self.beta).flatten()

    def evaluate(self, X, y):
        """Accuracy (fraction classified correctly) using a 0.5 threshold."""
        y = np.asarray(y).flatten()
        predictions = (self.predict(X) >= 0.5).astype(int)
        return float(np.mean(predictions == y))

    def _cost_function(self, Xe, y):
        """Binary cross-entropy for a design matrix that already has the bias column."""
        p = np.clip(sigmoid(Xe @ self.beta), EPSILON, 1 - EPSILON)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class NonLinearLogisticRegression(LogisticRegression):
    """Logistic regression on polynomial terms of exactly two input features.

    Parameters:
        degree (int): Degree of the polynomial feature mapping.
        learning_rate (float): Step size for gradient descent.
        num_iterations (int): Number of gradient descent steps.
    """

    def __init__(self, degree=2, learning_rate=0.01, num_iterations=1000):
        super().__init__(learning_rate, num_iterations)
        self.degree = degree

    def _design_matrix(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != 2:
            raise ValueError("NonLinearLogisticRegression expects exactly two features.")
        return add_bias(map_feature(X[:, 0], X[:, 1], self.degree))
