"""Linear and polynomial regression, solved two ways:

* ``RegressionModelNormalEquation``: closed-form solution of the normal equation.
* ``RegressionModelGradientDescent``: iterative batch gradient descent.

Both use mean squared error (MSE) as the cost function.
"""

import numpy as np

from .base import MachineLearningModel


def polynomial_features(X, degree):
    """Expand every input feature into its powers 1..degree.

    For features [x1, x2] and degree 2 the result is [x1, x2, x1^2, x2^2].
    (Interaction terms such as x1*x2 are not added.)

    Parameters:
        X (array-like): Features, shape (n_samples,) or (n_samples, n_features).
        degree (int): Highest power to include (1 returns X unchanged).

    Returns:
        np.ndarray: Shape (n_samples, n_features * degree).
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return np.hstack([X ** d for d in range(1, degree + 1)])


def add_bias(X):
    """Prepend a column of ones so the first coefficient acts as the intercept."""
    return np.c_[np.ones((X.shape[0], 1)), X]


def mse(Xe, y, beta):
    """Mean squared error of the linear model ``Xe @ beta`` against ``y``."""
    residuals = Xe @ beta - y
    return float(np.mean(residuals ** 2))


class _PolynomialRegression(MachineLearningModel):
    """Shared prediction and evaluation logic for the two regression models."""

    def __init__(self, degree):
        self.degree = degree
        self.beta = None
        self.cost_history = []

    def _design_matrix(self, X):
        return add_bias(polynomial_features(X, self.degree))

    def predict(self, X):
        """Predict target values.

        Parameters:
            X (array-like): Features, shape (n_samples,) or (n_samples, n_features).

        Returns:
            np.ndarray: Predictions, shape (n_samples,).
        """
        return (self._design_matrix(X) @ self.beta).flatten()

    def evaluate(self, X, y):
        """Mean squared error on the given data.

        Parameters:
            X (array-like): Features.
            y (array-like): True target values.

        Returns:
            float: MSE.
        """
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        return mse(self._design_matrix(X), y, self.beta)


class RegressionModelNormalEquation(_PolynomialRegression):
    """Polynomial regression fitted in closed form with the normal equation.

    beta = (X^T X)^-1 X^T y

    Parameters:
        degree (int): Degree of the polynomial (1 gives ordinary linear regression).
    """

    def fit(self, X, y):
        """Solve the normal equation for ``beta``.

        The cost of the solution (MSE on the training data) is stored as the
        single entry of ``cost_history``.
        """
        Xe = self._design_matrix(X)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        # Solving (X^T X) beta = X^T y gives the same result as inverting X^T X,
        # but is faster and numerically more stable.
        self.beta = np.linalg.solve(Xe.T @ Xe, Xe.T @ y)
        self.cost_history = [mse(Xe, y, self.beta)]
        return self


class RegressionModelGradientDescent(_PolynomialRegression):
    """Polynomial regression fitted with batch gradient descent.

    Parameters:
        degree (int): Degree of the polynomial.
        learning_rate (float): Step size for each update.
        num_iterations (int): Number of gradient descent steps.
    """

    def __init__(self, degree, learning_rate=0.01, num_iterations=1000):
        super().__init__(degree)
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations

    def fit(self, X, y):
        """Run gradient descent starting from beta = 0.

        The MSE after every iteration is appended to ``cost_history``.
        """
        Xe = self._design_matrix(X)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        n = Xe.shape[0]

        self.beta = np.zeros((Xe.shape[1], 1))
        self.cost_history = []
        for _ in range(self.num_iterations):
            gradient = Xe.T @ (Xe @ self.beta - y) / n
            self.beta -= self.learning_rate * gradient
            self.cost_history.append(mse(Xe, y, self.beta))
        return self
