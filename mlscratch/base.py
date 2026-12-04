"""Common interface shared by every model in the package."""

from abc import ABC, abstractmethod


class MachineLearningModel(ABC):
    """Abstract base class for the models in this package.

    Every model is trained with ``fit``, used with ``predict`` and scored
    with ``evaluate``. Iterative models also keep a ``cost_history`` list
    with the value of the cost function after each training step.
    """

    @abstractmethod
    def fit(self, X, y):
        """Train the model.

        Parameters:
            X (array-like): Training features, shape (n_samples, n_features).
            y (array-like): Training targets, shape (n_samples,).
        """

    @abstractmethod
    def predict(self, X):
        """Predict outputs for new data.

        Parameters:
            X (array-like): Features, shape (n_samples, n_features).

        Returns:
            np.ndarray: Predictions, shape (n_samples,).
        """

    @abstractmethod
    def evaluate(self, X, y):
        """Score the model on labelled data.

        Parameters:
            X (array-like): Features.
            y (array-like): True targets.

        Returns:
            float: The model's evaluation score.
        """
