"""Greedy forward feature selection that maximises the F1 score."""

import numpy as np
from sklearn.model_selection import train_test_split

from .roc_analysis import ROCAnalysis


class ForwardSelection:
    """Forward feature selection driven by the F1 score.

    Starting from no features, each round tries adding every remaining feature,
    keeps the one that gives the highest F1 score on a held-out 20% split, and
    stops when no feature improves the score.

    Parameters:
        X (array-like): Feature matrix.
        y (array-like): Binary target labels.
        model: Any object with ``fit`` and ``predict``. If ``predict`` returns
            probabilities they are thresholded at 0.5.
        test_size (float): Fraction of the data held out to score candidates.
        random_state (int): Seed for the internal train/test split.

    Attributes:
        selected_features (list[int]): Indices of the chosen features, in the order they were added.
        best_cost (float): F1 score of the final selection on the internal test split.
    """

    def __init__(self, X, y, model, test_size=0.2, random_state=100):
        self.X = np.asarray(X)
        self.y = np.asarray(y)
        self.model = model
        self.test_size = test_size
        self.random_state = random_state

        self.selected_features = []
        self.best_cost = -np.inf
        self.X_train, self.X_test, self.y_train, self.y_test = self.create_split(self.X, self.y)

    def create_split(self, X, y):
        """Split the data into training and test parts (80/20 by default)."""
        return train_test_split(X, y, test_size=self.test_size, random_state=self.random_state)

    def train_model_with_features(self, features):
        """Fit the model on the given feature columns and return its F1 score on the test split."""
        self.model.fit(self.X_train[:, features], self.y_train)
        y_pred = np.asarray(self.model.predict(self.X_test[:, features]))
        if np.issubdtype(y_pred.dtype, np.floating):
            y_pred = (y_pred >= 0.5).astype(int)
        return ROCAnalysis(y_pred, self.y_test).f_score()

    def forward_selection(self):
        """Greedily add features while the F1 score keeps improving."""
        remaining = list(range(self.X.shape[1]))
        while remaining:
            scores = {f: self.train_model_with_features(self.selected_features + [f]) for f in remaining}
            best_feature = max(scores, key=scores.get)
            # The first feature is always accepted; later ones must improve the score.
            if self.selected_features and scores[best_feature] <= self.best_cost:
                break
            self.selected_features.append(best_feature)
            remaining.remove(best_feature)
            self.best_cost = scores[best_feature]

    def fit(self):
        """Run forward selection, then refit the model on all data using the selected features."""
        self.forward_selection()
        self.model.fit(self.X[:, self.selected_features], self.y)
        return self

    def predict(self, X_test):
        """Predict with the refitted model, using only the selected features."""
        return self.model.predict(np.asarray(X_test)[:, self.selected_features])
