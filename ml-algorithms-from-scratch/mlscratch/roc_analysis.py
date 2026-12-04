"""Confusion-matrix based metrics for binary classifiers."""

import numpy as np


class ROCAnalysis:
    """Counts true/false positives/negatives and derives metrics from them.

    Parameters:
        y_predicted (array-like): Predicted labels (0 or 1).
        y_true (array-like): True labels (0 or 1).

    Attributes:
        tp, tn, fp, fn (int): Confusion-matrix counts.
    """

    def __init__(self, y_predicted, y_true):
        self.y_pred = np.asarray(y_predicted).flatten()
        self.y_true = np.asarray(y_true).flatten()
        if self.y_pred.shape != self.y_true.shape:
            raise ValueError("y_predicted and y_true must have the same length.")

        self.tp = int(np.sum((self.y_pred == 1) & (self.y_true == 1)))
        self.tn = int(np.sum((self.y_pred == 0) & (self.y_true == 0)))
        self.fp = int(np.sum((self.y_pred == 1) & (self.y_true == 0)))
        self.fn = int(np.sum((self.y_pred == 0) & (self.y_true == 1)))

    @staticmethod
    def _ratio(numerator, denominator):
        return numerator / denominator if denominator else 0.0

    def tp_rate(self):
        """True positive rate (sensitivity, recall): TP / (TP + FN)."""
        return self._ratio(self.tp, self.tp + self.fn)

    def fp_rate(self):
        """False positive rate: FP / (FP + TN)."""
        return self._ratio(self.fp, self.fp + self.tn)

    def precision(self):
        """Precision: TP / (TP + FP)."""
        return self._ratio(self.tp, self.tp + self.fp)

    def f_score(self, beta=1):
        """F-beta score, the weighted harmonic mean of precision and recall.

        Parameters:
            beta (float): Weight of recall relative to precision (1 gives the F1 score).
        """
        precision, recall = self.precision(), self.tp_rate()
        b2 = beta ** 2
        return self._ratio((1 + b2) * precision * recall, b2 * precision + recall)
