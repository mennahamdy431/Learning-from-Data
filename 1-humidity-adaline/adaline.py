"""ADALINE (adaptive linear neuron), written with NumPy only.

The model multiplies every input by a weight and adds a bias. Training moves the
weights a small step at a time in the direction that lowers the average squared error.
"""
import numpy as np


class Adaline:
    def __init__(self, rate=0.1, epochs=100, seed=1):
        self.rate = rate        # size of each step
        self.epochs = epochs    # number of passes over the training data
        self.seed = seed

    def fit(self, X, y, X_check=None, y_check=None):
        """Learn from X and y. The optional check set is only measured, never learned from."""
        X, y = np.asarray(X, float), np.asarray(y, float)
        random = np.random.default_rng(self.seed)
        self.weights = random.normal(0, 0.01, X.shape[1])
        self.bias = 0.0
        self.train_errors, self.check_errors = [], []

        for _ in range(self.epochs):
            error = y - self.predict(X)
            # Dividing by the number of rows keeps the step size independent of the data size
            self.weights += self.rate * X.T @ error / len(y)
            self.bias += self.rate * error.mean()
            self.train_errors.append(mean_squared_error(y, self.predict(X)))
            if X_check is not None:
                self.check_errors.append(mean_squared_error(y_check, self.predict(X_check)))
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.weights + self.bias


def mean_squared_error(actual, predicted):
    return float(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2))
