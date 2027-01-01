"""Run with: python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path[:0] = [str(ROOT / "1-humidity-adaline"), str(ROOT / "2-banknote-svm")]
from adaline import Adaline, mean_squared_error
from banknotes import FEATURES, build_model, load_notes
from humidity import TARGET, load_weather, prepare, split_by_time


class AdalineTest(unittest.TestCase):
    def setUp(self):
        self.X = np.random.default_rng(0).normal(size=(500, 2))
        self.y = 3 * self.X[:, 0] - 2 * self.X[:, 1] + 5

    def test_finds_a_known_rule(self):
        model = Adaline(rate=0.1, epochs=300).fit(self.X, self.y)
        np.testing.assert_allclose(model.weights, [3, -2], atol=1e-3)
        self.assertAlmostEqual(model.bias, 5, places=3)

    def test_error_never_rises_while_training(self):
        errors = Adaline(rate=0.1, epochs=100).fit(self.X, self.y).train_errors
        self.assertTrue(all(later <= earlier for earlier, later in zip(errors, errors[1:])))

    def test_mean_squared_error(self):
        self.assertEqual(mean_squared_error([1, 2], [1, 4]), 2)


class WeatherTest(unittest.TestCase):
    def test_test_hours_come_after_training_hours(self):
        train, test = split_by_time(load_weather())
        self.assertLess(train.time.max(), test.time.min())
        X_train, X_test = prepare(train, test)
        self.assertNotIn(TARGET, X_train)
        self.assertEqual(list(X_train), list(X_test))


class BanknoteTest(unittest.TestCase):
    def test_no_note_is_repeated(self):
        data = load_notes()
        self.assertEqual(len(data), 1348)
        self.assertFalse(data.duplicated().any())

    def test_softer_margin_uses_more_support_vectors(self):
        data = load_notes()
        counts = [build_model(C).fit(data[FEATURES], data["forged"])["svc"].n_support_.sum()
                  for C in (0.01, 1, 100)]
        self.assertGreater(counts[0], counts[1])
        self.assertGreater(counts[1], counts[2])


if __name__ == "__main__":
    unittest.main()
