"""Estimate humidity from other weather readings, using our own ADALINE.

Run with: python 1-humidity-adaline/humidity.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from adaline import Adaline

HERE = Path(__file__).parent
RESULTS = HERE.parent / "results"
TARGET = "Humidity"
NUMBERS = ["Temperature (C)", "Apparent Temperature (C)", "Wind Speed (km/h)",
           "Wind Bearing (degrees)", "Visibility (km)", "Pressure (millibars)"]


def load_weather():
    """Read the hourly data, remove bad rows and sort from oldest to newest."""
    data = pd.read_csv(HERE / "weatherHistory.csv")
    data["time"] = pd.to_datetime(data["Formatted Date"], utc=True)
    data = data.dropna().drop_duplicates("time")
    # Zero pressure or humidity is a broken sensor, not weather
    data = data[(data["Pressure (millibars)"] > 0) & (data[TARGET] > 0)]
    return data.sort_values("time").reset_index(drop=True)


def split_by_time(data, train_share=0.7):
    """Train on the earlier years and test on the later ones.

    A random split would put 2 pm in training and 3 pm of the same day in the test.
    """
    cut = int(len(data) * train_share)
    return data.iloc[:cut], data.iloc[cut:]


def prepare(train, test):
    """Turn both parts into scaled numbers, learning the scale from training rows only."""
    parts = []
    for part in (train, test):
        words = pd.get_dummies(part[["Summary", "Precip Type"]], dtype=float)
        parts.append(pd.concat([part[NUMBERS], words], axis=1))
    # The most common sky and "rain" are the starting point, so their columns are left out.
    # Keeping them would repeat information the bias already holds.
    X_train = parts[0].drop(columns=["Summary_Partly Cloudy", "Precip Type_rain"])
    X_test = parts[1].reindex(columns=X_train.columns, fill_value=0)
    mean, spread = X_train.mean(), X_train.std().replace(0, 1)
    return (X_train - mean) / spread, (X_test - mean) / spread


def score(name, actual, predicted):
    error = np.asarray(actual) - np.asarray(predicted)
    explained = 1 - (error ** 2).sum() / ((actual - actual.mean()) ** 2).sum()
    return {"model": name, "typical_error_points": np.abs(error).mean() * 100,
            "mse": (error ** 2).mean(), "r2": explained}


def chart_learning(model, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    epochs = range(1, model.epochs + 1)
    ax.plot(epochs, model.train_errors, color="#2a78d6", lw=2, label="Training years")
    ax.plot(epochs, model.check_errors, color="#eb6834", lw=2, label="Later years")
    ax.set_yscale("log")
    ax.set_title("ADALINE learns quickly, then levels off", loc="left", fontweight="bold")
    ax.set_xlabel("Passes over the training data")
    ax.set_ylabel("Mean squared error (log scale)")
    ax.grid(axis="y", color="#e1e0d9", lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    train, test = split_by_time(load_weather())
    X_train, X_test = prepare(train, test)
    y_train, y_test = train[TARGET], test[TARGET]

    model = Adaline(rate=0.1, epochs=300).fit(X_train, y_train, X_test, y_test)
    library = LinearRegression().fit(X_train, y_train)
    table = pd.DataFrame([
        score("Always guess the average", y_test, np.full(len(y_test), y_train.mean())),
        score("Our ADALINE", y_test, model.predict(X_test)),
        score("scikit-learn linear regression", y_test, library.predict(X_test)),
    ]).round(4)

    print(f"Trained on {len(train):,} hours ({train.time.min():%Y-%m} to {train.time.max():%Y-%m}), "
          f"tested on {len(test):,} ({test.time.min():%Y-%m} to {test.time.max():%Y-%m})")
    print(table.to_string(index=False))
    table.to_csv(RESULTS / "humidity_scores.csv", index=False)
    chart_learning(model, RESULTS / "humidity_learning.png")


if __name__ == "__main__":
    main()
