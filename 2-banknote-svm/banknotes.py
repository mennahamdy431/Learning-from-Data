"""Detect forged banknotes, and show what "hard" and "soft" margins change.

Run with: python 2-banknote-svm/banknotes.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).parent
RESULTS = HERE.parent / "results"
# Four measurements taken from a photo of each note
FEATURES = ["variance", "skewness", "curtosis", "entropy"]
# C is the price of a mistake: a high price gives a hard margin, a low price a soft one
MARGINS = {"Very soft margin": 0.01, "Soft margin": 1, "Almost hard margin": 100}


def load_notes():
    """Read the notes. Repeated rows are removed so that none is in both training and test."""
    data = pd.read_csv(HERE / "banknotes.csv", header=None, names=FEATURES + ["forged"])
    return data.drop_duplicates().reset_index(drop=True)


def build_model(C=1, kernel="linear"):
    """Scaling is inside the model, so it only ever learns from training rows."""
    return make_pipeline(StandardScaler(), SVC(C=C, kernel=kernel))


def evaluate(name, model, X, y):
    """Predict each note with a model that was trained without it (5 folds)."""
    folds = StratifiedKFold(5, shuffle=True, random_state=1)
    predicted = cross_val_predict(model, X, y, cv=folds)
    genuine_ok, false_alarms, missed, caught = confusion_matrix(y, predicted).ravel()
    support = model.fit(X, y).named_steps["svc"].n_support_.sum()
    return {"model": name, "accuracy": (genuine_ok + caught) / len(y),
            "forged_missed": missed, "genuine_flagged": false_alarms,
            "support_vectors": support}


def chart_margins(data, path):
    """Two measurements only, so that the line and its margin can be drawn."""
    X, y = StandardScaler().fit_transform(data[FEATURES[:2]]), data["forged"].to_numpy()
    X, _, y, _ = train_test_split(X, y, train_size=250, stratify=y, random_state=3)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    grid_x, grid_y = np.meshgrid(np.linspace(-2.8, 2.8, 200), np.linspace(-2.8, 2.4, 200))
    for ax, (title, C) in zip(axes, [("Soft: wide margin, C = 0.01", 0.01),
                                     ("Almost hard: narrow margin, C = 100", 100)]):
        model = SVC(kernel="linear", C=C).fit(X, y)
        distance = model.decision_function(np.c_[grid_x.ravel(), grid_y.ravel()])
        ax.contour(grid_x, grid_y, distance.reshape(grid_x.shape), levels=[-1, 0, 1],
                   colors="#52514e", linestyles=["--", "-", "--"], linewidths=[1, 2, 1])
        for label, name, color, marker in [(0, "Genuine", "#2a78d6", "o"),
                                           (1, "Forged", "#eb6834", "^")]:
            ax.scatter(*X[y == label].T, color=color, marker=marker, s=26, alpha=0.8,
                       edgecolor="white", linewidth=0.5, label=name)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
        ax.set_xlabel("Variance (scaled)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Skewness (scaled)")
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    data = load_notes()
    X, y = data[FEATURES], data["forged"]
    rows = [evaluate(f"{name} (C = {C})", build_model(C), X, y) for name, C in MARGINS.items()]
    rows.append(evaluate("Curved boundary (RBF, C = 1)", build_model(1, "rbf"), X, y))
    table = pd.DataFrame(rows).round(4)
    print(f"{len(data):,} notes, {y.sum()} of them forged")
    print(table.to_string(index=False))
    table.to_csv(RESULTS / "banknote_scores.csv", index=False)
    chart_margins(data, RESULTS / "banknote_margins.png")


if __name__ == "__main__":
    main()
