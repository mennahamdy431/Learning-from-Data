# Learning from Data

Two small machine learning projects: estimating humidity with a model written from scratch, and detecting forged banknotes.

They began as coursework in 2022. **This version is a 2027 rewrite** with fairer testing and corrected mistakes.

| Project | Question | Result on data the model had not seen |
| --- | --- | --- |
| [1. Humidity](1-humidity-adaline) | Can other weather readings tell us the humidity? | Typically off by 10 points, against 16 for always guessing the average |
| [2. Banknotes](2-banknote-svm) | Is this banknote forged? | 99.3% correct with a soft margin, 1 forged note missed out of 610 |

## 1. Humidity with ADALINE

ADALINE is one of the oldest learning models: a weight for each input, adjusted a little after every pass over the data. Here it is written with NumPy only, in [`adaline.py`](1-humidity-adaline/adaline.py).

It learns from 66,221 hours (2005 to 2013) and is tested on the 28,381 hours after them.

| Model | Typical error | Share of variation explained (R²) |
| --- | --- | --- |
| Always guess the average | 16.0 points | -0.01 |
| **Our ADALINE** | **10.1 points** | **0.54** |
| scikit-learn linear regression | 10.1 points | 0.55 |

Our version almost matches the library, which is a good sign that it is written correctly. The error that remains shows that a straight-line model is too simple for humidity.

![ADALINE error after each pass](results/humidity_learning.png)

## 2. Forged banknotes with SVM

A support vector machine draws a boundary between two groups and keeps the widest gap it can. The setting `C` is the price of a mistake. A low price gives a soft margin, and a high price gives an almost hard one.

Each of the 1,348 notes is predicted by a model that was trained without it.

| Model | Correct | Forged notes missed | Genuine notes flagged | Support vectors |
| --- | --- | --- | --- | --- |
| Very soft (C = 0.01) | 98.8% | 3 | 13 | 457 |
| Soft (C = 1) | 99.3% | 1 | 9 | 52 |
| Almost hard (C = 100) | 99.6% | 2 | 4 | 19 |
| Curved boundary (RBF) | 99.9% | 0 | 2 | 85 |

Support vectors are the notes that decide where the boundary goes. A softer margin is wider, so more notes take part. The differences in accuracy are only a few notes, so they do not prove that one setting is best.

![Soft and hard margins](results/banknote_margins.png)

The chart uses two of the four measurements so that it can be drawn, which is why the groups overlap here.

## Run it

Tested with Python 3.11.

```
pip install -r requirements.txt
python 1-humidity-adaline/humidity.py
python 2-banknote-svm/banknotes.py
python -m unittest discover tests
```

## What was corrected in 2027

- **Hard and soft margins:** both original notebooks used the same setting (`C = 1`), so they did not compare anything.
- **Humidity test:** hours were split at random, so the model could train on 2 pm and be tested on 3 pm of the same day. Now it is tested on later years.
- **Bad readings:** rows with zero air pressure or zero humidity are broken sensors and are now removed.
- **Training:** the original trained 50 models from the beginning to draw one chart. Now one model records its error after each pass.
- **Repeated notes:** 24 repeated rows could land in both training and test. They are removed.

## Data

- `weatherHistory.csv`: hourly weather, 2006 to 2016
- `banknotes.csv`: the UCI Banknote Authentication data, four measurements from a photo of each note

The original code and report are in [`original_2022`](original_2022).
