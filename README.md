# ML algorithms from scratch

Machine learning libraries such as scikit-learn let you train a model in one line, and that line hides how the model actually learns. This project rebuilds several classic models **using only NumPy**, straight from their mathematical definitions, and then uses them to answer practical questions on real datasets:

- Why does feature scaling matter for gradient descent?
- How do you choose model complexity without fooling yourself?
- When does a curved decision boundary beat a straight one?
- Does removing features always make a classifier better?

The repository contains a small Python package with the implementations (`mlscratch`), a Jupyter notebook that runs five experiments with plots and some notes, and unit tests that check the from-scratch code against NumPy and scikit-learn.

Start with the [results summary](#results-at-a-glance) below, then open [`notebooks/experiments.ipynb`](notebooks/experiments.ipynb). 

## Results at a glance

| # | Question | Dataset | Finding |
|---|---|---|---|
| 1 | Do the closed-form solution and gradient descent give the same model, and does feature scaling matter? | Boston housing: 506 towns, predicting median house price | With scaled features, gradient descent matches the exact solution (typical error ≈ $6,300). On unscaled features it slows to a crawl and stays at a worse solution. |
| 2 | Can testing on held-out data find the right model complexity? | Synthetic data from a known cubic curve | Training error keeps falling as the polynomial degree rises, so it can't choose. Averaging the test error over 30 random splits picks degree 3, the true answer. |
| 3 | Does a curved decision boundary help? | Banknote images: 1,372 genuine and forged notes | A little: validation accuracy goes from 91.3% (straight line) to 92.0% (curve). |
| 4 | Does keeping only the "best" features improve a medical classifier? | Heart disease: 303 patients, 13 clinical measurements | No. Forward selection keeps 6 features, but the model with all 13 scores higher (F1 0.89 vs 0.85). |
| 5 | Which neural network settings work best for recognising handwritten digits? | 1,797 images of digits (8×8 pixels) | The best of 336 configurations reaches 97.8% accuracy on unseen digits (8 mistakes out of 360). |

Parts 1–4 use only the from-scratch models. Part 5 uses scikit-learn's neural network as a comparison point.

## What's implemented

Every model follows the same interface: `fit(X, y)` to train, `predict(X)` to make predictions, and `evaluate(X, y)` to score.

**Regression** (predicting a number), in [`mlscratch/regression.py`](mlscratch/regression.py):

- `RegressionModelNormalEquation` finds the best-fitting line or curve in one step by solving the *normal equation*, $\beta = (X^TX)^{-1}X^Ty$. It's exact, but it gets expensive when there are many features.
- `RegressionModelGradientDescent` reaches the same answer step by step. It repeatedly nudges the coefficients in the direction that reduces the error, and records the error after every step so you can watch it learn. This is the same idea used to train neural networks.
- Both support polynomial features of any degree, so they can fit curves as well as straight lines.

**Classification** (predicting yes/no), in [`mlscratch/logistic.py`](mlscratch/logistic.py):

- `LogisticRegression` predicts the probability that a sample belongs to class 1 and is trained with gradient descent. Its decision boundary is a straight line (or a flat plane).
- `NonLinearLogisticRegression` first expands two input features into polynomial terms ($x_1, x_2, x_1^2, x_1x_2, x_2^2, \dots$). That lets the same algorithm learn curved decision boundaries.

**Evaluation and model selection:**

- `ROCAnalysis` ([`roc_analysis.py`](mlscratch/roc_analysis.py)) counts correct and incorrect predictions and computes the standard metrics:
  - **recall**: how many of the real positives were caught
  - **false positive rate**: how many negatives were wrongly flagged
  - **precision**: how many flagged cases were real
  - **F1 score**: a balance of precision and recall
- `ForwardSelection` ([`forward_selection.py`](mlscratch/forward_selection.py)) starts with no features and adds them one at a time. In each round it keeps the feature that improves the F1 score most, and it stops when no remaining feature helps.

The [tests](tests/test_models.py) check that these implementations match established tools:
- the normal equation against NumPy's least-squares solver
- gradient descent against the normal equation
- logistic regression against scikit-learn
- the metrics against `sklearn.metrics`

## The experiments in more detail

### 1. Closed-form solution vs gradient descent

**Setup:** predict the median house price in Boston-area towns from two features: the share of land used by industry, and the average number of rooms per home. Fit the model with the normal equation, then with gradient descent, using the same learning rate on raw and on scaled (normalized) features.

**Result:** the normal equation gives a mean squared error of 39.15, which means predictions are typically off by about $6,300. On raw features, gradient descent drops quickly at first and then flattens out around 43.8, where it barely moves. The two features have very different ranges, so one of them dominates every update step. After scaling, gradient descent steadily approaches the exact solution. With a learning rate of 0.01, 500 steps are enough to get within 1% of it.

**Takeaway:** scale your features before using gradient descent.

![Gradient descent with and without normalization](images/gradient_descent_normalization.png)

### 2. Choosing a polynomial degree

**Setup:** 300 noisy points are generated from a known cubic curve ([generator script](scripts/make_polynomial_data.py)), so the correct degree, 3, is known in advance. Fit polynomials of degree 1 to 6 and try to identify the right one without looking at the answer.

**Result:** degrees 1–2 clearly miss the shape. Degrees 3–6 look almost the same, and the training error keeps creeping down as the degree increases, so the training error alone would always favour the most complex model. Instead, the data is split 30 times into 80% for training and 20% for testing, and the test error is averaged for each degree. Degree 3 has the lowest average. In individual splits, though, degree 5 or 6 often "won" (18 of 30 times).

**Takeaway:** judge models on data they haven't seen, and average over several splits, because one split can mislead you.

![Polynomial fits for degrees 1 to 6](images/polynomial_degrees.png)

### 3. Straight vs curved decision boundary

**Setup:** classify banknotes as genuine or forged using two statistics computed from an image of each note. Compare plain logistic regression with the polynomial version (degree 2). Both are trained on 80% of the notes and checked on the remaining 20%.

**Result:** both models converge smoothly. The curved model reaches a lower training cost and a slightly higher validation accuracy (92.0% vs 91.3%).

**Takeaway:** extra flexibility helps a little here, because the two classes are already mostly separable by a straight line.

![Cost over iterations for both logistic models](images/logistic_cost.png)

### 4. Feature selection for heart disease prediction

**Setup:** predict whether a patient has heart disease from 13 clinical measurements, such as chest pain type, blood pressure and exercise test results. Run forward selection with the from-scratch logistic regression, then compare the selected-feature model with an all-feature model on held-out patients.

**Result:** forward selection keeps six features: thalassemia test result, exercise-induced ST depression, resting ECG, chest pain type, resting blood pressure and sex. On the held-out patients, though, the model with all 13 features does better on every metric. It catches more of the patients who are sick (recall 0.91 vs 0.88), raises fewer false alarms (false positive rate 0.14 vs 0.21) and has a higher F1 (0.89 vs 0.85).

**Takeaway:** fewer features give a simpler model, but not automatically a better one. The selection was also tuned on a single small split, so it may have picked up on noise.

### 5. Neural network for handwritten digits

**Setup:** use scikit-learn's `MLPClassifier` (a basic neural network) to recognise the digits 0–9 from small 8×8 images. A grid search tries 336 combinations of:
- network size and depth
- activation function
- regularization strength
- optimizer
- learning-rate schedule

Each combination is scored with 5-fold cross-validation, which means training and checking it five times on different parts of the data.

**Result:** the best network has two hidden layers of 100 neurons, tanh activation, fairly strong regularization (alpha = 1) and the Adam optimizer. It averages 98.05% in cross-validation and reaches 97.78% on test images it never saw. Its few mistakes are mostly between digits that look alike, such as 5 vs 6 or 9, and 8 vs 1 or 5.

![Confusion matrix of the best MLP](images/confusion_matrix.png)

## Running it yourself

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Leewankenobi/ml-algorithms-from-scratch.git
cd ml-algorithms-from-scratch
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest                           # run the tests (a few seconds)
jupyter notebook notebooks/experiments.ipynb
```

All random splits are seeded, so re-running the notebook reproduces the numbers above. Part 5 (the grid search) takes several minutes. Everything else runs in seconds.

The models can also be used on their own:

```python
from mlscratch import RegressionModelNormalEquation, LogisticRegression

reg = RegressionModelNormalEquation(degree=3).fit(X, y)
print(reg.evaluate(X, y))        # mean squared error

clf = LogisticRegression(learning_rate=0.1, num_iterations=1000).fit(X, labels)
probabilities = clf.predict(X)   # probability of class 1 for each sample
print(clf.evaluate(X, labels))   # accuracy
```

## Project structure

```
ml-algorithms-from-scratch/
├── mlscratch/                  # the from-scratch implementations
│   ├── base.py                 # shared fit / predict / evaluate interface
│   ├── regression.py           # normal equation + gradient descent
│   ├── logistic.py             # linear + non-linear logistic regression
│   ├── roc_analysis.py         # recall, false positive rate, precision, F-score
│   └── forward_selection.py    # greedy forward feature selection
├── notebooks/
│   └── experiments.ipynb       # the five experiments, with outputs and discussion
├── datasets/                   # data files, with sources and licenses
├── scripts/
│   └── make_polynomial_data.py # regenerates the synthetic dataset
├── tests/
│   └── test_models.py          # checks against NumPy / scikit-learn
└── images/                     # figures used in this README
```

## Datasets

| Dataset | Source | License |
|---|---|---|
| Banknote authentication | [UCI ML Repository](https://doi.org/10.24432/C55P57) (Lohweg, 2012) | CC BY 4.0 |
| Heart disease (Cleveland) | [UCI ML Repository](https://doi.org/10.24432/C52P4X) (Janosi et al., 1989) | CC BY 4.0 |
| Handwritten digits | [UCI ML Repository](https://doi.org/10.24432/C50P49) (Alpaydin & Kaynak, 1998), loaded via `sklearn.datasets.load_digits` | CC BY 4.0 |
| Boston housing (two features and price only) | Harrison & Rubinfeld (1978), via [StatLib](http://lib.stat.cmu.edu/datasets/boston) | No license stated by the source |
| Synthetic polynomial | Generated by this repository | Same as the code (all rights reserved) |

See [`datasets/README.md`](datasets/README.md) for full citations and notes on each file.

## Background

This project started as coursework for *Introduction to Machine Learning* (2DV516) at Linnaeus University. It has since been restructured into a package, tested and documented as a standalone project.

## License

Copyright © 2026 Leah Zerezghi. All rights reserved.

You're welcome to read the code and learn from it, but please don't copy, reuse or redistribute it without my permission. If you're taking 2DV516 yourself, don't submit any of it as your own work.

The datasets keep their original licenses (see above).
