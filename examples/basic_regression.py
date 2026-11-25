"""Basic SupRB regression with the C++ backend.

Adapted from ``examples/example_1.py`` of the Python reference implementation
(https://github.com/heidmic/suprb, GPL-3.0). It fits SupRB to the
Higdon & Gramacy & Lee test function, evaluates it with cross-validation,
prints the rules of the final model and round-trips the model through JSON.

Run:  python examples/basic_regression.py
Set SUPRB_EXAMPLES_QUICK=1 for a short smoke-test run.
"""

import os
import tempfile

import numpy as np
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.utils import check_random_state, shuffle

import suprb_cpp
from suprb_cpp import SupRB
from suprb_cpp.optimizer.rule.es import ES1xLambda
from suprb_cpp.optimizer.solution.ga import GeneticAlgorithm

QUICK = os.environ.get("SUPRB_EXAMPLES_QUICK") == "0"
# Short rule discovery for quick runs; delay must stay below n_iter.
QUICK_ES = dict(n_iter=100, delay=10) if QUICK else {}


def load_higdon_gramacy_lee(n_samples=1000, noise=0.0, random_state=None):
    """Piecewise function: sine wave on [0, 10), linear on [10, 20]."""
    rng = check_random_state(random_state)
    X = np.linspace(0, 20, num=n_samples)
    y = np.where(X < 10, np.sin(np.pi * X / 5) + 0.2 * np.cos(4 * np.pi * X / 5), X / 10 - 1)
    y += rng.normal(scale=noise, size=n_samples)
    return shuffle(X.reshape(-1, 1), y, random_state=random_state)


def make_model(random_state):
    return SupRB(
        rule_discovery=ES1xLambda(**QUICK_ES),
        solution_composition=GeneticAlgorithm(n_iter=8 if QUICK else 32),
        n_iter=4 if QUICK else 32,
        n_rules=4,
        verbose=0,
        random_state=random_state,
    )


def print_rules(model):
    """Print the rules of the elitist solution (intervals are in scaled input space)."""
    rules = [r for r, used in zip(model.pool_, model.elitist_.genome) if used]
    print(f"\nElitist uses {len(rules)} of {len(model.pool_)} rules:")
    for r in sorted(rules, key=lambda r: r.bounds[0, 0]):
        lo, hi = r.bounds[0]
        print(f"  x in [{lo:+.3f}, {hi:+.3f}]  ->  y = {r.coef[0]:+.3f} * x {r.intercept:+.3f}"
              f"   (error {r.error:.4f}, experience {r.experience:.0f})")


if __name__ == "__main__":
    random_state = 42
    X, y = load_higdon_gramacy_lee(noise=0.1, random_state=random_state)
    X = MinMaxScaler(feature_range=(-1, 1)).fit_transform(X)
    y = StandardScaler().fit_transform(y.reshape(-1, 1)).ravel()
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=random_state)

    # 1) Cross-validation on the training data, as in the reference example.
    scores = cross_validate(make_model(random_state), X_train, y_train, cv=4,
                            scoring=["r2", "neg_mean_squared_error"])
    print("Cross-validation (4 folds):")
    print(f"  R^2: {scores['test_r2'].mean():.3f} +- {scores['test_r2'].std():.3f}")
    print(f"  MSE: {-scores['test_neg_mean_squared_error'].mean():.4f}")

    # 2) Final model on all training data, evaluated on the held-out test set.
    model = make_model(random_state).fit(X_train, y_train)
    print(f"\nTest R^2: {model.score(X_test, y_test):.3f}  (stopped: {model.stop_reason_})")
    print_rules(model)

    # 3) JSON round trip; the file can also be read by the C++ library.
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "model.json")
        suprb_cpp.json.dump(model, path)
        loaded = suprb_cpp.json.load(path)
    assert np.allclose(loaded.predict(X_test), model.predict(X_test))
    print("\nJSON round trip: predictions identical.")
