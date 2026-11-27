"""Compare SupRB (C++ backend) with common scikit-learn regressors.

Adapted from ``examples/compare_sklearn.py`` of the Python reference
implementation (https://github.com/heidmic/suprb, GPL-3.0). Instead of
downloading the Concrete Compressive Strength dataset from OpenML, it uses
the copy shipped in ``examples/concrete.csv`` so it runs offline.

Run:  python examples/compare_sklearn.py
Set SUPRB_EXAMPLES_QUICK=1 for a short smoke-test run.
"""

import os
import time
from pathlib import Path

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from suprb_cpp import SupRB
from suprb_cpp.optimizer.rule import es
from suprb_cpp.optimizer.rule.mutation import HalfnormIncrease
from suprb_cpp.optimizer.solution import ga
from suprb_cpp.rule.fitness import VolumeWu
from suprb_cpp.rule.initialization import MeanInit

QUICK = os.environ.get("SUPRB_EXAMPLES_QUICK") == "1"
# Short rule discovery for quick runs; delay must stay below n_iter.
QUICK_ES = dict(n_iter=100, delay=10) if QUICK else {}
DATA = Path(__file__).with_name("concrete.csv")


def rmse_original(pipe, X, y):
    """RMSE in the original target unit (MPa)."""
    return root_mean_squared_error(y, pipe.predict(X))


def rmse_standardised(pipe, X, y):
    """RMSE in the standardised target space the regressor is trained in.

    Uses the target scaler fitted on the training part of the current fold,
    i.e. RMSE_std = RMSE_MPa / sigma_train (the shift cancels out).
    """
    scaler = pipe[-1].transformer_
    y_std = scaler.transform(y.reshape(-1, 1)).ravel()
    pred_std = scaler.transform(pipe.predict(X).reshape(-1, 1)).ravel()
    return root_mean_squared_error(y_std, pred_std)


def load_concrete(n_samples=None, random_state=None):
    """Concrete: 8 features -> compressive strength (MPa), 1030 samples."""
    data = np.loadtxt(DATA, delimiter=",", skiprows=1)
    rng = np.random.default_rng(random_state)
    data = data[rng.permutation(len(data))[:n_samples]]
    return data[:, :8], data[:, 8]


if __name__ == "__main__":
    random_state = 42
    X, y = load_concrete(n_samples=300 if QUICK else None, random_state=random_state)

    suprb = SupRB(
        rule_discovery=es.ES1xLambda(
            **QUICK_ES,
            operator="&",
            init=MeanInit(fitness=VolumeWu(alpha=0.8)),
            mutation=HalfnormIncrease(sigma=2),
        ),
        solution_composition=ga.GeneticAlgorithm(
            n_iter=8 if QUICK else 128,
            crossover=ga.crossover.Uniform(),
            selection=ga.selection.Tournament(),
            mutation=ga.mutation.BitFlips(),
        ),
        n_iter=4 if QUICK else 32,
        n_rules=4,
        verbose=0,
        random_state=random_state,
    )
    models = {
        "LinearRegression": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(random_state=random_state),
        "RandomForest": RandomForestRegressor(n_estimators=20 if QUICK else 100, random_state=random_state),
        "GradientBoosting": GradientBoostingRegressor(random_state=random_state),
        "KNeighbors": KNeighborsRegressor(),
        "SupRB": suprb,
    }

    # The scaler sits inside the pipeline so each fold is scaled on its own
    # training part only (the reference scales once up front).
    cv = KFold(n_splits=4, shuffle=True, random_state=random_state)
    header = f"{'model':<18} {'RMSE [MPa]':>10} {'std':>8} {'RMSE [std]':>11} {'std':>8} {'time [s]':>9}"
    print(header)
    print("-" * len(header))
    for name, model in models.items():
        pipe = make_pipeline(
            MinMaxScaler(feature_range=(-1, 1)),
            TransformedTargetRegressor(regressor=model, transformer=StandardScaler()),
        )
        # wall-clock time of the whole cross-validated pipeline (all folds:
        # scaling, fitting, prediction and scoring)
        start = time.perf_counter()
        scores = cross_validate(pipe, X, y, cv=cv, scoring={"orig": rmse_original, "std": rmse_standardised})
        elapsed = time.perf_counter() - start
        orig, sd = scores["test_orig"], scores["test_std"]
        print(f"{name:<18} {orig.mean():>10.4f} {orig.std():>8.4f} {sd.mean():>11.4f} {sd.std():>8.4f} {elapsed:>9.2f}")