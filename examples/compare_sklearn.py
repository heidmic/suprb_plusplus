"""Compare SupRB (C++ backend) with common scikit-learn regressors.

Adapted from ``examples/compare_sklearn.py`` of the Python reference
implementation (https://github.com/heidmic/suprb, GPL-3.0). Instead of
downloading the Concrete dataset from OpenML, it uses the Combined Cycle
Power Plant data shipped in ``examples/ccpp.csv`` so it runs offline.

Run:  python examples/compare_sklearn.py
Set SUPRB_EXAMPLES_QUICK=1 for a short smoke-test run.
"""

import os
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeRegressor

from suprb_cpp import SupRB
from suprb_cpp.optimizer.rule import es
from suprb_cpp.optimizer.rule.mutation import HalfnormIncrease
from suprb_cpp.optimizer.solution import ga
from suprb_cpp.rule.fitness import VolumeWu
from suprb_cpp.rule.initialization import MeanInit

QUICK = os.environ.get("SUPRB_EXAMPLES_QUICK") == "0"
# Short rule discovery for quick runs; delay must stay below n_iter.
QUICK_ES = dict(n_iter=100, delay=10) if QUICK else {}
DATA = Path(__file__).with_name("concrete.csv")


def load_concrete(n_samples=None, random_state=None):
    """Concrete: 8 features -> compressive strength."""
    data = np.loadtxt(DATA, delimiter=",", skiprows=1)
    rng = np.random.default_rng(random_state)
    data = data[rng.permutation(len(data))[:n_samples]]
    return data[:, :8], data[:, 8]


if __name__ == "__main__":
    random_state = 42
    X, y = load_concrete(n_samples=300 if QUICK else 2000, random_state=random_state)
    y = (y - y.mean()) / y.std()  # standardised target, as in the reference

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
    print(f"{'model':<18} {'RMSE mean':>10} {'RMSE std':>10}")
    for name, model in models.items():
        pipe = make_pipeline(MinMaxScaler(feature_range=(-1, 1)), model)
        rmse = -cross_val_score(pipe, X, y, cv=cv, scoring="neg_root_mean_squared_error")
        print(f"{name:<18} {rmse.mean():>10.4f} {rmse.std():>10.4f}")
