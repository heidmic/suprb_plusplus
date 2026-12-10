"""Tests of the sklearn interface of SupRB C++ (run: pytest python/tests)."""

import _thread
import importlib.util
import json
import os
import pickle
import threading
import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import suprb_cpp
from suprb_cpp import SupRB
from suprb_cpp.optimizer.rule.es import ES1xLambda
from suprb_cpp.optimizer.rule.mutation import HalfnormIncrease
from suprb_cpp.optimizer.rule.ns import NoveltySearch
from suprb_cpp.optimizer.rule.ns.novelty_calculation import ProgressiveMinimalCriteria
from suprb_cpp.optimizer.rule.ns.novelty_search_type import MinimalCriteria
from suprb_cpp.optimizer.solution.ga import GeneticAlgorithm
from suprb_cpp.optimizer.solution.ga.crossover import NPoint as GANPoint
from suprb_cpp.optimizer.solution.spea2 import StrengthParetoEvolutionaryAlgorithm2
from suprb_cpp.rule.initialization import MeanInit
from suprb_cpp.solution.fitness import ComplexityEmary, ComplexityWu

HAVE_SUPRB = importlib.util.find_spec("suprb") is not None
# Set by the CI interop job: a missing or unusable reference fails instead of skipping.
REQUIRE_REFERENCE = os.environ.get("SUPRB_REQUIRE_REFERENCE") == "1"


def skip_or_fail(reason):
    if REQUIRE_REFERENCE:
        pytest.fail(f"{reason} (SUPRB_REQUIRE_REFERENCE=1)")
    pytest.skip(reason)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (300, 2))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 + rng.normal(0, 0.05, 300)
    y = (y - y.mean()) / y.std()  # SupRB expects a standardised target (X is in [-1, 1])
    return X, y


def small(**kw):
    params = dict(
        rule_discovery=ES1xLambda(n_iter=200, delay=20),
        solution_composition=GeneticAlgorithm(n_iter=16),
        n_iter=6,
        verbose=0,
        random_state=3,
    )
    params.update(kw)
    return SupRB(**params)


def small_ns_spea2(**kw):
    return small(
        rule_discovery=NoveltySearch(n_iter=3, novelty_calculation=ProgressiveMinimalCriteria(MinimalCriteria())),
        solution_composition=StrengthParetoEvolutionaryAlgorithm2(n_iter=8),
        **kw,
    )


# ---------------------------------------------------------------- sklearn protocol
def test_fit_predict_score(data):
    X, y = data
    m = small().fit(X, y)
    assert m.predict(X).shape == (len(X),)
    assert m.score(X, y) > 0.8
    assert m.n_features_in_ == 2
    assert len(m.pool_) == 6 * 4
    assert m.elitist_.genome.dtype == bool and m.elitist_.genome.shape == (24,)
    assert m.input_space_.shape == (2, 2)
    assert m.pareto_front_ is None


def test_nested_params_clone():
    m = small()
    m.set_params(rule_discovery__mutation__sigma=0.5, solution_composition__crossover__n=2)
    assert m.get_params()["rule_discovery__mutation__sigma"] == 0.5
    c = clone(m)
    assert c.get_params()["rule_discovery__mutation__sigma"] == 0.5
    assert c.rule_discovery is not m.rule_discovery


_REF_KEY = "solution_composition__init__fitness__complexity_reference"


@pytest.mark.parametrize("cls", [ComplexityWu, ComplexityEmary])
@pytest.mark.parametrize("reference", [None, 16])
def test_scalar_complexity_reference(data, cls, reference):
    X, y = data
    # Capacity is 8; the reference is deliberately different. Check every recorded iteration.
    m = small(n_iter=2, n_rules=4).set_params(solution_composition__init__fitness=cls())
    m.set_params(**{_REF_KEY: reference})
    m = clone(m).fit(X, y)
    h = m.history_
    assert not m.is_error_ and np.any(h["complexity"] > 0)
    a = m.solution_composition.init.fitness.alpha
    accuracy = np.exp(-2 * h["error"])
    simplicity = 1 - h["complexity"] / (8 if reference is None else reference)
    expected = (a * accuracy + (1 - a) * simplicity if cls is ComplexityEmary else
                (1 + a**2) * accuracy * simplicity / (a**2 * accuracy + simplicity))
    np.testing.assert_allclose(h["fitness"], 100 * expected, rtol=1e-12)
    text = m.to_json()
    config = json.loads(text)["config"]
    if reference is None:
        assert _REF_KEY not in config
    else:
        assert config[_REF_KEY] == reference
    loaded = suprb_cpp.json.loads(text)
    assert loaded.get_params()[_REF_KEY] == reference
    np.testing.assert_allclose(loaded.predict(X), m.predict(X), atol=1e-12)


@pytest.mark.parametrize("reference", [0, -2, True, 16.0, "16", 2**100, 8])
def test_invalid_complexity_reference_before_fit(data, reference):
    # Including the initial rule, capacity is 9, so 8 is not a valid denominator.
    m = small(n_iter=2, n_rules=4, n_initial_rules=1).set_params(**{_REF_KEY: reference})
    with pytest.raises(ValueError, match="complexity_reference"):
        m.fit(*data)
    assert not hasattr(m, "model_")


def test_default_objects_not_shared():
    a, b = ES1xLambda(), ES1xLambda()
    assert a.mutation is not b.mutation
    a.set_params(mutation__sigma=0.1)
    assert b.mutation.sigma == 1.22


def test_deterministic_and_threads(data):
    X, y = data
    p1 = small(n_jobs=1).fit(X, y).predict(X)
    p2 = small(n_jobs=1).fit(X, y).predict(X)
    p4 = small(n_jobs=4).fit(X, y).predict(X)
    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_array_equal(p1, p4)


def test_pipeline_cv_grid(data):
    X, y = data
    # the recommended pre-processing: X onto [-1, 1], standardised target
    pipe = make_pipeline(
        MinMaxScaler(feature_range=(-1, 1)),
        TransformedTargetRegressor(regressor=small(n_iter=3), transformer=StandardScaler()),
    )
    scores = cross_val_score(pipe, X, y, cv=3)
    assert scores.shape == (3,)
    grid = GridSearchCV(
        small(n_iter=3), {"rule_discovery__mutation__sigma": [0.5, 1.22], "n_rules": [2, 4]}, cv=2, n_jobs=2
    ).fit(X, y)
    assert set(grid.best_params_) == {"rule_discovery__mutation__sigma", "n_rules"}
    assert grid.best_estimator_.predict(X).shape == (len(X),)


def test_pickle(data):
    X, y = data
    m = small().fit(X, y)
    m2 = pickle.loads(pickle.dumps(m))
    np.testing.assert_allclose(m2.predict(X), m.predict(X), rtol=0, atol=1e-12)
    assert len(m2.pool_) == m.elitist_.genome.sum()  # pickled model keeps the elitist's rules
    # unfitted estimator and components pickle as well
    pickle.loads(pickle.dumps(small_ns_spea2()))


def test_cleanup(data):
    X, y = data
    m = small().fit(X, y)
    pred = m.predict(X)
    n = int(m.elitist_.genome.sum())
    m2 = small().fit(X, y, cleanup=True)
    np.testing.assert_allclose(m2.predict(X), pred, atol=1e-12)
    assert len(m2.pool_) == n


def test_rule_views(data):
    X, y = data
    m = small().fit(X, y)
    rules = [r for r, g in zip(m.pool_, m.elitist_.genome) if g]
    assert all(r.matches(X).any() for r in rules)


# ---------------------------------------------------------------- algorithms
def test_ns_spea2(data):
    X, y = data
    m = small_ns_spea2().fit(X, y)
    assert m.score(X, y) > 0.5
    front = m.pareto_front_
    assert front and all(np.shape(s.fitness) == (2,) for s in front)
    assert np.shape(m.elitist_.fitness) == (2,)


def test_paper_density(data):
    # These runs are tiny, so a single seed can land on a poor model by chance.
    # Use the median over a few seeds to check that paper_density works at all.
    X, y = data
    scores = []
    for seed in range(5):
        m = small_ns_spea2(random_state=seed)
        m.set_params(solution_composition__paper_density=True)
        scores.append(m.fit(X, y).score(X, y))
    assert np.median(scores) > 0.5


# ---------------------------------------------------------------- errors
def test_unknown_component():
    class RandomSearch(MeanInit):  # pretend it is a Python-only optimizer
        _suprb_name = "suprb.optimizer.rule.rs.RandomSearch"

    with pytest.raises(ValueError, match="not available in the C\\+\\+ implementation"):
        SupRB(rule_discovery=RandomSearch()).fit(np.zeros((5, 1)), np.zeros(5))


def test_bad_types(data):
    X, y = data
    with pytest.raises(ValueError, match="expected a float"):
        small(rule_discovery=ES1xLambda(mutation=HalfnormIncrease(sigma="x"))).fit(X, y)
    with pytest.raises(ValueError, match="expected a rule mutation"):
        small(rule_discovery=ES1xLambda(mutation=GANPoint())).fit(X, y)
    with pytest.raises(ValueError, match="multi-objective solution fitness"):
        small(solution_composition=StrengthParetoEvolutionaryAlgorithm2(init=GeneticAlgorithm().init)).fit(X, y)
    with pytest.raises(ValueError, match="Ridge"):
        small(rule_discovery=ES1xLambda(init=MeanInit(model=Ridge(solver="sag")))).fit(X, y)
    with pytest.raises(ValueError, match="random_state"):
        small(random_state=np.random.RandomState(0)).fit(X, y)
    with pytest.raises(ValueError, match="logger"):
        small(logger=object()).fit(X, y)


def test_graceful_error(data):
    X, y = data
    bad = small(rule_discovery=ES1xLambda(n_iter=200, delay=20, init=MeanInit(bounds=np.array([[-1.0, 1.0]]))))
    with pytest.warns(UserWarning, match="error has occurred"):
        bad.fit(X, y)  # bounds for 1 feature, data has 2
    assert bad.is_error_
    np.testing.assert_array_equal(bad.predict(X), 0.0)


def test_keyboard_interrupt(data):
    X, y = data
    m = small(rule_discovery=ES1xLambda(n_iter=5000, delay=20), n_iter=10000)
    threading.Timer(0.5, _thread.interrupt_main).start()
    with pytest.raises(KeyboardInterrupt):
        m.fit(X, y)


def test_verbose_goes_to_python_stdout(data, capsys):
    X, y = data
    small(verbose=2, n_iter=2).fit(X, y)
    assert "Statistics" in capsys.readouterr().out


# ---------------------------------------------------------------- JSON / Python interoperability
def test_json_roundtrip(data, tmp_path):
    X, y = data
    m = small_ns_spea2().fit(X, y)
    pred = m.predict(X)
    suprb_cpp.json.dump(m, tmp_path / "m.json")
    m2 = suprb_cpp.json.load(tmp_path / "m.json")
    np.testing.assert_allclose(m2.predict(X), pred, atol=1e-12)
    assert isinstance(m2.rule_discovery, NoveltySearch)
    assert isinstance(m2.solution_composition.init.fitness, suprb_cpp.solution.fitness.NormalizedMOSolutionFitness)


# Baseline only: numeric features, regression, zero default rule and default
# out-of-bounds settings, i.e. a file in the format of suprb.json.dump().
@pytest.mark.parametrize("empty_pool", [False, True])
def test_reference_objects_and_python_load(data, tmp_path, empty_pool):
    if not HAVE_SUPRB:
        skip_or_fail("Python reference package suprb not installed")
    import suprb.json as pj
    from suprb.optimizer.rule.es import ES1xLambda as PES
    from suprb.optimizer.solution.ga import GeneticAlgorithm as PGA

    X, y = data
    m = SupRB(rule_discovery=PES(n_iter=200, delay=20), solution_composition=PGA(n_iter=16), n_iter=6, verbose=0,
              random_state=3).fit(X, y)
    np.testing.assert_array_equal(m.predict(X), small().fit(X, y).predict(X))
    path = tmp_path / "m.json"
    suprb_cpp.json.dump(m, path)
    doc = json.loads(path.read_text())
    assert not {"default_rule", "oob_tolerance", "out_of_bounds"} & doc["config"].keys()
    assert not {"default_rule", "task", "feature_schema"} & doc.keys()
    if empty_pool:  # an elitist without rules: both sides predict 0
        doc["pool"] = []
        path.write_text(json.dumps(doc))
    try:
        ref = pj.load(path)
    except TypeError as e:  # loader bug of suprb before f58e1eb (heidmic/suprb#217)
        skip_or_fail(f"suprb.json.load is broken in this suprb version: {e}")
    expected = suprb_cpp.json.load(path).predict(X)
    if empty_pool:
        np.testing.assert_array_equal(expected, 0.0)
    np.testing.assert_allclose(ref.predict(X), expected, atol=1e-12)
