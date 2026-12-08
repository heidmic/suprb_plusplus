"""Random search baseline, uninformed rule initialisations, ES archive_best and
evaluation counters in the Python interface (run: pytest python/tests)."""

import json

import numpy as np
import pytest
from sklearn.base import clone

import suprb_cpp
from suprb_cpp import SupRB
from suprb_cpp.optimizer.rule.es import ES1xLambda
from suprb_cpp.optimizer.rule.ns import NoveltySearch
from suprb_cpp.optimizer.rule.rs import RandomSearch
from suprb_cpp.optimizer.solution.ga import GeneticAlgorithm
from suprb_cpp.rule.initialization import TargetVolumeInit, UniformOffsetInit

N_RULES = 4


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    X = rng.uniform(-1, 1, (200, 3))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 - 0.5 * X[:, 2]
    y = (y - y.mean()) / y.std()
    return X, y


@pytest.fixture(scope="module")
def cat_data():
    rng = np.random.default_rng(5)
    x0 = rng.uniform(-1, 1, 300)
    c = rng.integers(0, 5, 300).astype(float)
    X = np.column_stack([x0, c])
    y = np.sin(3 * x0) + np.array([1.0, -1.0, 0.5, 0.0, 2.0])[c.astype(int)]
    return X, (y - y.mean()) / y.std()


def small(rd, **kw):
    params = dict(rule_discovery=rd, solution_composition=GeneticAlgorithm(n_iter=8), n_iter=3,
                  n_rules=N_RULES, verbose=0, random_state=11)
    params.update(kw)
    return SupRB(**params)


# ---------------------------------------------------------------- RandomSearch
@pytest.mark.parametrize("selection", ["fitness", "novelty"])
@pytest.mark.parametrize("init", [TargetVolumeInit, UniformOffsetInit])
def test_random_search_fits_and_counts_evaluations(data, selection, init):
    X, y = data
    m = small(RandomSearch(n_candidates=50, final_selection=selection, init=init()), n_initial_rules=3).fit(X, y)
    assert m.stop_reason_ == "completed" and len(m.pool_) > 0
    h = m.history_
    np.testing.assert_array_equal(h["rd_evaluations"], N_RULES * 50)  # every candidate is one Rule.fit
    assert m.initial_rules_evaluations_ == 3 * 50
    assert np.all(h["rules_accepted"] <= N_RULES)
    assert m.score(X, y) > 0.0


@pytest.mark.parametrize("selection", ["fitness", "novelty"])
def test_random_search_reproducible_and_independent_of_n_jobs(data, selection):
    X, y = data
    preds = [small(RandomSearch(n_candidates=40, final_selection=selection, n_jobs=j)).fit(X, y).predict(X)
             for j in (1, 1, 3)]
    np.testing.assert_array_equal(preds[0], preds[1])
    np.testing.assert_array_equal(preds[0], preds[2])


def test_random_search_novelty_never_adds_duplicate_match_sets(data):
    X, y = data
    m = small(RandomSearch(n_candidates=60, final_selection="novelty"), n_iter=4).fit(X, y)
    sets = [tuple(r.matches(X)) for r in m.pool_]
    assert len(sets) == len(set(sets))


def test_random_search_parameter_validation(data):
    X, y = data
    for bad in (dict(final_selection="pareto"), dict(n_candidates=0)):
        with pytest.raises(ValueError, match="final_selection|n_candidates"):
            small(RandomSearch(**bad)).fit(X, y)


def test_random_search_params_clone_and_json(data):
    X, y = data
    m = small(RandomSearch(n_candidates=30, final_selection="novelty"))
    assert m.get_params()["rule_discovery__n_candidates"] == 30
    m.set_params(rule_discovery__n_candidates=25)
    c = clone(m)
    assert c.get_params()["rule_discovery__n_candidates"] == 25
    assert c.get_params()["rule_discovery__final_selection"] == "novelty"
    c.fit(X, y)
    cfg = json.loads(c.to_json())["config"]
    assert cfg["rule_discovery"] == "class:suprb_cpp.optimizer.rule.rs.RandomSearch"
    assert cfg["rule_discovery__n_candidates"] == 25
    assert cfg["rule_discovery__init"] == "class:suprb_cpp.rule.initialization.TargetVolumeInit"
    loaded = suprb_cpp.json.loads(c.to_json())
    np.testing.assert_allclose(loaded.predict(X), c.predict(X), atol=1e-12)
    assert loaded.initial_rules_evaluations_ == 0


@pytest.mark.parametrize("init", [TargetVolumeInit, UniformOffsetInit])
def test_uninformed_inits_with_categorical_features(cat_data, init):
    X, y = cat_data
    m = small(RandomSearch(n_candidates=60, init=init()), categorical_features=[1], n_iter=4).fit(X, y)
    assert m.stop_reason_ == "completed" and len(m.pool_) > 0
    for r in m.pool_:
        assert r.categorical_features == (1,)
        assert 1 <= len(r.categories[0]) <= 5
        # every rule still matches at least one training example
        assert r.matches(X).any()
    # the target-volume sampler does admit more than one category for some rules
    if init is TargetVolumeInit:
        assert any(len(r.categories[0]) > 1 for r in m.pool_)


def test_uninformed_inits_are_available():
    comps = suprb_cpp.available_components()
    for name in ("suprb_cpp.optimizer.rule.rs.RandomSearch", "suprb_cpp.rule.initialization.TargetVolumeInit",
                 "suprb_cpp.rule.initialization.UniformOffsetInit"):
        assert name in comps


# ---------------------------------------------------------------- ES archive_best
def test_es_archive_best_requires_comma_operator(data):
    X, y = data
    for op in ("+", "&"):
        with pytest.raises(ValueError, match="archive_best"):
            small(ES1xLambda(n_iter=20, delay=5, operator=op, archive_best=True)).fit(X, y)


def test_es_archive_best_counts_and_json(data):
    X, y = data
    n_iter, lmbda = 15, 6
    plain = small(ES1xLambda(n_iter=n_iter, lmbda=lmbda, operator=",")).fit(X, y)
    best = small(ES1xLambda(n_iter=n_iter, lmbda=lmbda, operator=",", archive_best=True)).fit(X, y)
    # same search, same budget: start rule + n_iter * lmbda children per rule
    np.testing.assert_array_equal(plain.history_["rd_evaluations"], N_RULES * (1 + n_iter * lmbda))
    np.testing.assert_array_equal(best.history_["rd_evaluations"], plain.history_["rd_evaluations"])
    # the option is written only when set (configs of old runs stay unchanged)
    assert "rule_discovery__archive_best" not in json.loads(plain.to_json())["config"]
    assert json.loads(best.to_json())["config"]["rule_discovery__archive_best"] is True
    loaded = suprb_cpp.json.loads(best.to_json())
    np.testing.assert_allclose(loaded.predict(X), best.predict(X), atol=1e-12)


def test_es_archive_best_rules_at_least_as_fit_in_first_iteration(data):
    """Identical seeds -> identical origins and searches; the archive returns the
    fittest accepted rule of the run, so it is never less fit than the last parent."""
    X, y = data
    kw = dict(n_iter=1, n_rules=N_RULES)
    es = lambda ab: ES1xLambda(n_iter=15, lmbda=6, operator=",", archive_best=ab)
    plain = small(es(False), **kw).fit(X, y)
    best = small(es(True), **kw).fit(X, y)
    f_plain = sorted(r.fitness for r in plain.pool_)
    f_best = sorted(r.fitness for r in best.pool_)
    assert len(f_best) >= len(f_plain)
    assert max(f_best) >= max(f_plain) - 1e-12


# ---------------------------------------------------------------- budget of NS
def test_ns_evaluation_count_matches_budget_formula(data):
    X, y = data
    n_iter, mu, lmbda = 3, 8, 20  # even lmbda: every parent pair yields two evaluated children
    m = small(NoveltySearch(n_iter=n_iter, mu=mu, lmbda=lmbda)).fit(X, y)
    np.testing.assert_array_equal(m.history_["rd_evaluations"], mu + n_iter * lmbda)
