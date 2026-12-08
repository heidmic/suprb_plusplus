"""Random search baseline, uninformed rule initialisations, ES archive_best,
cost counters (rd_candidates / rd_fits) and NoveltySearch(budget_per_rule) in
the Python interface (run: pytest python/tests)."""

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
def test_random_search_fits_and_counts_candidates(data, selection, init):
    X, y = data
    m = small(RandomSearch(n_candidates=50, final_selection=selection, init=init()), n_initial_rules=3).fit(X, y)
    assert m.stop_reason_ == "completed" and len(m.pool_) > 0
    h = m.history_
    np.testing.assert_array_equal(h["rd_candidates"], N_RULES * 50)
    assert np.all(h["rd_fits"] <= h["rd_candidates"])  # the refit of the chosen rules is not counted
    assert m.initial_rules_candidates_ == 3 * 50
    assert m.total_rd_candidates_ == m.initial_rules_candidates_ + h["rd_candidates"].sum()
    assert m.total_rd_fits_ == m.initial_rules_fits_ + h["rd_fits"].sum()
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
    assert loaded.initial_rules_candidates_ == 0 and loaded.initial_rules_fits_ == 0
    assert loaded.total_rd_candidates_ == 0 and loaded.total_rd_fits_ == 0
    assert "total_rd_candidates" not in json.dumps(json.loads(c.to_json()))  # the JSON format is unchanged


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
    np.testing.assert_array_equal(plain.history_["rd_candidates"], N_RULES * (1 + n_iter * lmbda))
    np.testing.assert_array_equal(best.history_["rd_candidates"], plain.history_["rd_candidates"])
    # the archive draws no random numbers: the first search is identical (later pools differ)
    assert best.history_["rd_fits"][0] == plain.history_["rd_fits"][0]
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
@pytest.mark.parametrize("lmbda", [20, 21])
def test_ns_candidate_count_matches_budget_formula(data, lmbda):
    X, y = data
    n_iter, mu = 3, 8  # odd lmbda: children come in pairs, lambda_eff = 20
    m = small(NoveltySearch(n_iter=n_iter, mu=mu, lmbda=lmbda)).fit(X, y)
    np.testing.assert_array_equal(m.history_["rd_candidates"], mu + n_iter * 20)
    # default NS (MCNS, Random selection) only matches its children: far fewer models
    assert np.all(m.history_["rd_fits"] < m.history_["rd_candidates"] / 2)


def test_ns_budget_per_rule(data):
    X, y = data
    ns = NoveltySearch(n_iter=1, mu=8, lmbda=20, budget_per_rule=100)
    m = small(ns, n_initial_rules=3).fit(X, y)
    # n_iter = ceil((n_rules * 100 - 8) / 20): 20 generations per call, 15 for the initial call
    np.testing.assert_array_equal(m.history_["rd_candidates"], 8 + 20 * 20)
    assert m.initial_rules_candidates_ == 8 + 15 * 20
    cfg = json.loads(m.to_json())["config"]
    assert cfg["rule_discovery__budget_per_rule"] == 100
    plain = small(NoveltySearch(n_iter=1, mu=8, lmbda=20))
    assert "rule_discovery__budget_per_rule" not in json.loads(plain.fit(X, y).to_json())["config"]
    assert clone(m).get_params()["rule_discovery__budget_per_rule"] == 100


def test_ns_budget_per_rule_warnings_and_validation(data):
    X, y = data
    with pytest.warns(RuntimeWarning, match="is odd"):
        small(NoveltySearch(mu=8, lmbda=21, budget_per_rule=100)).fit(X, y)
    with pytest.warns(RuntimeWarning, match="already needs"):
        m = small(NoveltySearch(mu=8, lmbda=20, budget_per_rule=1)).fit(X, y)
    np.testing.assert_array_equal(m.history_["rd_candidates"], 8 + 20)
    for bad in (0, -1, 2.5):
        with pytest.raises((ValueError, TypeError), match="budget_per_rule"):
            small(NoveltySearch(budget_per_rule=bad)).fit(X, y)
