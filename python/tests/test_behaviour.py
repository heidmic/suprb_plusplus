"""Behavioural tests of SupRB C++ via Python: early stopping, console output,
input validation, rule views and JSON edge cases (run: pytest python/tests)."""

import json

import numpy as np
import pytest
from sklearn.exceptions import DataConversionWarning, NotFittedError

import suprb_cpp
from suprb_cpp import SupRB
from suprb_cpp.optimizer.rule.es import ES1xLambda
from suprb_cpp.optimizer.solution.ga import GeneticAlgorithm
from suprb_cpp.optimizer.solution.spea2 import StrengthParetoEvolutionaryAlgorithm2


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, (200, 2))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2
    y = (y - y.mean()) / y.std()  # SupRB expects a standardised target (X is in [-1, 1])
    return X, y


def small(**kw):
    params = dict(
        rule_discovery=ES1xLambda(n_iter=100, delay=10),
        solution_composition=GeneticAlgorithm(n_iter=8),
        n_iter=5,
        verbose=0,
        random_state=4,
    )
    params.update(kw)
    return SupRB(**params)


def test_es_clip_excluding_origin_reports_configuration_error(data):
    from suprb_cpp.optimizer.rule.constraint import Clip

    X, y = data  # every sampled origin is outside the first clip interval
    clip = Clip(bounds=np.array([[2.0, 3.0], [-1.0, 1.0]]))
    model = small(rule_discovery=ES1xLambda(constraint=clip))
    with pytest.warns(UserWarning, match="excludes the selected origin"):
        model.fit(X, y)
    assert model.is_error_ and model.stop_reason_ == "error"


# ---------------------------------------------------------------- early stopping
def test_early_stopping_stops_and_reports(data, capsys):
    X, y = data
    full = small(n_iter=20).fit(X, y)
    assert full.step_ == 20
    # nothing counts as an improvement -> stop after `patience` iterations
    m = small(n_iter=20, early_stopping_patience=3, early_stopping_delta=1e9, verbose=1).fit(X, y)
    assert m.step_ == 2  # zero-based index of the iteration that triggered the stop
    out = capsys.readouterr().out
    assert "stopped early after 3 cycles" in out
    assert "Final training score" in out


def test_early_stopping_quiet_and_reproducible(data, capsys):
    X, y = data
    a = small(n_iter=20, early_stopping_patience=3, early_stopping_delta=1e9).fit(X, y)
    b = small(n_iter=20, early_stopping_patience=3, early_stopping_delta=1e9).fit(X, y)
    assert capsys.readouterr().out == ""
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    # (not comparable with n_iter=3: the solution fitness normalises by n_rules * n_iter)


def test_early_stopping_never_triggers_with_negative_delta(data):
    X, y = data
    m = small(n_iter=8, early_stopping_patience=1, early_stopping_delta=-np.inf).fit(X, y)
    assert m.step_ == 8


def test_early_stopping_ignored_for_multi_objective(data):
    X, y = data
    m = small(n_iter=4, solution_composition=StrengthParetoEvolutionaryAlgorithm2(n_iter=4),
              early_stopping_patience=1, early_stopping_delta=1e9).fit(X, y)
    assert m.step_ == 4


# ---------------------------------------------------------------- console output
@pytest.mark.parametrize("verbose, n_stats, final", [(0, 0, False), (1, 0, True), (2, 3, True)])
def test_verbose_levels(data, capsys, verbose, n_stats, final):
    X, y = data
    small(n_iter=3, verbose=verbose).fit(X, y)
    out = capsys.readouterr().out
    assert out.count("Statistics") == n_stats
    assert ("Final training score" in out) == final
    if n_stats:
        assert "[3/3] Statistics: {'error': " in out


# ---------------------------------------------------------------- validation
def test_parameter_validation(data):
    X, y = data
    for bad in (dict(n_iter=-1), dict(n_rules=1.5), dict(random_state=-1), dict(verbose="x")):
        with pytest.raises(ValueError):
            small(**bad).fit(X, y)
    with pytest.raises(ValueError):
        small().fit(X, np.c_[y, y])
    with pytest.warns(DataConversionWarning):  # a column vector is accepted (as by sklearn regressors)
        small(n_iter=1).fit(X, y.reshape(-1, 1))


def test_minimal_criteria_parameters(data):
    from suprb_cpp.optimizer.rule.ns import NoveltySearch
    from suprb_cpp.optimizer.rule.ns.novelty_calculation import NoveltyCalculation
    from suprb_cpp.optimizer.rule.ns.novelty_search_type import MinimalCriteria, NoveltySearchType

    X, y = data
    # MCNS with the "auto" minimum is the default of NoveltySearch
    default = NoveltySearch().novelty_calculation.novelty_search_type
    assert isinstance(default, MinimalCriteria)
    assert default.get_params() == dict(min_examples_matched="auto", max_filtered_percentile=25.0)

    def ns(search_type):
        return NoveltySearch(n_iter=2, lmbda=40, novelty_calculation=NoveltyCalculation(novelty_search_type=search_type))

    for ok in (MinimalCriteria(), MinimalCriteria(15), MinimalCriteria(0, 10.0), MinimalCriteria("auto", 50),
               NoveltySearchType()):
        m = small(rule_discovery=ns(ok), n_iter=2).fit(X, y)
        assert m.elitist_ is not None
    for bad in (MinimalCriteria(-1), MinimalCriteria("all"), MinimalCriteria(1.5), MinimalCriteria("auto", 101),
                MinimalCriteria("auto", -1)):
        with pytest.raises(ValueError):
            small(rule_discovery=ns(bad), n_iter=1).fit(X, y)


def test_not_fitted():
    m = small()
    for call in (lambda: m.predict(np.zeros((2, 2))), lambda: m.pool_, lambda: m.elitist_, lambda: m.step_,
                 lambda: m.to_json()):
        with pytest.raises(NotFittedError):
            call()


def test_predict_checks_n_features(data):
    X, y = data
    m = small(n_iter=1).fit(X, y)
    with pytest.raises(ValueError):
        m.predict(X[:, :1])


# ---------------------------------------------------------------- fitted state
def test_rule_views_match_model(data):
    X, y = data
    m = small().fit(X, y)
    rules = [r for r, g in zip(m.pool_, m.elitist_.genome) if g]
    assert len(rules) == m.elitist_.complexity
    M = np.stack([r.matches(X) for r in rules])
    only = np.where(M.sum(axis=0) == 1)[0]
    if only.size == 0:
        pytest.skip("no sample is matched by exactly one rule")
    # with a single matching rule, the mixed prediction is that rule's prediction
    pred = m.predict(X[only])
    for k, i in enumerate(only):
        r = rules[int(np.argmax(M[:, i]))]
        np.testing.assert_allclose(r.predict(X[i:i + 1])[0], pred[k], atol=1e-10)


def test_available_components():
    comps = suprb_cpp.available_components()
    assert "suprb.optimizer.rule.es.es.ES1xLambda" in comps
    assert "suprb.optimizer.solution.spea2.base.StrengthParetoEvolutionaryAlgorithm2" in comps


# ---------------------------------------------------------------- JSON
def test_json_indent_and_unknown_class(data):
    X, y = data
    m = small(n_iter=2).fit(X, y)
    text = suprb_cpp.json.dumps(m, indent=2)
    assert "\n  " in text and json.loads(text) == json.loads(m.to_json())

    doc = json.loads(m.to_json())
    doc["config"]["rule_discovery__mutation"] = "class:suprb.optimizer.rule.mutation.DoesNotExist"
    with pytest.warns(UserWarning, match="DoesNotExist is not available"):
        loaded = suprb_cpp.json.loads(json.dumps(doc))
    np.testing.assert_allclose(loaded.predict(X), m.predict(X), atol=1e-12)


def test_json_rejects_corrupt_file(data):
    X, y = data
    doc = json.loads(small(n_iter=2).fit(X, y).to_json())
    doc["pool"][0]["model"]["coef_"] = "[1.0]"  # 2 features, 1 coefficient
    with pytest.raises(Exception, match="dimension"):
        suprb_cpp.json.loads(json.dumps(doc))


# ---------------------------------------------------------------- history / callback / logging
HISTORY_KEYS = {
    "iteration", "error", "fitness", "complexity", "training_score", "coverage", "mean_experience",
    "mean_volume", "pool_size", "rules_requested", "rules_accepted", "rd_candidates", "rd_fits", "rd_seconds", "sc_seconds",
    "early_stopping_counter", "hypervolume", "pareto_front_size",
}


def test_history_consistent_with_fitted_state(data):
    X, y = data
    m = small(n_initial_rules=3).fit(X, y)
    h = m.history_
    assert set(h) == HISTORY_KEYS and m.stop_reason_ == "completed"
    assert all(len(v) == 5 for v in h.values())
    np.testing.assert_array_equal(h["iteration"], np.arange(5))
    assert h["error"][-1] == m.elitist_.error and h["complexity"][-1] == m.elitist_.complexity
    assert h["pool_size"][-1] == len(m.pool_)
    np.testing.assert_array_equal(h["pool_size"], m.initial_rules_accepted_ + np.cumsum(h["rules_accepted"]))
    assert np.all(h["rules_requested"] == 4) and np.all(h["rules_accepted"] <= 4)
    assert h["training_score"][-1] == pytest.approx(m.score(X, y), abs=1e-12)
    # coverage recomputed from the rule views
    rules = [r for r, g in zip(m.pool_, m.elitist_.genome) if g]
    covered = np.any([r.matches(X) for r in rules], axis=0).mean() if rules else 0.0
    assert h["coverage"][-1] == pytest.approx(covered, abs=1e-12)
    assert np.all((h["coverage"] >= 0) & (h["coverage"] <= 1))
    assert np.all(h["rd_seconds"] >= 0) and np.all(np.isnan(h["hypervolume"]))
    # elitist fitness never decreases for the elitist-preserving GA
    assert np.all(np.diff(h["fitness"]) >= -1e-12)


def test_history_dataframe_pickle_and_json(data):
    import pickle

    pd = pytest.importorskip("pandas")
    X, y = data
    m = small().fit(X, y)
    assert pd.DataFrame(m.history_).shape == (5, len(HISTORY_KEYS))
    m2 = pickle.loads(pickle.dumps(m))
    np.testing.assert_array_equal(m2.history_["error"], m.history_["error"])
    assert m2.stop_reason_ == "completed"
    loaded = suprb_cpp.json.loads(m.to_json())
    assert set(loaded.history_) == HISTORY_KEYS and len(loaded.history_["iteration"]) == 0


def test_history_multi_objective(data):
    X, y = data
    m = small(n_iter=3, solution_composition=StrengthParetoEvolutionaryAlgorithm2(n_iter=4)).fit(X, y)
    h = m.history_
    assert h["objectives"].shape == (3, 2) and np.all(np.isnan(h["fitness"]))
    assert np.all(h["pareto_front_size"] >= 1) and np.all(h["hypervolume"] >= 0)
    assert h["pareto_front_size"][-1] == len(m.pareto_front_)


def test_history_early_stopping(data, caplog):
    X, y = data
    with caplog.at_level("INFO", logger="suprb_cpp"):
        m = small(n_iter=20, early_stopping_patience=3, early_stopping_delta=1e9).fit(X, y)
    assert m.stop_reason_ == "early_stopping"
    np.testing.assert_array_equal(m.history_["early_stopping_counter"], [1, 2, 3])
    assert any("stopped early after 3 cycles" in r.getMessage() for r in caplog.records)


def test_callback_receives_records_and_can_stop(data, capsys):
    X, y = data
    seen = []

    def cb(record):
        seen.append(record)
        return record["iteration"] == 1

    m = small(n_iter=10, callback=cb, verbose=1).fit(X, y)
    assert m.stop_reason_ == "callback" and m.step_ == 1 and len(seen) == 2
    assert [r["iteration"] for r in seen] == [0, 1]
    assert seen[-1]["error"] == m.history_["error"][-1] == m.elitist_.error
    assert "stopped by request after iteration 2 of 10" in capsys.readouterr().out
    assert np.all(np.isfinite(m.predict(X)))
    # falsy/None returns never stop
    assert small(n_iter=3, callback=lambda r: None).fit(X, y).stop_reason_ == "completed"
    assert small(n_iter=3, callback=lambda r: 0).fit(X, y).stop_reason_ == "completed"


def test_callback_exceptions_propagate(data):
    X, y = data

    class Boom(Exception):
        pass

    def cb(record):
        if record["iteration"] == 2:
            raise Boom("from callback")

    with pytest.raises(Boom, match="from callback"):
        small(callback=cb).fit(X, y)
    with pytest.raises(ValueError, match="callback must be callable"):
        small(callback=42).fit(X, y)


def test_callback_is_a_clonable_param(data):
    from sklearn.base import clone

    def cb(record):
        return None

    m = small(callback=cb)
    assert m.get_params()["callback"] is cb and clone(m).callback is cb


def test_empty_pool_warning_and_debug_summary(data, caplog):
    from suprb_cpp.optimizer.rule.acceptance import MaxError

    X, y = data
    rd = ES1xLambda(n_iter=10, delay=5, acceptance=MaxError(max_error=-1.0))
    with pytest.warns(suprb_cpp.PopulationEmptyWarning, match="population is empty"):
        m = small(n_iter=2, rule_discovery=rd).fit(X, y)
    assert np.all(m.history_["pool_size"] == 0) and np.all(m.history_["coverage"] == 0)
    with caplog.at_level("DEBUG", logger="suprb_cpp"):
        small(n_iter=2).fit(X, y)
    assert any(r.levelname == "DEBUG" and "fit finished (completed) after 2 iterations" in r.getMessage()
               for r in caplog.records)
