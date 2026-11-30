"""Prediction-time reporting: out-of-bounds, unknown-category and unmatched samples."""

import warnings

import numpy as np
import pytest

import suprb_cpp
from suprb_cpp import SupRB
from suprb_cpp.optimizer.rule.es import ES1xLambda
from suprb_cpp.optimizer.solution.ga import GeneticAlgorithm


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7)
    X = rng.uniform(-1, 1, (300, 2))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2
    return X, (y - y.mean()) / y.std()


def small(**kw):
    params = dict(rule_discovery=ES1xLambda(n_iter=100, delay=10), solution_composition=GeneticAlgorithm(n_iter=8),
                  n_iter=3, verbose=0, random_state=4)
    params.update(kw)
    return SupRB(**params)


def query(model, n=400, seed=0):
    """Grid inside the input space plus a few points outside of it."""
    rng = np.random.default_rng(seed)
    lo, hi = model.input_space_[:, 0], model.input_space_[:, 1]
    Xq = rng.uniform(lo, hi, (n, 2))
    Xq[:5, 0] = hi[0] + 0.3        # outside in feature 0
    Xq[5:7, 1] = lo[1] - 0.1       # outside in feature 1
    return Xq


def elitist_matches(model, X):
    rules = [r for r, used in zip(model.pool_, model.elitist_.genome) if used]
    return np.any([r.matches(X) for r in rules], axis=0) if rules else np.zeros(len(X), dtype=bool)


def test_diagnose_masks(data):
    X, y = data
    m = small().fit(X, y)
    Xq = query(m)
    d = m.diagnose(Xq)
    expected_oob = np.zeros(len(Xq), dtype=bool)
    expected_oob[:7] = True
    np.testing.assert_array_equal(d["out_of_bounds"], expected_oob)
    np.testing.assert_array_equal(d["out_of_bounds_per_feature"], [5, 2])
    np.testing.assert_array_equal(d["unmatched"], ~elitist_matches(m, Xq))
    assert not d["unknown_category"].any()
    assert d["unmatched"].any() and not d["unmatched"].all()  # few rules: gaps exist
    # unmatched samples are predicted by the (implicit) default rule 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", suprb_cpp.PredictionWarning)
        assert np.all(m.predict(Xq)[d["unmatched"]] == 0.0)
    # training data is never out of bounds
    assert not m.diagnose(X)["out_of_bounds"].any()


def test_predict_warns_per_category(data):
    X, y = data
    m = small().fit(X, y)
    Xq = query(m)
    d = m.diagnose(Xq)
    with pytest.warns(suprb_cpp.PredictionWarning) as rec:
        m.predict(Xq)
    by_class = {type(w.message): str(w.message) for w in rec}
    assert set(by_class) == {suprb_cpp.OutOfBoundsWarning, suprb_cpp.DefaultRuleWarning}
    assert by_class[suprb_cpp.OutOfBoundsWarning].startswith("7 of 400 samples (1.8%) are outside")
    assert "per feature {0: 5, 1: 2}" in by_class[suprb_cpp.OutOfBoundsWarning]
    assert by_class[suprb_cpp.DefaultRuleWarning].startswith(f"{d['unmatched'].sum()} of 400 samples")
    # the common base class silences all of them
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.simplefilter("ignore", suprb_cpp.PredictionWarning)
        m.predict(Xq)


def test_no_warning_when_everything_is_covered(data):
    X, y = data
    m = small().fit(X, y)
    covered = X[~m.diagnose(X)["unmatched"]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m.predict(covered)


def test_report_survives_json_and_pickle(data):
    import pickle

    X, y = data
    m = small().fit(X, y)
    Xq = query(m)
    ref = m.diagnose(Xq)
    for other in (suprb_cpp.json.loads(m.to_json()), pickle.loads(pickle.dumps(m))):
        d = other.diagnose(Xq)
        for k in ref:
            np.testing.assert_array_equal(d[k], ref[k])


def test_unknown_category_warning():
    rng = np.random.default_rng(3)
    X = np.column_stack([rng.uniform(-1, 1, 300), rng.integers(0, 3, 300)])
    y = np.where(X[:, 1] == 0, X[:, 0], -X[:, 0])
    m = small(categorical_features=[1], unknown_category="nomatch").fit(X, (y - y.mean()) / y.std())
    Xq = X[:10].copy()
    Xq[:4, 1] = [7, np.nan, -1, 0.5]
    d = m.diagnose(Xq)
    np.testing.assert_array_equal(d["unknown_category"], np.arange(10) < 4)
    assert d["unmatched"][:4].all()  # nomatch: no rule matches an unknown category
    with pytest.warns(suprb_cpp.UnknownCategoryWarning, match="4 of 10 samples"):
        m.predict(Xq)


def test_graceful_exit_diagnose(data):
    from suprb_cpp.optimizer.solution.ga import RouletteWheel
    from suprb_cpp.solution.fitness import PseudoBIC
    from suprb_cpp.solution.initialization import RandomInit

    X, y = data
    bad = small(solution_composition=GeneticAlgorithm(n_iter=4, selection=RouletteWheel(),
                                                      init=RandomInit(fitness=PseudoBIC())))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bad.fit(X, y)
    if bad.is_error_:
        assert bad.diagnose(X)["unmatched"].all()


# ---------------------------------------------------------------- default rule
@pytest.mark.parametrize("kind", ["zero", "mean", "linear"])
def test_default_rule_predicts_unmatched(data, kind):
    X, y = data
    m = small(default_rule=kind).fit(X, y)
    Xq = query(m)
    d = m.diagnose(Xq)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", suprb_cpp.PredictionWarning)
        pred = m.predict(Xq)
        train = m.predict(X)
    np.testing.assert_allclose(pred[d["unmatched"]], m.default_rule_.predict(Xq[d["unmatched"]]), rtol=0, atol=1e-12)
    # the solution error (SC) is the training MSE including the default rule's share
    assert m.elitist_.error == pytest.approx(max(np.mean((train - y) ** 2), 1e-4), rel=1e-9)
    assert m.elitist_.complexity == int(np.sum(m.elitist_.genome))
    if kind == "zero":
        assert m.default_rule_.intercept == 0.0 and not m.default_rule_.coef.any()
    if kind == "mean":
        assert m.default_rule_.intercept == pytest.approx(y.mean()) and not m.default_rule_.coef.any()
    if kind == "linear":
        from sklearn.linear_model import Ridge

        ref = Ridge(alpha=0.01).fit(X, y)
        np.testing.assert_allclose(m.default_rule_.coef, ref.coef_, atol=1e-10)
        assert m.default_rule_.intercept == pytest.approx(ref.intercept_, abs=1e-10)
    # JSON / pickle keep it
    for other in (suprb_cpp.json.loads(m.to_json()),):
        assert other.default_rule == kind
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", suprb_cpp.PredictionWarning)
            np.testing.assert_array_equal(other.predict(Xq), pred)
        np.testing.assert_allclose(other.default_rule_.predict(Xq), m.default_rule_.predict(Xq), atol=1e-12)
    assert ('"default_rule"' in m.to_json()) == (kind != "zero")


def test_linear_default_rule_can_replace_rules():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (400, 1))
    y = 0.9 * X[:, 0] + rng.normal(0, 0.05, 400)
    y = (y - y.mean()) / y.std()
    zero = small(n_iter=8).fit(X, y)
    lin = small(n_iter=8, default_rule="linear").fit(X, y)
    assert lin.elitist_.complexity < zero.elitist_.complexity
    assert lin.elitist_.error <= zero.elitist_.error * 1.05


def test_default_rule_training_message(data, caplog):
    import logging

    X, y = data
    with caplog.at_level(logging.INFO, logger="suprb_cpp"):
        m = small(default_rule="mean").fit(X, y)
    n = int(m.diagnose(X)["unmatched"].sum())
    texts = [r.getMessage() for r in caplog.records]
    assert any(f"{n} of {len(X)} training samples" in t for t in texts) == (n > 0)


def test_default_rule_validation(data):
    X, y = data
    for bad in ("median", "", 0):
        with pytest.raises(ValueError, match="default_rule"):
            small(default_rule=bad).fit(X, y)
    # None: "zero" for regression, as the reference
    m = small(default_rule=None).fit(X, y)
    np.testing.assert_array_equal(m.default_rule_.predict(X), 0.0)


def test_default_rule_view_for_files_without_one(data):
    X, y = data
    m = suprb_cpp.json.loads(small().fit(X, y).to_json())
    r = m.default_rule_
    assert r.intercept == 0.0 and not r.coef.any()
    np.testing.assert_array_equal(r.predict(X), 0.0)


# ---------------------------------------------------------------- oob_tolerance / out_of_bounds
def test_oob_tolerance_near_samples_are_matched_clamped(data):
    X, y = data
    m = small(default_rule="mean").fit(X, y)
    lo, hi = m.input_space_[:, 0], m.input_space_[:, 1]
    inside = np.array([[hi[0], 0.0], [lo[0], 0.0]])
    near = inside.copy()
    near[:, 0] += np.array([1, -1]) * 0.004 * (hi[0] - lo[0])
    with warnings.catch_warnings():
        warnings.simplefilter("error", suprb_cpp.OutOfBoundsWarning)
        m.predict(near)
    assert not m.diagnose(near)["out_of_bounds"].any()
    # same rules as at the boundary (constant default rule: identical where unmatched)
    np.testing.assert_array_equal(m.diagnose(near)["unmatched"], m.diagnose(inside)["unmatched"])
    m.set_params(oob_tolerance=0.0)
    assert m.diagnose(near)["out_of_bounds"].all()


@pytest.mark.parametrize("mode", ["default", "clamp", "extrapolate"])
def test_out_of_bounds_policies(data, mode):
    X, y = data
    m = small(default_rule="mean", out_of_bounds=mode).fit(X, y)
    lo, hi = m.input_space_[:, 0], m.input_space_[:, 1]
    far = np.array([[hi[0] + 1.0, 0.0]])
    edge = np.array([[hi[0], 0.0]])
    with pytest.warns(suprb_cpp.OutOfBoundsWarning):
        p = m.predict(far)
    if mode == "default":
        assert p[0] == pytest.approx(m.default_rule_.predict(far)[0])
        assert m.diagnose(far)["unmatched"][0]
    elif mode == "clamp":
        assert p[0] == pytest.approx(m.predict(edge)[0], rel=1e-12)
    # JSON round trip keeps the policy and the predictions
    loaded = suprb_cpp.json.loads(suprb_cpp.json.dumps(m))
    assert (loaded.oob_tolerance, loaded.out_of_bounds) == (0.005, mode)
    with pytest.warns(suprb_cpp.OutOfBoundsWarning):
        np.testing.assert_allclose(loaded.predict(far), p, rtol=1e-12)


def test_out_of_bounds_set_after_fit_and_invalid(data):
    X, y = data
    m = small(default_rule="linear").fit(X, y)  # differs between clamp/extrapolate even if unmatched
    far = np.array([[m.input_space_[0, 1] + 1.0, 0.0]])
    with pytest.warns(suprb_cpp.OutOfBoundsWarning):
        clamped = m.set_params(out_of_bounds="clamp").predict(far)
        extrapolated = m.set_params(out_of_bounds="extrapolate").predict(far)
    assert clamped[0] != extrapolated[0]
    assert "out_of_bounds" in suprb_cpp.json.dumps(m)
    for bad in (dict(oob_tolerance=-0.1), dict(oob_tolerance=float("nan")), dict(out_of_bounds="wrap")):
        with pytest.raises(ValueError):
            small(**bad).fit(X, y)
        with pytest.raises(ValueError):
            m.set_params(oob_tolerance=0.005, out_of_bounds="default").set_params(**bad).predict(far)
