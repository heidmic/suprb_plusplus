"""SupRBClassifier (C++ extension): labels, probabilities, persistence and sklearn integration."""

import pickle
import warnings

import numpy as np
import pytest
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

import suprb_cpp
from suprb_cpp import SupRB, SupRBClassifier, SupRBRegressor
from suprb_cpp.optimizer.rule.es import ES1xLambda
from suprb_cpp.optimizer.solution.ga import GeneticAlgorithm
from suprb_cpp.optimizer.solution.spea2 import StrengthParetoEvolutionaryAlgorithm2


@pytest.fixture(scope="module")
def data():
    """Three classes in string labels, separable by axis-parallel boxes."""
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (300, 2))
    y = np.where(X[:, 0] > 0.3, "c", np.where(X[:, 1] > 0, "a", "b"))
    return X, y


def small(**kw):
    params = dict(rule_discovery=ES1xLambda(n_iter=100, delay=10), solution_composition=GeneticAlgorithm(n_iter=8),
                  n_iter=6, verbose=0, random_state=1)
    params.update(kw)
    return SupRBClassifier(**params)


@pytest.fixture(autouse=True)
def quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", suprb_cpp.PredictionWarning)
        yield


def test_estimator_types():
    assert SupRB is SupRBRegressor
    assert is_regressor(SupRB()) and not is_classifier(SupRB())
    assert is_classifier(SupRBClassifier()) and not is_regressor(SupRBClassifier())
    assert not hasattr(SupRB(), "predict_proba")
    assert hasattr(SupRBClassifier(), "predict_proba")


def test_supRB_treats_integer_labels_as_regression(data):
    X, _ = data
    y = (X[:, 0] > 0).astype(int)
    m = SupRB(n_iter=2, verbose=0, random_state=1).fit(X, y)
    assert m.task_ == "regression" and not hasattr(m, "classes_")
    assert m.predict(X).dtype == np.float64


@pytest.mark.parametrize("sc", ["ga", "spea2"])
def test_fit_predict_labels(data, sc):
    X, y = data
    comp = GeneticAlgorithm(n_iter=8) if sc == "ga" else StrengthParetoEvolutionaryAlgorithm2(n_iter=8)
    m = small(solution_composition=comp).fit(X, y)
    assert m.task_ == "classification"
    np.testing.assert_array_equal(m.classes_, ["a", "b", "c"])
    p = m.predict(X)
    assert p.dtype == y.dtype and set(p) <= set(m.classes_)
    assert balanced_accuracy_score(y, p) > 0.8
    assert m.score(X, y) == pytest.approx(np.mean(p == y))  # ClassifierMixin: accuracy
    # history training_score is the balanced accuracy of that iteration's elitist
    np.testing.assert_allclose(m.history_["training_score"], 1 - m.history_["error"], atol=1e-12)


def test_probabilities(data):
    X, y = data
    m = small().fit(X, y)
    P = m.predict_proba(X)
    assert P.shape == (len(X), 3)
    np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-12)
    assert (P >= 0).all()
    np.testing.assert_array_equal(m.classes_[P.argmax(axis=1)], m.predict(X))
    with np.errstate(divide="ignore"):
        np.testing.assert_array_equal(m.predict_log_proba(X), np.log(P))
    for r in m.pool_:
        assert r.proba.shape == (3,) and r.proba.sum() == pytest.approx(1.0)


def test_default_rule(data):
    X, y = data
    far = np.array([[5.0, 5.0]])  # out_of_bounds="default": the default rule predicts
    freq = np.array([np.mean(y == c) for c in ["a", "b", "c"]])
    m = small().fit(X, y)  # None -> "mean": training class frequencies
    np.testing.assert_allclose(m.default_rule_.proba, freq, atol=1e-15)
    np.testing.assert_allclose(m.predict_proba(far)[0], freq, atol=1e-15)
    assert m.diagnose(far)["unmatched"].all()
    m = small(default_rule="zero").fit(X, y)  # uniform
    np.testing.assert_allclose(m.predict_proba(far)[0], 1 / 3, atol=1e-15)
    with pytest.raises(ValueError, match="linear"):
        small(default_rule="linear").fit(X, y)


def test_target_validation(data):
    X, y = data
    with pytest.raises(ValueError, match="2 classes"):
        small().fit(X, np.full(len(X), "a"))
    with pytest.raises(ValueError):
        small().fit(X, np.linspace(0, 1, len(X)))  # continuous target


def test_json_round_trip(data):
    X, y = data
    m = small().fit(X, y)
    m2 = suprb_cpp.json.loads(m.to_json())
    assert isinstance(m2, SupRBClassifier) and m2.task_ == "classification"
    np.testing.assert_array_equal(m2.classes_, m.classes_)
    np.testing.assert_array_equal(m2.predict(X), m.predict(X))
    np.testing.assert_allclose(m2.predict_proba(X), m.predict_proba(X), rtol=0, atol=1e-12)
    # regression models keep loading as SupRB
    r = SupRB(n_iter=2, verbose=0, random_state=1).fit(X, X[:, 0])
    assert type(suprb_cpp.json.loads(r.to_json())) is SupRB


def test_pickle_and_clone(data):
    X, y = data
    m = small().fit(X, y)
    m2 = pickle.loads(pickle.dumps(m))
    np.testing.assert_array_equal(m2.classes_, m.classes_)
    np.testing.assert_allclose(m2.predict_proba(X), m.predict_proba(X), rtol=0, atol=1e-12)
    c = clone(m)
    assert type(c) is SupRBClassifier and not hasattr(c, "classes_")


def test_stratified_cross_validation(data):
    X, y = data
    scores = cross_val_score(small(n_iter=3), X, y, cv=3, scoring="balanced_accuracy")
    assert scores.shape == (3,) and (scores > 0.5).all()
    # classification scorers that need probabilities work (sklearn sees a classifier)
    cross_val_score(small(n_iter=2), X, y, cv=StratifiedKFold(2), scoring="neg_log_loss")
