"""Categorical features in the Python interface of SupRB C++ (run: pytest python/tests).

Categorical columns hold integer codes 0..k-1; rules match them by a set of
admitted categories (MixedBound) and the local Ridge model uses a one-hot
encoding of the admitted categories.
"""

import json
import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder

import suprb_cpp
from suprb_cpp import SupRB
from suprb_cpp.optimizer.rule.es import ES1xLambda
from suprb_cpp.optimizer.rule.mutation import CategoryBitFlip, CategoryIncrease, Halfnorm, HalfnormIncrease
from suprb_cpp.optimizer.solution.ga import GeneticAlgorithm
from suprb_cpp.rule.matching import MixedBound, OrderedBound

K = 6
OFFSET = np.array([1.0, -1.0, 0.5, 1.0, -0.5, 2.0])


@pytest.fixture(scope="module")
def data():
    """y = sin(3 x0) + offset[c] with a categorical column c (code 0..K-1) in column 1."""
    rng = np.random.default_rng(7)
    n = 400
    x0 = rng.uniform(-1, 1, n)
    c = rng.integers(0, K, n).astype(float)
    x2 = rng.uniform(-1, 1, n)
    X = np.column_stack([x0, c, x2])
    y = np.sin(3 * x0) + OFFSET[c.astype(int)] + 0.2 * x2
    y = (y - y.mean()) / y.std()  # SupRB expects a standardised target (X is in [-1, 1])
    return X, y


def small(**kw):
    params = dict(
        rule_discovery=ES1xLambda(n_iter=150, delay=20),
        solution_composition=GeneticAlgorithm(n_iter=16),
        n_iter=6,
        verbose=0,
        random_state=2,
        categorical_features=[1],
    )
    params.update(kw)
    return SupRB(**params)


@pytest.fixture(scope="module")
def fitted(data):
    X, y = data
    return small().fit(X, y)


# ---------------------------------------------------------------- fit / fitted state
def test_fit_predict_and_attributes(data, fitted):
    X, y = data
    assert fitted.score(X, y) > 0.8
    np.testing.assert_array_equal(fitted.categorical_features_, [1])
    np.testing.assert_array_equal(fitted.categorical_cardinalities_, [K])
    cfg = json.loads(fitted.model_.config_json())
    assert cfg["matching_type"] == "class:suprb_cpp.rule.matching.MixedBound"
    assert cfg["categorical_features"] == [1]
    assert cfg["unknown_category"] == "dontcare"


def test_numeric_model_has_empty_categorical_attributes(data):
    X, y = data
    m = small(categorical_features=None, n_iter=1).fit(X, y)
    assert m.categorical_features_.size == 0 and m.categorical_cardinalities_.size == 0
    assert all(r.categorical_features == () for r in m.pool_)


def test_rule_views(data, fitted):
    X, _ = data
    for r in fitted.pool_:
        assert r.categorical_features == (1,) and r.cardinalities == (K,)
        (cats,) = r.categories
        assert cats.size >= 1 and np.all(np.diff(cats) > 0) and cats.max() < K
        assert r.coef[1] == 0.0  # categorical columns are encoded in category_coef
        (cc,) = r.category_coef
        assert cc.shape == (K,)
        assert np.all(cc[np.setdiff1d(np.arange(K), cats)] == 0.0)
        # a rule matches exactly the rows whose category it admits (and numeric bounds)
        m = r.matches(X)
        assert not np.any(m & ~np.isin(X[:, 1], cats))


def test_rule_views_match_model_including_unknown(data, fitted):
    X, _ = data
    Xq = X.copy()
    Xq[:40, 1] = np.nan  # unknown categories: matched only by rules admitting every category
    Xq[40:60, 1] = K + 3
    Xq[60:80, 1] = 2.5
    rules = [r for r, g in zip(fitted.pool_, fitted.elitist_.genome) if g]
    M = np.stack([r.matches(Xq) for r in rules])
    only = np.where(M.sum(axis=0) == 1)[0]
    assert only.size > 0
    pred = fitted.predict(Xq[only])
    for k, i in enumerate(only):
        r = rules[int(np.argmax(M[:, i]))]
        np.testing.assert_allclose(r.predict(Xq[i:i + 1])[0], pred[k], atol=1e-10)
    # unmatched rows are predicted as 0
    none = np.where(M.sum(axis=0) == 0)[0]
    np.testing.assert_array_equal(fitted.predict(Xq[none]), 0.0)


# ---------------------------------------------------------------- ways to specify the columns
def test_specification_forms_are_equivalent(data, fitted):
    pd = pytest.importorskip("pandas")
    X, y = data
    ref = fitted.predict(X)
    for spec in (1, [1], np.array([1]), [False, True, False]):
        np.testing.assert_array_equal(small(categorical_features=spec).fit(X, y).predict(X), ref)
    df = pd.DataFrame(X, columns=["a", "colour", "b"])
    m = small(categorical_features=["colour"]).fit(df, y)
    np.testing.assert_array_equal(m.predict(df), ref)
    np.testing.assert_array_equal(m.categorical_features_, [1])


def test_empty_specification_is_numeric(data):
    X, y = data
    a = small(categorical_features=[], n_iter=2).fit(X, y)
    b = small(categorical_features=None, n_iter=2).fit(X, y)
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    assert json.loads(a.model_.config_json())["matching_type"] == "class:suprb.rule.matching.OrderedBound"


def test_matching_type_mixedbound_explicit(data, fitted):
    X, y = data
    m = small(matching_type=MixedBound()).fit(X, y)
    np.testing.assert_array_equal(m.predict(X), fitted.predict(X))


# ---------------------------------------------------------------- cardinalities / unknown categories
def test_cardinalities_given(data):
    X, y = data
    m = small(categorical_cardinalities=[K + 2]).fit(X, y)
    np.testing.assert_array_equal(m.categorical_cardinalities_, [K + 2])
    assert all(r.category_coef[0].shape == (K + 2,) for r in m.pool_)
    # code K (unseen in training but < k) is a known category: no rule admitting all
    # K + 2 categories is required, so the predictions may differ from NaN (unknown)
    Xq = X[:50].copy()
    Xq[:, 1] = K
    assert np.all(np.isfinite(m.predict(Xq)))
    cfg = json.loads(m.model_.config_json())
    assert cfg["categorical_cardinalities"] == [K + 2]
    loaded = suprb_cpp.json.loads(m.to_json())
    assert list(loaded.categorical_cardinalities) == [K + 2]


@pytest.mark.parametrize("bad", [np.nan, -1.0, K + 0.0, 2.5, 1e12])
def test_unknown_codes_are_equivalent(data, fitted, bad):
    X, _ = data
    Xq = X[:60].copy()
    Xq[:, 1] = bad
    ref = X[:60].copy()
    ref[:, 1] = np.nan
    np.testing.assert_array_equal(fitted.predict(Xq), fitted.predict(ref))


def test_unknown_category_dontcare_vs_nomatch(data):
    X, y = data
    Xq = X[:80].copy()
    Xq[:, 1] = np.nan
    nomatch = small(unknown_category="nomatch").fit(X, y)
    np.testing.assert_array_equal(nomatch.predict(Xq), 0.0)
    # identical training (unknown_category only acts in predict)
    dontcare = small(unknown_category="dontcare").fit(X, y)
    np.testing.assert_array_equal(nomatch.predict(X), dontcare.predict(X))
    full = [r for r, g in zip(dontcare.pool_, dontcare.elitist_.genome) if g and r.categories[0].size == K]
    p = dontcare.predict(Xq)
    if not full:
        np.testing.assert_array_equal(p, 0.0)
    else:
        assert np.any(p != 0.0)


def test_nan_only_allowed_in_categorical_columns(data, fitted):
    X, y = data
    Xq = X[:5].copy()
    Xq[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        fitted.predict(Xq)
    Xq = X[:5].copy()
    Xq[0, 1] = np.inf
    with pytest.raises(ValueError):
        fitted.predict(Xq)
    Xf = X.copy()
    Xf[0, 1] = np.nan
    with pytest.raises(ValueError):
        small().fit(Xf, y)


@pytest.mark.parametrize(
    "params, match",
    [
        (dict(categorical_features=[3]), "out of range"),
        (dict(categorical_features=[-1]), "out of range"),
        (dict(categorical_features=[1, 1]), "duplicates"),
        (dict(categorical_features=[0]), "non-negative integer codes"),
        (dict(categorical_features=[True, False]), "boolean mask"),
        (dict(categorical_features=[1.5]), "must contain ints"),
        (dict(categorical_features=[[1]]), "1-dimensional"),
        (dict(categorical_features=["x"]), "feature names"),
        (dict(categorical_cardinalities=[K - 1]), "only"),
        (dict(categorical_cardinalities=[0]), ">= 1"),
        (dict(categorical_cardinalities=[K, K]), "one entry per"),
        (dict(categorical_features=None, categorical_cardinalities=[K]), "without categorical_features"),
        (dict(categorical_cardinalities=[2**16 + 1]), "at most"),
        (dict(unknown_category="ignore"), "unknown_category"),
        (dict(matching_type=OrderedBound()), "OrderedBound cannot match"),
        (dict(categorical_mutation=CategoryBitFlip(rate=-1.0)), "rate"),
        (dict(categorical_mutation=Halfnorm()), "categorical mutation"),
    ],
)
def test_parameter_validation(data, params, match):
    X, y = data
    with pytest.raises(ValueError, match=match):
        small(**params).fit(X, y)


def test_too_many_inferred_categories(data):
    X, y = data
    X = X.copy()
    X[0, 1] = 2**16
    with pytest.raises(ValueError, match="at most"):
        small().fit(X, y)


# ---------------------------------------------------------------- categorical mutation
def test_no_categorical_mutation_keeps_single_categories(data):
    X, y = data
    m = small(categorical_mutation=CategoryBitFlip(rate=0.0), n_iter=3).fit(X, y)
    # masks start as {category of the origin} and are never changed (crossover swaps whole sets)
    assert all(r.categories[0].size == 1 for r in m.pool_)


@pytest.mark.parametrize("mutation", [CategoryBitFlip(), CategoryIncrease(rate=2.0)])
def test_categorical_mutations_reproducible_and_parallel(data, mutation):
    X, y = data
    a = small(categorical_mutation=mutation, n_iter=3).fit(X, y)
    b = small(categorical_mutation=clone(mutation), n_iter=3, n_jobs=3).fit(X, y)
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    cfg = json.loads(a.model_.config_json())
    assert cfg["categorical_mutation"] == "class:" + type(mutation)._suprb_name
    assert cfg["categorical_mutation__rate"] == mutation.rate


def test_default_categorical_mutation_depends_on_numeric_mutation(data):
    X, y = data
    grow = small(rule_discovery=ES1xLambda(n_iter=150, delay=20, mutation=HalfnormIncrease()), n_iter=2).fit(X, y)
    explicit = small(rule_discovery=ES1xLambda(n_iter=150, delay=20, mutation=HalfnormIncrease()), n_iter=2,
                     categorical_mutation=CategoryIncrease()).fit(X, y)
    np.testing.assert_array_equal(grow.predict(X), explicit.predict(X))
    flip = small(rule_discovery=ES1xLambda(n_iter=150, delay=20, mutation=Halfnorm()), n_iter=2).fit(X, y)
    explicit = small(rule_discovery=ES1xLambda(n_iter=150, delay=20, mutation=Halfnorm()), n_iter=2,
                     categorical_mutation=CategoryBitFlip()).fit(X, y)
    np.testing.assert_array_equal(flip.predict(X), explicit.predict(X))


# ---------------------------------------------------------------- persistence / sklearn
def test_json_and_pickle_roundtrip(data, fitted, tmp_path):
    X, y = data
    Xq = X.copy()
    Xq[:30, 1] = np.nan
    loaded = suprb_cpp.json.loads(fitted.to_json())
    np.testing.assert_array_equal(loaded.predict(Xq), fitted.predict(Xq))
    assert isinstance(loaded.matching_type, MixedBound)
    assert list(loaded.categorical_features) == [1] and loaded.unknown_category == "dontcare"
    np.testing.assert_array_equal(loaded.categorical_features_, [1])
    assert [r.categories[0].tolist() for r in loaded.pool_] == [
        r.categories[0].tolist() for r, g in zip(fitted.pool_, fitted.elitist_.genome) if g
    ]
    # the loaded parameters reproduce the model when refitted
    refit = clone(loaded).set_params(n_iter=fitted.n_iter).fit(X, y)
    np.testing.assert_array_equal(refit.predict(X), fitted.predict(X))
    p = pickle.loads(pickle.dumps(fitted))
    np.testing.assert_array_equal(p.predict(Xq), fitted.predict(Xq))
    np.testing.assert_array_equal(p.categorical_cardinalities_, [K])
    suprb_cpp.json.dump(clone(fitted).fit(X, y), tmp_path / "m.json")
    np.testing.assert_array_equal(suprb_cpp.json.load(tmp_path / "m.json").predict(Xq), fitted.predict(Xq))


def test_cleanup_keeps_categories(data, fitted):
    X, y = data
    m = clone(fitted).fit(X, y, cleanup=True)
    np.testing.assert_array_equal(m.predict(X), fitted.predict(X))
    assert all(r.categories for r in m.pool_)


def test_pipeline_with_ordinal_encoder_and_grid_search(data):
    pd = pytest.importorskip("pandas")
    X, y = data
    names = np.array(["red", "green", "blue", "cyan", "magenta", "yellow"])
    df = pd.DataFrame({"x0": X[:, 0], "colour": names[X[:, 1].astype(int)], "x2": X[:, 2]})
    pre = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), ["colour"])],
        remainder=MinMaxScaler(feature_range=(-1, 1)),  # numeric features onto [-1, 1]
    )
    pipe = make_pipeline(pre, small(categorical_features=[0], n_iter=3))
    grid = GridSearchCV(pipe, {"suprb__unknown_category": ["dontcare", "nomatch"]}, cv=2).fit(df, y)
    assert grid.best_score_ > 0.5
    new = df.head(10).assign(colour="black")  # unknown category -> NaN code
    assert np.all(np.isfinite(grid.predict(new)))
