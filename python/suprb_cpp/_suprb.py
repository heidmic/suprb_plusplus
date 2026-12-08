"""The sklearn estimators ``suprb_cpp.SupRB``, ``SupRBRegressor`` and ``SupRBClassifier``."""

from __future__ import annotations

import logging
import numbers
import traceback
import warnings
from dataclasses import dataclass

import json as _json

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.metaestimators import available_if
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from . import _core

__all__ = [
    "SupRB", "SupRBRegressor", "SupRBClassifier", "Rule", "Solution", "PopulationEmptyWarning", "PredictionWarning", "OutOfBoundsWarning",
    "UnknownCategoryWarning", "DefaultRuleWarning", "to_spec",
]

logger = logging.getLogger("suprb_cpp")


class PopulationEmptyWarning(RuntimeWarning):
    """The rule pool is still empty after rule discovery (as ``suprb``'s warning)."""


class PredictionWarning(UserWarning):
    """Base class of the warnings ``predict`` issues about individual samples (see ``SupRB.diagnose``)."""


class OutOfBoundsWarning(PredictionWarning):
    """Some samples have a numeric feature outside the training input space (``input_space_``)."""


class UnknownCategoryWarning(PredictionWarning):
    """Some samples have a categorical code that is unknown to the model (see ``unknown_category``)."""


class DefaultRuleWarning(PredictionWarning):
    """Some samples are not matched by any rule and are predicted by the default rule."""


# ============================================================================ fitted-state views
@dataclass(frozen=True)
class Rule:
    """A fitted rule: interval condition ``bounds`` (n_features, 2) and a local Ridge model.

    Classification rules have ``proba`` (class frequencies of the match set, in
    the order of ``classes_``) instead of a Ridge model; ``predict`` then returns
    these probabilities for every row.

    With categorical features, ``categories[p]`` holds the admitted category codes of
    column ``categorical_features[p]`` (its ``bounds`` row is then ignored), and the
    local model adds ``category_coef[p][code]`` (one-hot coefficients) to the linear
    part over the numeric columns (``coef`` is 0 for categorical columns).
    """

    bounds: np.ndarray
    coef: np.ndarray
    intercept: float
    error: float
    fitness: float
    experience: float
    is_fitted: bool
    categorical_features: tuple = ()
    categories: tuple = ()
    category_coef: tuple = ()
    cardinalities: tuple = ()
    unknown_category: str = "dontcare"
    proba: np.ndarray | None = None

    def _numeric(self, n_features: int) -> np.ndarray:
        num = np.ones(n_features, dtype=bool)
        num[list(self.categorical_features)] = False
        return num

    @staticmethod
    def _known(v: np.ndarray, k: int) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            return (v >= 0) & (v < k) & (v == np.floor(v))

    def matches(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        num = self._numeric(X.shape[1])
        m = np.all((self.bounds[num, 0] <= X[:, num]) & (X[:, num] <= self.bounds[num, 1]), axis=1)
        for j, cats, k in zip(self.categorical_features, self.categories, self.cardinalities):
            v = X[:, j]
            known = self._known(v, k)
            ok = known & np.isin(v, cats)
            if self.unknown_category == "dontcare" and len(cats) == k:
                ok |= ~known
            m &= ok
        return m

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.proba is not None:
            return np.tile(self.proba, (X.shape[0], 1))
        if not self.categorical_features:
            return X @ self.coef + self.intercept
        num = self._numeric(X.shape[1])
        p = X[:, num] @ self.coef[num] + self.intercept
        for j, coef, k in zip(self.categorical_features, self.category_coef, self.cardinalities):
            v = X[:, j]
            known = self._known(v, k)
            p[known] += coef[v[known].astype(np.int64)]
        return p


@dataclass(frozen=True)
class Solution:
    """A solution (subset of the pool). ``fitness`` is a vector for multi-objective SC."""

    genome: np.ndarray
    error: float
    fitness: float | np.ndarray
    complexity: int


# ============================================================================ spec conversion
_PRIMITIVES = (str, bool, int, float, type(None))


def _full_name(obj) -> str:
    cls = type(obj)
    return getattr(cls, "_suprb_name", "") or f"{cls.__module__}.{cls.__qualname__}"


def to_spec(value):
    """Convert a (nested) component into the spec understood by the C++ factory.

    Accepts SupRB C++ parameter objects, the corresponding objects of the Python
    reference package ``suprb`` and ``sklearn.linear_model.Ridge``.
    """
    if isinstance(value, BaseEstimator):
        spec = {"__class__": _full_name(value)}
        for key, v in value.get_params(deep=False).items():
            spec[key] = to_spec(v)
        return spec
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, _PRIMITIVES) or isinstance(value, np.ndarray):
        return value
    if isinstance(value, (list, tuple)):
        return np.asarray(value, dtype=float)
    if type(value).__module__.startswith("suprb."):
        # Plain (non-BaseEstimator) helper objects of the reference, e.g. FilterSubpopulation.
        return {"__class__": _full_name(value)}
    raise TypeError(f"cannot pass a parameter of type {type(value).__name__} to SupRB C++")


def _seed(random_state):
    if random_state is None:
        return None
    if isinstance(random_state, numbers.Integral) and not isinstance(random_state, bool):
        if random_state < 0:
            raise ValueError(f"random_state must be a non-negative int, got {random_state}")
        return int(random_state)
    raise ValueError(
        "random_state must be None or a non-negative int (SupRB C++ uses its own generator, "
        f"a numpy RandomState/Generator cannot be passed), got {type(random_state).__name__}"
    )


def _check_int(name, value, minimum):
    if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}")
    return int(value)


_UNKNOWN_CATEGORY = ("dontcare", "nomatch")
_DEFAULT_RULE = ("zero", "mean", "linear")
_TASKS = ("regression", "classification")
_OUT_OF_BOUNDS = ("default", "clamp", "extrapolate")
# Every rule stores a bitset and k one-hot coefficients per categorical feature.
_MAX_CATEGORIES = 2**16

# Columns of SupRB.history_ (in this order); the rest are float64.
_HISTORY_KEYS = (
    "iteration", "error", "fitness", "complexity", "training_score", "coverage", "mean_experience",
    "mean_volume", "pool_size", "rules_requested", "rules_accepted", "rd_candidates", "rd_fits", "rd_seconds",
    "sc_seconds",
    "early_stopping_counter", "hypervolume", "pareto_front_size",
)
_HISTORY_INT_KEYS = frozenset(
    {"iteration", "complexity", "pool_size", "rules_requested", "rules_accepted", "rd_candidates", "rd_fits",
     "early_stopping_counter",
     "pareto_front_size"}
)


# ============================================================================ estimator
class _BaseSupRB(BaseEstimator):
    """SupRB — the supervised rule-based learning system, C++ backend.

    Drop-in replacement for ``suprb.SupRB`` (same parameters and defaults);
    ``SupRBRegressor`` is the same class. ``SupRBClassifier`` (C++ extension,
    see below) takes the same parameters.
    Components are configured with the classes in ``suprb_cpp.optimizer`` /
    ``suprb_cpp.rule`` / ``suprb_cpp.solution`` (or the identical classes of the
    Python package ``suprb``).

    Parameters
    ----------
    rule_discovery : ES1xLambda, NoveltySearch or RandomSearch, default=None (ES1xLambda())
    solution_composition : GeneticAlgorithm or StrengthParetoEvolutionaryAlgorithm2,
        default=None (GeneticAlgorithm())
    matching_type : OrderedBound or MixedBound, default=None
        ``None``: ``OrderedBound`` for purely numeric data, ``MixedBound`` with
        ``categorical_features``.
    n_iter : int, default=32
        Number of alternating RD/SC iterations.
    n_initial_rules : int, default=0
    n_rules : int, default=4
        Rules discovered per iteration.
    random_state : int, default=None
    verbose : int, default=1
        Console output: 1 final summary, 2 one line per iteration, 4 steps.
    logger : None
        Only ``None`` is supported; kept for signature compatibility. Use
        ``history_`` (always recorded) or ``callback`` instead.
    n_jobs : int, default=1
        Threads used for rule discovery; ``<= 0``: all hardware threads.
    early_stopping_patience : int, default=-1
    early_stopping_delta : float, default=0
    callback : callable, default=None
        ``callback(record) -> bool | None``, called after every iteration with
        that iteration's ``history_`` record (dict). Returning ``True`` stops
        training (``stop_reason_ == "callback"``); exceptions propagate.
        Use it for MLflow/TensorBoard logging, time limits or progress bars.
    categorical_features : array-like of int, bool or str, default=None
        Categorical columns (C++ extension): indices, a boolean mask of length
        ``n_features`` or feature names (if ``X`` is a DataFrame). Such a column
        must hold integer codes ``0..k-1`` (e.g. from ``OrdinalEncoder``); rules
        match it by a *set* of admitted categories instead of an interval, and the
        local Ridge model uses a one-hot encoding of the admitted categories.
    categorical_cardinalities : array-like of int, default=None
        Number of categories ``k`` per entry of ``categorical_features``;
        ``None``: largest training code + 1. Set it if some categories may be
        missing from the training data.
    unknown_category : {"dontcare", "nomatch"}, default="dontcare"
        Treatment of codes not in ``0..k-1`` (including NaN) in ``predict``:
        ``"dontcare"`` — only rules admitting *every* category of that feature
        match; ``"nomatch"`` — no rule matches (default rule, like uncovered
        numeric inputs). Unknown codes are an error in ``fit``.
    categorical_mutation : CategoryBitFlip or CategoryIncrease, default=None
        Mutation of the category sets in rule discovery. ``None``:
        ``CategoryIncrease`` for ``HalfnormIncrease``/``UniformIncrease``, else
        ``CategoryBitFlip``.
    default_rule : {"zero", "mean", "linear"} or None, default=None
        Prediction for samples that no rule of a solution matches (C++
        extension): ``"zero"`` as the reference, ``"mean"`` the training mean of
        ``y``, ``"linear"`` a Ridge model fitted once on all training data. The
        default rule is part of every solution: solution composition sees its
        predictions in the error, it does not count towards the complexity and
        it cannot be deselected (``default_rule_``). For classification,
        ``"zero"`` predicts uniform class probabilities, ``"mean"`` the training
        class frequencies, and ``"linear"`` is not available. ``None``:
        ``"zero"`` for regression (as the reference), ``"mean"`` for
        classification.
    oob_tolerance : float, default=0.005
        Prediction (C++ extension): numeric inputs within ``oob_tolerance`` times
        the feature's range of ``input_space_`` count as inside: they are matched
        as if clamped to it, the local models are evaluated at the real value,
        and they are not reported. ``0`` reproduces the reference (only
        floating-point noise is absorbed).
    out_of_bounds : {"default", "clamp", "extrapolate"}, default="default"
        Prediction for samples further outside (C++ extension): ``"default"``
        the default rule; ``"clamp"`` the prediction at the sample clamped to
        ``input_space_`` (constant continuation); ``"extrapolate"`` the rules
        matching the clamped sample, evaluated at the real sample. Such samples
        are reported in all cases (``OutOfBoundsWarning``, ``diagnose``).
        Both parameters are read at predict time and also apply after ``fit``
        or loading.

    Classification (C++ extension)
    ------------------------------
    Rules predict the class frequencies of their match set; the rule error
    (rule fitness, mixing weights, acceptance) is their Brier score. Solution
    composition uses ``1 - balanced accuracy`` of the mixed prediction as the
    solution error, so the elitist and the Pareto front are chosen by a metric
    that is insensitive to class imbalance (``history_["training_score"]`` is
    the balanced accuracy). Classification is ``SupRBClassifier``; ``SupRB``
    always treats ``y`` as a regression target, also for integer labels.

    Attributes
    ----------
    task_ : {"regression", "classification"}
        ``"regression"`` for ``SupRB``, ``"classification"`` for ``SupRBClassifier``.
    classes_ : ndarray of shape (n_classes,)
        ``SupRBClassifier`` only: the class labels (``predict_proba`` columns).
    pool_ : list of Rule
    elitist_ : Solution
    pareto_front_ : list of Solution or None (SPEA2 only)
    input_space_ : ndarray of shape (n_features, 2)
    step_ : int
    is_error_ : bool
    n_features_in_ : int
    history_ : dict of str -> ndarray
        Per-iteration diagnostics (``pandas.DataFrame(history_)`` works):
        ``iteration, error, fitness, complexity, training_score, coverage,
        mean_experience, mean_volume, pool_size, rules_requested, rules_accepted,
        rd_candidates, rd_fits, rd_seconds, sc_seconds, early_stopping_counter, hypervolume,
        pareto_front_size`` and, for multi-objective SC, ``objectives``
        (n_iterations, n_objectives). ``coverage`` is the share of training
        samples matched by at least one rule of the elitist (unmatched samples
        are predicted by the default rule). Cost of the iteration's rule
        discovery (C++ extension): ``rd_candidates`` counts every candidate
        rule whose match set was computed (incl. rules that match nothing and
        rejected ones), i.e. its search budget; ``rd_fits`` counts the local
        models actually computed (a reused model of an identical match set and
        only-matched novelty search children do not count), i.e. its
        computational cost. Kept by pickling, empty for JSON-loaded models.
    stop_reason_ : str
        ``"completed"``, ``"early_stopping"``, ``"callback"`` or ``"error"``.
    initial_rules_accepted_ : int
    initial_rules_candidates_, initial_rules_fits_ : int
        Cost of the initial rules (``n_initial_rules``), as in ``history_``.
    total_rd_candidates_, total_rd_fits_ : int
        Cost of the whole fit: initial rules plus all ``history_`` entries
        (0 for JSON-loaded models; not part of the JSON format).
    categorical_features_ : ndarray of int
        Indices of the categorical columns (empty for purely numeric data).
    categorical_cardinalities_ : ndarray of int
        Number of categories per entry of ``categorical_features_``.
    default_rule_ : Rule
        The fitted default rule; ``default_rule_.predict(X)`` is what unmatched
        samples get (its ``bounds`` are the bounding box of the training data
        and play no role in matching).

    Events are also reported on the ``logging`` logger ``"suprb_cpp"`` (INFO:
    early stop / stop by callback, DEBUG: fit summary) and as
    ``PopulationEmptyWarning``.

    ``predict`` warns about individual samples: ``OutOfBoundsWarning`` (a numeric
    feature outside ``input_space_``), ``UnknownCategoryWarning`` and
    ``DefaultRuleWarning`` (no rule matches; this can also happen inside the input
    space). All derive from ``PredictionWarning``, so they can be filtered
    together, e.g. ``warnings.simplefilter("ignore", suprb_cpp.PredictionWarning)``.
    ``diagnose(X)`` returns which samples are affected.
    """

    def __init__(
        self,
        rule_discovery=None,
        solution_composition=None,
        matching_type=None,
        n_iter: int = 32,
        n_initial_rules: int = 0,
        n_rules: int = 4,
        random_state: int = None,
        verbose: int = 1,
        logger=None,
        n_jobs: int = 1,
        early_stopping_patience: int = -1,
        early_stopping_delta: float = 0,
        callback=None,
        categorical_features=None,
        categorical_cardinalities=None,
        unknown_category: str = "dontcare",
        categorical_mutation=None,
        default_rule: str | None = None,
        oob_tolerance: float = 0.005,
        out_of_bounds: str = "default",
    ):
        self.rule_discovery = rule_discovery
        self.solution_composition = solution_composition
        self.matching_type = matching_type
        self.n_iter = n_iter
        self.n_initial_rules = n_initial_rules
        self.n_rules = n_rules
        self.random_state = random_state
        self.verbose = verbose
        self.logger = logger
        self.n_jobs = n_jobs
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_delta = early_stopping_delta
        self.callback = callback
        self.categorical_features = categorical_features
        self.categorical_cardinalities = categorical_cardinalities
        self.unknown_category = unknown_category
        self.categorical_mutation = categorical_mutation
        self.default_rule = default_rule
        self.oob_tolerance = oob_tolerance
        self.out_of_bounds = out_of_bounds

    # ------------------------------------------------------------------ sklearn tags
    # "regression" or "classification", fixed by the public subclass
    _task = None

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        # Unlike the Python reference, no non_deterministic tag: with a fixed
        # random_state the result is reproducible (also independent of n_jobs),
        # so scikit-learn runs its consistency and invariance checks.
        if tags.regressor_tags is not None:
            tags.regressor_tags.poor_score = True
        if tags.classifier_tags is not None:
            tags.classifier_tags.poor_score = True
        return tags

    # ------------------------------------------------------------------ categorical features
    def _categorical_indices(self, n_features: int) -> list[int]:
        """Resolve ``categorical_features`` (indices, boolean mask or column names) to indices."""
        cf = self.categorical_features
        if cf is None:
            return []
        if isinstance(cf, (str, numbers.Integral)):
            cf = [cf]
        arr = np.asarray(cf)
        if arr.ndim != 1:
            raise ValueError("categorical_features must be 1-dimensional")
        if arr.size == 0:
            return []
        if arr.dtype == bool:
            if arr.shape[0] != n_features:
                raise ValueError(
                    f"categorical_features as boolean mask must have length n_features={n_features}, "
                    f"got {arr.shape[0]}"
                )
            return [int(j) for j in np.flatnonzero(arr)]
        if arr.dtype.kind in "US" or (arr.dtype == object and all(isinstance(v, str) for v in arr)):
            names = getattr(self, "feature_names_in_", None)
            if names is None:
                raise ValueError("categorical_features given by name requires X with feature names (a DataFrame)")
            lookup = {str(n): i for i, n in enumerate(names)}
            missing = [str(v) for v in arr if str(v) not in lookup]
            if missing:
                raise ValueError(f"categorical_features: unknown feature names {missing}")
            idx = [lookup[str(v)] for v in arr]
        else:
            idx = []
            for v in arr.tolist():
                if not isinstance(v, numbers.Integral) or isinstance(v, bool):
                    raise ValueError(f"categorical_features must contain ints, bools or str, got {v!r}")
                if not 0 <= v < n_features:
                    raise ValueError(f"categorical feature index {v} out of range [0, {n_features})")
                idx.append(int(v))
        if len(set(idx)) != len(idx):
            raise ValueError("categorical_features contains duplicates")
        return idx

    def _categorical_config(self, X: np.ndarray) -> tuple[list[int], list[int]]:
        """Validate the categorical parameters against the training data."""
        if self.unknown_category not in _UNKNOWN_CATEGORY:
            raise ValueError(f"unknown_category must be one of {_UNKNOWN_CATEGORY}, got {self.unknown_category!r}")
        idx = self._categorical_indices(X.shape[1])
        card = self.categorical_cardinalities
        card = [] if card is None else list(np.atleast_1d(np.asarray(card)).tolist())
        if card and not idx:
            raise ValueError("categorical_cardinalities given without categorical_features")
        if card and len(card) != len(idx):
            raise ValueError(
                f"categorical_cardinalities must have one entry per categorical feature ({len(idx)}), got {len(card)}"
            )
        card = [_check_int("categorical_cardinalities", k, 1) for k in card]
        for p, j in enumerate(idx):
            v = X[:, j]
            if np.any(v < 0) or np.any(v != np.floor(v)):
                raise ValueError(f"categorical feature {j} must contain non-negative integer codes")
            if card and v.size and v.max() >= card[p]:
                raise ValueError(
                    f"categorical feature {j} has code {int(v.max())} but only {card[p]} categories"
                )
            k = card[p] if card else int(v.max()) + 1
            if k > _MAX_CATEGORIES:
                raise ValueError(
                    f"categorical feature {j} has {k} categories (at most {_MAX_CATEGORIES} are supported; "
                    "group rare categories or treat the feature as numeric)"
                )
        return idx, card

    @property
    def categorical_features_(self) -> np.ndarray:
        check_is_fitted(self, "model_")
        s = self.model_.schema()
        return np.asarray([] if s is None else s["categorical_features"], dtype=np.int64)

    @property
    def categorical_cardinalities_(self) -> np.ndarray:
        check_is_fitted(self, "model_")
        s = self.model_.schema()
        return np.asarray([] if s is None else s["cardinalities"], dtype=np.int64)

    # ------------------------------------------------------------------ fit / predict
    def _make_model(self, categorical=([], []), task="regression", n_classes=0) -> "_core.Model":
        if self.logger is not None:
            raise ValueError(
                "SupRB C++ does not support suprb loggers; use history_ (recorded on every fit) "
                "or callback=... for custom per-iteration logging"
            )
        if self.callback is not None and not callable(self.callback):
            raise ValueError(f"callback must be callable or None, got {type(self.callback).__name__}")
        return _core.Model(
            rule_discovery=to_spec(self.rule_discovery),
            solution_composition=to_spec(self.solution_composition),
            matching_type=to_spec(self.matching_type),
            n_iter=_check_int("n_iter", self.n_iter, 0),
            n_initial_rules=_check_int("n_initial_rules", self.n_initial_rules, 0),
            n_rules=_check_int("n_rules", self.n_rules, 0),
            random_state=_seed(self.random_state),
            verbose=_check_int("verbose", self.verbose, -(2**31)),
            n_jobs=_check_int("n_jobs", self.n_jobs, -(2**31)),
            early_stopping_patience=_check_int("early_stopping_patience", self.early_stopping_patience, -(2**31)),
            early_stopping_delta=float(self.early_stopping_delta),
            categorical_features=categorical[0],
            categorical_cardinalities=categorical[1],
            unknown_category=self.unknown_category,
            categorical_mutation=to_spec(self.categorical_mutation),
            default_rule=self._resolve_default_rule(task),
            **dict(zip(("oob_tolerance", "out_of_bounds"), self._bounds_policy())),
            task=task,
            n_classes=n_classes,
        )

    def _resolve_default_rule(self, task):
        if self.default_rule is None:
            return "mean" if task == "classification" else "zero"
        rule = self._check_choice("default_rule", self.default_rule, _DEFAULT_RULE)
        if task == "classification" and rule == "linear":
            raise ValueError("default_rule='linear' is not available for classification; use 'mean', 'zero' or None")
        return rule

    def _is_classifier(self) -> bool:
        return self._task == "classification"

    def _bounds_policy(self):
        tol = self.oob_tolerance
        if isinstance(tol, bool) or not isinstance(tol, numbers.Real) or not np.isfinite(tol) or tol < 0:
            raise ValueError(f"oob_tolerance must be a finite number >= 0, got {tol!r}")
        return float(tol), self._check_choice("out_of_bounds", self.out_of_bounds, _OUT_OF_BOUNDS)

    @staticmethod
    def _check_choice(name, value, choices):
        if not isinstance(value, str) or value not in choices:
            raise ValueError(f"{name} must be one of {choices}, got {value!r}")
        return value

    def fit(self, X, y, cleanup: bool = False):
        """Fit SupRB.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)
        cleanup : bool, default=False
            Keep only the elitist's rules afterwards (as ``suprb.SupRB.fit``);
            the model can then only predict.
        """
        X, y = validate_data(self, X, y, ensure_2d=True, y_numeric=self._task == "regression", dtype=np.float64)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()
        if y.ndim != 1:
            raise ValueError("SupRB C++ supports only single-output targets (y of shape (n_samples,))")

        task = self._task
        n_classes = 0
        if task == "classification":
            check_classification_targets(y)
            classes, codes = np.unique(y, return_inverse=True)
            if classes.size < 2:
                raise ValueError(f"classification needs samples of at least 2 classes in y, "
                                 f"but y contains only one class: {classes[0]!r}")
            y, n_classes = codes.astype(np.float64), int(classes.size)
        else:
            y = np.asarray(y, dtype=np.float64)
        model = self._make_model(self._categorical_config(X), task, n_classes)
        self.task_ = task
        if task == "classification":
            self.classes_ = classes
        self.is_error_ = False
        # Exceptions raised by the user callback must propagate unchanged; any other
        # error becomes the reference's "bad configuration" warning (graceful exit).
        callback_error = []

        def callback(record):
            try:
                return self.callback(record)
            except BaseException as e:
                callback_error.append(e)
                raise

        try:
            model.fit(X, y, None if self.callback is None else callback)
        except (KeyboardInterrupt, MemoryError):
            raise
        except Exception as e:  # graceful exit, as in suprb.SupRB._catch_errors
            if callback_error and e is callback_error[0]:
                raise
            warnings.warn(
                f"An error has occurred. This is likely due to a bad configuration:\n{e}\n"
                f"Traceback:\n{traceback.format_exc()}"
            )
            self.is_error_ = True
        self.model_ = model
        self.history_ = self._history_arrays(model.history())
        self.stop_reason_ = "error" if self.is_error_ else model.stop_reason
        self.initial_rules_accepted_ = model.initial_rules_accepted
        self.initial_rules_candidates_ = model.initial_rules_candidates
        self.initial_rules_fits_ = model.initial_rules_fits
        self.total_rd_candidates_ = model.total_rd_candidates
        self.total_rd_fits_ = model.total_rd_fits
        self._report(model.messages())
        if cleanup and not self.is_error_:
            model.cleanup()
        self.is_fitted_ = True
        return self

    @staticmethod
    def _history_arrays(records) -> dict:
        """Per-iteration records (list of dicts) -> dict of 1-D arrays, one entry per iteration."""
        h = {
            k: np.asarray([r[k] for r in records], dtype=np.int64 if k in _HISTORY_INT_KEYS else np.float64)
            for k in _HISTORY_KEYS
        }
        if records and "objectives" in records[0]:
            h["objectives"] = np.vstack([r["objectives"] for r in records])
        return h

    def _report(self, messages):
        """Forward the C++ fit messages to ``warnings`` / the ``suprb_cpp`` logger."""
        for level, text in messages:
            if level == "warning":
                if "population is empty" in text:
                    warnings.warn(text[len("warning: "):] if text.startswith("warning: ") else text,
                                  PopulationEmptyWarning, stacklevel=3)
                else:
                    warnings.warn(text, RuntimeWarning, stacklevel=3)
            elif level == "info":
                logger.info(text)
            # errors already became the graceful-exit warning in fit()
        h = self.history_
        if len(h["iteration"]):
            logger.debug(
                "fit finished (%s) after %d iterations: error=%.6g complexity=%d coverage=%.3f pool=%d "
                "rd=%.3fs sc=%.3fs",
                self.stop_reason_, len(h["iteration"]), h["error"][-1], h["complexity"][-1], h["coverage"][-1],
                h["pool_size"][-1], h["rd_seconds"].sum(), h["sc_seconds"].sum(),
            )

    def _validate_predict_X(self, X) -> np.ndarray:
        check_is_fitted(self)
        cat = self.categorical_features_
        if cat.size == 0:
            X = validate_data(self, X, ensure_2d=True, reset=False, dtype=np.float64)
        else:
            # NaN in a categorical column is an unknown category (see unknown_category)
            X = validate_data(self, X, ensure_2d=True, reset=False, dtype=np.float64, ensure_all_finite="allow-nan")
            num = np.ones(X.shape[1], dtype=bool)
            num[cat] = False
            if np.isnan(X[:, num]).any():
                raise ValueError("Input X contains NaN in a numeric (non-categorical) feature.")
        return X

    def predict(self, X) -> np.ndarray:
        """Predict ``X`` (classification: class labels); warns about out-of-bounds,
        unknown-category and unmatched samples."""
        X = self._validate_predict_X(X)
        classifier = getattr(self, "task_", "regression") == "classification"
        if getattr(self, "is_error_", False):
            return np.full(X.shape[0], self.classes_[0]) if classifier else np.zeros(X.shape[0])
        self.model_.set_bounds_policy(*self._bounds_policy())
        pred, report = self.model_.predict(X, report=True)
        self._warn_report(report, X.shape[0])
        return self.classes_[pred.astype(np.int64)] if classifier else pred

    @available_if(_is_classifier)
    def predict_proba(self, X) -> np.ndarray:
        """Classification: class probabilities of shape (n_samples, n_classes), columns
        in the order of ``classes_`` (the mixed class frequencies of the matching
        rules, or the default rule's); warns like ``predict``."""
        X = self._validate_predict_X(X)
        if getattr(self, "is_error_", False):
            return np.full((X.shape[0], self.classes_.size), 1.0 / self.classes_.size)
        self.model_.set_bounds_policy(*self._bounds_policy())
        proba, report = self.model_.predict(X, report=True, proba=True)
        self._warn_report(report, X.shape[0])
        return proba

    @available_if(_is_classifier)
    def predict_log_proba(self, X) -> np.ndarray:
        with np.errstate(divide="ignore"):
            return np.log(self.predict_proba(X))

    def diagnose(self, X) -> dict:
        """Which samples of ``X`` ``predict`` would treat specially.

        Returns
        -------
        dict with boolean masks of shape (n_samples,)
            ``"out_of_bounds"`` (a numeric feature outside ``input_space_`` by
            more than ``oob_tolerance``),
            ``"unknown_category"`` and ``"unmatched"`` (no rule matches, the
            default rule predicts), plus ``"out_of_bounds_per_feature"``
            (n_features,): number of samples outside the input space per feature.
            The masks are independent: unmatched samples may lie inside the
            input space, out-of-bounds samples may still be matched.
        """
        X = self._validate_predict_X(X)
        n = X.shape[0]
        masks = {k: np.zeros(n, dtype=bool) for k in ("out_of_bounds", "unknown_category", "unmatched")}
        if getattr(self, "is_error_", False):  # graceful-exit model: nothing to match
            masks["unmatched"][:] = True
            masks["out_of_bounds_per_feature"] = np.zeros(X.shape[1], dtype=np.int64)
            return masks
        self.model_.set_bounds_policy(*self._bounds_policy())
        _, report = self.model_.predict(X, report=True)
        for k in masks:
            masks[k][report[k]] = True
        masks["out_of_bounds_per_feature"] = report["out_of_bounds_per_feature"]
        return masks

    @staticmethod
    def _warn_report(report, n):
        def share(rows):
            return f"{len(rows)} of {n} samples ({100.0 * len(rows) / n:.1f}%)"

        oob = report["out_of_bounds"]
        if len(oob):
            per = report["out_of_bounds_per_feature"]
            cols = ", ".join(f"{j}: {per[j]}" for j in np.flatnonzero(per))
            warnings.warn(f"{share(oob)} are outside the training input space by more than oob_tolerance "
                          f"(per feature {{{cols}}}); "
                          "see diagnose(X)", OutOfBoundsWarning, stacklevel=3)
        if len(report["unknown_category"]):
            warnings.warn(f"{share(report['unknown_category'])} have an unknown category; see diagnose(X)",
                          UnknownCategoryWarning, stacklevel=3)
        if len(report["unmatched"]):
            warnings.warn(f"{share(report['unmatched'])} are not matched by any rule and are predicted by the "
                          "default rule; see diagnose(X)", DefaultRuleWarning, stacklevel=3)

    # ------------------------------------------------------------------ fitted state
    def _rule(self, d) -> Rule:
        if "categories" in d:
            s = self.model_.schema()
            d = dict(
                d,
                categorical_features=tuple(s["categorical_features"]),
                cardinalities=tuple(s["cardinalities"]),
                unknown_category=s["unknown_category"],
            )
        return Rule(**d)

    @staticmethod
    def _solution(d) -> Solution:
        f = d["fitness"]
        return Solution(d["genome"], d["error"], np.asarray(f) if isinstance(f, list) else f, d["complexity"])

    @property
    def pool_(self) -> list[Rule]:
        check_is_fitted(self, "model_")
        return [self._rule(d) for d in self.model_.pool()]

    @property
    def default_rule_(self) -> Rule:
        check_is_fitted(self, "model_")
        d = self.model_.default_rule()
        if d is None:  # JSON files without a default rule: constant 0 (classification: uniform)
            space = self.input_space_
            d = dict(bounds=space, coef=np.zeros(len(space)), intercept=0.0, error=float("nan"),
                     fitness=float("nan"), experience=0.0, is_fitted=True)
            classifier = getattr(self, "task_", None) == "classification"
            if classifier:
                d["proba"] = np.full(self.classes_.size, 1.0 / self.classes_.size)
            s = self.model_.schema()
            if s is not None:
                d["categories"] = tuple(np.arange(k) for k in s["cardinalities"])
                d["category_coef"] = () if classifier else tuple(np.zeros(k) for k in s["cardinalities"])
        return self._rule(d)

    @property
    def elitist_(self) -> Solution:
        check_is_fitted(self, "model_")
        return self._solution(self.model_.elitist())

    @property
    def pareto_front_(self) -> list[Solution] | None:
        check_is_fitted(self, "model_")
        front = self.model_.pareto_front()
        return None if front is None else [self._solution(d) for d in front]

    @property
    def input_space_(self) -> np.ndarray:
        check_is_fitted(self, "model_")
        return self.model_.input_space()

    @property
    def step_(self) -> int:
        check_is_fitted(self, "model_")
        return self.model_.step

    def to_json(self, indent: int | None = None) -> str:
        """Model as JSON in the format of ``suprb.json.dump`` (Python can load it).

        A loaded model is returned as loaded: ``oob_tolerance`` / ``out_of_bounds``
        changed afterwards are not written.
        """
        check_is_fitted(self, "model_")
        if not self.model_.is_loaded:
            self.model_.set_bounds_policy(*self._bounds_policy())
        text = self.model_.to_json(-1 if indent is None else indent)
        if getattr(self, "task_", None) != "classification":
            return text
        # The class labels are only known here: add them to the C++ "task" entry.
        doc = _json.loads(text)
        doc["task"]["classes"] = self.classes_.tolist()
        return _json.dumps(doc, indent=indent)

    def _cleanup(self):
        """Keep only the elitist's rules (``suprb.SupRB._cleanup``)."""
        check_is_fitted(self, "model_")
        self.model_.cleanup()


# ============================================================================ public estimators
class SupRB(RegressorMixin, _BaseSupRB):
    __doc__ = _BaseSupRB.__doc__
    _task = "regression"


# The regressor under its sklearn-style name; the same class (repr, pickles and
# isinstance checks are those of SupRB).
SupRBRegressor = SupRB


class SupRBClassifier(ClassifierMixin, _BaseSupRB):
    """SupRB for classification (``y`` holds class labels); parameters as ``SupRB``.

    Rules predict class frequencies, rule errors are Brier scores and solution
    composition selects by balanced accuracy (see "Classification" in ``SupRB``).
    """

    _task = "classification"
