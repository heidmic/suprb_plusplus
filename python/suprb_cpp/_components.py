"""Parameter objects of SupRB C++ (sklearn ``BaseEstimator`` subclasses).

Every class mirrors the class of the same name in the Python reference
implementation (https://github.com/heidmic/suprb): same module path below
``suprb_cpp``, same ``__init__`` signature, same defaults. The objects only hold
hyperparameters; the algorithms run in C++. ``_suprb_name`` is the fully
qualified name of the Python counterpart, which is also the key of the C++
factory (and the name written to / read from JSON models).

Default component objects in signatures are *copied* in ``__init__`` so that
``set_params`` on one estimator never leaks into another one (the Python
reference shares these default instances between all estimators).
"""

from __future__ import annotations

import copy
import inspect

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.linear_model import Ridge

__all__: list[str] = []  # populated by the public modules


class Component(BaseEstimator):
    """Base of all SupRB C++ parameter objects."""

    _suprb_name: str = ""

    def _store(self, values: dict) -> None:
        """Store the ``__init__`` arguments (``locals()``) as attributes, as sklearn expects."""
        for name, param in inspect.signature(type(self).__init__).parameters.items():
            if name == "self":
                continue
            value = values[name]
            if value is param.default and isinstance(value, BaseEstimator):
                value = copy.deepcopy(value)
            setattr(self, name, value)


# ============================================================================ rule level
class OrderedBound(Component):
    """Interval matching ``[lower_i, upper_i]`` for purely numeric data (see ``MixedBound``)."""

    _suprb_name = "suprb.rule.matching.OrderedBound"

    def __init__(self, bounds: np.ndarray | None = None):
        self._store(locals())


class MixedBound(Component):
    """Intervals for numeric features plus a set of admitted categories for every
    categorical feature (GABIL-style internal disjunction). C++ extension.

    Which columns are categorical is set by ``SupRB(categorical_features=...)``;
    ``matching_type=None`` selects ``MixedBound`` automatically in that case.
    """

    _suprb_name = "suprb_cpp.rule.matching.MixedBound"

    def __init__(self, bounds: np.ndarray | None = None):
        self._store(locals())


class PseudoAccuracy(Component):
    _suprb_name = "suprb.rule.fitness.PseudoAccuracy"


class VolumeEmary(Component):
    _suprb_name = "suprb.rule.fitness.VolumeEmary"

    def __init__(self, alpha: float = 0.99):
        self._store(locals())


class VolumeWu(Component):
    _suprb_name = "suprb.rule.fitness.VolumeWu"

    def __init__(self, alpha: float = 0.05):
        self._store(locals())


class _RuleInit(Component):
    pass


class MeanInit(_RuleInit):
    _suprb_name = "suprb.rule.initialization.MeanInit"

    def __init__(self, bounds: np.ndarray = None, model=None, fitness=None, matching_type=None):
        self._store(locals())


class NormalInit(_RuleInit):
    _suprb_name = "suprb.rule.initialization.NormalInit"

    def __init__(self, bounds: np.ndarray = None, model=None, fitness=None, matching_type=None, sigma: float = 0.1):
        self._store(locals())


class HalfnormInit(_RuleInit):
    _suprb_name = "suprb.rule.initialization.HalfnormInit"

    def __init__(self, bounds: np.ndarray = None, model=None, fitness=None, matching_type=None, sigma: float = 0.1):
        self._store(locals())


class TargetVolumeInit(_RuleInit):
    """Uninformed box around the origin with a drawn share of the input space (C++ extension).

    Target share ``c ~ U(0, 1]`` of the input-space volume, split over the
    features by Dirichlet(1, ..., 1) weights ``p``: feature ``i`` gets the
    relative width ``c ** p_i``. Numeric intervals contain the origin and are
    shifted back into the input space (width kept); a categorical feature with
    ``k`` categories admits the origin's category plus ``round(c ** p_i * k) - 1``
    others (stochastic rounding, at least one category).
    """

    _suprb_name = "suprb_cpp.rule.initialization.TargetVolumeInit"

    def __init__(self, bounds: np.ndarray = None, model=None, fitness=None, matching_type=None):
        self._store(locals())


class UniformOffsetInit(_RuleInit):
    """``[o - u1 * R/2, o + u2 * R/2]`` per feature, ``u1, u2 ~ U(0, 1)`` (C++ extension).

    Sensitivity variant of ``TargetVolumeInit``; categorical features admit the
    share ``(u1 + u2) / 2`` of their categories. The covered volume share
    shrinks exponentially with the number of features.
    """

    _suprb_name = "suprb_cpp.rule.initialization.UniformOffsetInit"

    def __init__(self, bounds: np.ndarray = None, model=None, fitness=None, matching_type=None):
        self._store(locals())


# ---------------------------------------------------------------- origin generation
class UniformInputOrigin(Component):
    _suprb_name = "suprb.optimizer.rule.origin.UniformInputOrigin"


class UniformSamplesOrigin(Component):
    _suprb_name = "suprb.optimizer.rule.origin.UniformSamplesOrigin"


class Matching(Component):
    _suprb_name = "suprb.optimizer.rule.origin.Matching"

    def __init__(self, use_elitist: bool = True):
        self._store(locals())


class SquaredError(Component):
    _suprb_name = "suprb.optimizer.rule.origin.SquaredError"

    def __init__(self, use_elitist: bool = True):
        self._store(locals())


# ---------------------------------------------------------------- rule mutation
class _RuleMutation(Component):
    def __init__(self, matching_type=None, sigma: float = 0.1):
        self._store(locals())


class Normal(_RuleMutation):
    _suprb_name = "suprb.optimizer.rule.mutation.Normal"


class Halfnorm(_RuleMutation):
    _suprb_name = "suprb.optimizer.rule.mutation.Halfnorm"


class HalfnormIncrease(_RuleMutation):
    _suprb_name = "suprb.optimizer.rule.mutation.HalfnormIncrease"


class Uniform(_RuleMutation):
    _suprb_name = "suprb.optimizer.rule.mutation.Uniform"


class UniformIncrease(_RuleMutation):
    _suprb_name = "suprb.optimizer.rule.mutation.UniformIncrease"


class CategoryBitFlip(Component):
    """Categorical mutation (C++ extension): flips every category bit of a rule with
    probability ``min(1, rate / k)`` (k = number of categories), i.e. the admitted
    set can grow *and* shrink. A set never becomes empty. Default for the
    non-growing numeric mutations."""

    _suprb_name = "suprb_cpp.optimizer.rule.mutation.CategoryBitFlip"

    def __init__(self, rate: float = 1.0):
        self._store(locals())


class CategoryIncrease(Component):
    """Categorical mutation (C++ extension): admits every not yet admitted category
    with probability ``min(1, rate / k)``; the set only grows (categorical analogue of
    ``HalfnormIncrease``, its default for HalfnormIncrease / UniformIncrease)."""

    _suprb_name = "suprb_cpp.optimizer.rule.mutation.CategoryIncrease"

    def __init__(self, rate: float = 1.0):
        self._store(locals())


class SigmaRange(Component):
    _suprb_name = "suprb.optimizer.rule.mutation.SigmaRange"

    def __init__(self, mutation=None, low: float = 0.001, high: float = 0.1):
        self._store(locals())


# ---------------------------------------------------------------- rule selection
class Fittest(Component):
    _suprb_name = "suprb.optimizer.rule.selection.Fittest"


class RouletteWheel(Component):
    _suprb_name = "suprb.optimizer.rule.selection.RouletteWheel"


class NondominatedSort(Component):
    _suprb_name = "suprb.optimizer.rule.selection.NondominatedSort"


class Random(Component):
    _suprb_name = "suprb.optimizer.rule.selection.Random"


# ---------------------------------------------------------------- rule acceptance
class MaxError(Component):
    _suprb_name = "suprb.optimizer.rule.acceptance.MaxError"

    def __init__(self, max_error: float = 0.01):
        self._store(locals())


class Variance(Component):
    _suprb_name = "suprb.optimizer.rule.acceptance.Variance"

    def __init__(self, beta: float = 1):
        self._store(locals())


# ---------------------------------------------------------------- rule constraint
class MinRange(Component):
    _suprb_name = "suprb.optimizer.rule.constraint.MinRange"

    def __init__(self, min_range: float = 1e-6):
        self._store(locals())


class Clip(Component):
    _suprb_name = "suprb.optimizer.rule.constraint.Clip"

    def __init__(self, bounds: np.ndarray = None):
        self._store(locals())


class CombinedConstraint(Component):
    _suprb_name = "suprb.optimizer.rule.constraint.CombinedConstraint"

    def __init__(self, min_range: MinRange = None, clip: Clip = None):
        self._store(locals())


# ---------------------------------------------------------------- rule crossover
class UniformCrossover(Component):
    _suprb_name = "suprb.optimizer.rule.crossover.UniformCrossover"

    def __init__(self, matching_type=None, crossover_rate: float = 0.2):
        self._store(locals())


# ---------------------------------------------------------------- novelty search
class NoveltySearchType(Component):
    _suprb_name = "suprb.optimizer.rule.ns.novelty_search_type.NoveltySearchType"


class MinimalCriteria(NoveltySearchType):
    """Minimal criteria novelty search (MCNS), the default of :class:`NoveltySearch`.

    A rule takes part in the novelty computation and selection only if it
    matches at least ``min(P, minimum)`` training examples:

    - ``minimum`` is the absolute minimum. An int sets it directly; with
      ``"auto"`` (default) it is the number of parameters of the rule's local
      model (regression: numeric features + intercept, plus admitted
      categories beyond the first per categorical feature; classification:
      number of classes - 1). With fewer matched examples than parameters the
      local model is underdetermined and fits its own match set (almost)
      perfectly, so its error is overly optimistic. If a fixed value is
      preferred, 15 is a good catch-all.
    - ``P`` is the ``max_filtered_percentile``-th percentile of the match
      counts in the current population. It lowers the requirement when many
      rules are small, so at most about ``max_filtered_percentile`` % of the
      population is filtered out.

    Parameters
    ----------
    min_examples_matched: int >= 0 or "auto", default="auto"
    max_filtered_percentile: float in [0, 100], default=25
    """

    _suprb_name = "suprb.optimizer.rule.ns.novelty_search_type.MinimalCriteria"

    def __init__(
        self,
        min_examples_matched="auto",
        max_filtered_percentile: float = 25.0,
    ):
        self._store(locals())


class LocalCompetition(NoveltySearchType):
    _suprb_name = "suprb.optimizer.rule.ns.novelty_search_type.LocalCompetition"

    def __init__(self, max_neighborhood_range: int = 15):
        self._store(locals())


class ArchiveNovel(Component):
    _suprb_name = "suprb.optimizer.rule.ns.archive.ArchiveNovel"


class ArchiveRandom(Component):
    _suprb_name = "suprb.optimizer.rule.ns.archive.ArchiveRandom"


class ArchiveNone(Component):
    _suprb_name = "suprb.optimizer.rule.ns.archive.ArchiveNone"


class NoveltyCalculation(Component):
    _suprb_name = "suprb.optimizer.rule.ns.novelty_calculation.NoveltyCalculation"

    def __init__(self, novelty_search_type=NoveltySearchType(), archive=ArchiveNovel(), k_neighbor: int = 15):
        self._store(locals())


class ProgressiveMinimalCriteria(NoveltyCalculation):
    _suprb_name = "suprb.optimizer.rule.ns.novelty_calculation.ProgressiveMinimalCriteria"


class NoveltyFitnessPareto(NoveltyCalculation):
    _suprb_name = "suprb.optimizer.rule.ns.novelty_calculation.NoveltyFitnessPareto"


class NoveltyFitnessBiased(NoveltyCalculation):
    """As in Python, ``k_neighbor`` is not a parameter here (fixed to 15)."""

    _suprb_name = "suprb.optimizer.rule.ns.novelty_calculation.NoveltyFitnessBiased"

    def __init__(self, novelty_bias: float = 0.5, novelty_search_type=NoveltySearchType(), archive=ArchiveNovel()):
        self._store(locals())


# ---------------------------------------------------------------- rule discovery optimizers
class ES1xLambda(Component):
    """(1,λ) / (1+λ) / (1&λ) evolution strategy for rule discovery."""

    _suprb_name = "suprb.optimizer.rule.es.es.ES1xLambda"

    def __init__(
        self,
        n_iter: int = 10000,
        lmbda: int = 20,
        operator: str = "&",
        delay: int = 146,
        origin_generation=SquaredError(),
        init=MeanInit(fitness=VolumeWu(), model=Ridge(alpha=0.01)),
        mutation=HalfnormIncrease(sigma=1.22),
        selection=Fittest(),
        acceptance=Variance(),
        constraint=CombinedConstraint(clip=Clip(), min_range=MinRange()),
        random_state: int = None,
        n_jobs: int = 1,
        archive_best: bool = False,
    ):
        """``archive_best`` (C++ extension, ``operator=","`` only): return the fittest
        rule that passed ``acceptance`` among all rules evaluated in the run
        instead of the last parent (the final selection of
        ``RandomSearch(final_selection="fitness")``)."""
        self._store(locals())


class RandomSearch(Component):
    """Random search baseline for rule discovery (C++ extension).

    ``n_rules`` origins per call, ``n_candidates`` rules sampled around each
    with ``init`` (``rd_candidates = n_rules * n_candidates``). Only candidates
    passing ``acceptance`` are eligible. ``final_selection="fitness"``: the
    fittest eligible candidate per origin (as ``ES1xLambda(operator=",",
    archive_best=True)``); ``"novelty"``: up to ``n_rules`` candidates of the
    joint list chosen like the final selection of ``NoveltySearch``.
    """

    _suprb_name = "suprb_cpp.optimizer.rule.rs.RandomSearch"

    def __init__(
        self,
        n_candidates: int = 1000,
        final_selection: str = "fitness",
        origin_generation=SquaredError(),
        init=TargetVolumeInit(fitness=VolumeWu(), model=Ridge(alpha=0.01)),
        acceptance=Variance(),
        constraint=CombinedConstraint(clip=Clip(), min_range=MinRange()),
        random_state: int = None,
        n_jobs: int = 1,
    ):
        self._store(locals())


class NoveltySearch(Component):
    """Novelty search for rule discovery (incl. minimal criteria / local competition variants).

    The default ``novelty_calculation`` uses minimal criteria NS (:class:`MinimalCriteria`);
    pass ``NoveltyCalculation(novelty_search_type=NoveltySearchType())`` for plain NS.

    Children are created in pairs, so a generation has ``lambda_eff = 2 * (lmbda // 2)``
    candidates and a call costs ``rd_candidates = mu + n_iter * lambda_eff``.

    ``budget_per_rule`` (C++ extension, ``None``: use ``n_iter``): candidates per
    requested rule. Every call then runs
    ``n_iter = max(1, ceil((n_rules * budget_per_rule - mu) / lambda_eff))``
    generations for its own ``n_rules`` (also the initial call with
    ``n_initial_rules``) and ignores ``n_iter``. A warning is issued for an odd
    ``lmbda`` and if ``mu`` plus one generation already exceeds the budget.

    If neither ``selection`` nor ``novelty_calculation`` reads fitness (e.g. the
    default ``Random`` selection with plain NS or MCNS) and
    ``use_population_for_archive`` is off, children are only matched and just the
    rules offered to the final selection are fitted: the same model, fewer
    ``rd_fits``.
    """

    _suprb_name = "suprb.optimizer.rule.ns.ns.NoveltySearch"

    def __init__(
        self,
        n_iter: int = 10,
        mu: int = 16,
        lmbda: int = 160,
        roh: int = 15,
        random_state: int = None,
        n_jobs: int = 1,
        n_elitists=10,
        use_population_for_archive=False,
        origin_generation=SquaredError(),
        init=HalfnormInit(fitness=VolumeWu(), model=Ridge(alpha=0.01)),
        crossover=UniformCrossover(),
        mutation=Normal(),
        selection=Random(),
        acceptance=Variance(),
        constraint=CombinedConstraint(clip=Clip(), min_range=MinRange()),
        novelty_calculation=NoveltyCalculation(novelty_search_type=MinimalCriteria()),
        budget_per_rule: int | None = None,
    ):
        self._store(locals())


# ============================================================================ solution level
class PseudoBIC(Component):
    _suprb_name = "suprb.solution.fitness.PseudoBIC"


class ComplexityEmary(Component):
    """Emary fitness; complexity_reference fixes the rule-count denominator (None: per fit)."""

    _suprb_name = "suprb.solution.fitness.ComplexityEmary"

    complexity_reference = None  # default for component pickles from before this parameter existed

    def __init__(self, alpha: float = 0.85, complexity_reference: int | None = None):
        self._store(locals())


class ComplexityWu(Component):
    """Wu fitness; complexity_reference fixes the rule-count denominator (None: per fit)."""

    _suprb_name = "suprb.solution.fitness.ComplexityWu"

    complexity_reference = None  # default for older pickles

    def __init__(self, alpha: float = 0.3, complexity_reference: int | None = None):
        self._store(locals())


class NormalizedMOSolutionFitness(Component):
    _suprb_name = "suprb.solution.fitness.NormalizedMOSolutionFitness"


class FilterSubpopulation(Component):
    """Identity filter (the subclasses of the reference are not ported)."""

    _suprb_name = "suprb.solution.mixing_model.FilterSubpopulation"

    def __init__(self, rule_amount: int = 6, random_state=42):
        self._store(locals())


class ExperienceCalculation(Component):
    """Raw experience (the capping subclasses of the reference are not ported)."""

    _suprb_name = "suprb.solution.mixing_model.ExperienceCalculation"

    def __init__(self, lower_bound: float = -np.inf, upper_bound: float = np.inf):
        self._store(locals())


class ErrorExperienceHeuristic(Component):
    _suprb_name = "suprb.solution.mixing_model.ErrorExperienceHeuristic"

    def __init__(
        self,
        filter_subpopulation=FilterSubpopulation(),
        experience_calculation=ExperienceCalculation(),
        experience_weight: float = 1,
    ):
        self._store(locals())


class ZeroInit(Component):
    _suprb_name = "suprb.solution.initialization.ZeroInit"

    def __init__(self, mixing=None, fitness=None):
        self._store(locals())


class RandomInit(Component):
    _suprb_name = "suprb.solution.initialization.RandomInit"

    def __init__(self, mixing=None, fitness=None, p: float = 0.5):
        self._store(locals())


class Elitist(Component):
    _suprb_name = "suprb.optimizer.solution.archive.Elitist"


class BetaSolutionSampler(Component):
    _suprb_name = "suprb.optimizer.solution.sampler.BetaSolutionSampler"

    def __init__(self, a: float = 1.5, b: float = 1.5, projected: bool = True):
        self._store(locals())


class DiversitySolutionSampler(Component):
    _suprb_name = "suprb.optimizer.solution.sampler.DiversitySolutionSampler"


# ---------------------------------------------------------------- GA operators
class GANPoint(Component):
    _suprb_name = "suprb.optimizer.solution.ga.crossover.NPoint"

    def __init__(self, n: int = 2):
        self._store(locals())


class GAUniform(Component):
    _suprb_name = "suprb.optimizer.solution.ga.crossover.Uniform"


class GABitFlips(Component):
    _suprb_name = "suprb.optimizer.solution.ga.mutation.BitFlips"


class GARandom(Component):
    _suprb_name = "suprb.optimizer.solution.ga.selection.Random"


class GARouletteWheel(Component):
    _suprb_name = "suprb.optimizer.solution.ga.selection.RouletteWheel"


class GALinearRank(Component):
    _suprb_name = "suprb.optimizer.solution.ga.selection.LinearRank"


class GATournament(Component):
    _suprb_name = "suprb.optimizer.solution.ga.selection.Tournament"

    def __init__(self, k: int = 5):
        self._store(locals())


class GeneticAlgorithm(Component):
    """Single-objective GA for solution composition (default of SupRB)."""

    _suprb_name = "suprb.optimizer.solution.ga.base.GeneticAlgorithm"

    def __init__(
        self,
        n_iter: int = 32,
        population_size: int = 32,
        elitist_ratio: float = 0.17,
        mutation=GABitFlips(),
        crossover=GANPoint(n=3),
        selection=GATournament(),
        init=RandomInit(fitness=ComplexityWu(), mixing=ErrorExperienceHeuristic()),
        archive=Elitist(),
        random_state: int = None,
        n_jobs: int = 1,
        warm_start: bool = True,
        mutation_rate: float = 0.001,
        crossover_rate: float = 0.9,
    ):
        self._store(locals())


# ---------------------------------------------------------------- SPEA2 operators
class SPEA2NPoint(Component):
    _suprb_name = "suprb.optimizer.solution.spea2.crossover.NPoint"

    def __init__(self, crossover_rate: float = 0.9, n: int = 2):
        self._store(locals())


class SPEA2Uniform(Component):
    _suprb_name = "suprb.optimizer.solution.spea2.crossover.Uniform"

    def __init__(self, crossover_rate: float = 0.9):
        self._store(locals())


class SPEA2BitFlips(Component):
    _suprb_name = "suprb.optimizer.solution.spea2.mutation.BitFlips"

    def __init__(self, mutation_rate: float = 0.05):
        self._store(locals())


class SPEA2BinaryTournament(Component):
    _suprb_name = "suprb.optimizer.solution.spea2.selection.BinaryTournament"


class StrengthParetoEvolutionaryAlgorithm2(Component):
    """Multi-objective SPEA2 for solution composition.

    ``paper_density`` is a C++ extension (not in the reference): ``False``
    reproduces the reference (density = int(sigma_k)); ``True`` uses
    D(i) = 1 / (sigma_k + 2) from Zitzler et al. (2001).
    As in the reference, ``mutation_rate`` / ``crossover_rate`` are only stored;
    the operators use their own rates.
    """

    _suprb_name = "suprb.optimizer.solution.spea2.base.StrengthParetoEvolutionaryAlgorithm2"

    def __init__(
        self,
        n_iter: int = 32,
        population_size: int = 32,
        archive_size: int = 32,
        mutation=SPEA2BitFlips(),
        crossover=SPEA2NPoint(n=3),
        selection=SPEA2BinaryTournament(),
        sampler=BetaSolutionSampler(),
        mutation_rate: float = 0.025,
        crossover_rate: float = 0.75,
        kth_nearest: int = -1,
        init=RandomInit(fitness=NormalizedMOSolutionFitness(), mixing=ErrorExperienceHeuristic()),
        random_state: int = None,
        n_jobs: int = 1,
        warm_start: bool = True,
        early_stopping_patience: int = -1,
        early_stopping_delta: float = 0,
        paper_density: bool = False,
    ):
        self._store(locals())


# Operators that share their short name with another component get their
# Python-reference name in the public modules (e.g. ga.crossover.NPoint).
for _cls, _name in [
    (GANPoint, "NPoint"),
    (GAUniform, "Uniform"),
    (GABitFlips, "BitFlips"),
    (GARandom, "Random"),
    (GARouletteWheel, "RouletteWheel"),
    (GALinearRank, "LinearRank"),
    (GATournament, "Tournament"),
    (SPEA2NPoint, "NPoint"),
    (SPEA2Uniform, "Uniform"),
    (SPEA2BitFlips, "BitFlips"),
    (SPEA2BinaryTournament, "BinaryTournament"),
]:
    _cls.__name__ = _cls.__qualname__ = _name


def registry() -> dict[str, type]:
    """suprb class name -> SupRB C++ parameter class."""
    out = {}
    stack = [Component]
    while stack:
        cls = stack.pop()
        for sub in cls.__subclasses__():
            stack.append(sub)
            if sub.__dict__.get("_suprb_name"):
                out[sub._suprb_name] = sub
    return out
