# SupRB C++

C++17 implementation of the **Supervised Rule-based Learning System (SupRB)** following
Heider et al. (2023) and the dissertation of M. Heider (2025). The Python
implementation <https://github.com/heidmic/suprb> served as the reference (originally
version 1.0.15; compatibility is now tested against its `master` branch, see
[Compatibility with Python](#compatibility-with-python)).

SupRB alternates between two independent optimizers:

1. **Rule Discovery (RD)**: Adds `n_rules` new rules per iteration
   (interval condition + local ridge model) to a growing pool.
   Implemented are `rd::ES1xLambda` (1,λ-ES with `','`, `'+'`, `'&'`) and `rd::NoveltySearch`
   (MinimalCriteria (default), LocalCompetition, ProgressiveMinimalCriteria,
   NoveltyFitnessPareto, NoveltyFitnessBiased; archive Novel/Random/None).
2. **Solution Composition (SC)**: Selects a subset of the pool via a bit string;
   the selected rules are mixed into a global prediction. Implemented are
   `sc::GeneticAlgorithm` (Tournament, RouletteWheel, LinearRank, Random;
   NPoint/Uniform; BitFlips; elitist archive) and
   `sc::StrengthParetoEvolutionaryAlgorithm2` (multi-objective: error vs. complexity,
   beta sampler for the elitist).

As an extension beyond the reference, the C++ version supports **categorical
features** (see [Categorical features](#categorical-features)) and a
**random search baseline** for rule discovery with cost counters and a
budget option for novelty search (see
[Random search baseline](#random-search-baseline) and
[Budget and cost counters](#budget-and-cost-counters)).

Dependencies: none apart from the C++17 standard library and threads.

## Building

### CMake (recommended)

```sh
( cmake -E rm -rf build )
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --config Release
ctest --test-dir build --output-on-failure # hint: you might need ctest --test-dir build -C Release --output-on-failure
```

Options: `-DSUPRB_BUILD_TESTS=OFF`, `-DSUPRB_BUILD_EXAMPLES=OFF`,
`-DSUPRB_BUILD_PYTHON=ON` (builds the Python module in place, see below).
Installation (`cmake --install build`) exports the target `suprb::suprb`.

### Make (without CMake)

```sh
make            # build/libsuprb.a, build/suprb_example, build/suprb_predict, build/test_*
make test
make coverage   # line coverage with gcov/gcovr (pip install gcovr)
```

Sanitizer run, for example:

```sh
make clean && make test CXXFLAGS="-std=c++17 -O1 -g -fsanitize=address,undefined"
```

The test for invalid weights intentionally prints `weighted_choice: negative or NaN weight`
to stderr.

### Tests

| Suite | Contents |
|---|---|
| `tests/test_suprb.cpp` | End-to-end ES/NS × GA/SPEA2, reproducibility, `n_jobs` independence, JSON round trip, Python fixture, SC helper functions, early stopping, prediction report, default rule (variants, SC error, JSON), out-of-bounds tolerance and policies |
| `tests/test_categorical.cpp` | Categorical features: schema, matching, volume, one-hot ridge against an explicit design matrix, mutation/crossover, reproducibility/`n_jobs`, unknown categories, validation, JSON round trip and error cases, benefit over ordinal codes |
| `tests/test_components.cpp` | Semantics of every RD operator (mutation, init, origin, selection, acceptance, constraints, crossover), novelty search types/archives/computations, all RD configurations as smoke tests, errors in worker threads, input validation, console output per `verbose` level, ridge fallback for singular systems, JSON parser/formatting/error cases, history/messages/`request_stop` |
| `python/tests/test_sklearn.py` | sklearn protocol, Pipeline/CV/GridSearch, pickle, threads, KeyboardInterrupt, Python interop |
| `python/tests/test_categorical.py` | Categorical features via Python: rule views against the model (including unknown codes), specification by index/mask/name, cardinalities, `dontcare`/`nomatch`, NaN handling, parameter validation, both mutation operators and the default, JSON/pickle/`cleanup`, pipeline with `OrdinalEncoder` + `GridSearchCV` |
| `python/tests/test_behaviour.py` | Early stopping (termination, message, ignored for MO), `verbose` levels, parameter validation, NotFitted, rule views, JSON edge cases, `history_` (consistency with the fitted state, independently recomputed coverage, MO, pickle/JSON), callback (stop, exceptions, clone), logging/warnings |
| `tests/test_rs.cpp` | Random search baseline: `TargetVolumeInit`/`UniformOffsetInit` (origin covered, widths, shift at the border, categories), `select_novel` (order, ties, duplicates, empty pool), `RandomSearch` (budget, both final selections, paired origins with ES, `n_jobs` independence), ES `archive_best`, end to end |
| `tests/test_budget.cpp` | Cost counters: `Rule::match` against `Rule::fit`, `rd_candidates`/`rd_fits` (rules without matches, reused models), initial/total getters, `n_jobs` independence, JSON unchanged; `requires_fitness()` of all NS components; match-only NS gives the same model as fitting every child (numeric, mixed, classification, several NS variants); budget formulas of ES/RS/NS; `budget_per_rule` (generations, initial call, warnings, validation) |
| `python/tests/test_random_search.py` | Random search via Python: both final selections × both inits, `rd_candidates`/`rd_fits`, initial/total attributes, reproducibility/`n_jobs`, no duplicate match sets, validation, params/clone/JSON, categorical features; ES `archive_best` (operator check, budget, JSON); NS budget formula and `budget_per_rule` |
| `python/tests/test_prediction.py` | Prediction report: `diagnose` masks against the rules, warning classes and texts, filtering, JSON/pickle, unknown categories; default rule: predictions, SC error, Ridge reference, JSON, training message, validation; `oob_tolerance` / `out_of_bounds` |

Line coverage (gcovr, all three C++ suites): 95 %; Python package (coverage.py): 97 %.
Uncovered code consists mainly of `class_name()`/`write_params()` of individual
components (exercised by the Python tests) and defensive branches.

## Usage as a library

Inputs must be **min-max scaled to [-1, 1]** and the target **standardized**
(as for the Python version): rule bounds, initialisation and mutation step
sizes assume this range. As in Python, `SupRB::fit()` does not scale data
itself. `suprb/scaling.hpp` (included by `suprb.hpp`) provides
`scaling::MinMaxScaler` and `scaling::StandardScaler` with sklearn semantics;
fit them on the training data only and apply the same transformation to new
data. Categorical columns are codes and are not scaled.

```cpp
#include "suprb/suprb.hpp"
using namespace suprb;

Matrix X_raw = Matrix::from_rows(rows);   // std::vector<std::vector<double>>
Vector y_raw = targets;                   // std::vector<double>

scaling::MinMaxScaler x_scaler;           // X -> [-1, 1]
scaling::StandardScaler y_scaler;         // y -> mean 0, std 1
Matrix X = x_scaler.fit_transform(X_raw);
Vector y = y_scaler.fit_transform(y_raw);

SupRB model;
model.rule_discovery       = std::make_shared<rd::ES1xLambda>(1000, 20, '&', 146);
model.solution_composition = std::make_shared<sc::GeneticAlgorithm>();
// Multi-objective variant:
// model.solution_composition = std::make_shared<sc::StrengthParetoEvolutionaryAlgorithm2>();
// Novelty search:
// model.rule_discovery = std::make_shared<rd::NoveltySearch>();
model.n_iter       = 32;
model.n_rules      = 4;
model.random_state = 42;   // unset: non-deterministic seed
model.n_jobs       = -1;   // RD threads; <= 0: all hardware threads
model.verbose      = 1;    // 2: per iteration, 4: individual steps
model.on_iteration = [&model](const SupRB& m, size_t it) {
    const IterationRecord& r = m.history().back();   // metrics of this iteration
    if (r.coverage > 0.99) model.request_stop();     // stop after this iteration
};

model.fit(X, y);
// new data: same scaling as the training data, predictions back in original units
Vector pred = y_scaler.inverse_transform(model.predict(x_scaler.transform(X_new_raw)));

const Solution& best = model.elitist();   // selected rules, error, complexity
json::dump(model, "model.json");          // Python-compatible JSON
```

As in Python, `fit()` does not abort on an exception in RD/SC: the error is
reported on stderr, `is_error()` becomes `true` and `predict()` returns zeros.
With `model.rethrow_errors = true` the exception is propagated instead.

Early stopping (`early_stopping_patience`, `early_stopping_delta`) is available at
model level for single-objective SC and in SPEA2 as a parameter of the optimizer.

### Comparing scalar GA runs at different rule capacities

`ComplexityWu` and `ComplexityEmary` reward simplicity using `1 - k / R`,
where `k` counts selected non-default rules. By default (`complexity_reference=None`),
`R = max(1, n_initial_rules + n_iter * n_rules)` separately for each fit. To keep
one rule's contribution on the same scale across search capacities, specify one
positive integer for the entire comparison before looking at the results:

```python
from suprb_cpp import SupRB
from suprb_cpp.optimizer.solution.ga import GeneticAlgorithm

# Example study: all configurations can generate at most 64 rules.
model = SupRB(n_initial_rules=0, n_iter=8, n_rules=4, solution_composition=GeneticAlgorithm())
model.set_params(solution_composition__init__fitness__complexity_reference=64)
```

C++: pass the reference as the second constructor argument, e.g. `ComplexityWu(0.3, 64)`.
Each fit checks that its configured capacity fits on this scale. It never clips a
score, discards a candidate or imposes a deployment rule limit. Use the same fitness
family and `alpha` when comparing penalties. A larger `R` also makes each extra rule
cost less in the simplicity term; record it with the experiment. `PseudoBIC` and
SPEA2's multi-objective fitness are unchanged. Explicit references are written to the
model config (a SupRB++ extension); the default adds no field to legacy JSON.

### Default rule

Samples that no rule of a solution matches are predicted by the **default
rule** (`model.default_rule`):

| Value | Prediction |
|---|---|
| `DefaultRule::Zero` (default) | 0, as in the Python reference (for a standardized target: the training mean) |
| `DefaultRule::Mean` | Mean of the training target |
| `DefaultRule::Linear` | Ridge model (alpha of the RD local model) fitted once on all training data |

The default rule is part of every solution and cannot be deselected: SC
evaluates solutions with it (unmatched training samples enter the error with
its prediction), but it does not count towards the complexity. Leaving a
region to the default rule is therefore a regular choice of SC; with `Linear`
it can replace rules entirely if the data is (locally) linear. If you want a
linear rule that SC can select or drop, add it to the pool instead.
`default_rule_model()` returns the fitted rule. After `fit`, an Info message
reports how many training samples the elitist leaves to the default rule.

### Inputs outside the input space

Rules are clipped to the training input space `[lo, hi]` (`input_space()`), so
without further measures a test sample just outside it is never matched.
`predict` therefore distinguishes two cases per numeric feature:

- **Near** — within `oob_tolerance * (hi - lo)` (default `0.005`, i.e. 0.5 % of
  the feature's range, plus a few ulps for floating-point noise): the sample is
  matched as if clamped to `[lo, hi]`, the local models are evaluated at the
  real value, and it is *not* reported. The tolerance is relative to the range,
  not to the sample density, so it does not shrink with large or very
  nonuniform training sets.
- **Far** — further outside (or NaN): the sample is reported as out of bounds
  and treated according to `out_of_bounds`:

| `OutOfBounds` | Prediction |
|---|---|
| `Default` (default) | The default rule (no rule is matched) |
| `Clamp` | Prediction at the sample clamped to `[lo, hi]`: constant continuation |
| `Extrapolate` | The rules matching the clamped sample, evaluated at the real sample (linear extrapolation) |

Both parameters only affect `predict` and may be changed after `fit`;
`SupRB::bounds_policy()` returns them as a `BoundsPolicy`. Categorical features
are not affected (see `unknown_category`). `oob_tolerance = 0` reproduces the
Python reference.

### Classification

`model.task = Task::classification()` (C++ extension, `task.hpp`) makes
SupRB a classifier. `y` then holds class codes `0..k-1`, and `Task::n_classes`
sets `k` (`0` = largest code + 1). Matching, rule discovery and solution
composition stay the same. Three things change:

- **Local model**: a rule predicts the class frequencies of its match set (`Rule::proba`).
- **Rule error**: the Brier score of these frequencies on the match set. It
  takes the role of the MSE in the rule fitness, the mixing weights and the
  acceptance (`Variance`: Brier ≤ `(1 − 1/k) / beta`, i.e. clearly better than
  uniform probabilities).
- **Solution error**: `1 − balanced accuracy` of the mixed prediction, so the
  elitist and the Pareto front are chosen by a metric that is insensitive to
  class imbalance. `history()[i].training_score` is the balanced accuracy.

`predict` returns class codes (argmax, ties to the smallest code) and
`predict_proba(X, report)` returns the mixed class probabilities
(`n_samples × k`). For the default rule, `Zero` predicts uniform probabilities
and `Mean` the training class frequencies; `Linear` is rejected. JSON files of
classifiers carry a top-level `"task"` entry, and their rules store
`"class_proba_"` instead of a Ridge model. Regression files are unchanged, and
the Python reference cannot load classifiers.

### Categorical features

Categorical columns contain integer codes `0..k-1` (e.g. from
`OrdinalEncoder`). Instead of an interval, a rule holds a **set of admitted
categories** for each such column (GABIL-style internal disjunction, De Jong et
al. 1993); numerical columns are still matched via intervals
(`matching_type = suprb_cpp.rule.matching.MixedBound`). The local ridge model
uses the numerical columns plus a one-hot encoding of the categories admitted by
the rule.

```cpp
model.categorical_features      = {1, 4};   // column indices
model.categorical_cardinalities = {12, 3};  // optional; empty: largest training code + 1
model.unknown_category = UnknownCategory::DontCare;   // or NoMatch
model.categorical_mutation = std::make_shared<rd::CategoryBitFlip>(1.0);  // optional
```

- **Mutation**: `rd::CategoryBitFlip(rate)` flips each category bit with
  probability `min(1, rate / k)`; the set can grow and shrink.
  `rd::CategoryIncrease(rate)` only adds categories. If not specified,
  `CategoryIncrease` is used for `HalfnormIncrease`/`UniformIncrease` and
  `CategoryBitFlip` otherwise. A set never becomes empty. Crossover exchanges
  whole category sets.
- **Initialization**: A new rule initially admits only the category of its
  origin.
- **Volume**: numerical volume × fraction |set| / k per categorical column.
- **Unknown categories** (in `predict`: codes outside `0..k-1`, non-integer
  or NaN): `DontCare` lets only rules match that admit *all* categories of that
  column; `NoMatch` lets no rule match (the default rule predicts).
  During training, unknown codes are an error.
- **JSON**: Models contain `feature_schema`, the category sets and
  `category_coef_`. The Python reference `suprb` **cannot** load such models;
  purely numerical models remain byte-identical to the previous format.

On a synthetic dataset with 12 categories, SupRB always found 2 rules across
8 seeds (test MSE 0.00052); with ordinal codes as a numerical feature it found
12–14 rules (MSE 0.00053–0.0045).

### Diagnostics and logging

`fit()` records one `IterationRecord` per iteration (`model.history()`).
This costs one pass over the elitist's match bitsets, but no additional
prediction:

| Field | Meaning |
|---|---|
| `error`, `fitness`, `complexity` | Elitist after SC (`fitness` is NaN for multi-objective SC; use `objectives` instead) |
| `training_score` | R² = 1 − error / Var(y), identical to `score(X, y)` |
| `coverage` | Fraction of training samples covered by at least one rule of the elitist; uncovered samples are predicted by the default rule |
| `mean_experience`, `mean_volume` | Mean over the elitist's rules; volume relative to the input space |
| `pool_size`, `rules_requested`, `rules_accepted` | Pool size and how many new rules passed acceptance |
| `rd_candidates` | Candidate rules of this iteration's RD whose match set was computed (incl. rejected and non-matching ones), i.e. its search budget |
| `rd_fits` | Local models actually computed by this iteration's RD (no reused model of an identical match set, no only-matched NS child), i.e. its computational cost |
| `rd_seconds`, `sc_seconds` | Runtime of RD and SC |
| `early_stopping_counter` | Value of the counter that decides on termination |
| `hypervolume`, `pareto_front_size` | Multi-objective SC only |

In addition there are `stop_reason()` (`completed`, `early_stopping`, `callback`,
`error`), `initial_rules_accepted()`, `initial_rules_candidates()`,
`initial_rules_fits()`, `total_rd_candidates()`, `total_rd_fits()` (see
[Budget and cost counters](#budget-and-cost-counters)) and `messages()`: events with level
Info/Warning/Error, i.e. early stop, stop on request, empty pool and errors.
Warnings and errors are additionally written to stderr; set
`print_warnings = false` to disable this. `request_stop()` ends training after the
current iteration.

### Random search baseline

C++ extension for studying rule discovery itself: does a search operator
find better rules than uninformed sampling with the same budget and the same
final selection?

- `rd::RandomSearch(n_candidates, final_selection, origin, init, acceptance, constraint)`
  draws `n_rules` origins per call (same random stream layout as `ES1xLambda`,
  so the same seed gives the same origins) and samples `n_candidates` rules
  around each of them (`n_rules * n_candidates` candidates). Only candidates
  that match at least one example and pass `acceptance` are eligible.
  - `final_selection = "fitness"`: per origin the fittest eligible candidate
    (= final selection of `ES1xLambda(',', archive_best = true)`).
  - `final_selection = "novelty"`: all eligible candidates form one list;
    up to `n_rules` are chosen like the final selection of `NoveltySearch`
    (shared function `rd::select_novel`: iteratively the candidate with the
    largest Hamming distance of its match set to the nearest rule of the pool
    or the already chosen ones; ties: fitter, then earlier; candidates whose
    match set already exists are never chosen). To bound memory, only one
    candidate per distinct match set (the fittest) is kept, without its local
    model; this does not change the result. The chosen rules are refitted at
    the end; this refit is not counted in `rd_fits`, so both final selections
    have the same cost for the same candidates.
- Uninformed initialisations (usable with every RD):
  - `rd::TargetVolumeInit` (default of `RandomSearch`): target share
    `c ~ U(0, 1]` of the input-space volume, split by Dirichlet(1, …, 1)
    weights `p`; feature `i` gets the relative width `c^p_i`. Numeric
    intervals contain the origin and are shifted back into the input space
    (width kept); a categorical feature admits the origin's category plus
    others, about `c^p_i · k` in total.
  - `rd::UniformOffsetInit` (sensitivity variant): `[o − u₁·R/2, o + u₂·R/2]`
    per feature. Its covered volume shrinks exponentially with the dimension
    (median share ≈ 2 % at d = 5, ≈ 0.04 % at d = 10).
- `ES1xLambda::archive_best` (operator `','` only, default `false`): return
  the fittest accepted rule of the whole run (start rule included) instead of
  the last parent. Not written to JSON at its default, so existing configs stay
  unchanged.
- Budget: see [Budget and cost counters](#budget-and-cost-counters).

Python:

```python
from suprb_cpp.optimizer.rule.rs import RandomSearch
from suprb_cpp.rule.initialization import TargetVolumeInit, UniformOffsetInit

rs = RandomSearch(n_candidates=1000, final_selection="novelty", init=TargetVolumeInit())
es = ES1xLambda(operator=",", archive_best=True)
m = SupRB(rule_discovery=rs).fit(X, y)
m.history_["rd_candidates"], m.history_["rd_fits"], m.total_rd_candidates_
```

This `RandomSearch` is not a port of `suprb.optimizer.rule.rs.RandomSearch`
of the Python reference (different sampling, budget and final selection);
it therefore has its own class name `suprb_cpp.optimizer.rule.rs.RandomSearch`.

### Budget and cost counters

C++ extension, so that rule discovery methods can be compared at the same
budget. Two counters per RD call:

- `rd_candidates`: every candidate rule whose match set was computed,
  including rules that match nothing and rejected ones. This is the **search
  budget** and the basis of fair comparisons.
- `rd_fits`: local models actually computed. A model reused because the match
  set did not change, a novelty search child that was only matched, and the
  refit of the rules chosen by `RandomSearch(final_selection="novelty")` do not
  count. This is the **computational cost**.

Both are recorded per iteration in `history()` / `history_`; the cost of the
initial rules is `initial_rules_candidates()` / `initial_rules_fits()`, the
sum of the whole fit `total_rd_candidates()` / `total_rd_fits()` (Python:
attributes with a trailing `_`). They are not part of the model JSON, which is
unchanged; JSON-loaded models report 0. Parallel ES runs are counted
individually and summed, so the counters do not depend on `n_jobs`.

Candidates per call:

| RD | `rd_candidates` |
|---|---|
| ES `','`, `'+'` | `n_rules · (1 + n_iter · λ)` |
| ES `'&'` | variable (early stop), at most as for `','` |
| NS | `μ + n_iter · λ_eff`, `λ_eff = 2 · ⌊λ / 2⌋` (children are created in pairs) |
| RS | `n_rules · n_candidates` |

`NoveltySearch(budget_per_rule=b)` (default: unset, `n_iter` is used) derives
the number of generations of every call from its own `n_rules`, also for the
initial call with `n_initial_rules`, and then ignores `n_iter`:

    n_iter = max(1, ceil((n_rules · b − μ) / λ_eff))

The budget `n_rules · b` is met up to rounding to whole generations (at most
`λ_eff − 1` more). A warning is issued for an odd λ and if `μ` plus one
generation already exceed the budget. `budget_per_rule` is written to the
config only if set.

**Match-only novelty search.** NS needs the fitness of its children only if a
component reads it (`requires_fitness()`): e.g. the selections `Fittest`,
`RouletteWheel`, `NondominatedSort`, local competition,
`ProgressiveMinimalCriteria`, `NoveltyFitnessPareto`, `NoveltyFitnessBiased`.
Plain NS, MCNS (`MinimalCriteria`), the archives and the `Random` selection
(the default) do not. If no component needs fitness and
`use_population_for_archive` is off, children are only matched
(`Rule::match`), and only the rules offered to the final selection are fitted.
The resulting model is identical to fitting every child (tested), `rd_fits`
is much lower. The start population `μ` is always fitted. New components
report `requires_fitness() = true` unless they override it, so nothing runs on
unfitted rules by accident.

### Prediction report

`predict(X, &report)` additionally fills a `PredictionReport` (row indices,
ascending):

| Field | Meaning |
|---|---|
| `out_of_bounds` | A numeric feature lies outside the training input space (`input_space()`) by more than `oob_tolerance`; NaN counts as outside |
| `out_of_bounds_per_feature` | Number of such samples per column |
| `unknown_category` | A categorical feature holds an unknown code |
| `unmatched` | No rule matches; the default rule predicts the sample |

The categories are independent: a sample between two rules is unmatched although
it lies inside the input space. `report.summary()` gives one line of text; with
`print_warnings` (default) it is also written to stderr whenever it is not empty.
`LoadedModel::predict` behaves the same.

### Loading a model and predicting

```cpp
#include "suprb/json.hpp"
auto m = suprb::json::load("model.json");   // written by C++ or Python
suprb::Vector p = m.predict(X);
```

`LoadedModel` is a lightweight predictor (elitist rules, input space,
mixing parameters, configuration). It cannot be trained further.

## Python bindings (scikit-learn compatible)

The package `suprb_cpp` is a drop-in replacement for `suprb.SupRB` with a C++ backend:
same parameters, defaults and module paths (`suprb.X.Y` → `suprb_cpp.X.Y`).

### Installation

Requires Python ≥ 3.9, scikit-learn ≥ 1.6 and NumPy ≥ 1.20.

```sh
pip install .              # builds the extension suprb_cpp._core (pybind11, requires a C++17 compiler)
pip install -e .           # development mode
pip install ".[test]"     # additionally installs pytest and pandas (for the DataFrame tests)
```

Alternatively without pip via CMake (the module is placed in `python/suprb_cpp/`):

```sh
cmake -S . -B build -DSUPRB_BUILD_PYTHON=ON -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
cmake --build build -j
PYTHONPATH=python python -m pytest python/tests
```

### Usage

```python
from suprb_cpp import SupRB
from suprb_cpp.optimizer.rule.es import ES1xLambda
from suprb_cpp.optimizer.rule.ns import NoveltySearch
from suprb_cpp.optimizer.rule.ns.novelty_search_type import MinimalCriteria
from suprb_cpp.optimizer.solution.ga import GeneticAlgorithm
from suprb_cpp.optimizer.solution.spea2 import StrengthParetoEvolutionaryAlgorithm2

model = SupRB(
    rule_discovery=ES1xLambda(n_iter=1000, lmbda=20, operator="&", delay=146),
    solution_composition=GeneticAlgorithm(),
    n_iter=32, n_jobs=-1, random_state=42,
)
model.fit(X, y)          # releases the GIL during training; Ctrl+C aborts
model.predict(X)
model.score(X, y)        # R²
```

`X` and `y` above are already scaled. To work with raw data, put the scaling
into the estimator so it is fitted on training data only (also per fold in
cross-validation) and predictions are returned in the original units:

```python
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

pipe = make_pipeline(
    MinMaxScaler(feature_range=(-1, 1)),
    TransformedTargetRegressor(regressor=model, transformer=StandardScaler()),
)
pipe.fit(X_raw, y_raw).predict(X_new_raw)
suprb = pipe[-1].regressor_  # fitted SupRB; its rules live in the scaled space
```

```python

model.elitist_           # Solution(genome, error, fitness, complexity)
model.pool_              # list of Rule(bounds, coef, intercept, error, fitness, ...)
model.pareto_front_      # SPEA2 only, otherwise None
```

- **sklearn**: `get_params`/`set_params` with nested parameters
  (`rule_discovery__n_iter`), `clone`, `Pipeline`, `GridSearchCV`,
  `cross_val_score`, pickle.
- **Original objects**: Components from the Python package `suprb` are accepted
  as well (`SupRB(rule_discovery=suprb.optimizer.rule.es.ES1xLambda(...))`).
- **Strict validation**: Unknown classes and parameters as well as unsupported
  values (e.g. `logger`, `RandomState` objects, custom filter/mixing subclasses,
  ridge with `positive=True`) raise `ValueError` instead of being silently
  ignored.
- **Output**: `verbose` messages go to `sys.stdout` (visible in Jupyter).
- **Diagnostics**: `history_` is a dict of NumPy arrays with the fields from
  [Diagnostics and logging](#diagnostics-and-logging); `pandas.DataFrame(m.history_)`
  works directly. In addition there are `stop_reason_` and `initial_rules_accepted_`.
  `history_` survives pickling; JSON models have an empty history.
- **Callback**: `SupRB(callback=f)`: `f(record)` is called after every iteration with
  the history entry as a dict. If `f` returns `True`, training stops. Exceptions
  raised by `f` are propagated and not turned into a warning.
  ```python
  import mlflow
  def log(r):
      mlflow.log_metrics({k: float(r[k]) for k in ("error", "coverage", "pool_size")}, step=r["iteration"])
  SupRB(callback=log).fit(X, y)
  ```
- **logging/warnings**: Logger `"suprb_cpp"`: INFO for early stop and stop by
  callback, DEBUG for a summary of the fit. An empty pool emits a
  `suprb_cpp.PopulationEmptyWarning`. `logger=` (logger objects from `suprb`) is
  still rejected; `history_` and `callback` replace it.
- **Prediction warnings**: `predict` warns with `OutOfBoundsWarning` (numeric
  feature outside `input_space_` by more than `oob_tolerance`, with counts per
  feature),
  `UnknownCategoryWarning` and `DefaultRuleWarning` (no rule matches). All derive
  from `suprb_cpp.PredictionWarning`, so e.g. inside `cross_validate`
  `warnings.simplefilter("ignore", suprb_cpp.PredictionWarning)` silences them.
  `model.diagnose(X)` returns which samples are affected (boolean masks
  `out_of_bounds`, `unknown_category`, `unmatched` and the counts
  `out_of_bounds_per_feature`).
- **JSON**: `suprb_cpp.json.dump(model, "m.json")` / `suprb_cpp.json.load("m.json")`
  in the same format as `suprb.json`. Loaded models can only predict.
- **Default rule**: `SupRB(default_rule="zero" | "mean" | "linear")`, see
  [above](#default-rule); the fitted rule is `default_rule_` (a `Rule`).
- **Out-of-bounds inputs**: `SupRB(oob_tolerance=0.005, out_of_bounds="default"
  | "clamp" | "extrapolate")`, see [above](#inputs-outside-the-input-space).
  Read at predict time, so `set_params` after `fit` (or after loading) works.
- **Classification**: `SupRBClassifier` (same parameters as `SupRB`, see
  [above](#classification)) accepts any labels (`classes_`), returns them from
  `predict`, and adds `predict_proba` / `predict_log_proba`. `score` is the
  accuracy. sklearn treats it as a classifier, so `cross_val_score` stratifies,
  and scorers such as `balanced_accuracy` or `neg_log_loss` work.
  `default_rule=None` (the default) means `"mean"` for classification and
  `"zero"` for regression. `suprb_cpp.json.load` returns classifiers as
  `SupRBClassifier`. `SupRB` itself stays a regressor (`SupRBRegressor` is the
  same class) and treats integer labels as numbers.
- **Categorical features** (see [above](#categorical-features)):
  ```python
  from sklearn.compose import ColumnTransformer
  from sklearn.compose import TransformedTargetRegressor
  from sklearn.pipeline import make_pipeline
  from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder, StandardScaler
  from suprb_cpp.optimizer.rule.mutation import CategoryIncrease

  pre = ColumnTransformer(
      [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=float("nan")), ["color"])],
      remainder=MinMaxScaler(feature_range=(-1, 1)))  # categorical column ends up first (index 0)
  pipe = make_pipeline(pre, TransformedTargetRegressor(
      regressor=SupRB(categorical_features=[0], unknown_category="dontcare"),
      transformer=StandardScaler()))
  ```
  `categorical_features` accepts indices, a boolean mask or, for DataFrames,
  column names. Further parameters: `categorical_cardinalities`,
  `unknown_category` (`"dontcare"`/`"nomatch"`) and `categorical_mutation`
  (`CategoryBitFlip(rate)` or `CategoryIncrease(rate)`). In `predict`, NaN is
  allowed in categorical columns as an unknown category, but not in numerical ones.
  After fitting, `categorical_features_` and `categorical_cardinalities_` are
  available; each `Rule` additionally has `categories` (admitted codes) and
  `category_coef` (one-hot coefficients), and `Rule.matches`/`Rule.predict`
  take both into account. Invalid specifications (index out of range, duplicates,
  non-integer or too large codes, more than 65,536 categories,
  `matching_type=OrderedBound()`) raise `ValueError` before training.

## Example programs

### Python

```sh
python examples/basic_regression.py   # fit, cross-validate, print rules, JSON round trip
python examples/compare_sklearn.py    # RMSE vs. scikit-learn regressors on examples/concrete.csv
```

Both are adapted from the examples of the Python reference implementation
(https://github.com/heidmic/suprb). `SUPRB_EXAMPLES_QUICK=1` runs a short
version; `python/tests/test_examples.py` uses it as a smoke test.

### C++

```sh
# Training: CSV (optional header line), last column = target, raw values
build/suprb_example train.csv model.json [X_test.csv pred.csv] [--spea2] [--ns] [--seed N] [--iter N] [--no-scale]

# Prediction with a saved model (C++ or Python); the optional scaling file
# makes it accept raw inputs and return predictions in the original units
build/suprb_predict model.json X.csv pred.csv [model.json.scaling]
```

`suprb_example` fits the min-max scaling of X and the standardisation of y on
the training file, trains on the scaled data and writes the fitted scaling to
`model.json.scaling`; predictions in `pred.csv` are in the original units.
`--no-scale` skips this for data that is already scaled. The JSON model itself
always works in the scaled space (as in Python).

By default, `suprb_example` uses ES (1000 steps, λ = 20, `'&'`, delay 146)
and GA; `--spea2` and `--ns` select the alternatives.

## Compatibility with Python

Compatibility is tested against the `master` branch of
<https://github.com/heidmic/suprb>, last at commit `f58e1eb` (2026-11-30).
The Python package reports version 1.0.15 regardless of the commit and is not
on PyPI, so the commit is the reference. Everything in this section applies to
the **baseline**: regression, numerical features, the zero default rule and the
default out-of-bounds settings. Models that use an extension (default rule
`mean`/`linear`, categorical features, classification) are written in an
extended format that the Python package cannot load. Likewise a scalar fitness with
an explicit `complexity_reference` requires a reader that understands that parameter.

- **JSON format**: `json::dump` produces output byte-identical to
  `suprb.json.dump()` (same key order, separators, float representation,
  class names `class:suprb....`, including `matching_type__bounds`). As in Python,
  only the elitist's rules are stored. A non-zero default rule adds the config
  entry `default_rule` and a top-level `default_rule` (stored like a pool rule);
  with `Zero` the file stays in the reference format. Files without the entry
  load with the zero default. Likewise `oob_tolerance` / `out_of_bounds` are
  only written when they differ from the C++ defaults; files without them
  (including Python reference files) load with the C++ defaults, i.e. with
  the 0.5 % tolerance. For reference-identical predictions set
  `LoadedModel::bounds_policy.tolerance = 0` (Python: `oob_tolerance=0`).
- **Loading in both directions** (as of `f58e1eb`): Models trained in C++ load
  in Python and vice versa. Predictions agree up to floating-point rounding
  (max. deviation 8.9e-16 C++→Python, 6.7e-16 Python→C++ for a Python model
  with 23 rules on Friedman #1).
- **Tests**: `test_reference_objects_and_python_load` in
  `python/tests/test_sklearn.py` checks C++→Python, also for a file with an
  empty pool (both predict 0). It is skipped if `suprb` is not installed;
  with `SUPRB_REQUIRE_REFERENCE=1` it fails instead. In CI it runs only in the
  manually triggered `interop` job of `.github/workflows/python.yml`
  (*Run workflow*, input `suprb_ref`, default `f58e1eb`), which installs the
  reference with its own pins on Python 3.12.11. The
  fixture in `tests/data/` (`python_model.json`, `python_X.csv`,
  `python_pred.csv`) was written by an earlier Python version; `test_suprb`
  checks that C++ reproduces its predictions.
- **Older Python versions**: Before `f58e1eb` (heidmic/suprb#217),
  `suprb.json.load()` fails with
  `NPoint.__init__() got an unexpected keyword argument 'crossover_rate'`,
  even for files written by Python itself. The interop test is then skipped.
- **Installing the Python package next to `suprb_cpp`**: The Python `master`
  pins `python_requires ==3.12.11` and exact versions (e.g. scikit-learn
  1.7.0), so a plain install would replace scikit-learn in the environment
  (the CI job does exactly that, in a fresh environment). To keep an existing
  environment as it is:
  ```sh
  pip install tqdm matplotlib pandas
  pip install --no-deps --ignore-requires-python "git+https://github.com/heidmic/suprb@f58e1eb999a689a7dadfa8442ada6ec1f4dd7e5e"
  ```

## Differences from the Python implementation

- **Fixes in `'&'` and minimal criteria NS** (also proposed for the Python
  reference as a separate patch; until it is merged, default ES and NS runs
  differ from reference `master`):
  - *ES `'&'`*: The stopping test now includes the newest child. A run stops only
    if the oldest of the last `delay` parents is at least as fit as all of its
    `delay` successors, the child just selected included. Previously that child
    was ignored, so a run could stop and return the oldest parent while
    discarding a fitter child. Without an early stop within `n_iter`
    generations, `'&'` now returns the fittest parent of the run instead of the
    last one. Since the test now runs in every generation (a generation without
    a valid child keeps its parent), the returned rule is always the fittest
    parent of the run. The minimum number of evaluations is unchanged.
  - *MinimalCriteria*: The reference computed the threshold as
    `min(percentile(counts, min_examples_matched), 25)`, i.e. the parameter
    (15) acted as the percentile and the absolute minimum 25 was hard-coded,
    contrary to its own comment. Now a rule is kept if it matches at least
    `min(percentile(counts, max_filtered_percentile), minimum)` examples, where
    `minimum` is `min_examples_matched` (an int) or, with `"auto"` (default),
    the number of parameters of the rule's local model (regression: numeric
    features + intercept, plus admitted categories beyond the first per
    categorical feature; classification: classes − 1). With fewer matched
    examples the local model is underdetermined. Defaults: `"auto"`,
    `max_filtered_percentile=25`. A fixed `min_examples_matched=15` is a good
    catch-all. **Old configurations**: an explicit `min_examples_matched` used to
    be a percentile and is now an absolute minimum.
  - *NS default*: `NoveltySearch` uses minimal criteria NS
    (`NoveltyCalculation(MinimalCriteria())`) by default instead of plain NS.
    Plain NS: `NoveltyCalculation(novelty_search_type=NoveltySearchType())`.
    Model files store the novelty search type explicitly, so existing JSON
    files load unchanged.
- **ES rule discovery**: Each ES run keeps its original point covered. After initialization or
  mutation, only a numeric endpoint that excludes the origin is moved back to it; categorical
  masks retain the origin category. The configured constraint still applies: if it excludes
  the origin (e.g. an explicit numeric `Clip` box), discovery reports a configuration error
  rather than moving the origin or expanding the clip box. Novelty search is unchanged.
- **Random numbers**: A custom, platform-independent generator (`random.hpp`)
  replaces NumPy. The same seed yields reproducible runs in C++, but **not**
  the same number sequences as in Python. Results are therefore comparable
  statistically, not bit for bit.
- **Cross-platform reproducibility**: The same seed gives a bit-identical model
  on Linux/GCC, Windows/MSVC and macOS/Clang. To achieve this, the code uses no
  `std::` distributions, and integer sampling does not depend on `__int128`.
  `exp`, `log`, `log1p` and `lgamma` come from `portable_math.hpp`, which is
  built only from IEEE basic operations, instead of the C runtime. All build
  files disable FMA contraction (`-ffp-contract=off` / `/fp:precise`). If you
  build with your own flags, keep that setting. `test_suprb` checks golden
  fingerprints of the RNG streams and of four fitted models.
- **Deliberately retained semantics**: The behaviour of the Python version was kept
  even where it deviates from the paper: an odd last parent is mutated without
  crossover, the GA elitist archive grows, and the SPEA2 density is cast to int
  (`trunc(σ_k)`). `EnvironmentalArchive::paper_density = true` switches to the
  paper formula `1 / (σ_k + 2)`. Selection, crossover, mutation, archive and
  early stopping also follow Python.
- **Local models**: Ridge regression is implemented directly (normal equations with
  Cholesky, centred data, unpenalized intercept, equivalent to sklearn `Ridge(alpha)`),
  without depending on sklearn.
- **Parallelization**: `n_jobs` parallelizes RD via `std::thread`, without joblib.
  Per-rule seeds are drawn in advance, so the result does not depend on the number of threads.
- **sklearn API only in Python**: The C++ class has `fit`/`predict` and
  `get_config()`; `get_params`/`set_params` and pipeline integration are provided
  by the Python package `suprb_cpp`.
- **sklearn tags**: Unlike Python, `SupRB` does not set the
  `non_deterministic` tag, because a fixed `random_state` gives a
  reproducible model. scikit-learn's estimator checks therefore also run
  `check_pipeline_consistency`, `check_methods_sample_order_invariance` and
  `check_methods_subset_invariance`.
- **Classification** is a C++ extension; the Python reference only does regression.
- **Optimizers not ported**: Of the Python optimizers, RS (see the separate
  [random search baseline](#random-search-baseline) instead), ABC, ACO,
  GWO, NSGA-II/III, PSO, SAGA and TS are missing. Using them from Python raises `ValueError`.

## Reference run

16 iterations, ES 1000 steps, GA with default values, seed 42, same dataset:

| | R² | Rules | Runtime |
|---|---|---|---|
| Python (1.0.15, earlier state) | 0.8837 | 27 | 164.9 s |
| C++ | 0.8806 | 24 | 2.8 s |

The Python version ran concurrently on the same 2-core machine, so the
runtimes are only a rough indication. With seed 1, C++ reaches
R² 0.8944 with 19 rules. The Python run used an earlier state of the
repository and has not been repeated against `f58e1eb`.

## Tested

- g++ 13.3 with Make and CMake/ctest, no warnings with `-Wall -Wextra -Wpedantic`
- AddressSanitizer, UndefinedBehaviorSanitizer and ThreadSanitizer without findings
- Line coverage C++ (`make coverage`, gcovr) 95 %, Python package 97 %
- `python/tests` after `pip install ".[test]"` (pybind11 3.1.0), as in the
  Linux jobs of `.github/workflows/python.yml` (Windows jobs not run locally).
  The suite includes scikit-learn's estimator checks for `SupRB` and
  `SupRBClassifier` (`test_estimator_checks.py`); their number depends on the
  scikit-learn version:
  - Python 3.9.25, lower bounds NumPy 1.20.3, scikit-learn 1.6.0:
    213 passed, 2 skipped
  - Python 3.14.10, scikit-learn 1.9.1, NumPy 2.5.5: 213 passed, 4 skipped
  - Python 3.12.11 with `suprb` installed from `f58e1eb` with its pins
    (scikit-learn 1.7.0, pandas 2.3.0, pytest 8.4.1),
    `SUPRB_REQUIRE_REFERENCE=1`: 217 passed
  - Skipped: the two interop cases without `suprb`; with scikit-learn 1.9
    two Array API checks (`SCIPY_ARRAY_API` not set)
  - scikit-learn 1.5.2 fails at import (`validate_data`)
  - `check_estimator` with default parameters (scikit-learn 1.9.1, run by
    hand): `SupRB` 51 passed, `SupRBClassifier` 54 passed, 1 skipped each
    (Array API)

**Not tested**: clang/libc++ and MSVC, including the portable
fallback path in `random.hpp` that works without `__int128`.

## Project structure

```
include/suprb/   public headers (suprb.hpp includes everything;
                 bits.hpp: popcount for category masks, ridge.hpp: local model,
                 scaling.hpp: MinMaxScaler/StandardScaler for the required scaling)
src/             implementation (RD, ES, NS, RS, SC, GA, SPEA2, JSON, matrix,
                 ridge.cpp: ridge solver, parallel.hpp: internal thread pool)
examples/        suprb_example (training), suprb_predict (prediction),
                 basic_regression.py, compare_sklearn.py (Python)
tests/           test_suprb.cpp, test_components.cpp, test_categorical.cpp, test_rs.cpp + Python interop fixture in tests/data/
python/src/      pybind11 bindings (bindings.cpp → suprb_cpp._core)
python/suprb_cpp/  sklearn interface, components, JSON
python/tests/    pytest suite
.github/workflows/  cmake-multi-platform.yml (C++, ctest), python.yml (pip install + pytest)
pyproject.toml, setup.py   pip build
```

## References

- M. Heider, H. Stegherr, J. Wurth, R. Sraj, J. Hähner. 2022 *Separating Rule Discovery
  and Global Solution Composition in a Learning Classifier System*. In Genetic and Evolutionary Computation Conference Companion (GECCO ’22 Companion). https://doi.org/10.1145/3520304.3529014.
- M. Heider, H. Stegherr, R. Sraj, D. Pätzel, J. Wurth and J. Hähner. 2023. *SupRB in the context of rule-based machine learning methods: a comparative study*. Applied Soft Computing 147, 110706. https://doi.org/10.1016/j.asoc.2023.110706.
- M. Heider. 2025. *Disentangling the model selection tasks for improved explainability in a rule-based machine learning system*. Dissertation, University of Augsburg. https://opus.bibliothek.uni-augsburg.de/opus4/120504.
- Python reference: <https://github.com/heidmic/suprb>
