// SupRB C++ — rule discovery (RD): shared components and operators.
#pragma once

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "suprb/json.hpp"
#include "suprb/matrix.hpp"
#include "suprb/random.hpp"
#include "suprb/rule.hpp"
#include "suprb/solution.hpp"

namespace suprb::rd {

// ================================================================ helpers
/// Adopt the input-space bounds `estimated` by SupRB::fit unless the user fixed
/// `bounds` explicitly (`auto_bounds` marks estimated bounds, which are replaced
/// on every fit). User bounds with the wrong dimensionality are rejected;
/// `owner` prefixes the error message.
inline void adopt_estimated_bounds(std::shared_ptr<const Bounds>& bounds, bool& auto_bounds,
                                   const std::shared_ptr<const Bounds>& estimated, const std::string& owner) {
    if (bounds && !auto_bounds && bounds->dims() != estimated->dims())
        throw std::invalid_argument(owner + ": bounds have " + std::to_string(bounds->dims()) +
                                    " dimensions, but X has " + std::to_string(estimated->dims()) + " features");
    if (!bounds || auto_bounds) {
        bounds = estimated;
        auto_bounds = true;
    }
}

// ================================================================ origin generation
/// Determines the examples around which new rules are initialised.
struct RuleOriginGeneration : Component {
    virtual std::vector<Vector> operator()(size_t n_rules, const Matrix& X, const Vector& y, const Pool& pool,
                                           const Solution* elitist, Rng& rng) const = 0;
};

/// Uniform in the bounding box of X.
struct UniformInputOrigin : RuleOriginGeneration {
    std::vector<Vector> operator()(size_t, const Matrix&, const Vector&, const Pool&, const Solution*,
                                   Rng&) const override;
    std::string class_name() const override { return "suprb.optimizer.rule.origin.UniformInputOrigin"; }
};

/// Uniformly drawn training examples.
struct UniformSamplesOrigin : RuleOriginGeneration {
    std::vector<Vector> operator()(size_t, const Matrix&, const Vector&, const Pool&, const Solution*,
                                   Rng&) const override;
    std::string class_name() const override { return "suprb.optimizer.rule.origin.UniformSamplesOrigin"; }
};

/// Roulette wheel over training examples with weights from the pool / elitist.
struct RouletteWheelOrigin : RuleOriginGeneration {
    explicit RouletteWheelOrigin(bool use_elitist = true) : use_elitist(use_elitist) {}
    std::vector<Vector> operator()(size_t, const Matrix&, const Vector&, const Pool&, const Solution*,
                                   Rng&) const override;
    void write_params(Config& cfg, const std::string& prefix) const override {
        cfg.add(prefix + "use_elitist", use_elitist);
    }
    virtual Vector weights(const std::vector<const Rule*>& subgroup, const Matrix& X, const Vector& y,
                           const Solution& elitist) const = 0;
    bool use_elitist;
};

/// Examples matched by fewer rules are more likely.
struct Matching : RouletteWheelOrigin {
    using RouletteWheelOrigin::RouletteWheelOrigin;
    Vector weights(const std::vector<const Rule*>&, const Matrix&, const Vector&, const Solution&) const override;
    std::string class_name() const override { return "suprb.optimizer.rule.origin.Matching"; }
};

/// Examples with a higher squared error of the elitist are more likely (default;
/// classification: per-sample Brier score of the mixed class probabilities).
struct SquaredError : RouletteWheelOrigin {
    using RouletteWheelOrigin::RouletteWheelOrigin;
    Vector weights(const std::vector<const Rule*>&, const Matrix&, const Vector&, const Solution&) const override;
    std::string class_name() const override { return "suprb.optimizer.rule.origin.SquaredError"; }
};

// ================================================================ rule initialisation
struct RuleInit : Component {
    explicit RuleInit(std::shared_ptr<RuleFitness> fitness = nullptr, double model_alpha = 0.01)
        : fitness(fitness ? fitness : std::make_shared<VolumeWu>()), model(model_alpha) {}

    /// New (unfitted) rule around `mean` (uniform in `bounds` if empty).
    /// With a feature schema, every category mask starts as {category of mean};
    /// sample_rule() may then widen it.
    RulePtr operator()(Rng& rng, const Vector* mean = nullptr) const;
    /// Unfitted rule with the given genotype and this initialisation's components
    /// (input space, local model, fitness, task, schema).
    RulePtr make_rule(Bounds b, std::vector<CategoryMask> categories = {}) const;
    /// Sample the genotype of `rule` around `mean` (default: sample_bounds on the
    /// numeric bounds, category masks stay {category of mean}).
    virtual void sample_rule(Rule& rule, const Vector& mean, Rng& rng) const { sample_bounds(rule.bounds, mean, rng); }
    virtual void sample_bounds(Bounds& b, const Vector& mean, Rng& rng) const = 0;
    void write_params(Config& cfg, const std::string& prefix) const override;

    std::shared_ptr<const Bounds> bounds;  // input space; estimated from X if not set
    bool auto_bounds = false;              // true if `bounds` was estimated by SupRB::fit (re-estimated next fit)
    std::shared_ptr<RuleFitness> fitness;
    Ridge model;  // prototype of the local model
    SchemaPtr schema;  // set by SupRB::fit (null: all features numeric)
    uint32_t n_classes = 0;  // set by SupRB::fit (> 0: classification rules)
};

/// Both bounds equal the mean (default for ES).
struct MeanInit : RuleInit {
    using RuleInit::RuleInit;
    void sample_bounds(Bounds& b, const Vector& mean, Rng& rng) const override;
    std::string class_name() const override { return "suprb.rule.initialization.MeanInit"; }
};

/// Bounds drawn from N(mean, sigma), then sorted.
struct NormalInit : RuleInit {
    explicit NormalInit(double sigma = 0.1, std::shared_ptr<RuleFitness> fitness = nullptr)
        : RuleInit(std::move(fitness)), sigma(sigma) {}
    void sample_bounds(Bounds& b, const Vector& mean, Rng& rng) const override;
    std::string class_name() const override { return "suprb.rule.initialization.NormalInit"; }
    void write_params(Config& cfg, const std::string& prefix) const override;
    double sigma;
};

/// mean -/+ halfnorm(sigma): always matches the origin (default for NS).
struct HalfnormInit : RuleInit {
    explicit HalfnormInit(double sigma = 0.1, std::shared_ptr<RuleFitness> fitness = nullptr)
        : RuleInit(std::move(fitness)), sigma(sigma) {}
    void sample_bounds(Bounds& b, const Vector& mean, Rng& rng) const override;
    std::string class_name() const override { return "suprb.rule.initialization.HalfnormInit"; }
    void write_params(Config& cfg, const std::string& prefix) const override;
    double sigma;
};

/// Uninformed box around the origin with a drawn share of the input space
/// (C++ extension, for random search baselines).
///
/// Per rule: target share c ~ U(0, 1] of the input-space volume and weights
/// p ~ Dirichlet(1, ..., 1) over all features. Feature i gets the relative
/// width c^p_i (the product over all features is c):
///  - numeric: width c^p_i * (upper_i - lower_i) of the input space, placed
///    uniformly such that it contains the origin; an interval reaching beyond
///    the input space is shifted back inside (width and origin are kept);
///  - categorical (k categories): m = stochastic rounding of c^p_i * k, at
///    least 1; the origin's category plus m - 1 others drawn uniformly.
/// Without a schema all features are numeric.
struct TargetVolumeInit : RuleInit {
    using RuleInit::RuleInit;
    void sample_rule(Rule& rule, const Vector& mean, Rng& rng) const override;
    void sample_bounds(Bounds& b, const Vector& mean, Rng& rng) const override;
    std::string class_name() const override { return "suprb_cpp.rule.initialization.TargetVolumeInit"; }
};

/// Sensitivity variant of TargetVolumeInit: independent offsets per feature
/// (C++ extension). Numeric: [o - u1 * R/2, o + u2 * R/2] with u1, u2 ~ U(0, 1)
/// and R the input-space width, shifted back inside like TargetVolumeInit.
/// Categorical: relative width (u1 + u2) / 2 (the numeric distribution), m by
/// stochastic rounding of that share * k, at least 1, origin category included.
/// Note: the covered volume share shrinks exponentially with the dimension.
struct UniformOffsetInit : RuleInit {
    using RuleInit::RuleInit;
    void sample_rule(Rule& rule, const Vector& mean, Rng& rng) const override;
    void sample_bounds(Bounds& b, const Vector& mean, Rng& rng) const override;
    std::string class_name() const override { return "suprb_cpp.rule.initialization.UniformOffsetInit"; }
};

// ================================================================ novelty-based final selection
/// Final selection by novelty shared by NoveltySearch and RandomSearch.
///
/// The candidates (match bitsets over `n_samples` training samples, with their
/// fitness) are ordered by fitness (descending, stable). Every candidate's score
/// is its Hamming distance to the nearest rule of `pool` (infinite for an empty
/// pool). Up to `n_select` times the candidate with the largest score is chosen
/// (ties: the fitter / earlier one) and all scores are updated with the distance
/// to it; candidates are never compared with each other before one of them is
/// chosen. Stops early when the largest score is 0 (only match sets that are
/// already present remain). Returns indices into `bits` in selection order.
/// The result does not depend on n_jobs.
std::vector<size_t> select_novel(const std::vector<const std::vector<uint64_t>*>& bits,
                                 const std::vector<double>& fitness, const Pool& pool, size_t n_samples,
                                 size_t n_select, int n_jobs = 1);

// ================================================================ mutation
/// Mutation of the category masks of a rule (applied after the numeric mutation).
/// Masks never become empty: a feature whose mask would be empty keeps its old mask.
struct CategoricalMutation : Component {
    explicit CategoricalMutation(double rate) : rate(rate) {
        if (!(rate >= 0.0)) throw std::invalid_argument("categorical mutation: rate must be >= 0");
    }
    virtual void mutate(Rule& rule, Rng& rng) const = 0;
    void write_params(Config& cfg, const std::string& prefix) const override { cfg.add(prefix + "rate", rate); }
    /// Per-category probability for a feature with k categories: min(1, rate / k).
    double probability(uint32_t k) const { return std::min(1.0, rate / static_cast<double>(k)); }
    double rate;  // expected number of changed categories per feature (if all are eligible)
};

/// Flip every category bit with probability min(1, rate / k): grows *and* shrinks
/// the admitted set (GABIL-style bit mutation).
struct CategoryBitFlip : CategoricalMutation {
    explicit CategoryBitFlip(double rate = 1.0) : CategoricalMutation(rate) {}
    void mutate(Rule& rule, Rng& rng) const override;
    std::string class_name() const override { return "suprb_cpp.optimizer.rule.mutation.CategoryBitFlip"; }
};

/// Add every not yet admitted category with probability min(1, rate / k): the
/// admitted set only grows (categorical analogue of HalfnormIncrease).
struct CategoryIncrease : CategoricalMutation {
    explicit CategoryIncrease(double rate = 1.0) : CategoricalMutation(rate) {}
    void mutate(Rule& rule, Rng& rng) const override;
    std::string class_name() const override { return "suprb_cpp.optimizer.rule.mutation.CategoryIncrease"; }
};

struct RuleMutation : Component {
    explicit RuleMutation(double sigma) : sigma(sigma) {}
    /// Returns a mutated copy (the parent is left untouched).
    virtual RulePtr operator()(const Rule& rule, Rng& rng) const {
        auto child = rule.clone();
        mutate(*child, rng, sigma);
        mutate_categories(*child, rng);
        return child;
    }
    virtual void mutate(Rule& rule, Rng& rng, double sigma) const = 0;
    void write_params(Config& cfg, const std::string& prefix) const override;
    /// Categorical mutation used if SupRB::categorical_mutation is not set:
    /// CategoryIncrease for the growing numeric operators, CategoryBitFlip otherwise.
    virtual std::shared_ptr<CategoricalMutation> default_categorical() const {
        return std::make_shared<CategoryBitFlip>();
    }
    void mutate_categories(Rule& rule, Rng& rng) const {
        if (categorical && !rule.categories.empty()) categorical->mutate(rule, rng);
    }
    double sigma;
    /// Set by SupRB::fit when the data has categorical features (null otherwise).
    std::shared_ptr<const CategoricalMutation> categorical;
};

/// Gaussian noise on both bounds.
struct Normal : RuleMutation {
    explicit Normal(double sigma = 0.1) : RuleMutation(sigma) {}
    void mutate(Rule&, Rng&, double) const override;
    std::string class_name() const override { return "suprb.optimizer.rule.mutation.Normal"; }
};

/// Re-sample both bounds around the centre with half-normal noise (scale sigma/2).
struct Halfnorm : RuleMutation {
    explicit Halfnorm(double sigma = 0.1) : RuleMutation(sigma) {}
    void mutate(Rule&, Rng&, double) const override;
    std::string class_name() const override { return "suprb.optimizer.rule.mutation.Halfnorm"; }
};

/// Widen both bounds by half-normal noise (scale sigma/2) — default for ES
/// (the ES passes sigma = 1.22; the stand-alone default is 0.1 as in Python).
struct HalfnormIncrease : RuleMutation {
    explicit HalfnormIncrease(double sigma = 0.1) : RuleMutation(sigma) {}
    void mutate(Rule&, Rng&, double) const override;
    std::shared_ptr<CategoricalMutation> default_categorical() const override {
        return std::make_shared<CategoryIncrease>();
    }
    std::string class_name() const override { return "suprb.optimizer.rule.mutation.HalfnormIncrease"; }
};

/// Uniform noise U(-sigma, sigma) on both bounds.
struct Uniform : RuleMutation {
    explicit Uniform(double sigma = 0.1) : RuleMutation(sigma) {}
    void mutate(Rule&, Rng&, double) const override;
    std::string class_name() const override { return "suprb.optimizer.rule.mutation.Uniform"; }
};

/// Widen both bounds by U(0, sigma).
struct UniformIncrease : RuleMutation {
    explicit UniformIncrease(double sigma = 0.1) : RuleMutation(sigma) {}
    void mutate(Rule&, Rng&, double) const override;
    std::shared_ptr<CategoricalMutation> default_categorical() const override {
        return std::make_shared<CategoryIncrease>();
    }
    std::string class_name() const override { return "suprb.optimizer.rule.mutation.UniformIncrease"; }
};

/// Draws sigma ~ U(low, high) for every call and delegates to `mutation`.
struct SigmaRange : RuleMutation {
    explicit SigmaRange(std::shared_ptr<RuleMutation> mutation = std::make_shared<Normal>(), double low = 0.001,
                        double high = 0.1)
        : RuleMutation(0.0), mutation(std::move(mutation)), low(low), high(high) {}
    RulePtr operator()(const Rule& rule, Rng& rng) const override;
    void mutate(Rule& r, Rng& rng, double s) const override { mutation->mutate(r, rng, s); }
    std::shared_ptr<CategoricalMutation> default_categorical() const override {
        return mutation->default_categorical();
    }
    std::string class_name() const override { return "suprb.optimizer.rule.mutation.SigmaRange"; }
    void write_params(Config& cfg, const std::string& prefix) const override;
    std::shared_ptr<RuleMutation> mutation;
    double low, high;
};

// ================================================================ selection
struct RuleSelection : Component {
    virtual std::vector<RulePtr> operator()(const std::vector<RulePtr>& rules, Rng& rng, size_t size = 1) const = 0;
    /// Does this selection read fitness or error? Default true, so a new selection
    /// never runs on unfitted rules by accident (NoveltySearch only matches its
    /// children if no component requires fitness).
    virtual bool requires_fitness() const { return true; }
};

/// The `size` fittest rules (descending, stable).
struct Fittest : RuleSelection {
    std::vector<RulePtr> operator()(const std::vector<RulePtr>&, Rng&, size_t) const override;
    std::string class_name() const override { return "suprb.optimizer.rule.selection.Fittest"; }
};

/// Fitness-proportional, with replacement.
struct RouletteWheel : RuleSelection {
    std::vector<RulePtr> operator()(const std::vector<RulePtr>&, Rng&, size_t) const override;
    std::string class_name() const override { return "suprb.optimizer.rule.selection.RouletteWheel"; }
};

/// Random rules from the (error, volume) Pareto front.
struct NondominatedSort : RuleSelection {
    std::vector<RulePtr> operator()(const std::vector<RulePtr>&, Rng&, size_t) const override;
    std::string class_name() const override { return "suprb.optimizer.rule.selection.NondominatedSort"; }
};

/// Uniform, with replacement (default for NS).
struct Random : RuleSelection {
    std::vector<RulePtr> operator()(const std::vector<RulePtr>&, Rng&, size_t) const override;
    bool requires_fitness() const override { return false; }
    std::string class_name() const override { return "suprb.optimizer.rule.selection.Random"; }
};

// ================================================================ acceptance
struct RuleAcceptance : Component {
    virtual bool operator()(const Rule& rule, const Matrix& X, const Vector& y) const = 0;
};

struct MaxError : RuleAcceptance {
    explicit MaxError(double max_error = 0.01) : max_error(max_error) {}
    bool operator()(const Rule&, const Matrix&, const Vector&) const override;
    std::string class_name() const override { return "suprb.optimizer.rule.acceptance.MaxError"; }
    void write_params(Config& cfg, const std::string& prefix) const override {
        cfg.add(prefix + "max_error", max_error);
    }
    double max_error;
};

/// Accept if error <= mean(y_matched^2) / beta, i.e. the rule beats the
/// constant zero model on its match set (targets are assumed standardised).
/// Classification: error (Brier score) <= (1 - 1/k) / beta, i.e. the rule beats
/// uniform class probabilities (with beta = 1 every non-empty rule does).
struct Variance : RuleAcceptance {
    explicit Variance(double beta = 1.0) : beta(beta) {}
    bool operator()(const Rule&, const Matrix&, const Vector&) const override;
    std::string class_name() const override { return "suprb.optimizer.rule.acceptance.Variance"; }
    void write_params(Config& cfg, const std::string& prefix) const override;
    double beta;
};

// ================================================================ constraints
struct RuleConstraint : Component {
    /// Modifies the rule in place and returns it for convenience.
    virtual Rule& operator()(Rule& rule) const = 0;
    virtual void set_bounds_if_missing(const std::shared_ptr<const Bounds>&) {}
};

struct MinRange : RuleConstraint {
    explicit MinRange(double min_range = 1e-6) : min_range(min_range) {}
    Rule& operator()(Rule& rule) const override {
        rule.min_range(min_range);
        return rule;
    }
    std::string class_name() const override { return "suprb.optimizer.rule.constraint.MinRange"; }
    void write_params(Config& cfg, const std::string& prefix) const override {
        cfg.add(prefix + "min_range", min_range);
    }
    double min_range;
};

struct Clip : RuleConstraint {
    explicit Clip(std::shared_ptr<const Bounds> bounds = nullptr) : bounds(std::move(bounds)) {}
    Rule& operator()(Rule& rule) const override;
    void set_bounds_if_missing(const std::shared_ptr<const Bounds>& b) override {
        adopt_estimated_bounds(bounds, auto_bounds, b, "Clip");
    }
    std::string class_name() const override { return "suprb.optimizer.rule.constraint.Clip"; }
    void write_params(Config& cfg, const std::string& prefix) const override;
    std::shared_ptr<const Bounds> bounds;
    bool auto_bounds = false;
};

/// clip(min_range(rule))
struct CombinedConstraint : RuleConstraint {
    explicit CombinedConstraint(std::shared_ptr<MinRange> min_range = std::make_shared<MinRange>(),
                                std::shared_ptr<Clip> clip = std::make_shared<Clip>())
        : min_range(std::move(min_range)), clip(std::move(clip)) {}
    Rule& operator()(Rule& rule) const override { return (*clip)((*min_range)(rule)); }
    void set_bounds_if_missing(const std::shared_ptr<const Bounds>& b) override { clip->set_bounds_if_missing(b); }
    std::string class_name() const override { return "suprb.optimizer.rule.constraint.CombinedConstraint"; }
    void write_params(Config& cfg, const std::string& prefix) const override;
    std::shared_ptr<MinRange> min_range;
    std::shared_ptr<Clip> clip;
};

// ================================================================ crossover
struct RuleCrossover : Component {
    explicit RuleCrossover(double crossover_rate) : crossover_rate(crossover_rate) {}
    /// With probability crossover_rate returns two new children, otherwise the parents themselves.
    std::pair<RulePtr, RulePtr> operator()(const RulePtr& A, const RulePtr& B, Rng& rng) const {
        if (rng.random() < crossover_rate) return execute(*A, *B, rng);
        return {A, B};
    }
    virtual std::pair<RulePtr, RulePtr> execute(const Rule& A, const Rule& B, Rng& rng) const = 0;
    void write_params(Config& cfg, const std::string& prefix) const override;
    double crossover_rate;
};

/// Each dimension's [lower, upper] pair is taken from A or B with probability 1/2.
struct UniformCrossover : RuleCrossover {
    explicit UniformCrossover(double crossover_rate = 0.2) : RuleCrossover(crossover_rate) {}
    std::pair<RulePtr, RulePtr> execute(const Rule& A, const Rule& B, Rng& rng) const override;
    std::string class_name() const override { return "suprb.optimizer.rule.crossover.UniformCrossover"; }
};

// ================================================================ budget counters
/// Cost of a rule discovery call (C++ extension, see SupRB::history()).
///  candidates: rules whose match set was computed, incl. rules that match
///              nothing and rejected ones — the search budget;
///  fits:       local models actually computed (Rule::fit with a new match set;
///              no match, a reused model of an identical match set and
///              Rule::match do not count) — the computational cost.
struct RdCounters {
    size_t candidates = 0;
    size_t fits = 0;

    /// Count `rule` as one candidate after Rule::fit or Rule::match.
    void add_candidate(const Rule& rule) {
        ++candidates;
        add_fit(rule);
    }
    /// Count only the local model of the last Rule::fit (a rule that was already
    /// counted as candidate and is fitted later).
    void add_fit(const Rule& rule) {
        if (rule.last_fit_new_model()) ++fits;
    }
    RdCounters& operator+=(const RdCounters& o) {
        candidates += o.candidates;
        fits += o.fits;
        return *this;
    }
};

// ================================================================ base optimizer
struct RuleDiscovery : Component {
    RuleDiscovery(size_t n_iter, std::shared_ptr<RuleOriginGeneration> origin_generation,
                  std::shared_ptr<RuleInit> init, std::shared_ptr<RuleAcceptance> acceptance,
                  std::shared_ptr<RuleConstraint> constraint)
        : n_iter(n_iter), origin_generation(std::move(origin_generation)), init(std::move(init)),
          acceptance(std::move(acceptance)), constraint(std::move(constraint)) {}

    /// Generate (up to) `n_rules` new rules; rules failing `acceptance` are dropped.
    virtual std::vector<RulePtr> optimize(const Matrix& X, const Vector& y, size_t n_rules) = 0;

    /// Called by SupRB::fit — fills unset bounds (RuleInit, Clip) with the data bounds.
    virtual void set_bounds_if_missing(const std::shared_ptr<const Bounds>& b);
    /// Called by SupRB::fit — feature schema (null: numeric only) and categorical
    /// mutation (null: the mutation operator's default) for this fit.
    virtual void set_schema(const SchemaPtr& schema, const std::shared_ptr<const CategoricalMutation>& categorical);
    /// The numeric rule mutation of this optimizer (receives the categorical mutation).
    virtual RuleMutation* rule_mutation() const { return nullptr; }
    virtual void reset() {}

    /// Cost of the last optimize() call (reset by every call).
    RdCounters counters;
    /// Warnings of the last optimize() call (reset by every call); SupRB moves
    /// them into its messages (once per distinct text).
    std::vector<std::string> warnings;

    void write_common_params(Config& cfg, const std::string& prefix) const;

    std::vector<RulePtr> filter_invalid_rules(const Matrix& X, const Vector& y,
                                              const std::vector<RulePtr>& rules) const;
    /// init -> constraint -> fit for each origin; every rule is counted in `counters` (if set).
    std::vector<RulePtr> initial_rules(const std::vector<Vector>& origins, const Matrix& X, const Vector& y,
                                       Rng& rng, RdCounters* counters = nullptr) const;

    size_t n_iter;
    std::shared_ptr<RuleOriginGeneration> origin_generation;
    std::shared_ptr<RuleInit> init;
    std::shared_ptr<RuleAcceptance> acceptance;
    std::shared_ptr<RuleConstraint> constraint;
    int n_jobs = 1;  // propagated from SupRB::n_jobs

    // ---- set by SupRB before every call of optimize()
    const Pool* pool = nullptr;
    const Solution* elitist = nullptr;
    uint64_t seed = 0;
};

}  // namespace suprb::rd
