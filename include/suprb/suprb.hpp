// SupRB C++ — the main estimator.
//
// SupRB alternates two independent optimizers:
//   1. Rule discovery (RD) adds n_rules new rules to an ever-growing pool,
//   2. Solution composition (SC) selects a subset of the pool (bit string) that
//      is mixed into a global prediction.
// Inputs should be min-max scaled to [-1, 1], targets standardised.
#pragma once

#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "suprb/es.hpp"
#include "suprb/ga.hpp"
#include "suprb/json.hpp"
#include "suprb/matrix.hpp"
#include "suprb/ns.hpp"
#include "suprb/prediction.hpp"
#include "suprb/rule.hpp"
#include "suprb/rule_discovery.hpp"
#include "suprb/rs.hpp"
#include "suprb/scaling.hpp"
#include "suprb/solution.hpp"
#include "suprb/solution_composition.hpp"
#include "suprb/spea2.hpp"

namespace suprb {

/// Per-iteration diagnostics, recorded during fit() (see SupRB::history()).
/// Cost: one pass over the elitist's match bitsets per iteration; no extra predictions.
struct IterationRecord {
    size_t iteration = 0;
    // elitist after this iteration's solution composition
    double error = std::numeric_limits<double>::quiet_NaN();
    double fitness = std::numeric_limits<double>::quiet_NaN();  // NaN for multi-objective SC
    Vector objectives;                                            // multi-objective SC only
    size_t complexity = 0;
    double training_score = std::numeric_limits<double>::quiet_NaN();  // R^2 = 1 - error / Var(y);
                                                                        // classification: balanced accuracy = 1 - error
    double coverage = 0.0;         // share of training samples matched by >= 1 elitist rule
    double mean_experience = std::numeric_limits<double>::quiet_NaN();  // over the elitist's rules
    double mean_volume = std::numeric_limits<double>::quiet_NaN();      // rule volume / input-space volume
    // pool / rule discovery
    size_t pool_size = 0;
    size_t rules_requested = 0;
    size_t rules_accepted = 0;     // rules that passed the acceptance criterion
    // cost of this iteration's rule discovery (C++ extension, see rd::RdCounters)
    size_t rd_candidates = 0;      // candidates whose match set was computed (search budget)
    size_t rd_fits = 0;            // local models actually computed (computational cost)
    // wall-clock seconds
    double rd_seconds = 0.0;
    double sc_seconds = 0.0;
    // stopping state
    int early_stopping_counter = 0;
    double hypervolume = std::numeric_limits<double>::quiet_NaN();  // multi-objective SC only
    size_t pareto_front_size = 0;                                    // multi-objective SC only
};

/// Noteworthy event of a fit (also printed, depending on verbose / print_warnings).
struct FitMessage {
    enum class Level { Info, Warning, Error };
    Level level;
    std::string text;
};

class SupRB {
public:
    SupRB() = default;
    SupRB(std::shared_ptr<rd::RuleDiscovery> rule_discovery, std::shared_ptr<sc::SolutionComposition> solution_composition)
        : rule_discovery(std::move(rule_discovery)), solution_composition(std::move(solution_composition)) {}

    /// Fit the model. On an exception inside RD/SC the error is reported on
    /// stderr, `is_error()` becomes true and predict() returns zeros (mirrors the
    /// Python implementation's graceful exit). Set `rethrow_errors` to propagate.
    SupRB& fit(const Matrix& X, const Vector& y);
    /// Predict X. `report` (optional) receives the samples that were out of bounds,
    /// had unknown categories or were not matched by any rule; with
    /// `print_warnings` a one-line summary of them goes to stderr.
    /// Classification: the predicted class codes (argmax of predict_proba).
    Vector predict(const Matrix& X, PredictionReport* report = nullptr) const;
    /// Classification only: class probabilities (n_samples x n_classes), report as for predict().
    Matrix predict_proba(const Matrix& X, PredictionReport* report = nullptr) const;

    // ------------------------------------------------------------ parameters
    std::shared_ptr<rd::RuleDiscovery> rule_discovery;              // default: ES1xLambda
    std::shared_ptr<sc::SolutionComposition> solution_composition;  // default: GeneticAlgorithm
    size_t n_iter = 32;
    size_t n_initial_rules = 0;
    size_t n_rules = 4;
    std::optional<uint64_t> random_state;  // unset: non-deterministic seed
    int verbose = 1;                       // >= 1: final summary, >= 2: per iteration, >= 4: steps
    int n_jobs = 1;                        // threads for RD (ES); <= 0: all hardware threads
    int early_stopping_patience = -1;      // only for single-objective SC
    double early_stopping_delta = 0.0;
    /// Prediction for samples no rule of the elitist matches, during SC (it enters
    /// the solution error, but not the complexity) and in predict(). It is part
    /// of every solution and cannot be deselected.
    DefaultRule default_rule = DefaultRule::Zero;
    /// Regression (default) or classification; y then holds class codes 0..k-1
    /// (see task.hpp). n_classes = 0: largest code in y + 1.
    Task task;
    /// predict(): numeric inputs within oob_tolerance * (feature range) of the
    /// training input space count as inside (matched clamped, evaluated as is);
    /// samples further outside are reported and treated according to
    /// out_of_bounds (see BoundsPolicy). Both are used at predict time only.
    double oob_tolerance = 0.005;
    OutOfBounds out_of_bounds = OutOfBounds::Default;
    bool rethrow_errors = false;
    bool print_warnings = true;  // print fit warnings/errors (always in messages()) and predict() warnings on stderr

    // ------------------------------------------------------------ categorical features
    /// Column indices of categorical features (codes 0..k-1 in X). Empty: all numeric.
    std::vector<size_t> categorical_features;
    /// Number of categories per entry of categorical_features; empty: max code + 1 of the training data.
    std::vector<uint32_t> categorical_cardinalities;
    /// Treatment of codes outside 0..k-1 (or NaN) at prediction time.
    UnknownCategory unknown_category = UnknownCategory::DontCare;
    /// Mutation of the category masks; null: CategoryIncrease for HalfnormIncrease /
    /// UniformIncrease, CategoryBitFlip for all other rule mutations.
    std::shared_ptr<rd::CategoricalMutation> categorical_mutation;

    /// Called after every iteration (after SC and after history().back() was
    /// recorded); argument: iteration index. May call request_stop().
    std::function<void(const SupRB&, size_t)> on_iteration;

    /// Stop after the current iteration (e.g. from on_iteration); the elitist is kept.
    void request_stop() { stop_requested_ = true; }

    // ------------------------------------------------------------ fitted state
    const Pool& pool() const { return *pool_; }
    const Solution& elitist() const { return elitist_; }
    bool is_fitted() const { return is_fitted_; }
    bool is_error() const { return is_error_; }
    size_t n_features_in() const { return n_features_in_; }
    size_t step() const { return step_; }
    const Bounds& input_space() const { return *input_space_; }
    /// Feature schema of the last fit (null if all features are numeric).
    const SchemaPtr& schema() const { return schema_; }
    /// The fitted default rule (see `default_rule`; null before fit).
    const Rule* default_rule_model() const { return default_rule_.get(); }
    /// Task of the last fit (classification: with the resolved n_classes).
    const Task& fitted_task() const { return task_; }
    BoundsPolicy bounds_policy() const { return {oob_tolerance, out_of_bounds}; }
    const std::vector<IterationRecord>& history() const { return history_; }
    const std::vector<FitMessage>& messages() const { return messages_; }
    /// Rules accepted by the initial rule discovery (n_initial_rules requested).
    size_t initial_rules_accepted() const { return initial_rules_accepted_; }
    /// Cost of the rule discovery that generated the initial rules (see rd::RdCounters).
    size_t initial_rules_candidates() const { return initial_counters_.candidates; }
    size_t initial_rules_fits() const { return initial_counters_.fits; }
    /// Cost of the whole fit: initial rules plus every history() entry.
    size_t total_rd_candidates() const;
    size_t total_rd_fits() const;
    /// "completed", "early_stopping", "callback" or "error" (empty before fit).
    const std::string& stop_reason() const { return stop_reason_; }

    /// Configured rule capacity (at least 1 for normalization). Rejects overflow
    /// and scalar fitness references that do not cover the configured search.
    size_t checked_rule_capacity() const;

    /// Flat sklearn-style parameter map (used by json::dump).
    Config get_config() const;

private:
    void discover_rules(const Matrix& X, const Vector& y, bool initial);
    void compose_solution(const Matrix& X, const Vector& y);
    bool check_early_stopping();
    void log(const std::string& msg, int priority) const;
    void message(FitMessage::Level level, const std::string& text);
    void record(const Vector& y, size_t requested, size_t accepted, const rd::RdCounters& counters, double rd_s,
                double sc_s);
    SchemaPtr make_schema(const Matrix& X) const;
    /// R^2, classification: balanced accuracy.
    double training_score(const Vector& y, const Vector& pred) const;
    Vector predict_impl(const Matrix& X, PredictionReport* report, Matrix* proba) const;

    std::shared_ptr<Pool> pool_ = std::make_shared<Pool>();  // heap-allocated: solutions keep a pointer to it
    Solution elitist_;
    std::shared_ptr<const Bounds> input_space_ = std::make_shared<Bounds>();
    SchemaPtr schema_;
    std::shared_ptr<const Rule> default_rule_;
    Task task_;
    bool is_fitted_ = false;
    bool is_error_ = false;
    size_t n_features_in_ = 0;
    size_t step_ = 0;

    std::vector<uint64_t> rule_discovery_seeds_;
    std::vector<uint64_t> solution_composition_seeds_;
    uint64_t initial_rule_seed_ = 0;
    int early_stopping_counter_ = 0;
    double previous_fitness_ = 0.0;
    bool stop_requested_ = false;
    double y_variance_ = 0.0;
    size_t last_accepted_ = 0;
    size_t initial_rules_accepted_ = 0;
    rd::RdCounters last_counters_;
    rd::RdCounters initial_counters_;
    std::vector<IterationRecord> history_;
    std::vector<FitMessage> messages_;
    std::string stop_reason_;
};

}  // namespace suprb
