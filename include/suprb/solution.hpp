// SupRB C++ — solutions (bit-string selections of rules from the pool).
#pragma once

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "suprb/json.hpp"
#include "suprb/matrix.hpp"
#include "suprb/random.hpp"
#include "suprb/rule.hpp"

namespace suprb {

class Solution;

// ---------------------------------------------------------------- mixing
/// Optional extras of a mixing call (used by predict_with_report).
struct MixingOptions {
    /// Out: 1 per row with at least one contributing rule, 0 per row that fell
    /// back to the default prediction.
    std::vector<uint8_t>* matched = nullptr;
    /// Rows to match instead of the rows of X (e.g. clamped to the input space);
    /// the local models are still evaluated on X. Not with `cache`.
    const Matrix* match = nullptr;
    /// Rows with a 1 skip matching and go straight to the default rule. Not with `cache`.
    const std::vector<uint8_t>* use_default = nullptr;
};

struct MixingModel : Component {
    /// Prediction of the given subpopulation. With `cache`, X must be the
    /// training data the rules were fitted on (uses their stored match sets and
    /// predictions), otherwise matching and local models are evaluated anew.
    /// Regression only.
    virtual Vector operator()(const Matrix& X, const std::vector<const Rule*>& subpopulation, bool cache,
                              const MixingOptions& options = {}) const = 0;
    /// Classification: mixed class probabilities (n_samples x task.n_classes);
    /// arguments as for operator().
    virtual Matrix predict_proba(const Matrix& X, const std::vector<const Rule*>& subpopulation, bool cache,
                                 const MixingOptions& options = {}) const = 0;

    /// Predicts the rows no selected rule matches (null: 0). Set by SupRB::fit
    /// (like SolutionFitness::max_genome_length); with `cache`, it must have been
    /// fitted on the same training data (see make_default_rule).
    std::shared_ptr<const Rule> default_rule;
    /// Set by SupRB::fit like default_rule (classification: resolved n_classes).
    Task task;
};

/// Weighted average of the matching rules' predictions with weights
/// tau = experience * experience_weight / error (inverse-variance–like heuristic).
/// Classification mixes the rules' class frequencies with the same weights.
struct ErrorExperienceHeuristic : MixingModel {
    explicit ErrorExperienceHeuristic(double experience_weight = 1.0) : experience_weight(experience_weight) {}
    Vector operator()(const Matrix& X, const std::vector<const Rule*>& subpopulation, bool cache,
                      const MixingOptions& options = {}) const override;
    Matrix predict_proba(const Matrix& X, const std::vector<const Rule*>& subpopulation, bool cache,
                         const MixingOptions& options = {}) const override;
    std::string class_name() const override { return "suprb.solution.mixing_model.ErrorExperienceHeuristic"; }
    void write_params(Config& cfg, const std::string& prefix) const override;
    double experience_weight;

private:
    template <class Add>
    Vector accumulate(const Matrix& X, const std::vector<const Rule*>& subpopulation, bool cache,
                      const MixingOptions& options, Add&& add) const;
};

// ---------------------------------------------------------------- solution fitness
struct SolutionFitness : Component {
    virtual bool is_multi_objective() const { return false; }
    /// Single-objective fitness (maximised).
    virtual double scalar(const Solution& s) const = 0;
    /// Objectives of multi-objective fitnesses (all minimised).
    virtual Vector objectives(const Solution& /*s*/) const { return {}; }
    /// Maximum genome length n_rules * n_iter + n_initial_rules (set by SupRB::fit).
    size_t max_genome_length = 1;
};

/// -(N log(error) + complexity * log(N)), N = genome length.
struct PseudoBIC : SolutionFitness {
    double scalar(const Solution& s) const override;
    std::string class_name() const override { return "suprb.solution.fitness.PseudoBIC"; }
};

inline double c_norm(double complexity, double N) { return 1.0 - complexity / N; }

struct ComplexitySolutionFitness : SolutionFitness {
    explicit ComplexitySolutionFitness(double alpha, std::optional<size_t> reference = std::nullopt);
    double scalar(const Solution& s) const override;
    void write_params(Config& cfg, const std::string& prefix) const override;
    virtual double combine(double x1, double x2) const = 0;
    double alpha;
    /// Fixed denominator in 1 - complexity / R; unset uses the capacity of this fit.
    const std::optional<size_t> complexity_reference;
};

struct ComplexityEmary : ComplexitySolutionFitness {
    explicit ComplexityEmary(double alpha = 0.85, std::optional<size_t> reference = std::nullopt)
        : ComplexitySolutionFitness(alpha, reference) {}
    double combine(double x1, double x2) const override { return emary(alpha, x1, x2); }
    std::string class_name() const override { return "suprb.solution.fitness.ComplexityEmary"; }
};

/// Default single-objective solution fitness of SupRB.
struct ComplexityWu : ComplexitySolutionFitness {
    explicit ComplexityWu(double alpha = 0.3, std::optional<size_t> reference = std::nullopt)
        : ComplexitySolutionFitness(alpha, reference) {}
    double combine(double x1, double x2) const override { return wu(alpha, x1, x2); }
    std::string class_name() const override { return "suprb.solution.fitness.ComplexityWu"; }
};

/// Two minimised objectives in [0, 1]: [complexity / N, 1 - PACC(error)].
struct NormalizedMOSolutionFitness : SolutionFitness {
    bool is_multi_objective() const override { return true; }
    double scalar(const Solution& s) const override;  // not used by MO optimizers
    Vector objectives(const Solution& s) const override;
    std::string class_name() const override { return "suprb.solution.fitness.NormalizedMOSolutionFitness"; }
    Vector hv_reference{1.0, 1.0};
};

// ---------------------------------------------------------------- solution
class Solution {
public:
    Solution() = default;
    Solution(std::vector<uint8_t> genome, const Pool* pool, std::shared_ptr<const MixingModel> mixing,
             std::shared_ptr<const SolutionFitness> fitness)
        : genome(std::move(genome)), pool(pool), mixing(std::move(mixing)), fitness_fn(std::move(fitness)) {}

    /// Evaluates the solution on the training data (uses cached rule predictions).
    Solution& fit(const Matrix& X, const Vector& y);
    /// Mixture-of-experts prediction of the selected rules (`matched`: see MixingOptions);
    /// classification: the class codes (argmax of predict_proba).
    Vector predict(const Matrix& X, bool cache = false, std::vector<uint8_t>* matched = nullptr) const;
    /// Classification: mixed class probabilities.
    Matrix predict_proba(const Matrix& X, bool cache = false, std::vector<uint8_t>* matched = nullptr) const;
    std::vector<const Rule*> subpopulation() const;

    /// Copy with a different genome; fitted state is reset (Python: clone(genome=...)).
    Solution with_genome(std::vector<uint8_t> g) const {
        return Solution(std::move(g), pool, mixing, fitness_fn);
    }

    std::vector<uint8_t> genome;
    const Pool* pool = nullptr;
    std::shared_ptr<const MixingModel> mixing;
    std::shared_ptr<const SolutionFitness> fitness_fn;

    bool is_fitted = false;
    double error = std::numeric_limits<double>::infinity();
    size_t complexity = 0;
    size_t input_size = 0;
    double fitness = -std::numeric_limits<double>::infinity();  // single-objective
    Vector objectives;                                            // multi-objective (minimised)
    double internal_fitness = 0.0;                                // SPEA2 F(i) = R(i) + D(i)
};

// ---------------------------------------------------------------- initialisation
struct SolutionInit : Component {
    SolutionInit(std::shared_ptr<MixingModel> mixing, std::shared_ptr<SolutionFitness> fitness)
        : mixing(mixing ? mixing : std::make_shared<ErrorExperienceHeuristic>()),
          fitness(fitness ? fitness : std::make_shared<ComplexityWu>()) {}
    virtual Solution operator()(const Pool& pool, Rng& rng) const = 0;
    /// Extend the genome to the current pool size.
    virtual void pad(Solution& s, Rng& rng) const = 0;
    void write_params(Config& cfg, const std::string& prefix) const override;

    std::shared_ptr<MixingModel> mixing;
    std::shared_ptr<SolutionFitness> fitness;
};

struct ZeroInit : SolutionInit {
    explicit ZeroInit(std::shared_ptr<MixingModel> mixing = nullptr, std::shared_ptr<SolutionFitness> fitness = nullptr)
        : SolutionInit(std::move(mixing), std::move(fitness)) {}
    Solution operator()(const Pool& pool, Rng& rng) const override;
    void pad(Solution& s, Rng& rng) const override;
    std::string class_name() const override { return "suprb.solution.initialization.ZeroInit"; }
};

/// Each bit is 1 with probability p.
struct RandomInit : SolutionInit {
    explicit RandomInit(std::shared_ptr<MixingModel> mixing = nullptr, std::shared_ptr<SolutionFitness> fitness = nullptr,
                        double p = 0.5)
        : SolutionInit(std::move(mixing), std::move(fitness)), p(p) {}
    Solution operator()(const Pool& pool, Rng& rng) const override;
    void pad(Solution& s, Rng& rng) const override;
    std::string class_name() const override { return "suprb.solution.initialization.RandomInit"; }
    void write_params(Config& cfg, const std::string& prefix) const override;
    double p;
};

}  // namespace suprb
