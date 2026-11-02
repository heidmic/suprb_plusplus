// SupRB C++ — solution composition (SC): shared infrastructure.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "suprb/json.hpp"
#include "suprb/matrix.hpp"
#include "suprb/random.hpp"
#include "suprb/rule.hpp"
#include "suprb/solution.hpp"

namespace suprb::sc {

// ================================================================ archives
struct SolutionArchive : Component {
    /// Offer new solutions to the archive.
    virtual void operator()(const std::vector<Solution>& new_population) = 0;
    void refit(const Matrix& X, const Vector& y);
    /// Zero-pad genomes to the current pool size.
    void pad();
    virtual void reset() { population.clear(); }

    std::vector<Solution> population;
    const Pool* pool = nullptr;
};

/// Keeps the single best solution ever seen (default of the GA).
struct Elitist : SolutionArchive {
    void operator()(const std::vector<Solution>& new_population) override;
    std::string class_name() const override { return "suprb.optimizer.solution.archive.Elitist"; }
};

// ================================================================ base optimizers
struct SolutionComposition : Component {
    SolutionComposition(size_t n_iter, std::shared_ptr<SolutionInit> init, std::shared_ptr<SolutionArchive> archive,
                        bool warm_start)
        : n_iter(n_iter), init(std::move(init)), archive(std::move(archive)), warm_start(warm_start) {}

    virtual void optimize(const Matrix& X, const Vector& y) = 0;
    /// Current best solution (nullptr before the first optimize()).
    virtual const Solution* elitist() = 0;
    virtual bool is_multi_objective() const { return init->fitness->is_multi_objective(); }
    virtual void reset();

    size_t n_iter;
    std::shared_ptr<SolutionInit> init;
    std::shared_ptr<SolutionArchive> archive;
    bool warm_start;
    int n_jobs = 1;  // propagated from SupRB::n_jobs (currently unused)

    // ---- set by SupRB
    const Pool* pool = nullptr;
    uint64_t seed = 0;
};

struct PopulationBasedSolutionComposition : SolutionComposition {
    PopulationBasedSolutionComposition(size_t population_size, size_t n_iter, std::shared_ptr<SolutionInit> init,
                                       std::shared_ptr<SolutionArchive> archive, bool warm_start)
        : SolutionComposition(n_iter, std::move(init), std::move(archive), warm_start),
          population_size(population_size) {}

    /// Metaheuristic-independent frame: (re)initialise/pad, refit archive,
    /// run `optimize_population()`, update archive.
    void optimize(const Matrix& X, const Vector& y) override;
    const Solution* elitist() override;
    void reset() override;

    virtual void optimize_population(const Matrix& X, const Vector& y) = 0;
    void fit_population(const Matrix& X, const Vector& y);

    size_t population_size;
    std::vector<Solution> population;

protected:
    void init_population();
    Rng rng_;
};

// ================================================================ genome operators
// Shared by the GA and SPEA2 operator classes (which differ only in how their
// rates are configured). `who` names the operator in error messages.
namespace genome {
/// A[:i] + B[i:] applied for every cut i in `cuts`, in the given order.
std::vector<uint8_t> n_point(const std::vector<uint8_t>& A, const std::vector<uint8_t>& B,
                             const std::vector<size_t>& cuts, const char* who);
/// Gene i from A if a uniform draw is <= 0.5, else from B.
std::vector<uint8_t> uniform(const std::vector<uint8_t>& A, const std::vector<uint8_t>& B, Rng& rng, const char* who);
/// Flip every bit independently with probability `rate`.
std::vector<uint8_t> bit_flips(const std::vector<uint8_t>& g, double rate, Rng& rng);
}  // namespace genome

// ================================================================ multi-objective helpers
/// a dominates b (minimisation).
bool dominates(const Vector& a, const Vector& b);
/// Pareto rank of every point (0 = non-dominated), Deb et al.'s fast non-dominated sort.
std::vector<int> fast_non_dominated_sort(const std::vector<Vector>& points);
/// Crowding distance within each front of `ranks`.
Vector crowding_distances(const std::vector<Vector>& points, const std::vector<int>& ranks);
/// 2D hypervolume as in suprb.optimizer.solution.base.hypervolume.
double hypervolume(const std::vector<const Solution*>& pareto_front, const Vector& reference);

// ================================================================ samplers
/// Picks the elitist from the Pareto front.
struct SolutionSampler : Component {
    virtual const Solution* operator()(const std::vector<const Solution*>& front, Rng& rng) const = 0;
};

/// Beta(a, b)-weighted sampling over the front (projected: f0 / (f0 + f1)).
struct BetaSolutionSampler : SolutionSampler {
    explicit BetaSolutionSampler(double a = 1.5, double b = 1.5, bool projected = true)
        : a(a), b(b), projected(projected) {}
    const Solution* operator()(const std::vector<const Solution*>& front, Rng& rng) const override;
    std::string class_name() const override { return "suprb.optimizer.solution.sampler.BetaSolutionSampler"; }
    void write_params(Config& cfg, const std::string& prefix) const override;
    double a, b;
    bool projected;
};

/// Crowding-distance-weighted sampling over the front.
struct DiversitySolutionSampler : SolutionSampler {
    const Solution* operator()(const std::vector<const Solution*>& front, Rng& rng) const override;
    std::string class_name() const override { return "suprb.optimizer.solution.sampler.DiversitySolutionSampler"; }
};

struct MOSolutionComposition : PopulationBasedSolutionComposition {
    MOSolutionComposition(size_t population_size, size_t n_iter, std::shared_ptr<SolutionInit> init,
                          std::shared_ptr<SolutionArchive> archive, std::shared_ptr<SolutionSampler> sampler,
                          bool warm_start, int early_stopping_patience, double early_stopping_delta)
        : PopulationBasedSolutionComposition(population_size, n_iter, std::move(init), std::move(archive), warm_start),
          sampler(std::move(sampler)), early_stopping_patience(early_stopping_patience),
          early_stopping_delta(early_stopping_delta) {}

    void optimize(const Matrix& X, const Vector& y) override;
    /// Samples the elitist from the Pareto front.
    const Solution* elitist() override;
    bool is_multi_objective() const override { return true; }

    virtual std::vector<const Solution*> pareto_front() const = 0;
    double hypervolume() const;
    /// Hypervolume-based early stopping inside one optimize() call.
    bool check_early_stopping();

    std::shared_ptr<SolutionSampler> sampler;
    int early_stopping_patience;
    double early_stopping_delta;

protected:
    double best_hypervolume_ = 0.0;
    int early_stopping_counter_ = 0;
};

}  // namespace suprb::sc
