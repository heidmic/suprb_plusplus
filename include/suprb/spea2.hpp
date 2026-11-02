// SupRB C++ — multi-objective solution composition via SPEA2 (Zitzler, Laumanns, Thiele 2001).
#pragma once

#include "suprb/solution_composition.hpp"

namespace suprb::sc::spea2 {

// ---------------------------------------------------------------- operators
/// SPEA2 operators carry their own rates (as in the reference implementation).
struct SolutionCrossover : Component {
    explicit SolutionCrossover(double crossover_rate = 0.9) : crossover_rate(crossover_rate) {}
    Solution operator()(const Solution& A, const Solution& B, Rng& rng) const {
        if (rng.random() < crossover_rate) return crossover(A, B, rng);
        return A;
    }
    virtual Solution crossover(const Solution& A, const Solution& B, Rng& rng) const = 0;
    void write_params(Config& cfg, const std::string& prefix) const override {
        cfg.add(prefix + "crossover_rate", crossover_rate);
    }
    double crossover_rate;
};

/// n-point crossover where, per cut, A := A[:i] + B[i:] and B := B[:i] + A[i:].
struct NPoint : SolutionCrossover {
    explicit NPoint(double crossover_rate = 0.9, size_t n = 2) : SolutionCrossover(crossover_rate), n(n) {}
    Solution crossover(const Solution& A, const Solution& B, Rng& rng) const override;
    std::string class_name() const override { return "suprb.optimizer.solution.spea2.crossover.NPoint"; }
    void write_params(Config& cfg, const std::string& prefix) const override;
    size_t n;
};

struct Uniform : SolutionCrossover {
    using SolutionCrossover::SolutionCrossover;
    Solution crossover(const Solution& A, const Solution& B, Rng& rng) const override;
    std::string class_name() const override { return "suprb.optimizer.solution.spea2.crossover.Uniform"; }
};

struct SolutionMutation : Component {
    explicit SolutionMutation(double mutation_rate = 0.05) : mutation_rate(mutation_rate) {}
    virtual Solution operator()(const Solution& s, Rng& rng) const = 0;
    void write_params(Config& cfg, const std::string& prefix) const override {
        cfg.add(prefix + "mutation_rate", mutation_rate);
    }
    double mutation_rate;
};

struct BitFlips : SolutionMutation {
    using SolutionMutation::SolutionMutation;
    Solution operator()(const Solution& s, Rng& rng) const override;
    std::string class_name() const override { return "suprb.optimizer.solution.spea2.mutation.BitFlips"; }
};

/// Selection on the SPEA2 internal fitness (lower is better).
struct SolutionSelection : Component {
    virtual std::vector<size_t> operator()(const std::vector<Solution>& population, size_t n, Rng& rng) const = 0;
};

struct BinaryTournament : SolutionSelection {
    std::vector<size_t> operator()(const std::vector<Solution>&, size_t, Rng&) const override;
    std::string class_name() const override { return "suprb.optimizer.solution.spea2.selection.BinaryTournament"; }
};

// ---------------------------------------------------------------- internal fitness
/// Raw fitness R(i) = sum of the strengths S(j) of all j dominating i.
Vector raw_internal_fitness(const std::vector<Vector>& objectives);
/// Euclidean distance (objective space) of point i to its k-th nearest neighbour
/// (k = 0 is the point itself), like `distance_to_kth` of the reference.
double distance_to_kth(const std::vector<Vector>& objectives, size_t i, size_t k);

/// Density D(i), sigma_i^k = distance to the k-th nearest neighbour.
///  paper = false (default, reference-compatible): D(i) = floor(sigma_i^k)
///     — the Python implementation stores the distance in an int32 array;
///  paper = true: D(i) = 1 / (sigma_i^k + 2) as in Zitzler et al. (2001).
Vector density(const std::vector<Vector>& objectives, size_t k, bool paper = false);

/// SPEA2 environmental selection: keeps all non-dominated solutions of
/// population ∪ archive, fills up with the best dominated ones or truncates
/// with the iterative k-th-nearest-neighbour procedure.
struct EnvironmentalArchive : SolutionArchive {
    EnvironmentalArchive(size_t max_population_size, size_t kth_nearest)
        : max_population_size(max_population_size), kth_nearest(kth_nearest) {}
    void operator()(const std::vector<Solution>& new_population) override;
    std::string class_name() const override { return "suprb.optimizer.solution.spea2.archive.EnvironmentalArchive"; }
    void write_params(Config& cfg, const std::string& prefix) const override;
    size_t max_population_size;
    size_t kth_nearest;   // clamped to (|population ∪ archive| - 1) if larger
    bool paper_density = false;  // see density()
};

}  // namespace suprb::sc::spea2

namespace suprb::sc {

struct StrengthParetoEvolutionaryAlgorithm2 : MOSolutionComposition {
    StrengthParetoEvolutionaryAlgorithm2(
        size_t n_iter = 32, size_t population_size = 32, size_t archive_size = 32,
        std::shared_ptr<spea2::SolutionMutation> mutation = std::make_shared<spea2::BitFlips>(),
        std::shared_ptr<spea2::SolutionCrossover> crossover = std::make_shared<spea2::NPoint>(0.9, 3),
        std::shared_ptr<spea2::SolutionSelection> selection = std::make_shared<spea2::BinaryTournament>(),
        std::shared_ptr<SolutionSampler> sampler = std::make_shared<BetaSolutionSampler>(1.5, 1.5),
        long kth_nearest = -1,
        std::shared_ptr<SolutionInit> init = std::make_shared<RandomInit>(
            nullptr, std::make_shared<NormalizedMOSolutionFitness>()),
        bool warm_start = true, int early_stopping_patience = -1, double early_stopping_delta = 0.0,
        double mutation_rate = 0.025, double crossover_rate = 0.75);

    void optimize_population(const Matrix& X, const Vector& y) override;
    std::vector<const Solution*> pareto_front() const override;
    std::string class_name() const override { return "suprb.optimizer.solution.spea2.base.StrengthParetoEvolutionaryAlgorithm2"; }
    void write_params(Config& cfg, const std::string& prefix) const override;

    size_t archive_size;
    long kth_nearest;  // -1: floor(sqrt(population_size + archive_size))
    std::shared_ptr<spea2::SolutionMutation> mutation;
    std::shared_ptr<spea2::SolutionCrossover> crossover;
    std::shared_ptr<spea2::SolutionSelection> selection;
    /// Exported for config parity only: as in the reference implementation the
    /// operators use their own `mutation_rate` / `crossover_rate`.
    double mutation_rate;
    double crossover_rate;
};

}  // namespace suprb::sc
