// SupRB C++ — solution composition via a genetic algorithm (default of SupRB).
#pragma once

#include "suprb/solution_composition.hpp"

namespace suprb::sc::ga {

// ---------------------------------------------------------------- crossover
struct SolutionCrossover : Component {
    /// With probability `rate` the crossover child, otherwise (a copy of) A.
    Solution operator()(const Solution& A, const Solution& B, double rate, Rng& rng) const {
        if (rng.random() < rate) return crossover(A, B, rng);
        return A;
    }
    virtual Solution crossover(const Solution& A, const Solution& B, Rng& rng) const = 0;
};

/// Cut at n distinct random points; applied sequentially as in the reference
/// implementation: for each cut i, A := A[:i] + B[i:].
struct NPoint : SolutionCrossover {
    explicit NPoint(size_t n = 2) : n(n) {}
    Solution crossover(const Solution& A, const Solution& B, Rng& rng) const override;
    std::string class_name() const override { return "suprb.optimizer.solution.ga.crossover.NPoint"; }
    void write_params(Config& cfg, const std::string& prefix) const override { cfg.add(prefix + "n", n); }
    size_t n;
};

struct Uniform : SolutionCrossover {
    Solution crossover(const Solution& A, const Solution& B, Rng& rng) const override;
    std::string class_name() const override { return "suprb.optimizer.solution.ga.crossover.Uniform"; }
};

// ---------------------------------------------------------------- mutation
struct SolutionMutation : Component {
    virtual Solution operator()(const Solution& s, double rate, Rng& rng) const = 0;
};

/// Flip every bit with probability `rate`.
struct BitFlips : SolutionMutation {
    Solution operator()(const Solution& s, double rate, Rng& rng) const override;
    std::string class_name() const override { return "suprb.optimizer.solution.ga.mutation.BitFlips"; }
};

// ---------------------------------------------------------------- selection (returns indices)
struct SolutionSelection : Component {
    virtual std::vector<size_t> operator()(const std::vector<Solution>& population, size_t n, Rng& rng) const = 0;
};

struct RandomSelection : SolutionSelection {
    std::vector<size_t> operator()(const std::vector<Solution>&, size_t, Rng&) const override;
    std::string class_name() const override { return "suprb.optimizer.solution.ga.selection.Random"; }
};

struct RouletteWheel : SolutionSelection {
    std::vector<size_t> operator()(const std::vector<Solution>&, size_t, Rng&) const override;
    std::string class_name() const override { return "suprb.optimizer.solution.ga.selection.RouletteWheel"; }
};

struct LinearRank : SolutionSelection {
    std::vector<size_t> operator()(const std::vector<Solution>&, size_t, Rng&) const override;
    std::string class_name() const override { return "suprb.optimizer.solution.ga.selection.LinearRank"; }
};

/// n times: best of k uniformly drawn (with replacement) solutions.
struct Tournament : SolutionSelection {
    explicit Tournament(size_t k = 5) : k(k) {}
    std::vector<size_t> operator()(const std::vector<Solution>&, size_t, Rng&) const override;
    std::string class_name() const override { return "suprb.optimizer.solution.ga.selection.Tournament"; }
    void write_params(Config& cfg, const std::string& prefix) const override { cfg.add(prefix + "k", k); }
    size_t k;
};

}  // namespace suprb::sc::ga

namespace suprb::sc {

/// Generational GA with elitism. Note (as in the reference implementation):
/// after the first generation the population holds population_size + n_elitists
/// solutions; `population_size` parents are selected from it.
struct GeneticAlgorithm : PopulationBasedSolutionComposition {
    GeneticAlgorithm(size_t n_iter = 32, size_t population_size = 32, double elitist_ratio = 0.17,
                     std::shared_ptr<ga::SolutionMutation> mutation = std::make_shared<ga::BitFlips>(),
                     std::shared_ptr<ga::SolutionCrossover> crossover = std::make_shared<ga::NPoint>(3),
                     std::shared_ptr<ga::SolutionSelection> selection = std::make_shared<ga::Tournament>(),
                     std::shared_ptr<SolutionInit> init = std::make_shared<RandomInit>(),
                     std::shared_ptr<SolutionArchive> archive = std::make_shared<Elitist>(), bool warm_start = true,
                     double mutation_rate = 0.001, double crossover_rate = 0.9);

    void optimize_population(const Matrix& X, const Vector& y) override;
    std::string class_name() const override { return "suprb.optimizer.solution.ga.base.GeneticAlgorithm"; }
    void write_params(Config& cfg, const std::string& prefix) const override;

    double elitist_ratio;
    std::shared_ptr<ga::SolutionMutation> mutation;
    std::shared_ptr<ga::SolutionCrossover> crossover;
    std::shared_ptr<ga::SolutionSelection> selection;
    double mutation_rate;
    double crossover_rate;
};

}  // namespace suprb::sc
