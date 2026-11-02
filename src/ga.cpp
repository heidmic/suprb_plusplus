#include <algorithm>
#include <numeric>
#include <stdexcept>

#include "suprb/ga.hpp"

namespace suprb::sc::ga {

// ---------------------------------------------------------------- crossover
Solution NPoint::crossover(const Solution& A, const Solution& B, Rng& rng) const {
    const size_t len = A.genome.size();
    const auto cuts = rng.choice_without_replacement(len, std::min(n, len));
    return A.with_genome(genome::n_point(A.genome, B.genome, cuts, "NPoint"));
}

Solution Uniform::crossover(const Solution& A, const Solution& B, Rng& rng) const {
    return A.with_genome(genome::uniform(A.genome, B.genome, rng, "Uniform"));
}

// ---------------------------------------------------------------- mutation
Solution BitFlips::operator()(const Solution& s, double rate, Rng& rng) const {
    return s.with_genome(genome::bit_flips(s.genome, rate, rng));
}

// ---------------------------------------------------------------- selection
namespace {
void require_non_empty(const std::vector<Solution>& p) {
    if (p.empty()) throw std::invalid_argument("solution selection: empty population");
}
}  // namespace

std::vector<size_t> RandomSelection::operator()(const std::vector<Solution>& p, size_t n, Rng& rng) const {
    require_non_empty(p);
    return rng.choice(p.size(), n);
}

std::vector<size_t> RouletteWheel::operator()(const std::vector<Solution>& p, size_t n, Rng& rng) const {
    require_non_empty(p);
    const double sum = std::accumulate(p.begin(), p.end(), 0.0, [](double acc, const Solution& s) { return acc + s.fitness; });
    if (sum == 0.0) return rng.choice(p.size(), n);
    Vector w(p.size());
    for (size_t i = 0; i < p.size(); ++i) w[i] = p[i].fitness / sum;
    // Negative weights (e.g. PseudoBIC fitness) are rejected like numpy does.
    return rng.weighted_choice(w, n);
}

std::vector<size_t> LinearRank::operator()(const std::vector<Solution>& p, size_t n, Rng& rng) const {
    require_non_empty(p);
    std::vector<size_t> order(p.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return p[a].fitness < p[b].fitness; });
    Vector w(p.size());
    for (size_t r = 0; r < order.size(); ++r) w[order[r]] = static_cast<double>(r + 1);  // ranks 1..N
    return rng.weighted_choice(w, n);
}

std::vector<size_t> Tournament::operator()(const std::vector<Solution>& p, size_t n, Rng& rng) const {
    require_non_empty(p);
    std::vector<size_t> out(n);
    for (auto& o : out) {
        const auto contestants = rng.choice(p.size(), k);
        size_t best = contestants.at(0);
        for (size_t c : contestants)
            if (p[c].fitness > p[best].fitness) best = c;
        o = best;
    }
    return out;
}

}  // namespace suprb::sc::ga

namespace suprb::sc {

GeneticAlgorithm::GeneticAlgorithm(size_t n_iter, size_t population_size, double elitist_ratio,
                                   std::shared_ptr<ga::SolutionMutation> mutation,
                                   std::shared_ptr<ga::SolutionCrossover> crossover,
                                   std::shared_ptr<ga::SolutionSelection> selection, std::shared_ptr<SolutionInit> init,
                                   std::shared_ptr<SolutionArchive> archive, bool warm_start, double mutation_rate,
                                   double crossover_rate)
    : PopulationBasedSolutionComposition(population_size, n_iter, std::move(init), std::move(archive), warm_start),
      elitist_ratio(elitist_ratio), mutation(std::move(mutation)), crossover(std::move(crossover)),
      selection(std::move(selection)), mutation_rate(mutation_rate), crossover_rate(crossover_rate) {}

void GeneticAlgorithm::optimize_population(const Matrix& X, const Vector& y) {
    fit_population(X, y);
    const size_t n_elitists = static_cast<size_t>(static_cast<double>(population_size) * elitist_ratio);

    for (size_t it = 0; it < n_iter; ++it) {
        // Elitism: the n_elitists best (stable descending sort, like Python's sorted(reverse=True)).
        std::vector<size_t> order(population.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](size_t a, size_t b) { return population[a].fitness > population[b].fitness; });
        std::vector<Solution> next;
        next.reserve(population_size + n_elitists);
        for (size_t i = 0; i < std::min(n_elitists, order.size()); ++i) next.push_back(population[order[i]]);

        // Selection
        const std::vector<size_t> parents = (*selection)(population, population_size, rng_);

        // Crossover (pairs; an odd last parent is passed on unchanged)
        std::vector<Solution> children;
        children.reserve(parents.size());
        for (size_t i = 0; i + 1 < parents.size(); i += 2) {
            const Solution& A = population[parents[i]];
            const Solution& B = population[parents[i + 1]];
            children.push_back((*crossover)(A, B, crossover_rate, rng_));
            children.push_back((*crossover)(B, A, crossover_rate, rng_));
        }
        if (population_size % 2 != 0 && !parents.empty()) children.push_back(population[parents.back()]);

        // Mutation + replacement
        for (const auto& c : children) next.push_back((*mutation)(c, mutation_rate, rng_));
        population = std::move(next);

        fit_population(X, y);
    }
}

void GeneticAlgorithm::write_params(Config& cfg, const std::string& prefix) const {
    write_component(cfg, prefix + "archive", archive.get());
    write_component(cfg, prefix + "crossover", crossover.get());
    cfg.add(prefix + "crossover_rate", crossover_rate);
    cfg.add(prefix + "elitist_ratio", elitist_ratio);
    write_component(cfg, prefix + "init", init.get());
    write_component(cfg, prefix + "mutation", mutation.get());
    cfg.add(prefix + "mutation_rate", mutation_rate);
    cfg.add(prefix + "n_iter", n_iter);
    cfg.add(prefix + "n_jobs", n_jobs);
    cfg.add(prefix + "population_size", population_size);
    cfg.add(prefix + "random_state", "NoneType");
    write_component(cfg, prefix + "selection", selection.get());
    cfg.add(prefix + "warm_start", warm_start);
}

}  // namespace suprb::sc
