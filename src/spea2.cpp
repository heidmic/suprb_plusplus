#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "suprb/spea2.hpp"

namespace suprb::sc::spea2 {

// ---------------------------------------------------------------- operators
Solution NPoint::crossover(const Solution& A, const Solution& B, Rng& rng) const {
    // The reference also updates B := B[:i] + A_new[i:] after every cut, which
    // leaves B unchanged (A_new[i:] == B[i:]); only A's child is returned, so
    // this is the same n-point crossover as the GA's.
    const size_t len = A.genome.size();
    const auto cuts = rng.choice_without_replacement(len, std::min(n, len));
    return A.with_genome(genome::n_point(A.genome, B.genome, cuts, "spea2::NPoint"));
}

void NPoint::write_params(Config& cfg, const std::string& prefix) const {
    SolutionCrossover::write_params(cfg, prefix);
    cfg.add(prefix + "n", n);
}

Solution Uniform::crossover(const Solution& A, const Solution& B, Rng& rng) const {
    return A.with_genome(genome::uniform(A.genome, B.genome, rng, "spea2::Uniform"));
}

Solution BitFlips::operator()(const Solution& s, Rng& rng) const {
    return s.with_genome(genome::bit_flips(s.genome, mutation_rate, rng));
}

std::vector<size_t> BinaryTournament::operator()(const std::vector<Solution>& p, size_t n, Rng& rng) const {
    if (p.empty()) throw std::invalid_argument("BinaryTournament: empty population");
    std::vector<size_t> out(n);
    for (auto& o : out) {
        const size_t a = static_cast<size_t>(rng.integers(p.size()));
        const size_t b = static_cast<size_t>(rng.integers(p.size()));
        o = p[a].internal_fitness < p[b].internal_fitness ? a : b;
    }
    return out;
}

// ---------------------------------------------------------------- internal fitness
namespace {
std::vector<Vector> objectives_of(const std::vector<Solution>& p) {
    std::vector<Vector> f;
    f.reserve(p.size());
    for (const auto& s : p) f.push_back(s.objectives);
    return f;
}
}  // namespace

// SPEA2 raw fitness (Zitzler et al. 2001): strength S(i) = #solutions i dominates,
// R(i) = sum of S(j) over all j dominating i (0 for non-dominated solutions).
Vector raw_internal_fitness(const std::vector<Vector>& f) {
    const size_t n = f.size();
    std::vector<double> strength(n, 0.0);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j)
            if (i != j && dominates(f[i], f[j])) strength[i] += 1.0;
    Vector raw(n, 0.0);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j)
            if (i != j && dominates(f[j], f[i])) raw[i] += strength[j];
    return raw;
}

/// Euclidean distance (in objective space) from solution i to its k-th nearest
/// neighbour; k = 0 is the solution itself.
double distance_to_kth(const std::vector<Vector>& f, size_t i, size_t k) {
    Vector d(f.size());
    for (size_t j = 0; j < f.size(); ++j) {
        double s = 0.0;
        for (size_t m = 0; m < f[i].size(); ++m) s += (f[i][m] - f[j][m]) * (f[i][m] - f[j][m]);
        d[j] = std::sqrt(s);
    }
    if (k >= d.size()) throw std::out_of_range("distance_to_kth: k >= number of solutions");
    std::nth_element(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(k), d.end());
    return d[k];
}

Vector density(const std::vector<Vector>& f, size_t k, bool paper) {
    Vector out(f.size());
    for (size_t i = 0; i < f.size(); ++i) {
        const double sigma = distance_to_kth(f, i, k);
        // paper: D(i) = 1 / (sigma_k + 2); default: the reference's integer truncation.
        out[i] = paper ? 1.0 / (sigma + 2.0) : std::trunc(sigma);
    }
    return out;
}

void EnvironmentalArchive::operator()(const std::vector<Solution>& new_population) {
    std::vector<Solution> all;
    all.reserve(new_population.size() + population.size());
    all.insert(all.end(), new_population.begin(), new_population.end());
    all.insert(all.end(), population.begin(), population.end());
    if (all.empty()) return;

    // Internal fitness F = R + D over the union of new population and archive; lower is better.
    const std::vector<Vector> f = objectives_of(all);
    const size_t k = std::min(kth_nearest, all.size() - 1);
    const Vector raw = raw_internal_fitness(f);
    const Vector dens = density(f, k, paper_density);
    for (size_t i = 0; i < all.size(); ++i) all[i].internal_fitness = raw[i] + dens[i];

    std::vector<size_t> order(all.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return all[a].internal_fitness < all[b].internal_fitness; });

    // As in the reference: "non-dominated" = all solutions sharing the lowest internal fitness.
    const double best = all[order.front()].internal_fitness;
    size_t non_dominated = 0;
    for (size_t i : order)
        if (all[i].internal_fitness == best) ++non_dominated;

    // Fill up with the best dominated solutions, or truncate the non-dominated set.
    std::vector<Solution> next;
    if (non_dominated < max_population_size) {
        for (size_t i = 0; i < std::min(max_population_size, order.size()); ++i) next.push_back(all[order[i]]);
    } else {
        for (size_t i = 0; i < non_dominated; ++i) next.push_back(all[order[i]]);
        // Iterative truncation: remove the solution with the smallest distance to its
        // k-th nearest neighbour, ties broken by increasing k.
        while (next.size() > max_population_size) {
            const std::vector<Vector> af = objectives_of(next);
            std::vector<bool> candidate(next.size(), true);
            Vector dist(next.size());
            for (size_t kk = 1; kk < next.size(); ++kk) {
                for (size_t i = 0; i < next.size(); ++i) dist[i] = distance_to_kth(af, i, kk);
                double min_d = std::numeric_limits<double>::infinity();
                for (size_t i = 0; i < next.size(); ++i)
                    if (candidate[i]) min_d = std::min(min_d, dist[i]);
                size_t n_cand = 0;
                for (size_t i = 0; i < next.size(); ++i) {
                    candidate[i] = candidate[i] && dist[i] == min_d;
                    n_cand += candidate[i];
                }
                if (n_cand == 1 || kk == next.size() - 1) {
                    const size_t idx = static_cast<size_t>(std::find(candidate.begin(), candidate.end(), true) -
                                                           candidate.begin());
                    next.erase(next.begin() + static_cast<std::ptrdiff_t>(idx));
                    break;
                }
            }
        }
    }
    population = std::move(next);
}

void EnvironmentalArchive::write_params(Config& cfg, const std::string& prefix) const {
    cfg.add(prefix + "kth_nearest", kth_nearest);
    cfg.add(prefix + "max_population_size", max_population_size);
}

}  // namespace suprb::sc::spea2

namespace suprb::sc {

StrengthParetoEvolutionaryAlgorithm2::StrengthParetoEvolutionaryAlgorithm2(
    size_t n_iter, size_t population_size, size_t archive_size, std::shared_ptr<spea2::SolutionMutation> mutation,
    std::shared_ptr<spea2::SolutionCrossover> crossover, std::shared_ptr<spea2::SolutionSelection> selection,
    std::shared_ptr<SolutionSampler> sampler, long kth_nearest, std::shared_ptr<SolutionInit> init, bool warm_start,
    int early_stopping_patience, double early_stopping_delta, double mutation_rate, double crossover_rate)
    : MOSolutionComposition(
          population_size, n_iter, std::move(init),
          std::make_shared<spea2::EnvironmentalArchive>(
              archive_size, kth_nearest != -1
                                ? static_cast<size_t>(kth_nearest)
                                : static_cast<size_t>(std::sqrt(static_cast<double>(population_size + archive_size)))),
          std::move(sampler), warm_start, early_stopping_patience, early_stopping_delta),
      archive_size(archive_size), kth_nearest(kth_nearest), mutation(std::move(mutation)),
      crossover(std::move(crossover)), selection(std::move(selection)), mutation_rate(mutation_rate),
      crossover_rate(crossover_rate) {
    if (!this->init->fitness->is_multi_objective())
        throw std::invalid_argument("SPEA2 requires a multi-objective solution fitness (e.g. NormalizedMOSolutionFitness)");
    if (archive_size == 0) throw std::invalid_argument("SPEA2: archive_size must be > 0");
}

void StrengthParetoEvolutionaryAlgorithm2::optimize_population(const Matrix& X, const Vector& y) {
    fit_population(X, y);
    for (size_t it = 0; it < n_iter; ++it) {
        (*archive)(population);
        const auto& arch = archive->population;
        const std::vector<size_t> parents = (*selection)(arch, population_size, rng_);

        std::vector<Solution> children;
        children.reserve(parents.size());
        for (size_t i = 0; i + 1 < parents.size(); i += 2) {
            const Solution& A = arch[parents[i]];
            const Solution& B = arch[parents[i + 1]];
            children.push_back((*crossover)(A, B, rng_));
            children.push_back((*crossover)(B, A, rng_));
        }
        if (population_size % 2 != 0 && !parents.empty()) children.push_back(arch[parents.back()]);

        std::vector<Solution> next;
        next.reserve(children.size());
        for (const auto& c : children) {
            next.push_back((*mutation)(c, rng_));
            next.back().fit(X, y);
        }
        population = std::move(next);

        if (check_early_stopping()) break;
    }
}

std::vector<const Solution*> StrengthParetoEvolutionaryAlgorithm2::pareto_front() const {
    if (population.empty() || !archive) return {};
    const auto& arch = archive->population;
    std::vector<Vector> f;
    f.reserve(arch.size());
    for (const auto& s : arch) f.push_back(s.objectives);
    const auto ranks = fast_non_dominated_sort(f);
    std::vector<const Solution*> pf;
    for (size_t i = 0; i < arch.size(); ++i)
        if (ranks[i] == 0) pf.push_back(&arch[i]);
    std::stable_sort(pf.begin(), pf.end(),
                     [](const Solution* a, const Solution* b) { return a->objectives[0] > b->objectives[0]; });
    return pf;
}

void StrengthParetoEvolutionaryAlgorithm2::write_params(Config& cfg, const std::string& prefix) const {
    cfg.add(prefix + "archive_size", archive_size);
    write_component(cfg, prefix + "crossover", crossover.get());
    cfg.add(prefix + "crossover_rate", crossover_rate);
    cfg.add(prefix + "early_stopping_delta", early_stopping_delta);
    cfg.add(prefix + "early_stopping_patience", early_stopping_patience);
    write_component(cfg, prefix + "init", init.get());
    cfg.add(prefix + "kth_nearest", kth_nearest);
    write_component(cfg, prefix + "mutation", mutation.get());
    cfg.add(prefix + "mutation_rate", mutation_rate);
    cfg.add(prefix + "n_iter", n_iter);
    cfg.add(prefix + "n_jobs", n_jobs);
    cfg.add(prefix + "population_size", population_size);
    cfg.add(prefix + "random_state", "NoneType");
    write_component(cfg, prefix + "sampler", sampler.get());
    write_component(cfg, prefix + "selection", selection.get());
    cfg.add(prefix + "warm_start", warm_start);
}

}  // namespace suprb::sc
