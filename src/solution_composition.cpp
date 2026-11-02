#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "suprb/portable_math.hpp"
#include "suprb/solution_composition.hpp"

namespace suprb::sc {

// ================================================================ genome operators
namespace genome {

namespace {
void require_same_length(const std::vector<uint8_t>& A, const std::vector<uint8_t>& B, const char* who) {
    if (A.size() != B.size()) throw std::invalid_argument(std::string(who) + ": genome lengths differ");
}
}  // namespace

std::vector<uint8_t> n_point(const std::vector<uint8_t>& A, const std::vector<uint8_t>& B,
                             const std::vector<size_t>& cuts, const char* who) {
    require_same_length(A, B, who);
    std::vector<uint8_t> g = A;
    for (size_t i : cuts) std::copy(B.begin() + static_cast<std::ptrdiff_t>(i), B.end(), g.begin() + static_cast<std::ptrdiff_t>(i));
    return g;
}

std::vector<uint8_t> uniform(const std::vector<uint8_t>& A, const std::vector<uint8_t>& B, Rng& rng, const char* who) {
    require_same_length(A, B, who);
    std::vector<uint8_t> g(A.size());
    for (size_t i = 0; i < g.size(); ++i) g[i] = rng.random() <= 0.5 ? A[i] : B[i];
    return g;
}

std::vector<uint8_t> bit_flips(const std::vector<uint8_t>& g, double rate, Rng& rng) {
    std::vector<uint8_t> out(g.size());
    for (size_t i = 0; i < g.size(); ++i) out[i] = static_cast<uint8_t>((g[i] != 0) != (rng.random() < rate));
    return out;
}

}  // namespace genome

// ================================================================ archives
void SolutionArchive::refit(const Matrix& X, const Vector& y) {
    for (auto& s : population) s.fit(X, y);
}

void SolutionArchive::pad() {
    // Python pads archived genomes with zeros (not via the init's pad()).
    for (auto& s : population) {
        if (pool) s.pool = pool;
        if (s.pool && s.genome.size() < s.pool->size()) s.genome.resize(s.pool->size(), 0);
    }
}

// Keeps exactly one solution: the best ever seen (ties keep the archived one).
void Elitist::operator()(const std::vector<Solution>& new_population) {
    if (new_population.empty()) return;
    // max_element returns the first maximum, like Python's max().
    const auto best = std::max_element(new_population.begin(), new_population.end(),
                                       [](const Solution& a, const Solution& b) { return a.fitness < b.fitness; });
    if (population.empty() || population.front().fitness < best->fitness) population.assign(1, *best);
}

// ================================================================ base optimizers
void SolutionComposition::reset() {
    if (archive) archive->reset();
}

void PopulationBasedSolutionComposition::reset() {
    SolutionComposition::reset();
    population.clear();
}

void PopulationBasedSolutionComposition::init_population() {
    if (!warm_start || population.empty()) {
        population.clear();
        population.reserve(population_size);
        for (size_t i = 0; i < population_size; ++i) population.push_back((*init)(*pool, rng_));
    } else {
        for (auto& s : population) {
            s.pool = pool;
            init->pad(s, rng_);
        }
    }
}

void PopulationBasedSolutionComposition::fit_population(const Matrix& X, const Vector& y) {
    for (auto& s : population) s.fit(X, y);
}

// Template method shared by GA and SPEA2: (re)initialise the population, bring the
// archive up to date with the grown pool, run the concrete optimizer, archive.
void PopulationBasedSolutionComposition::optimize(const Matrix& X, const Vector& y) {
    if (!pool) throw std::logic_error("SolutionComposition: pool not set");
    rng_.seed(seed);

    init_population();

    // Pad archived solutions and refit them: rules may have been added to the pool.
    if (archive) {
        archive->pool = pool;
        archive->pad();
        archive->refit(X, y);
    }

    if (!pool->empty()) {
        optimize_population(X, y);
    } else {
        // Nothing to compose: a single (empty) solution keeps elitist() well-defined.
        population.clear();
        population.push_back((*init)(*pool, rng_));
        population.back().fit(X, y);
    }

    if (archive) {
        (*archive)(population);
        archive->refit(X, y);
    }
}

const Solution* PopulationBasedSolutionComposition::elitist() {
    if (population.empty()) return nullptr;
    const Solution* best = nullptr;
    auto consider = [&](const Solution& s) {
        if (!best || s.fitness > best->fitness) best = &s;
    };
    for (const auto& s : population) consider(s);
    if (archive)
        for (const auto& s : archive->population) consider(s);
    return best;
}

// ================================================================ multi-objective helpers
bool dominates(const Vector& a, const Vector& b) {
    if (a.size() != b.size()) throw std::invalid_argument("dominates: dimension mismatch");
    bool strictly = false;
    for (size_t m = 0; m < a.size(); ++m) {
        if (a[m] > b[m]) return false;
        if (a[m] < b[m]) strictly = true;
    }
    return strictly;
}

std::vector<int> fast_non_dominated_sort(const std::vector<Vector>& points) {
    const size_t n = points.size();
    std::vector<int> ranks(n, -1);
    std::vector<int> dominated_count(n, 0);
    std::vector<std::vector<size_t>> dominates_idx(n);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            if (dominates(points[j], points[i])) ++dominated_count[i];
            if (dominates(points[i], points[j])) dominates_idx[i].push_back(j);
        }
    std::vector<size_t> front;
    for (size_t i = 0; i < n; ++i)
        if (dominated_count[i] == 0) {
            ranks[i] = 0;
            front.push_back(i);
        }
    int rank = 0;
    while (!front.empty()) {
        std::vector<size_t> next;
        ++rank;
        for (size_t p : front)
            for (size_t q : dominates_idx[p])
                if (--dominated_count[q] == 0) {
                    ranks[q] = rank;
                    next.push_back(q);
                }
        std::sort(next.begin(), next.end());
        front = std::move(next);
    }
    return ranks;
}

Vector crowding_distances(const std::vector<Vector>& points, const std::vector<int>& ranks) {
    const size_t n = points.size();
    const double inf = std::numeric_limits<double>::infinity();
    Vector dist(n, 0.0);
    if (n == 0) return dist;
    const size_t n_obj = points.front().size();

    std::vector<int> unique_ranks(ranks.begin(), ranks.end());
    std::sort(unique_ranks.begin(), unique_ranks.end());
    unique_ranks.erase(std::unique(unique_ranks.begin(), unique_ranks.end()), unique_ranks.end());

    for (int r : unique_ranks) {
        std::vector<size_t> front;
        for (size_t i = 0; i < n; ++i)
            if (ranks[i] == r) front.push_back(i);
        if (front.size() <= 2) {
            for (size_t i : front) dist[i] = inf;
            continue;
        }
        for (size_t m = 0; m < n_obj; ++m) {
            std::vector<size_t> order(front);
            std::stable_sort(order.begin(), order.end(),
                             [&](size_t a, size_t b) { return points[a][m] < points[b][m]; });
            dist[order.front()] = inf;
            dist[order.back()] = inf;
            const double min_f = points[order.front()][m];
            const double max_f = points[order.back()][m];
            if (max_f > min_f) {
                const double range = max_f - min_f;
                for (size_t i = 1; i + 1 < order.size(); ++i)
                    dist[order[i]] += (points[order[i + 1]][m] - points[order[i - 1]][m]) / range;
            }
        }
    }
    return dist;
}

double hypervolume(const std::vector<const Solution*>& pareto_front, const Vector& reference) {
    if (pareto_front.empty()) return 0.0;
    std::vector<const Solution*> front(pareto_front);
    std::stable_sort(front.begin(), front.end(),
                     [](const Solution* a, const Solution* b) { return a->objectives[0] > b->objectives[0]; });
    double last_x = reference.at(0);
    double volume = 0.0;
    for (const Solution* s : front) {
        double prod = 1.0;
        for (size_t m = 1; m < reference.size(); ++m) prod *= reference[m] - s->objectives.at(m);
        volume += (last_x - s->objectives[0]) * prod;
        last_x = s->objectives[0];
    }
    return volume;
}

// ================================================================ samplers
namespace {
double beta_pdf(double x, double a, double b) {
    if (std::isnan(x)) return std::numeric_limits<double>::quiet_NaN();
    if (x < 0.0 || x > 1.0) return 0.0;
    const double log_norm = pmath::lgamma(a + b) - pmath::lgamma(a) - pmath::lgamma(b);
    if (x == 0.0) {
        if (a < 1.0) return std::numeric_limits<double>::infinity();
        if (a == 1.0) return pmath::exp(log_norm);
        return 0.0;
    }
    if (x == 1.0) {
        if (b < 1.0) return std::numeric_limits<double>::infinity();
        if (b == 1.0) return pmath::exp(log_norm);
        return 0.0;
    }
    return pmath::exp(log_norm + (a - 1.0) * pmath::log(x) + (b - 1.0) * pmath::log1p(-x));
}

/// inf -> 0; normalise; uniform if the sum is not positive (or NaN), as in the reference.
const Solution* sample_weighted(const std::vector<const Solution*>& front, Vector w, Rng& rng) {
    double sum = 0.0;
    for (auto& v : w) {
        if (std::isinf(v)) v = 0.0;
        sum += v;
    }
    if (!(sum > 0.0)) std::fill(w.begin(), w.end(), 1.0);
    return front[rng.weighted_choice(w, 1)[0]];
}
}  // namespace

const Solution* BetaSolutionSampler::operator()(const std::vector<const Solution*>& front, Rng& rng) const {
    if (front.empty()) return nullptr;
    const size_t n = front.size();
    Vector points(n);
    if (projected) {
        for (size_t i = 0; i < n; ++i) {
            const Vector& f = front[i]->objectives;
            double s = 0.0;
            for (double v : f) s += v;
            points[i] = f.at(0) / s;
        }
    } else {
        const double lo = 0.0001, hi = 1.0 - 0.0001;
        for (size_t i = 0; i < n; ++i) points[i] = n == 1 ? lo : lo + (hi - lo) * static_cast<double>(i) / (n - 1);
    }
    Vector w(n);
    for (size_t i = 0; i < n; ++i) w[i] = beta_pdf(points[i], a, b);
    // NaN weights make numpy's sum NaN -> uniform fallback.
    if (std::any_of(w.begin(), w.end(), [](double v) { return std::isnan(v); })) std::fill(w.begin(), w.end(), 0.0);
    return sample_weighted(front, std::move(w), rng);
}

void BetaSolutionSampler::write_params(Config& cfg, const std::string& prefix) const {
    cfg.add(prefix + "a", a);
    cfg.add(prefix + "b", b);
    cfg.add(prefix + "projected", projected);
}

const Solution* DiversitySolutionSampler::operator()(const std::vector<const Solution*>& front, Rng& rng) const {
    if (front.empty()) return nullptr;
    std::vector<Vector> pts;
    pts.reserve(front.size());
    for (const Solution* s : front) pts.push_back(s->objectives);
    return sample_weighted(front, crowding_distances(pts, std::vector<int>(front.size(), 0)), rng);
}

// ================================================================ multi-objective optimizer frame
void MOSolutionComposition::optimize(const Matrix& X, const Vector& y) {
    best_hypervolume_ = 0.0;
    early_stopping_counter_ = 0;
    PopulationBasedSolutionComposition::optimize(X, y);
}

const Solution* MOSolutionComposition::elitist() {
    const auto pf = pareto_front();
    if (pf.empty()) return nullptr;
    return (*sampler)(pf, rng_);
}

double MOSolutionComposition::hypervolume() const {
    Vector reference{1.0, 1.0};
    if (auto mo = std::dynamic_pointer_cast<NormalizedMOSolutionFitness>(init->fitness)) reference = mo->hv_reference;
    return sc::hypervolume(pareto_front(), reference);
}

bool MOSolutionComposition::check_early_stopping() {
    if (early_stopping_patience < 0) return false;
    const double hv = hypervolume();
    const double diff = hv - best_hypervolume_;
    if (best_hypervolume_ < hv) best_hypervolume_ = hv;
    if (diff > early_stopping_delta) {
        early_stopping_counter_ = 0;
    } else if (early_stopping_patience <= ++early_stopping_counter_) {
        return true;
    }
    return false;
}

}  // namespace suprb::sc
