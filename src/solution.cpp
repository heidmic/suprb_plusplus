#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "suprb/portable_math.hpp"
#include "suprb/solution.hpp"

namespace suprb {

// ---------------------------------------------------------------- mixing
namespace {
bool is_constant(const Rule& r) {
    for (double c : r.model.coef)
        if (c != 0.0) return false;
    for (const auto& v : r.category_coef)
        for (double c : v)
            if (c != 0.0) return false;
    return true;
}
}  // namespace

Vector ErrorExperienceHeuristic::operator()(const Matrix& X, const std::vector<const Rule*>& subpopulation,
                                            bool cache, const MixingOptions& options) const {
    std::vector<uint8_t>* matched = options.matched;
    const size_t n = X.rows;
    Vector pred(n, 0.0);
    Vector tau_sum(n, 0.0);

    if (cache) {
        if (options.match || options.use_default)
            throw std::logic_error("mixing(cache=true): match / use_default are not supported");
        for (const Rule* r : subpopulation) {
            if (r->n_samples != n) throw std::logic_error("mixing(cache=true): rule was fitted on different data");
            const double tau = (1.0 / r->error) * (r->experience * experience_weight);
            for (size_t k = 0; k < r->match_idx.size(); ++k) {
                const uint32_t i = r->match_idx[k];
                pred[i] += tau * r->pred[k];
                tau_sum[i] += tau;
            }
        }
    } else {
        std::vector<double> taus(subpopulation.size());
        for (size_t s = 0; s < subpopulation.size(); ++s)
            taus[s] = (1.0 / subpopulation[s]->error) * (subpopulation[s]->experience * experience_weight);
        for (size_t i = 0; i < n; ++i) {
            if (options.use_default && (*options.use_default)[i]) continue;
            const double* x = X.row(i);
            const double* xm = options.match ? options.match->row(i) : x;
            for (size_t s = 0; s < subpopulation.size(); ++s) {
                const Rule* r = subpopulation[s];
                if (!r->matches(xm)) continue;
                pred[i] += taus[s] * r->predict_row(x);
                tau_sum[i] += taus[s];
            }
        }
    }
    if (cache && default_rule && default_rule->n_samples != n)
        throw std::logic_error("mixing(cache=true): default rule was fitted on different data");
    // A constant default rule (zero, mean) stays constant for non-finite inputs (0 * NaN would be NaN).
    const bool constant_default = default_rule && is_constant(*default_rule);
    for (size_t i = 0; i < n; ++i) {
        if (tau_sum[i] > 0.0) pred[i] /= tau_sum[i];
        else if (!default_rule) continue;  // no rule and no default rule -> 0 (Python reference)
        else if (cache) pred[i] = default_rule->pred[i];
        else pred[i] = constant_default ? default_rule->model.intercept : default_rule->predict_row(X.row(i));
    }
    if (matched) {
        matched->resize(n);
        for (size_t i = 0; i < n; ++i) (*matched)[i] = tau_sum[i] > 0.0 ? 1 : 0;
    }
    return pred;
}

void ErrorExperienceHeuristic::write_params(Config& cfg, const std::string& prefix) const {
    // Mirrors the Python parameters (FilterSubpopulation / ExperienceCalculation are fixed here).
    cfg.add(prefix + "experience_calculation", "class:suprb.solution.mixing_model.ExperienceCalculation");
    cfg.add(prefix + "experience_weight", experience_weight);
    cfg.add(prefix + "filter_subpopulation", "class:suprb.solution.mixing_model.FilterSubpopulation");
}

// ---------------------------------------------------------------- fitness
double PseudoBIC::scalar(const Solution& s) const {
    const double N = static_cast<double>(s.input_size);
    return -(N * pmath::log(s.error) + static_cast<double>(s.complexity) * pmath::log(N));
}

double ComplexitySolutionFitness::scalar(const Solution& s) const {
    return combine(pseudo_accuracy(s.error),
                   c_norm(static_cast<double>(s.complexity), static_cast<double>(max_genome_length))) *
           100.0;
}

double NormalizedMOSolutionFitness::scalar(const Solution&) const {
    throw std::logic_error("NormalizedMOSolutionFitness is multi-objective; use objectives()");
}

Vector NormalizedMOSolutionFitness::objectives(const Solution& s) const {
    return {1.0 - c_norm(static_cast<double>(s.complexity), static_cast<double>(max_genome_length)),
            1.0 - pseudo_accuracy(s.error)};
}

// ---------------------------------------------------------------- solution
std::vector<const Rule*> Solution::subpopulation() const {
    if (!pool) throw std::logic_error("Solution: no pool");
    if (genome.size() != pool->size()) throw std::logic_error("Solution: genome length != pool size");
    std::vector<const Rule*> out;
    for (size_t i = 0; i < genome.size(); ++i)
        if (genome[i]) out.push_back((*pool)[i].get());
    return out;
}

Vector Solution::predict(const Matrix& X, bool cache, std::vector<uint8_t>* matched) const {
    MixingOptions options;
    options.matched = matched;
    return (*mixing)(X, subpopulation(), cache, options);
}

Solution& Solution::fit(const Matrix& X, const Vector& y) {
    const Vector pred = predict(X, /*cache=*/true);
    error = std::max(mean_squared_error(y, pred), 1e-4);
    input_size = genome.size();
    complexity = static_cast<size_t>(std::count_if(genome.begin(), genome.end(), [](uint8_t g) { return g != 0; }));
    if (fitness_fn->is_multi_objective()) {
        objectives = fitness_fn->objectives(*this);
    } else {
        fitness = fitness_fn->scalar(*this);
    }
    is_fitted = true;
    return *this;
}

// ---------------------------------------------------------------- initialisation
void SolutionInit::write_params(Config& cfg, const std::string& prefix) const {
    write_component(cfg, prefix + "fitness", fitness.get());
    write_component(cfg, prefix + "mixing", mixing.get());
}

Solution ZeroInit::operator()(const Pool& pool, Rng&) const {
    return Solution(std::vector<uint8_t>(pool.size(), 0), &pool, mixing, fitness);
}

void ZeroInit::pad(Solution& s, Rng&) const {
    if (s.pool && s.genome.size() < s.pool->size()) s.genome.resize(s.pool->size(), 0);
}

Solution RandomInit::operator()(const Pool& pool, Rng& rng) const {
    std::vector<uint8_t> g(pool.size());
    for (auto& b : g) b = rng.random() <= p ? 1 : 0;
    return Solution(std::move(g), &pool, mixing, fitness);
}

void RandomInit::pad(Solution& s, Rng& rng) const {
    if (!s.pool) return;
    while (s.genome.size() < s.pool->size()) s.genome.push_back(rng.random() <= p ? 1 : 0);
}

void RandomInit::write_params(Config& cfg, const std::string& prefix) const {
    SolutionInit::write_params(cfg, prefix);
    cfg.add(prefix + "p", p);
}

}  // namespace suprb
