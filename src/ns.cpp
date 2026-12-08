#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <limits>
#include <unordered_set>

#include "suprb/ns.hpp"

namespace suprb::rd {

namespace {

/// numpy.percentile with linear interpolation.
double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double pos = (q / 100.0) * static_cast<double>(v.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(lo + 1, v.size() - 1);
    const double frac = pos - static_cast<double>(lo);
    return v[lo] + (v[hi] - v[lo]) * frac;
}

/// Stable descending sort by (novelty_score, experience).
void sort_by_novelty(std::vector<RulePtr>& rules) {
    std::stable_sort(rules.begin(), rules.end(), [](const RulePtr& a, const RulePtr& b) {
        if (a->novelty_score != b->novelty_score) return a->novelty_score > b->novelty_score;
        return a->experience > b->experience;
    });
}

/// Append the first min(n, |rules|) rules to the archive.
void append_first(std::vector<RulePtr>& archive, const std::vector<RulePtr>& rules, size_t n) {
    archive.insert(archive.end(), rules.begin(), rules.begin() + static_cast<std::ptrdiff_t>(std::min(n, rules.size())));
}

}  // namespace

// ================================================================ novelty search types
std::vector<RulePtr> MinimalCriteria::filter_rules(const std::vector<RulePtr>& rules) const {
    std::vector<double> counts;
    counts.reserve(rules.size());
    for (const auto& r : rules) counts.push_back(static_cast<double>(r->match_idx.size()));
    const double cap = percentile(counts, max_filtered_percentile);
    std::vector<RulePtr> out;
    for (const auto& r : rules) {
        const double required = std::min(cap, static_cast<double>(minimum(*r)));
        if (static_cast<double>(r->match_idx.size()) >= required) out.push_back(r);
    }
    return out;
}

MinimalCriteria::MinimalCriteria(std::optional<size_t> min_examples_matched, double max_filtered_percentile)
    : min_examples_matched(min_examples_matched), max_filtered_percentile(max_filtered_percentile) {
    if (!(max_filtered_percentile >= 0.0 && max_filtered_percentile <= 100.0))
        throw std::invalid_argument("MinimalCriteria: max_filtered_percentile must be in [0, 100]");
}

size_t MinimalCriteria::minimum(const Rule& rule) const {
    return min_examples_matched ? *min_examples_matched : rule.n_model_params();
}

void MinimalCriteria::write_params(Config& cfg, const std::string& prefix) const {
    if (min_examples_matched) cfg.add(prefix + "min_examples_matched", *min_examples_matched);
    else cfg.add(prefix + "min_examples_matched", "auto");
    cfg.add(prefix + "max_filtered_percentile", max_filtered_percentile);
}

// Share of the (up to) max_neighborhood_range first rules that are fitter than `rule`.
double LocalCompetition::local_competition(const Rule& rule, const std::vector<RulePtr>& rules) const {
    const size_t range = std::min(rules.size(), static_cast<size_t>(std::max(0, max_neighborhood_range)));
    size_t fitter = 0;
    for (size_t i = 0; i < range; ++i)
        if (rules[i]->fitness > rule.fitness) ++fitter;
    return max_neighborhood_range > 0 ? static_cast<double>(fitter) / max_neighborhood_range : 0.0;
}

// ================================================================ archives
void ArchiveNovel::add(std::vector<RulePtr>& archive, std::vector<RulePtr> rules, size_t n, Rng&) const {
    sort_by_novelty(rules);
    append_first(archive, rules, n);
}

void ArchiveRandom::add(std::vector<RulePtr>& archive, std::vector<RulePtr> rules, size_t n, Rng& rng) const {
    rng.shuffle(rules);
    append_first(archive, rules, n);
}

// ================================================================ novelty calculation
std::vector<RulePtr> NoveltyCalculation::operator()(const std::vector<RulePtr>& rules,
                                                    const std::vector<RulePtr>& archive_rules) const {
    std::vector<RulePtr> filtered = novelty_search_type->filter_rules(rules);

    std::vector<RulePtr> all;
    all.reserve(archive_rules.size() + filtered.size());
    all.insert(all.end(), archive_rules.begin(), archive_rules.end());
    all.insert(all.end(), filtered.begin(), filtered.end());

    // Novelty = mean Hamming distance (of the match sets) to the k nearest
    // neighbours among archive + filtered population; the rule itself has distance 0.
    std::vector<double> distances(all.size());
    for (const auto& r : filtered) {
        for (size_t j = 0; j < all.size(); ++j) distances[j] = all[j] == r ? 0.0 : r->hamming(*all[j]);
        r->novelty_score = novelty_from_distances(*r, distances) + novelty_search_type->local_competition(*r, all);
    }
    return filtered;
}

double NoveltyCalculation::novelty_from_distances(const Rule&, std::vector<double>& distances) const {
    if (distances.size() < 2) return 0.0;
    const size_t k = std::min(k_neighbor, distances.size() - 1);
    if (k == 0) return 0.0;
    // partial_sort, not nth_element: nth_element leaves the k smallest values in an
    // implementation-defined order, and summing fractions in a different order changes
    // the rounding (libstdc++ vs. MSVC gave different models).
    std::partial_sort(distances.begin(), distances.begin() + static_cast<std::ptrdiff_t>(k), distances.end());
    double sum = 0.0;
    for (size_t i = 0; i < k; ++i) sum += distances[i];
    return sum / static_cast<double>(k);
}

void NoveltyCalculation::write_params(Config& cfg, const std::string& prefix) const {
    write_component(cfg, prefix + "archive", archive.get());
    cfg.add(prefix + "k_neighbor", k_neighbor);
    write_component(cfg, prefix + "novelty_search_type", novelty_search_type.get());
}

std::vector<RulePtr> ProgressiveMinimalCriteria::operator()(const std::vector<RulePtr>& rules,
                                                            const std::vector<RulePtr>& archive_rules) const {
    // Only rules at least as fit as the median take part in the novelty search.
    std::vector<double> f;
    f.reserve(rules.size());
    for (const auto& r : rules) f.push_back(r->fitness);
    const double median = percentile(f, 50.0);
    std::vector<RulePtr> kept;
    for (const auto& r : rules)
        if (r->fitness >= median) kept.push_back(r);
    return NoveltyCalculation::operator()(kept, archive_rules);
}

std::vector<RulePtr> NoveltyFitnessPareto::operator()(const std::vector<RulePtr>& rules,
                                                      const std::vector<RulePtr>& archive_rules) const {
    std::vector<RulePtr> ns = NoveltyCalculation::operator()(rules, archive_rules);
    if (ns.empty()) return ns;
    // Pareto front of (novelty, fitness): sorted by novelty, keep every rule that
    // does not lose fitness against the last kept one.
    std::stable_sort(ns.begin(), ns.end(), [](const RulePtr& a, const RulePtr& b) {
        if (a->novelty_score != b->novelty_score) return a->novelty_score > b->novelty_score;
        return a->fitness > b->fitness;
    });
    std::vector<RulePtr> front{ns.front()};
    for (size_t i = 1; i < ns.size(); ++i)
        if (ns[i]->fitness >= front.back()->fitness) front.push_back(ns[i]);
    return front;
}

double NoveltyFitnessBiased::novelty_from_distances(const Rule& rule, std::vector<double>& distances) const {
    const double novelty = NoveltyCalculation::novelty_from_distances(rule, distances);
    return novelty_bias * novelty + (1.0 - novelty_bias) * rule.fitness / 100.0;
}

void NoveltyFitnessBiased::write_params(Config& cfg, const std::string& prefix) const {
    write_component(cfg, prefix + "archive", archive.get());
    cfg.add(prefix + "novelty_bias", novelty_bias);
    write_component(cfg, prefix + "novelty_search_type", novelty_search_type.get());
}

// ================================================================ optimizer
NoveltySearch::NoveltySearch(size_t n_iter, size_t mu, size_t lmbda, size_t roh, size_t n_elitists,
                             bool use_population_for_archive, std::shared_ptr<RuleOriginGeneration> origin_generation,
                             std::shared_ptr<RuleInit> init, std::shared_ptr<RuleCrossover> crossover,
                             std::shared_ptr<RuleMutation> mutation, std::shared_ptr<RuleSelection> selection,
                             std::shared_ptr<RuleAcceptance> acceptance, std::shared_ptr<RuleConstraint> constraint,
                             std::shared_ptr<NoveltyCalculation> novelty_calculation,
                             std::optional<size_t> budget_per_rule)
    : RuleDiscovery(n_iter, std::move(origin_generation), std::move(init), std::move(acceptance),
                    std::move(constraint)),
      mu(mu), lmbda(lmbda), roh(roh), n_elitists(n_elitists), use_population_for_archive(use_population_for_archive),
      crossover(std::move(crossover)), mutation(std::move(mutation)), selection(std::move(selection)),
      novelty_calculation(std::move(novelty_calculation)), budget_per_rule(budget_per_rule) {
    if (this->novelty_calculation && this->novelty_calculation->k_neighbor + 2 >= lmbda)
        throw std::invalid_argument("NoveltySearch: k_neighbor + 2 must be < lmbda");
    if (budget_per_rule && *budget_per_rule == 0)
        throw std::invalid_argument("NoveltySearch: budget_per_rule must be > 0");
}

bool NoveltySearch::requires_fitness() const {
    return selection->requires_fitness() || novelty_calculation->requires_fitness();
}

size_t NoveltySearch::generations(size_t n_rules) const {
    if (!budget_per_rule) return n_iter;
    const size_t lam = lambda_eff();
    if (lam == 0) throw std::invalid_argument("NoveltySearch: budget_per_rule needs lmbda >= 2");
    const size_t budget = n_rules * *budget_per_rule;
    if (budget <= mu) return 1;
    return std::max<size_t>(1, (budget - mu + lam - 1) / lam);  // ceil((budget - mu) / lambda_eff)
}

std::vector<RulePtr> NoveltySearch::rule_selection(const std::vector<RulePtr>& rules, size_t n, size_t n_archive,
                                                   std::vector<RulePtr>& archive, Rng& rng) const {
    std::vector<RulePtr> ns_rules = (*novelty_calculation)(rules, archive);
    if (use_population_for_archive)
        archive.insert(archive.end(), ns_rules.begin(), ns_rules.end());
    else
        novelty_calculation->archive->add(archive, ns_rules, n_archive, rng);
    sort_by_novelty(ns_rules);
    if (ns_rules.size() > n) ns_rules.resize(n);
    return ns_rules;
}

std::vector<RulePtr> NoveltySearch::optimize(const Matrix& X, const Vector& y, size_t n_rules) {
    if (!pool) throw std::logic_error("NoveltySearch: pool not set");
    Rng rng(seed);
    counters = {};
    warnings.clear();

    const size_t n_generations = generations(n_rules);
    if (budget_per_rule) {
        const size_t budget = n_rules * *budget_per_rule;
        if (lmbda % 2 != 0)
            warnings.push_back("NoveltySearch: lmbda = " + std::to_string(lmbda) +
                               " is odd; children are created in pairs, so every generation produces " +
                               std::to_string(lambda_eff()) + " candidates (budget_per_rule uses lambda_eff = " +
                               std::to_string(lambda_eff()) + ").");
        const size_t planned = mu + n_generations * lambda_eff();
        if (planned >= budget + lambda_eff())
            warnings.push_back("NoveltySearch: budget_per_rule = " + std::to_string(*budget_per_rule) +
                               " for " + std::to_string(n_rules) + " rules is " + std::to_string(budget) +
                               " candidates, but mu + one generation already needs " + std::to_string(planned) +
                               " (mu = " + std::to_string(mu) + ", lambda_eff = " + std::to_string(lambda_eff()) +
                               "); the call uses " + std::to_string(planned) + ".");
    }
    // Only match the children if nothing reads their fitness (see ns.hpp).
    const bool fit_children = !only_matches();

    // The archive starts with the current pool; rules are shared read-only.
    std::vector<RulePtr> archive(pool->begin(), pool->end());

    const auto origins = (*origin_generation)(mu, X, y, *pool, elitist, rng);
    // The start population is always fitted: children with an unchanged match set
    // reuse its models, exactly as when every child is fitted.
    std::vector<RulePtr> population = initial_rules(origins, X, y, rng, &counters);

    std::vector<RulePtr> best_children;
    for (size_t it = 0; it < n_generations; ++it) {
        std::vector<RulePtr> parents = (*selection)(population, rng, lmbda);
        rng.shuffle(parents);
        if (parents.empty()) continue;

        // crossover (pairs) + mutation of every child
        std::vector<RulePtr> children;
        children.reserve(parents.size());
        for (size_t i = 0; i + 1 < parents.size(); i += 2) {
            auto [a, b] = (*crossover)(parents[i], parents[i + 1], rng);
            children.push_back(std::move(a));
            children.push_back(std::move(b));
        }
        std::vector<RulePtr> valid;
        valid.reserve(children.size());
        for (const auto& c : children) {
            RulePtr m = (*mutation)(*c, rng);
            (*constraint)(*m);
            if (fit_children) m->fit(X, y);
            else m->match(X);
            counters.add_candidate(*m);  // after match() last_fit_new_model() is false
            if (!m->match_idx.empty()) valid.push_back(std::move(m));
        }

        if (!valid.empty()) {
            // The best mu children (roh of them enter the archive) plus the
            // n_elitists best parents (none archived) form the next population.
            best_children = rule_selection(valid, mu, roh, archive, rng);
            std::vector<RulePtr> best_parents = rule_selection(parents, n_elitists, 0, archive, rng);
            population = best_children;
            population.insert(population.end(), best_parents.begin(), best_parents.end());
        }
    }

    if (n_rules == 0) return {};

    // archive starts with the pool; only its appended suffix contains candidates.
    Pool offered(archive.begin() + pool->size(), archive.end());
    if (offered.empty()) offered = best_children;

    // Only-matched candidates get their local model now (each rule once; a rule
    // whose model is still valid was fitted already or kept its parent's model).
    for (const auto& r : offered) {
        if (!r || r->match_idx.empty() || r->model_valid()) continue;
        r->fit(X, y);
        counters.add_fit(*r);
    }

    std::unordered_set<const Rule*> seen;
    Pool eligible;

    for (const auto& r : offered) {
        if (!r || !r->is_fitted || r->experience <= 0 ||
            !seen.insert(r.get()).second) {
            continue;
        }

        if (!(*acceptance)(*r, X, y)) {
            continue;
        }
        eligible.push_back(r);
    }

    // Most novel w.r.t. the pool and the already chosen rules (ties: fitness, then archive order).
    std::vector<const std::vector<uint64_t>*> bits;
    std::vector<double> fitness;
    bits.reserve(eligible.size());
    fitness.reserve(eligible.size());
    for (const auto& r : eligible) {
        bits.push_back(&r->match_bits);
        fitness.push_back(r->fitness);
    }
    Pool chosen;
    for (size_t i : select_novel(bits, fitness, *pool, X.rows, n_rules, n_jobs)) chosen.push_back(eligible[i]);
    return chosen;
}

void NoveltySearch::write_params(Config& cfg, const std::string& prefix) const {
    write_common_params(cfg, prefix);
    // C++ extension; only written when set, so the default config stays that of the reference.
    if (budget_per_rule) cfg.add(prefix + "budget_per_rule", *budget_per_rule);
    write_component(cfg, prefix + "crossover", crossover.get());
    cfg.add(prefix + "lmbda", lmbda);
    cfg.add(prefix + "mu", mu);
    write_component(cfg, prefix + "mutation", mutation.get());
    cfg.add(prefix + "n_elitists", n_elitists);
    write_component(cfg, prefix + "novelty_calculation", novelty_calculation.get());
    cfg.add(prefix + "roh", roh);
    write_component(cfg, prefix + "selection", selection.get());
    cfg.add(prefix + "use_population_for_archive", use_population_for_archive);
}

}  // namespace suprb::rd
