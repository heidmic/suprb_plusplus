#include <stdexcept>
#include <unordered_map>

#include "parallel.hpp"
#include "suprb/rs.hpp"

namespace suprb::rd {

namespace {

void validate_rs(const std::string& final_selection) {
    if (final_selection != "fitness" && final_selection != "novelty")
        throw std::invalid_argument("RandomSearch: final_selection must be 'fitness' or 'novelty', got '" +
                                    final_selection + "'");
}

/// What the novelty selection needs of an eligible candidate (a fitted rule keeps
/// its match index list and predictions as well, which can be large).
struct Candidate {
    Bounds bounds;
    std::vector<CategoryMask> categories;
    std::vector<uint64_t> match_bits;
    double fitness;
};

uint64_t hash_bits(const std::vector<uint64_t>& bits) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ bits.size();
    for (uint64_t w : bits) {
        uint64_t x = h ^ w;
        h = splitmix64(x);
    }
    return h;
}

/// Keeps one candidate per distinct match set: the fittest (ties: the first added).
/// select_novel would never choose any other of them (equal distances to
/// everything, ties are broken by fitness, then by order), so the selection
/// result is unchanged.
class UniqueCandidates {
public:
    void add(Candidate c) {
        auto& slots = by_hash_[hash_bits(c.match_bits)];
        for (size_t i : slots) {
            if (items_[i].match_bits != c.match_bits) continue;
            if (c.fitness > items_[i].fitness) items_[i] = std::move(c);
            return;
        }
        slots.push_back(items_.size());
        items_.push_back(std::move(c));
    }
    std::vector<Candidate>& items() { return items_; }

private:
    std::vector<Candidate> items_;
    std::unordered_map<uint64_t, std::vector<size_t>> by_hash_;
};

}  // namespace

RandomSearch::RandomSearch(size_t n_candidates, std::string final_selection,
                           std::shared_ptr<RuleOriginGeneration> origin_generation, std::shared_ptr<RuleInit> init,
                           std::shared_ptr<RuleAcceptance> acceptance, std::shared_ptr<RuleConstraint> constraint)
    : RuleDiscovery(1, std::move(origin_generation), std::move(init), std::move(acceptance), std::move(constraint)),
      n_candidates(n_candidates), final_selection(std::move(final_selection)) {
    validate_rs(this->final_selection);
}

std::vector<RulePtr> RandomSearch::optimize(const Matrix& X, const Vector& y, size_t n_rules) {
    validate_rs(final_selection);
    if (!pool) throw std::logic_error("RandomSearch: pool not set");
    counters = {};
    warnings.clear();
    if (n_rules == 0) return {};

    // Same stream layout as ES1xLambda: child seeds first, then the origins.
    Rng rng(seed);
    const std::vector<uint64_t> child_seeds = rng.spawn_seeds(n_rules);
    const auto origins = (*origin_generation)(n_rules, X, y, *pool, elitist, rng);
    if (origins.size() != n_rules) throw std::invalid_argument("RandomSearch: expected one origin per rule");
    for (const auto& o : origins)
        if (o.size() != X.cols) throw std::invalid_argument("RandomSearch: origin dimension mismatch");

    const bool by_fitness = final_selection == "fitness";
    std::vector<RulePtr> best(n_rules);                 // "fitness"
    std::vector<UniqueCandidates> eligible(n_rules);    // "novelty"
    std::vector<RdCounters> origin_counters(n_rules);  // one per origin: origins are parallel

    detail::parallel_for(n_rules, n_jobs, [&](size_t i) {
        Rng r(child_seeds[i]);
        for (size_t c = 0; c < n_candidates; ++c) {
            RulePtr rule = (*init)(r, &origins[i]);
            (*constraint)(*rule);
            rule->fit(X, y);
            origin_counters[i].add_candidate(*rule);
            if (!rule->is_fitted || rule->experience <= 0 || !(*acceptance)(*rule, X, y)) continue;
            if (by_fitness) {
                if (!best[i] || rule->fitness > best[i]->fitness) best[i] = std::move(rule);
            } else {
                eligible[i].add({std::move(rule->bounds), std::move(rule->categories), std::move(rule->match_bits),
                                 rule->fitness});
            }
        }
    });
    for (const auto& c : origin_counters) counters += c;

    std::vector<RulePtr> out;
    if (by_fitness) {
        for (auto& b : best)
            if (b) out.push_back(std::move(b));
        return out;
    }

    // One list over all origins (origin order, then generation order).
    UniqueCandidates all;
    for (auto& e : eligible) {
        for (auto& c : e.items()) all.add(std::move(c));
        e = UniqueCandidates();
    }
    std::vector<Candidate>& cands = all.items();
    std::vector<const std::vector<uint64_t>*> bits;
    std::vector<double> fitness;
    bits.reserve(cands.size());
    fitness.reserve(cands.size());
    for (const auto& c : cands) {
        bits.push_back(&c.match_bits);
        fitness.push_back(c.fitness);
    }
    for (size_t k : select_novel(bits, fitness, *pool, X.rows, n_rules, n_jobs)) {
        RulePtr rule = init->make_rule(cands[k].bounds, cands[k].categories);
        // Deterministic: reproduces the evaluated candidate. Not counted in rd_fits: the
        // model was already computed (and counted) during the search; recomputing it
        // only saves memory and adds no information.
        rule->fit(X, y);
        if (rule->match_bits != cands[k].match_bits || rule->fitness != cands[k].fitness)
            throw std::logic_error("RandomSearch: refitting a chosen candidate changed it");
        out.push_back(std::move(rule));
    }
    return out;
}

void RandomSearch::write_params(Config& cfg, const std::string& prefix) const {
    write_component(cfg, prefix + "acceptance", acceptance.get());
    write_component(cfg, prefix + "constraint", constraint.get());
    cfg.add(prefix + "final_selection", final_selection);
    write_component(cfg, prefix + "init", init.get());
    cfg.add(prefix + "n_candidates", n_candidates);
    cfg.add(prefix + "n_jobs", n_jobs);
    write_component(cfg, prefix + "origin_generation", origin_generation.get());
    cfg.add(prefix + "random_state", "NoneType");
}

}  // namespace suprb::rd
