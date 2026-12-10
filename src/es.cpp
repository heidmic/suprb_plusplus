#include <algorithm>
#include <deque>
#include <stdexcept>

#include "parallel.hpp"
#include "suprb/es.hpp"

namespace suprb::rd {

namespace {
void validate_es(char op, size_t delay, size_t n_iter, size_t lmbda, bool archive_best) {
    if (op != ',' && op != '+' && op != '&') throw std::invalid_argument("ES1xLambda: operator must be ',', '+' or '&'");
    if (archive_best && op != ',') throw std::invalid_argument("ES1xLambda: archive_best requires operator ','");
    if (op == '&' && delay >= n_iter) throw std::invalid_argument("ES1xLambda: delay must be < n_iter for '&'");
    if (lmbda == 0) throw std::invalid_argument("ES1xLambda: lmbda must be > 0");
}
}  // namespace

ES1xLambda::ES1xLambda(size_t n_iter, size_t lmbda, char op, size_t delay,
                       std::shared_ptr<RuleOriginGeneration> origin_generation, std::shared_ptr<RuleInit> init,
                       std::shared_ptr<RuleMutation> mutation, std::shared_ptr<RuleSelection> selection,
                       std::shared_ptr<RuleAcceptance> acceptance, std::shared_ptr<RuleConstraint> constraint,
                       bool archive_best)
    : RuleDiscovery(n_iter, std::move(origin_generation), std::move(init), std::move(acceptance),
                    std::move(constraint)),
      lmbda(lmbda), op(op), delay(delay), archive_best(archive_best), mutation(std::move(mutation)),
      selection(std::move(selection)) {
    validate_es(op, delay, n_iter, lmbda, archive_best);
}

std::vector<RulePtr> ES1xLambda::optimize(const Matrix& X, const Vector& y, size_t n_rules) {
    validate_es(op, delay, n_iter, lmbda, archive_best);
    if (!pool) throw std::logic_error("ES1xLambda: pool not set");
    counters = {};
    warnings.clear();
    Rng rng(seed);
    const std::vector<uint64_t> child_seeds = rng.spawn_seeds(n_rules);
    const auto origins = (*origin_generation)(n_rules, X, y, *pool, elitist, rng);
    if (origins.size() != n_rules) throw std::invalid_argument("ES1xLambda: expected one origin per rule");
    // Sample starts on the original serial RNG stream; fit them in their anchored ES runs.
    std::vector<RulePtr> initial;
    initial.reserve(n_rules);
    for (const auto& origin : origins) {
        if (origin.size() != X.cols) throw std::invalid_argument("ES1xLambda: origin dimension mismatch");
        initial.push_back((*init)(rng, &origin));
    }

    std::vector<RulePtr> results(n_rules);
    std::vector<RdCounters> run_counters(n_rules);  // one per run: runs are parallel
    detail::parallel_for(n_rules, n_jobs, [&](size_t i) {
        Rng r(child_seeds[i]);
        results[i] = optimize_single(X, y, initial[i], origins[i], r, &run_counters[i]);
    });
    for (const auto& c : run_counters) counters += c;
    return filter_invalid_rules(X, y, results);
}

// One (1, lambda)-ES run per start rule. Operators:
//   ','  the best child always replaces the parent,
//   '+'  the parent competes with its children,
//   '&'  like ',', but keeps a window of the last `delay` parents and stops as soon
//        as the oldest of them is at least as fit as all of its `delay` successors
//        (the newer parents in the window and the child just selected); that oldest
//        parent is returned. Without an early stop the fittest parent of the whole
//        run is returned instead of the last one, so '&' always returns the best
//        parent it found (an early stop returns that one as well, see below).
// Children that do not match any training sample are discarded. A generation without
// any valid child keeps its parent; for '&' that parent counts as the generation's
// child, so the stopping test runs in every generation.
RulePtr ES1xLambda::optimize_single(const Matrix& X, const Vector& y, RulePtr initial_rule, Vector origin,
                                    Rng& rng, RdCounters* counters) const {
    if (origin.size() != initial_rule->bounds.dims() || origin.size() != X.cols)
        throw std::invalid_argument("ES1xLambda: origin dimension mismatch");
    const auto schema = initial_rule->schema;
    if (schema) {
        for (size_t p = 0; p < schema->n_categorical(); ++p) {
            const size_t j = schema->categorical[p];
            origin[j] = schema->origin_code(p, origin[j]);
        }
    }

    auto fit_at_origin = [&](Rule& rule) {
        for (size_t j = 0; j < origin.size(); ++j) {
            if (schema && schema->is_categorical(j)) {
                rule.categories[schema->position[j]].set(static_cast<uint32_t>(origin[j]));
            } else {
                rule.bounds.lower[j] = std::min(rule.bounds.lower[j], origin[j]);
                rule.bounds.upper[j] = std::max(rule.bounds.upper[j], origin[j]);
            }
        }
        (*constraint)(rule);
        if (!rule.matches(origin.data()))
            throw std::invalid_argument("ES1xLambda: configured constraint " + constraint->class_name() +
                                        " excludes the selected origin; check the clip bounds");
        rule.fit(X, y);
        if (counters) counters->add_candidate(rule);
    };

    // archive_best: fittest accepted rule so far (strictly fitter replaces it).
    RulePtr best;
    auto consider = [&](const RulePtr& rule) {
        if (archive_best && rule->is_fitted && rule->experience > 0 && (!best || rule->fitness > best->fitness) &&
            (*acceptance)(*rule, X, y))
            best = rule;
    };

    fit_at_origin(*initial_rule);
    consider(initial_rule);
    RulePtr elitist_rule = std::move(initial_rule);
    std::deque<RulePtr> elitists;  // sliding window of the last `delay` parents, only for '&'
    RulePtr best_parent = elitist_rule;  // '&': fittest parent so far (ties: the earliest)

    std::vector<RulePtr> children;
    children.reserve(lmbda + 1);
    for (size_t it = 0; it < n_iter; ++it) {
        if (op == '&') {
            elitists.push_back(elitist_rule);
            if (elitists.size() > delay) elitists.pop_front();
        }

        children.clear();
        for (size_t c = 0; c < lmbda; ++c) {
            RulePtr child = (*mutation)(*elitist_rule, rng);
            fit_at_origin(*child);
            consider(child);
            if (child->is_fitted && child->experience > 0) children.push_back(std::move(child));
        }
        if (!children.empty()) {
            if (op == '+') children.push_back(elitist_rule);
            elitist_rule = (*selection)(children, rng, 1).at(0);
        }
        if (op != '&') continue;

        if (elitist_rule->fitness > best_parent->fitness) best_parent = elitist_rule;
        if (elitists.size() == delay) {
            // Stop if the oldest parent is at least as fit as all `delay` successors: the
            // other parents in the window and the newest child (the next parent). Because
            // this test runs in every generation, every earlier parent was the oldest once
            // and was beaten by a successor, so the returned parent is the fittest of the run.
            const double oldest = elitists.front()->fitness;
            const bool no_improvement =
                elitist_rule->fitness <= oldest &&
                std::all_of(std::next(elitists.begin()), elitists.end(),
                            [&](const RulePtr& e) { return e->fitness <= oldest; });
            if (no_improvement) return elitists.front();
        }
    }
    if (archive_best) return best;
    return op == '&' ? best_parent : elitist_rule;
}

void ES1xLambda::write_params(Config& cfg, const std::string& prefix) const {
    write_common_params(cfg, prefix);
    if (archive_best) cfg.add(prefix + "archive_best", archive_best);  // C++ extension; omitted at its default
    cfg.add(prefix + "delay", delay);
    cfg.add(prefix + "lmbda", lmbda);
    write_component(cfg, prefix + "mutation", mutation.get());
    cfg.add(prefix + "operator", std::string(1, op));
    write_component(cfg, prefix + "selection", selection.get());
}

}  // namespace suprb::rd
