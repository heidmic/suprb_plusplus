// SupRB C++ — tests of the rule discovery cost counters (rd_candidates / rd_fits),
// Rule::match, the match-only mode of NoveltySearch and NoveltySearch::budget_per_rule.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>

#include "suprb/scaling.hpp"
#include "suprb/suprb.hpp"

using namespace suprb;

namespace {
int failures = 0;
#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::cerr << __FILE__ << ":" << __LINE__ << " CHECK failed: " #cond "\n"; \
            ++failures;                                                               \
        }                                                                             \
    } while (0)

#define CHECK_THROWS(expr, ExType)                                                                \
    do {                                                                                          \
        bool thrown_ = false;                                                                     \
        try {                                                                                     \
            (void)(expr);                                                                         \
        } catch (const ExType&) {                                                                 \
            thrown_ = true;                                                                       \
        } catch (...) {                                                                           \
        }                                                                                         \
        if (!thrown_) {                                                                           \
            std::cerr << __FILE__ << ":" << __LINE__ << " expected " #ExType " from: " #expr "\n"; \
            ++failures;                                                                           \
        }                                                                                         \
    } while (0)

void make_data(size_t n, size_t d, uint64_t seed, Matrix& X, Vector& y) {
    Rng rng(seed);
    X = Matrix(n, d);
    y.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        double s = 0.0;
        for (size_t j = 0; j < d; ++j) s += (X(i, j) = rng.uniform(-1.0, 1.0));
        y[i] = std::sin(2.0 * s) + 0.05 * rng.normal();
    }
    y = scaling::StandardScaler().fit_transform(y);
}

/// x0 numeric, x1 categorical (k categories), x2 numeric.
void make_mixed(size_t n, uint32_t k, uint64_t seed, Matrix& X, Vector& y) {
    Rng rng(seed);
    X = Matrix(n, 3);
    y.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        X(i, 0) = rng.uniform(-1.0, 1.0);
        X(i, 1) = static_cast<double>(rng.integers(k));
        X(i, 2) = rng.uniform(-1.0, 1.0);
        const bool a = static_cast<uint32_t>(X(i, 1)) % 2 == 0;
        y[i] = (a ? 1.0 : -1.0) * (0.5 + X(i, 0)) + 0.3 * X(i, 2);
    }
    y = scaling::StandardScaler().fit_transform(y);
}

SupRB model(std::shared_ptr<rd::RuleDiscovery> rd_, uint64_t seed = 5) {
    SupRB m(std::move(rd_), std::make_shared<sc::GeneticAlgorithm>(8, 8));
    m.n_iter = 4;
    m.n_rules = 4;
    m.n_initial_rules = 3;
    m.random_state = seed;
    m.verbose = 0;
    m.print_warnings = false;
    m.rethrow_errors = true;
    return m;
}

RulePtr make_rule(const Matrix& X, double lo, double hi) {
    rd::MeanInit init;
    auto space = std::make_shared<Bounds>(X.cols);
    for (size_t j = 0; j < X.cols; ++j) {
        space->lower[j] = -1.0;
        space->upper[j] = 1.0;
    }
    init.bounds = space;
    Bounds b(X.cols);
    for (size_t j = 0; j < X.cols; ++j) {
        b.lower[j] = lo;
        b.upper[j] = hi;
    }
    return init.make_rule(b, {});
}

// ---------------------------------------------------------------- Rule::fit / Rule::match / counting
void test_rule_counting(const Matrix& X, const Vector& y) {
    rd::RdCounters c;

    // No match: a candidate, but no model.
    RulePtr none = make_rule(X, 5.0, 6.0);
    none->fit(X, y);
    c.add_candidate(*none);
    CHECK(!none->is_fitted && !none->last_fit_new_model() && c.candidates == 1 && c.fits == 0);

    // New match set: candidate and model.
    RulePtr r = make_rule(X, -0.5, 0.5);
    r->fit(X, y);
    c.add_candidate(*r);
    CHECK(r->is_fitted && r->last_fit_new_model() && r->model_valid() && c.candidates == 2 && c.fits == 1);

    // Same match set again (cache hit): candidate only.
    r->fit(X, y);
    c.add_candidate(*r);
    CHECK(r->is_fitted && !r->last_fit_new_model() && c.candidates == 3 && c.fits == 1);

    // A copy inherits the flag of its parent; match() resets it.
    r->bounds.upper[0] = 0.5000001;  // no sample moves: same match set
    r->fit(X, y);
    RulePtr fresh = make_rule(X, -0.5, 0.5);
    fresh->fit(X, y);
    RulePtr copy = fresh->clone();
    CHECK(copy->last_fit_new_model());
    copy->match(X);
    c.add_candidate(*copy);
    CHECK(!copy->last_fit_new_model() && c.candidates == 4 && c.fits == 1);
    // ... and keeps the valid model if its match set is unchanged.
    CHECK(copy->model_valid() && copy->is_fitted && copy->fitness == fresh->fitness);
}

void test_match_invalidates_model(const Matrix& X, const Vector& y) {
    // The trap: a mutated child is a copy of its parent with the parent's model.
    RulePtr parent = make_rule(X, -0.6, 0.4);
    parent->fit(X, y);
    RulePtr child = parent->clone();
    for (size_t j = 0; j < X.cols; ++j) child->bounds.upper[j] = 0.9;  // larger match set
    child->match(X);
    CHECK(child->match_idx.size() > parent->match_idx.size());
    CHECK(!child->model_valid() && !child->is_fitted && std::isinf(child->error) && child->fitness < -1e300);
    CHECK(child->experience == static_cast<double>(child->match_idx.size()));
    child->fit(X, y);
    CHECK(child->last_fit_new_model() && child->is_fitted);
    // Same result as a rule fitted from scratch.
    RulePtr scratch = make_rule(X, -0.6, 0.9);
    scratch->fit(X, y);
    CHECK(child->match_bits == scratch->match_bits);
    CHECK(child->model.coef == scratch->model.coef && child->model.intercept == scratch->model.intercept);
    CHECK(child->error == scratch->error && child->fitness == scratch->fitness);

    // match() of a rule that matches nothing.
    RulePtr gone = parent->clone();
    for (size_t j = 0; j < X.cols; ++j) gone->bounds.lower[j] = gone->bounds.upper[j] = 7.0;
    gone->match(X);
    CHECK(gone->match_idx.empty() && !gone->is_fitted && !gone->model_valid() && gone->experience == 0.0);
}

// ---------------------------------------------------------------- requires_fitness
struct CustomType : rd::NoveltySearchType {
    std::string class_name() const override { return "test.CustomType"; }
};
struct CustomCalculation : rd::NoveltyCalculation {
    using rd::NoveltyCalculation::NoveltyCalculation;
    std::string class_name() const override { return "test.CustomCalculation"; }
};

void test_requires_fitness() {
    using namespace rd;
    auto plain = std::make_shared<NoveltySearchType>();
    auto mcns = std::make_shared<MinimalCriteria>();
    CHECK(!plain->requires_fitness() && !mcns->requires_fitness());
    CHECK(LocalCompetition().requires_fitness() && CustomType().requires_fitness());
    CHECK(!ArchiveNovel().requires_fitness() && !ArchiveRandom().requires_fitness() &&
          !ArchiveNone().requires_fitness());
    CHECK(!Random().requires_fitness());
    CHECK(Fittest().requires_fitness() && RouletteWheel().requires_fitness() &&
          NondominatedSort().requires_fitness());

    CHECK(!NoveltyCalculation(plain).requires_fitness() && !NoveltyCalculation(mcns).requires_fitness());
    CHECK(NoveltyCalculation(std::make_shared<LocalCompetition>()).requires_fitness());
    CHECK(ProgressiveMinimalCriteria(mcns).requires_fitness());
    CHECK(NoveltyFitnessPareto(mcns).requires_fitness());
    CHECK(NoveltyFitnessBiased(0.5, mcns).requires_fitness());
    CHECK(CustomCalculation(mcns).requires_fitness());

    CHECK(!NoveltySearch().requires_fitness());  // default: MCNS, ArchiveNovel, Random
    NoveltySearch fittest;
    fittest.selection = std::make_shared<Fittest>();
    CHECK(fittest.requires_fitness());
}

// ---------------------------------------------------------------- match-only NS == fitting NS
std::shared_ptr<rd::NoveltySearch> make_ns(int variant, size_t n_iter = 3, size_t lmbda = 20) {
    using namespace rd;
    std::shared_ptr<NoveltyCalculation> nc;
    std::shared_ptr<Archive> archive = std::make_shared<ArchiveNovel>();
    if (variant == 3) archive = std::make_shared<ArchiveRandom>();
    if (variant == 0) nc = std::make_shared<NoveltyCalculation>(std::make_shared<MinimalCriteria>(), archive, 4);
    if (variant == 1) nc = std::make_shared<NoveltyCalculation>(std::make_shared<NoveltySearchType>(), archive, 4);
    if (variant == 2) nc = std::make_shared<NoveltyCalculation>(std::make_shared<MinimalCriteria>(3), archive, 4);
    if (variant == 3) nc = std::make_shared<NoveltyCalculation>(std::make_shared<MinimalCriteria>(), archive, 4);
    if (variant == 4) nc = std::make_shared<NoveltyCalculation>(std::make_shared<LocalCompetition>(5), archive, 4);
    auto ns = std::make_shared<NoveltySearch>(n_iter, 8, lmbda, 5, 3, /*use_population_for_archive=*/variant == 2);
    ns->novelty_calculation = nc;
    return ns;
}

/// Random selection that claims to need fitness: forces NS to fit every child
/// without changing anything else (same class name, same random numbers).
struct FittingRandom : rd::Random {
    bool requires_fitness() const override { return true; }
};

/// Fits the same NS twice, once only matching (if possible) and once fitting every child.
void compare_match_only(const Matrix& X, const Vector& y, int variant, const std::vector<size_t>& categorical,
                        bool classification, const char* what) {
    auto ns_match = make_ns(variant);
    auto ns_fit = make_ns(variant);
    ns_fit->selection = std::make_shared<FittingRandom>();
    const bool only_match = ns_match->only_matches();
    CHECK(!ns_fit->only_matches());
    SupRB a = model(ns_match), b = model(ns_fit);
    for (SupRB* m : {&a, &b}) {
        m->categorical_features = categorical;
        if (classification) m->task = Task::classification();
        m->fit(X, y);
    }
    const bool same_model = json::dump(a, "").dump() == json::dump(b, "").dump();
    const bool same_prediction = a.predict(X) == b.predict(X);
    if (!same_model || !same_prediction) std::cerr << "match-only differs: " << what << "\n";
    CHECK(same_model && same_prediction);
    CHECK(a.history().size() == b.history().size());
    for (size_t i = 0; i < a.history().size() && i < b.history().size(); ++i) {
        CHECK(a.history()[i].rd_candidates == b.history()[i].rd_candidates);
        CHECK(a.history()[i].rd_fits <= a.history()[i].rd_candidates);
        CHECK(b.history()[i].rd_fits <= b.history()[i].rd_candidates);
        if (!only_match) CHECK(a.history()[i].rd_fits == b.history()[i].rd_fits);
    }
    CHECK(a.initial_rules_candidates() == b.initial_rules_candidates());
    if (!only_match) CHECK(a.total_rd_fits() == b.total_rd_fits());
    if (only_match) {
        CHECK(a.total_rd_fits() < b.total_rd_fits());           // real saving
        CHECK(a.total_rd_fits() < a.total_rd_candidates() / 2);  // most children are only matched
    }
}

void test_match_only_equivalence(const Matrix& X, const Vector& y) {
    for (int v = 0; v < 5; ++v) compare_match_only(X, y, v, {}, false, ("numeric variant " + std::to_string(v)).c_str());

    Matrix Xm;
    Vector ym;
    make_mixed(300, 6, 3, Xm, ym);
    for (int v : {0, 1}) compare_match_only(Xm, ym, v, {1}, false, "mixed");

    Vector yc(X.rows);
    for (size_t i = 0; i < X.rows; ++i) yc[i] = y[i] < -0.4 ? 0.0 : (y[i] < 0.4 ? 1.0 : 2.0);
    compare_match_only(X, yc, 0, {}, true, "classification");
}

// ---------------------------------------------------------------- budget formulas
void test_budget_formulas(const Matrix& X, const Vector& y) {
    const size_t n = 4, n_init = 3;
    // ES ',' and '+': 1 + n_iter * lmbda per rule.
    for (char op : {',', '+'}) {
        SupRB m = model(std::make_shared<rd::ES1xLambda>(25, 6, op, 5));
        m.fit(X, y);
        CHECK(m.initial_rules_candidates() == n_init * (1 + 25 * 6));
        for (const auto& r : m.history()) {
            CHECK(r.rd_candidates == n * (1 + 25 * 6));
            CHECK(r.rd_fits > 0 && r.rd_fits <= r.rd_candidates);
        }
    }
    // RS: n_candidates per rule; the refit of the chosen rules ("novelty") is not counted,
    // so both final selections spend exactly the same fits on the same candidates.
    for (const std::string mode : {"fitness", "novelty"}) {
        SupRB m = model(std::make_shared<rd::RandomSearch>(40, mode));
        m.fit(X, y);
        CHECK(m.initial_rules_candidates() == n_init * 40);
        CHECK(m.initial_rules_fits() <= m.initial_rules_candidates());
        for (const auto& r : m.history()) {
            CHECK(r.rd_candidates == n * 40);
            CHECK(r.rd_fits <= r.rd_candidates);
        }
    }
    {
        // Same origins and candidates in the first call: identical fit counts.
        auto a = std::make_shared<rd::RandomSearch>(40, "fitness");
        auto b = std::make_shared<rd::RandomSearch>(40, "novelty");
        SupRB ma = model(a), mb = model(b);
        ma.fit(X, y);
        mb.fit(X, y);
        CHECK(ma.initial_rules_fits() == mb.initial_rules_fits());
    }
    // NS without budget: mu + n_iter * lambda_eff (odd lmbda: one parent stays unused).
    for (size_t lmbda : {20, 21}) {
        auto ns = make_ns(0, 3, lmbda);
        CHECK(ns->lambda_eff() == 20 && ns->generations(n) == 3);
        SupRB m = model(ns);
        m.fit(X, y);
        CHECK(m.initial_rules_candidates() == 8 + 3 * 20);
        for (const auto& r : m.history()) CHECK(r.rd_candidates == 8 + 3 * 20);
        bool warned = false;  // no budget_per_rule: no budget warning
        for (const auto& msg : m.messages()) warned |= msg.text.find("lambda_eff") != std::string::npos;
        CHECK(!warned);
    }
    // NS with budget_per_rule: n_iter = max(1, ceil((n * b - mu) / lambda_eff)), n_iter ignored.
    {
        auto ns = make_ns(0, /*n_iter=*/1, 20);
        ns->budget_per_rule = 100;
        CHECK(ns->generations(n) == 20);      // ceil((400 - 8) / 20) = 20 -> 8 + 400 = 408
        CHECK(ns->generations(n_init) == 15);  // ceil((300 - 8) / 20) = 15 -> 8 + 300 = 308
        CHECK(ns->generations(1) == 5);        // ceil((100 - 8) / 20) = 5 -> 108
        SupRB m = model(ns);
        m.fit(X, y);
        CHECK(m.initial_rules_candidates() == 308);
        for (const auto& r : m.history()) CHECK(r.rd_candidates == 408);
        CHECK(m.messages().empty() || std::none_of(m.messages().begin(), m.messages().end(), [](const FitMessage& f) {
                  return f.text.find("NoveltySearch:") != std::string::npos;
              }));
        // Written to the config only if set.
        bool found = false;
        const Config cm = m.get_config();
        for (const auto& [k, v] : cm.entries())
            if (k == "rule_discovery__budget_per_rule") found = v.as_double() == 100.0;
        CHECK(found);
        const Config cd = model(make_ns(0)).get_config();
        for (const auto& [k, v] : cd.entries()) CHECK(k != "rule_discovery__budget_per_rule");
    }
    // Warnings: odd lmbda and a budget below mu + one generation, each reported once per fit.
    {
        auto ns = make_ns(0, 3, 21);
        ns->budget_per_rule = 2;  // 4 * 2 = 8 <= mu: one generation, 8 + 20 = 28 candidates
        CHECK(ns->generations(n) == 1);
        SupRB m = model(ns);
        m.fit(X, y);
        for (const auto& r : m.history()) CHECK(r.rd_candidates == 28);
        size_t odd = 0, exceeded = 0;
        for (const auto& msg : m.messages()) {
            if (msg.level != FitMessage::Level::Warning) continue;
            odd += msg.text.find("is odd") != std::string::npos;
            exceeded += msg.text.find("already needs") != std::string::npos;
        }
        CHECK(odd == 1);       // the same text in every call: reported once
        CHECK(exceeded == 2);  // different texts for n_initial_rules and n_rules
    }
    CHECK_THROWS(rd::NoveltySearch(3, 8, 20, 5, 3, false, std::make_shared<rd::SquaredError>(),
                                   std::make_shared<rd::HalfnormInit>(), std::make_shared<rd::UniformCrossover>(),
                                   std::make_shared<rd::Normal>(0.1), std::make_shared<rd::Random>(),
                                   std::make_shared<rd::Variance>(), std::make_shared<rd::CombinedConstraint>(),
                                   std::make_shared<rd::NoveltyCalculation>(std::make_shared<rd::MinimalCriteria>()),
                                   0),
                 std::invalid_argument);
}

// ---------------------------------------------------------------- totals
void test_totals(const Matrix& X, const Vector& y) {
    for (int which = 0; which < 3; ++which) {
        std::shared_ptr<rd::RuleDiscovery> rd_;
        if (which == 0) rd_ = std::make_shared<rd::ES1xLambda>(30, 5, '&', 5);
        if (which == 1) rd_ = std::make_shared<rd::RandomSearch>(30, "novelty");
        if (which == 2) rd_ = make_ns(0);
        SupRB m = model(rd_);
        m.fit(X, y);
        size_t c = m.initial_rules_candidates(), f = m.initial_rules_fits();
        for (const auto& r : m.history()) {
            c += r.rd_candidates;
            f += r.rd_fits;
        }
        CHECK(m.total_rd_candidates() == c && m.total_rd_fits() == f);
        CHECK(m.total_rd_candidates() > 0 && m.total_rd_fits() > 0);
        // A refit starts from zero.
        m.fit(X, y);
        CHECK(m.total_rd_candidates() == c && m.total_rd_fits() == f);
    }
    // n_initial_rules = 0: totals are the history sums.
    SupRB m = model(std::make_shared<rd::RandomSearch>(10));
    m.n_initial_rules = 0;
    m.fit(X, y);
    CHECK(m.initial_rules_candidates() == 0 && m.total_rd_candidates() == m.n_iter * m.n_rules * 10);
}

}  // namespace

int main() {
    Matrix X;
    Vector y;
    make_data(300, 3, 7, X, y);

    test_rule_counting(X, y);
    test_match_invalidates_model(X, y);
    test_requires_fitness();
    test_match_only_equivalence(X, y);
    test_budget_formulas(X, y);
    test_totals(X, y);

    if (failures) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "All budget checks passed.\n";
    return 0;
}
