// SupRB C++ — unit tests of the individual components (rule discovery
// operators, novelty search, JSON, input validation, console output) and a
// smoke test over every rule-discovery configuration.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

#include "suprb/json.hpp"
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

/// Redirects std::cout and std::cerr for the lifetime of the object.
struct Capture {
    std::ostringstream out, err;
    std::streambuf* old_out;
    std::streambuf* old_err;
    Capture() : old_out(std::cout.rdbuf(out.rdbuf())), old_err(std::cerr.rdbuf(err.rdbuf())) {}
    ~Capture() {
        std::cout.rdbuf(old_out);
        std::cerr.rdbuf(old_err);
    }
};

size_t count(const std::string& s, const std::string& what) {
    size_t n = 0;
    for (size_t p = s.find(what); p != std::string::npos; p = s.find(what, p + 1)) ++n;
    return n;
}

void make_data(size_t n, uint64_t seed, Matrix& X, Vector& y, size_t dims = 1) {
    Rng rng(seed);
    X = Matrix(n, dims);
    y.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        double s = 0.0;
        for (size_t j = 0; j < dims; ++j) {
            X(i, j) = rng.uniform(-1.0, 1.0);
            s += X(i, j);
        }
        y[i] = s < 0 ? std::sin(3.0 * s) : 0.5 * s * s - 0.3;
    }
    y = scaling::StandardScaler().fit_transform(y);  // X is already in [-1, 1]
}

Bounds box(Vector lower, Vector upper) {
    Bounds b;
    b.lower = std::move(lower);
    b.upper = std::move(upper);
    return b;
}

const auto kSpace = std::make_shared<const Bounds>(box({-1.0}, {1.0}));

RulePtr make_rule(double lo, double hi, const Matrix& X, const Vector& y,
                  std::shared_ptr<const RuleFitness> f = std::make_shared<VolumeWu>()) {
    Bounds b(1);
    b.lower[0] = lo;
    b.upper[0] = hi;
    auto r = std::make_shared<Rule>(b, kSpace, Ridge(0.01), std::move(f));
    r->fit(X, y);
    return r;
}

bool sorted_bounds(const Rule& r) {
    for (size_t j = 0; j < r.bounds.dims(); ++j)
        if (r.bounds.lower[j] > r.bounds.upper[j]) return false;
    return true;
}

bool contains(const Rule& outer, const Rule& inner) {
    for (size_t j = 0; j < outer.bounds.dims(); ++j)
        if (outer.bounds.lower[j] > inner.bounds.lower[j] || outer.bounds.upper[j] < inner.bounds.upper[j])
            return false;
    return true;
}

bool finite(const Vector& v) {
    for (double d : v)
        if (!std::isfinite(d)) return false;
    return true;
}

// Changing search capacity must not change the score of the same solution at fixed R.
template <typename Fitness>
void test_complexity_reference() {
    Solution s;
    s.error = 0.25;
    s.complexity = 4;
    Fitness legacy(0.3), shared(0.3, 16);
    const auto score = [&](double simplicity) { return 100 * legacy.combine(pseudo_accuracy(s.error), simplicity); };
    legacy.max_genome_length = shared.max_genome_length = 8;
    CHECK(legacy.scalar(s) == score(0.5));
    CHECK(shared.scalar(s) == score(0.75));
    CHECK(legacy.scalar(s) != shared.scalar(s));
    const double fixed = shared.scalar(s);
    legacy.max_genome_length = shared.max_genome_length = 16;
    CHECK(shared.scalar(s) == fixed);
    CHECK(legacy.scalar(s) == fixed);
    CHECK_THROWS((Fitness(0.3, 0)), std::invalid_argument);
}

// ---------------------------------------------------------------- rule discovery operators
void test_mutations(const Matrix& X, const Vector& y) {
    const auto parent = make_rule(-0.2, 0.3, X, y);
    const double centre = 0.05;
    Rng rng(1);
    for (int t = 0; t < 50; ++t) {
        // all operators keep bounds ordered and leave the parent untouched
        std::vector<std::shared_ptr<rd::RuleMutation>> ops{
            std::make_shared<rd::Normal>(0.5),           std::make_shared<rd::Halfnorm>(0.5),
            std::make_shared<rd::HalfnormIncrease>(0.5), std::make_shared<rd::Uniform>(0.5),
            std::make_shared<rd::UniformIncrease>(0.5),  std::make_shared<rd::SigmaRange>()};
        for (const auto& op : ops) {
            const auto child = (*op)(*parent, rng);
            CHECK(child != parent);
            CHECK(sorted_bounds(*child));
        }
        CHECK(parent->bounds.lower[0] == -0.2 && parent->bounds.upper[0] == 0.3);

        // *Increase only grows the box, Halfnorm keeps the centre inside
        CHECK(contains(*rd::HalfnormIncrease(0.5)(*parent, rng), *parent));
        CHECK(contains(*rd::UniformIncrease(0.5)(*parent, rng), *parent));
        const auto h = rd::Halfnorm(0.5)(*parent, rng);
        CHECK(h->bounds.lower[0] <= centre && centre <= h->bounds.upper[0]);

        // SigmaRange with low == high == 0 is the identity
        const auto same = rd::SigmaRange(std::make_shared<rd::Uniform>(), 0.0, 0.0)(*parent, rng);
        CHECK(same->bounds.lower == parent->bounds.lower && same->bounds.upper == parent->bounds.upper);
    }
    // sigma = 0: Normal/Uniform do not move the bounds
    CHECK(rd::Normal(0.0)(*parent, rng)->bounds.lower == parent->bounds.lower);
    CHECK(rd::Uniform(0.0)(*parent, rng)->bounds.upper == parent->bounds.upper);
}

// Force crossings on opposite sides and a legal change on a third numeric axis.
struct CrossOrigin : rd::Normal {
    void mutate(Rule& r, Rng&, double) const override {
        r.bounds = box({0.4, -0.8, -0.5, 0}, {0.6, -0.2, 0.5, 2});
    }
};

void test_es_origin() {
    const Matrix X = Matrix::from_rows({{-1, -1, -1, 0}, {0.25, 0.25, 0.25, 2}, {1, 1, 1, 1}});
    const Vector y{-1, 0, 1};
    const Vector origin{0.25, 0.25, 0.25, 1.6};  // synthetic categorical draw rounds to 2
    auto schema = std::make_shared<FeatureSchema>(4, std::vector<size_t>{3}, std::vector<uint32_t>{3});
    rd::ES1xLambda es(0, 1, ',');
    es.mutation = std::make_shared<CrossOrigin>();
    es.set_schema(schema, std::make_shared<rd::CategoryBitFlip>(3.0));  // flip every category
    es.set_bounds_if_missing(std::make_shared<Bounds>(estimate_bounds(X)));
    Rng rng(7);
    auto start = (*es.init)(rng, &origin);
    start->bounds = box({0.3, -0.5, -0.7, 0}, {0.9, 0.1, 0.8, 2});  // possible NormalInit miss
    auto parent = es.optimize_single(X, y, start, origin, rng);
    CHECK(parent->bounds.lower == Vector({0.25, -0.5, -0.7, 0}));
    CHECK(parent->bounds.upper == Vector({0.9, 0.25, 0.8, 2}));
    CHECK(parent->match_idx == std::vector<uint32_t>{1});

    es.n_iter = 1;
    auto child = es.optimize_single(X, y, parent, origin, rng);
    CHECK(child->bounds.lower == Vector({0.25, -0.8, -0.5, 0}));
    CHECK(child->bounds.upper == Vector({0.6, 0.25, 0.5, 2}));
    CHECK(child->categories[0].all());  // restore 2, keep newly admitted 0 and 1
    CHECK(child->matches(X.row(1)) && child->match_idx == std::vector<uint32_t>{1});
    CHECK(parent->categories[0].members() == std::vector<uint32_t>{2});

    // End to end: a clip endpoint equal to the sampled origin is legal. Moving it
    // just below the origin must fail even when no mutation will take place.
    const Matrix one = Matrix::from_rows({{0.25}});
    const Vector target{1};
    Pool pool;
    rd::ES1xLambda clipped(0, 1, ',');
    clipped.pool = &pool;
    clipped.constraint = std::make_shared<rd::Clip>(std::make_shared<Bounds>(box({0.0}, {0.25})));
    clipped.set_bounds_if_missing(std::make_shared<Bounds>(box({0.0}, {1.0})));
    CHECK(clipped.optimize(one, target, 1).size() == 1);
    clipped.constraint = std::make_shared<rd::CombinedConstraint>(std::make_shared<rd::MinRange>(),
        std::make_shared<rd::Clip>(std::make_shared<Bounds>(box({0.0}, {std::nextafter(0.25, 0.0)}))));
    CHECK_THROWS(clipped.optimize(one, target, 1), std::invalid_argument);
}

// ---------------------------------------------------------------- '&' operator
/// Children keep the parent's box; `novelty_score` (unused by ES) counts the generation.
struct GenerationMutation : rd::RuleMutation {
    GenerationMutation() : rd::RuleMutation(0.0) {}
    RulePtr operator()(const Rule& rule, Rng&) const override {
        auto child = rule.clone();
        child->novelty_score = rule.novelty_score + 1.0;
        return child;
    }
    void mutate(Rule&, Rng&, double) const override {}
    std::string class_name() const override { return "test.GenerationMutation"; }
};

void test_support_volume() {
    auto space = std::make_shared<Bounds>(box({2, -2}, {2, 2}));
    Rule r(box({2, -1}, {2, 1}), space, Ridge(0.01), std::make_shared<VolumeWu>());
    r.error = 0.25;
    CHECK(space->volume() == 0 && r.space_volume() == 4 && r.volume() == 2);
    CHECK(r.volume_share() == 0.5);
    CHECK(VolumeWu()(r) == 100 * wu(0.05, pseudo_accuracy(r.error), 0.5));
    CHECK(VolumeEmary()(r) == 100 * emary(0.99, pseudo_accuracy(r.error), 0.5));
    r.bounds = box({1, -1}, {3, 1});
    CHECK(r.volume_share() == 0.5);
    r.bounds.lower[0] = 2.5;
    CHECK(r.volume_share() == 0);
    r.bounds = box({2, 0}, {2, 0});
    CHECK(r.volume_share() == 0 && VolumeWu()(r) == 0);
    CHECK(VolumeWu().combine(0, 0) == 0 && VolumeWu(0).combine(0.5, 0) == 0.5);
    for (double side : {1e-200, 1e200}) {
        r.input_space = std::make_shared<Bounds>(box({0, 0}, {side, side}));
        r.bounds = box({0, 0}, {side / 2, side});
        CHECK(r.volume_share() == 0.5 && std::isfinite(VolumeWu()(r)));
    }
    // All axes constant: genuine fit and a flat fitness plateau. With NaN
    // the '&' comparison never succeeds and all 30 generations run.
    struct Counter : GenerationMutation {
        mutable size_t calls = 0;
        RulePtr operator()(const Rule& parent, Rng& rng) const override {
            ++calls;
            return GenerationMutation::operator()(parent, rng);
        }
    };
    Matrix X(4, 2, 2.0);
    auto fixed = std::make_shared<Bounds>(estimate_bounds(X));
    auto start = std::make_shared<Rule>(*fixed, fixed, Ridge(0.01), std::make_shared<VolumeWu>());
    auto count = std::make_shared<Counter>();
    rd::ES1xLambda es(30, 1, '&', 3);
    es.mutation = count;
    es.set_bounds_if_missing(fixed);
    Rng rng(3);
    auto best = es.optimize_single(X, Vector{0, 1, 0, 1}, start, Vector{2, 2}, rng);
    CHECK(best->space_volume() == 1 && best->volume_share() == 1);
    CHECK(std::isfinite(best->fitness) && count->calls == 3);
}

/// Fitness of generation g is script[g] (0 beyond the script).
struct ScriptedFitness : RuleFitness {
    explicit ScriptedFitness(std::vector<double> script) : script(std::move(script)) {}
    double operator()(const Rule& rule) const override {
        const auto g = static_cast<size_t>(rule.novelty_score);
        return g < script.size() ? script[g] : 0.0;
    }
    std::string class_name() const override { return "test.ScriptedFitness"; }
    std::vector<double> script;
};

/// Runs '&' with lambda = 1 and returns the generation of the returned parent.
size_t run_and(const Matrix& X, const Vector& y, size_t n_iter, size_t delay, std::vector<double> script) {
    rd::ES1xLambda es(n_iter, 1, '&', delay);
    es.mutation = std::make_shared<GenerationMutation>();
    es.set_bounds_if_missing(kSpace);
    auto start = std::make_shared<Rule>(box({-1.0}, {1.0}), kSpace, Ridge(0.01),
                                        std::make_shared<ScriptedFitness>(std::move(script)));
    Rng rng(3);
    return static_cast<size_t>(es.optimize_single(X, y, start, Vector{0.0}, rng)->novelty_score);
}

void test_es_and(const Matrix& X, const Vector& y) {
    // Window [5, 4, 3], newest child 9: no stop, because the child beats the oldest
    // parent (before the fix the run stopped here, returned 5 and discarded the 9).
    // The run stops when 9 is the oldest and its successors 1, 1, 1 do not beat it.
    CHECK(run_and(X, y, 50, 3, {5, 4, 3, 9, 1, 1, 1}) == 3);
    // No improvement at all: stop after `delay` generations with the start rule.
    CHECK(run_and(X, y, 50, 3, {5, 4, 3, 2, 1}) == 0);
    // Ties count as no improvement; the oldest (earliest) parent is returned.
    CHECK(run_and(X, y, 50, 2, {5, 5, 5}) == 0);
    // No early stop within n_iter: the fittest parent of the run (generation 3),
    // not the last one (generation 4, fitness 0).
    CHECK(run_and(X, y, 4, 3, {1, 2, 3, 10, 0}) == 3);
    // Without stop and with the last parent being the best, the last one is returned.
    CHECK(run_and(X, y, 4, 3, {1, 2, 3, 4, 5}) == 4);
}

void test_inits() {
    Rng rng(2);
    const Vector mean{0.25};
    rd::MeanInit mi;
    mi.bounds = kSpace;
    const auto m = mi(rng, &mean);
    CHECK(m->bounds.lower == mean && m->bounds.upper == mean);
    for (int t = 0; t < 50; ++t) {
        const auto r = mi(rng);  // random mean within the input space
        CHECK(r->bounds.lower[0] >= -1.0 && r->bounds.upper[0] <= 1.0);
    }
    rd::NormalInit ni(0.3);
    rd::HalfnormInit hi(0.3);
    ni.bounds = hi.bounds = kSpace;
    for (int t = 0; t < 50; ++t) {
        CHECK(sorted_bounds(*ni(rng, &mean)));
        const auto h = hi(rng, &mean);
        CHECK(h->bounds.lower[0] <= 0.25 && 0.25 <= h->bounds.upper[0]);
    }
    rd::MeanInit no_bounds;
    CHECK_THROWS(no_bounds(rng), std::logic_error);
}

void test_origins(const Matrix& X, const Vector& y) {
    Rng rng(3);
    Pool pool;
    const auto in = rd::UniformInputOrigin()(20, X, y, pool, nullptr, rng);
    const Bounds b = estimate_bounds(X);
    CHECK(in.size() == 20);
    for (const auto& o : in) CHECK(o.size() == 1 && o[0] >= b.lower[0] && o[0] <= b.upper[0]);

    std::set<double> xs;
    for (size_t i = 0; i < X.rows; ++i) xs.insert(X(i, 0));
    for (const auto& o : rd::UniformSamplesOrigin()(20, X, y, pool, nullptr, rng)) CHECK(xs.count(o[0]) == 1);
    // RouletteWheelOrigin without elitist falls back to uniform sampling of X
    for (const auto& o : rd::SquaredError()(10, X, y, pool, nullptr, rng)) CHECK(xs.count(o[0]) == 1);

    // weights: Matching counts the rules that do NOT match an example,
    // SquaredError uses the squared residual of the elitist.
    pool = {make_rule(-1.0, 0.0, X, y), make_rule(-0.5, 0.5, X, y)};
    Solution el({1, 1}, &pool, std::make_shared<ErrorExperienceHeuristic>(), std::make_shared<PseudoBIC>());
    el.fit(X, y);
    const Vector wm = rd::Matching().weights(el.subpopulation(), X, y, el);
    const Vector pred = el.predict(X, true);
    const Vector ws = rd::SquaredError().weights(el.subpopulation(), X, y, el);
    for (size_t i = 0; i < X.rows; ++i) {
        const double x = X(i, 0);
        const double expected = (x > 0.0 ? 1.0 : 0.0) + (std::abs(x) > 0.5 ? 1.0 : 0.0);
        CHECK(wm[i] == expected);
        CHECK(std::abs(ws[i] - (pred[i] - y[i]) * (pred[i] - y[i])) < 1e-12);
    }
    // use_elitist=false: all rules of the pool are used
    Solution half = el.with_genome({1, 0});
    half.fit(X, y);
    CHECK(rd::SquaredError(false).weights(half.subpopulation(), X, y, half) == ws);
    for (const auto& o : rd::Matching()(10, X, y, pool, &el, rng)) CHECK(std::abs(o[0]) > 0.5 || o[0] > 0.0);
}

void test_selections(const Matrix& X, const Vector& y) {
    Rng rng(4);
    std::vector<RulePtr> rules{make_rule(-0.9, -0.1, X, y), make_rule(-0.3, 0.3, X, y), make_rule(0.1, 0.9, X, y),
                               make_rule(-1.0, 1.0, X, y)};
    const auto fit = rd::Fittest()(rules, rng, 2);
    CHECK(fit.size() == 2 && fit[0]->fitness >= fit[1]->fitness);
    for (const auto& r : rules) CHECK(r->fitness <= fit[0]->fitness);

    // RouletteWheel never picks rules with -inf fitness (= nothing matched)
    auto dead = make_rule(5.0, 6.0, X, y);
    CHECK(std::isinf(dead->fitness));
    std::vector<RulePtr> with_dead = rules;
    with_dead.push_back(dead);
    for (const auto& r : rd::RouletteWheel()(with_dead, rng, 50)) CHECK(r != dead);
    CHECK(rd::RouletteWheel()({dead, dead}, rng, 3).size() == 3);  // only invalid rules: uniform fallback
    CHECK(rd::RouletteWheel()({}, rng, 3).empty());

    // NondominatedSort: the result only contains non-dominated rules (error vs. volume)
    for (const auto& r : rd::NondominatedSort()(rules, rng, 20))
        for (const auto& o : rules) CHECK(!(o->error < r->error && o->volume() > r->volume()));
    CHECK(rd::NondominatedSort()({}, rng, 3).empty());

    CHECK(rd::Random()(rules, rng, 7).size() == 7);
    CHECK(rd::Random()({}, rng, 7).empty());
}

void test_acceptance_constraints_crossover(const Matrix& X, const Vector& y) {
    const auto r = make_rule(-0.3, 0.3, X, y);
    CHECK(rd::MaxError(r->error)(*r, X, y));
    CHECK(!rd::MaxError(r->error * 0.5)(*r, X, y));
    double s = 0.0;
    for (uint32_t i : r->match_idx) s += y[i] * y[i];
    const double default_error = s / r->match_idx.size();
    CHECK(rd::Variance(1.0)(*r, X, y) == (r->error <= default_error));
    CHECK(!rd::Variance()(*make_rule(5.0, 6.0, X, y), X, y));  // empty match set

    Rule big = *make_rule(-3.0, 3.0, X, y);
    rd::Clip clip(kSpace);
    clip(big);
    CHECK(big.bounds.lower[0] == -1.0 && big.bounds.upper[0] == 1.0);
    rd::Clip unset;
    CHECK_THROWS(unset(big), std::logic_error);
    const auto space2 = std::make_shared<const Bounds>(box({-1.0, -1.0}, {1.0, 1.0}));
    CHECK_THROWS(clip.set_bounds_if_missing(space2), std::invalid_argument);
    unset.set_bounds_if_missing(space2);
    CHECK(unset.auto_bounds && unset.bounds == space2);

    Rule point = *make_rule(0.2, 0.2, X, y);
    rd::CombinedConstraint(std::make_shared<rd::MinRange>(0.1), std::make_shared<rd::Clip>(kSpace))(point);
    CHECK(point.bounds.upper[0] - point.bounds.lower[0] >= 0.1 - 1e-12);

    // crossover: rate 0 returns the parents, rate 1 swaps whole dimensions
    Rng rng(5);
    Matrix X2;
    Vector y2;
    make_data(100, 9, X2, y2, 3);
    auto A = std::make_shared<Rule>(box({-1, -0.9, -0.8}, {0.1, 0.2, 0.3}), space2, Ridge(), nullptr);
    auto B = std::make_shared<Rule>(box({-0.1, -0.2, -0.3}, {0.7, 0.8, 0.9}), space2, Ridge(), nullptr);
    const auto keep = rd::UniformCrossover(0.0)(A, B, rng);
    CHECK(keep.first == A && keep.second == B);
    for (int t = 0; t < 20; ++t) {
        const auto [a, b] = rd::UniformCrossover(1.0)(A, B, rng);
        for (size_t j = 0; j < 3; ++j) {
            const bool from_a = a->bounds.lower[j] == A->bounds.lower[j];
            CHECK(a->bounds.upper[j] == (from_a ? A : B)->bounds.upper[j]);
            CHECK(b->bounds.lower[j] == (from_a ? B : A)->bounds.lower[j]);
        }
    }
}

// ---------------------------------------------------------------- novelty search
void test_novelty(const Matrix& X, const Vector& y) {
    std::vector<RulePtr> rules;
    for (int i = 0; i < 12; ++i) rules.push_back(make_rule(-1.0 + 0.15 * i, -0.6 + 0.15 * i, X, y));

    // MinimalCriteria (MCNS): r is kept iff |match(r)| >= min(P, minimum(r)), with P the
    // max_filtered_percentile-th percentile (numpy linear interpolation) of the match counts.
    std::vector<RulePtr> sized;
    for (int i = 0; i < 12; ++i) sized.push_back(make_rule(-1.0, -1.0 + 0.01 * (i * i + 1), X, y));
    auto percentile_of = [](std::vector<double> v, double q) {
        std::sort(v.begin(), v.end());
        const double pos = q / 100.0 * static_cast<double>(v.size() - 1);
        const size_t lo = static_cast<size_t>(std::floor(pos)), hi = std::min(lo + 1, v.size() - 1);
        return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
    };
    std::vector<double> counts;
    for (const auto& r : sized) counts.push_back(static_cast<double>(r->match_idx.size()));
    auto expected = [&](const rd::MinimalCriteria& mc) {
        const double cap = percentile_of(counts, mc.max_filtered_percentile);
        std::vector<RulePtr> out;
        for (const auto& r : sized)
            if (static_cast<double>(r->match_idx.size()) >= std::min(cap, static_cast<double>(mc.minimum(*r))))
                out.push_back(r);
        return out;
    };
    const double p25 = percentile_of(counts, 25.0);
    CHECK(counts.front() < 5.0 && p25 > 5.0 && p25 < 15.0);  // the data makes both bounds matter

    const rd::MinimalCriteria mc_auto;  // default: "auto" (= number of model parameters), 25 %
    CHECK(!mc_auto.min_examples_matched && mc_auto.max_filtered_percentile == 25.0);
    CHECK(sized[0]->n_model_params() == 2);  // one feature + intercept
    CHECK(mc_auto.minimum(*sized[0]) == 2);
    for (const auto& r : mc_auto.filter_rules(sized)) CHECK(r->match_idx.size() >= 2);
    CHECK(mc_auto.filter_rules(sized) == expected(mc_auto));

    // a fixed minimum below the percentile is the threshold ...
    const rd::MinimalCriteria mc5(5);
    CHECK(mc5.minimum(*sized[0]) == 5);
    const auto kept5 = mc5.filter_rules(sized);
    CHECK(kept5 == expected(mc5));
    for (const auto& r : sized)
        CHECK((std::find(kept5.begin(), kept5.end(), r) != kept5.end()) == (r->match_idx.size() >= 5));
    // ... a minimum above it is capped, so at most ~25 % of the population is filtered
    const rd::MinimalCriteria mc_big(1000);
    CHECK(mc_big.filter_rules(sized) == expected(mc_big));
    CHECK(mc_big.filter_rules(sized).size() >= 9);
    for (const auto& r : mc_big.filter_rules(sized)) CHECK(static_cast<double>(r->match_idx.size()) >= p25);
    CHECK(rd::MinimalCriteria(1000, 0.0).filter_rules(sized).size() == sized.size());
    CHECK(rd::MinimalCriteria(0).filter_rules(sized).size() == sized.size());
    CHECK_THROWS(rd::MinimalCriteria(std::nullopt, 101.0), std::invalid_argument);
    CHECK_THROWS(rd::MinimalCriteria(std::nullopt, -1.0), std::invalid_argument);

    // parameter count of the local model
    Rule no_intercept(box({-1.0}, {1.0}), kSpace, Ridge(0.01, false), nullptr);
    CHECK(no_intercept.n_model_params() == 1);
    Rule three_classes(box({-1.0}, {1.0}), kSpace, Ridge(0.01), nullptr);
    three_classes.n_classes = 3;
    CHECK(three_classes.n_model_params() == 2);

    // NoveltySearch uses MCNS with the "auto" minimum by default
    const auto default_type =
        std::dynamic_pointer_cast<rd::MinimalCriteria>(rd::NoveltySearch().novelty_calculation->novelty_search_type);
    CHECK(default_type && !default_type->min_examples_matched);

    rd::LocalCompetition lc(4);
    size_t fitter = 0;
    for (size_t i = 0; i < 4; ++i) fitter += rules[i]->fitness > rules[5]->fitness;
    CHECK(lc.local_competition(*rules[5], rules) == fitter / 4.0);
    CHECK(rd::LocalCompetition(0).local_competition(*rules[5], rules) == 0.0);

    // archives
    Rng rng(6);
    for (size_t i = 0; i < rules.size(); ++i) rules[i]->novelty_score = static_cast<double>(i % 5);
    std::vector<RulePtr> archive;
    rd::ArchiveNovel().add(archive, rules, 3, rng);
    CHECK(archive.size() == 3 && archive[0]->novelty_score == 4.0 && archive[2]->novelty_score == 3.0);
    rd::ArchiveRandom().add(archive, rules, 4, rng);
    CHECK(archive.size() == 7);
    rd::ArchiveNone().add(archive, rules, 4, rng);
    CHECK(archive.size() == 7);

    // novelty = mean distance to the k nearest neighbours
    rd::NoveltyCalculation nc(std::make_shared<rd::NoveltySearchType>(), std::make_shared<rd::ArchiveNovel>(), 3);
    std::vector<double> d{5.0, 0.0, 1.0, 2.0, 9.0};
    CHECK(nc.novelty_from_distances(*rules[0], d) == 1.0);  // (0 + 1 + 2) / 3
    std::vector<double> one{0.0};
    CHECK(nc.novelty_from_distances(*rules[0], one) == 0.0);
    const auto scored = nc(rules, {});
    CHECK(scored.size() == rules.size());
    for (const auto& r : scored) CHECK(r->novelty_score >= 0.0);

    rd::NoveltyFitnessBiased biased(0.3, std::make_shared<rd::NoveltySearchType>(), std::make_shared<rd::ArchiveNovel>(),
                                    3);
    std::vector<double> d2{5.0, 0.0, 1.0, 2.0, 9.0};
    CHECK(std::abs(biased.novelty_from_distances(*rules[3], d2) - (0.3 * 1.0 + 0.7 * rules[3]->fitness / 100.0)) <
          1e-12);

    // ProgressiveMinimalCriteria only scores rules with fitness >= median
    std::vector<double> f;
    for (const auto& r : rules) f.push_back(r->fitness);
    std::sort(f.begin(), f.end());
    const double median = 0.5 * (f[5] + f[6]);
    const auto pmc = rd::ProgressiveMinimalCriteria()(rules, {});
    CHECK(pmc.size() == 6);
    for (const auto& r : pmc) CHECK(r->fitness >= median);

    // NoveltyFitnessPareto: sorted by novelty, fitness never decreases along the front
    const auto front = rd::NoveltyFitnessPareto()(rules, {});
    CHECK(!front.empty());
    for (size_t i = 1; i < front.size(); ++i) {
        CHECK(front[i]->novelty_score <= front[i - 1]->novelty_score);
        CHECK(front[i]->fitness >= front[i - 1]->fitness);
    }
    CHECK(rd::NoveltyFitnessPareto()({}, {}).empty());

    // constructor validation (k_neighbor + 2 must be < lmbda)
    CHECK_THROWS(rd::NoveltySearch(1, 4, 10, 2, 2), std::invalid_argument);
}

// ---------------------------------------------------------------- all RD configurations end to end
SupRB tiny(std::shared_ptr<rd::RuleDiscovery> rd_, std::shared_ptr<sc::SolutionComposition> sc_ = nullptr) {
    SupRB m(std::move(rd_), sc_ ? sc_ : std::make_shared<sc::GeneticAlgorithm>(8, 8));
    m.n_iter = 3;
    m.n_rules = 3;
    m.n_initial_rules = 2;
    m.random_state = 17;
    m.verbose = 0;
    m.rethrow_errors = true;
    return m;
}

void check_fit(SupRB& m, const Matrix& X, const Vector& y, const char* what) {
    try {
        m.fit(X, y);
        const Vector p = m.predict(X);
        CHECK(m.is_fitted() && !m.is_error() && finite(p));
        SupRB again = m;  // same configuration and seed -> same result
        again.fit(X, y);
        CHECK(again.predict(X) == p);
    } catch (const std::exception& e) {
        std::cerr << "configuration " << what << " threw: " << e.what() << "\n";
        ++failures;
    }
}

void test_rd_matrix(const Matrix& X, const Vector& y) {
    using namespace rd;
    const std::vector<std::shared_ptr<RuleOriginGeneration>> origins{
        std::make_shared<UniformInputOrigin>(), std::make_shared<UniformSamplesOrigin>(),
        std::make_shared<Matching>(), std::make_shared<Matching>(false), std::make_shared<SquaredError>(),
        std::make_shared<SquaredError>(false)};
    const std::vector<std::shared_ptr<RuleInit>> inits{std::make_shared<MeanInit>(), std::make_shared<NormalInit>(),
                                                       std::make_shared<HalfnormInit>()};
    const std::vector<std::shared_ptr<RuleMutation>> mutations{
        std::make_shared<Normal>(),   std::make_shared<Halfnorm>(),        std::make_shared<HalfnormIncrease>(),
        std::make_shared<Uniform>(),  std::make_shared<UniformIncrease>(), std::make_shared<SigmaRange>()};
    const std::vector<std::shared_ptr<RuleSelection>> selections{
        std::make_shared<Fittest>(), std::make_shared<RouletteWheel>(), std::make_shared<NondominatedSort>(),
        std::make_shared<Random>()};
    const std::vector<std::shared_ptr<RuleAcceptance>> acceptances{std::make_shared<Variance>(),
                                                                   std::make_shared<MaxError>(10.0)};
    const std::vector<std::shared_ptr<RuleConstraint>> constraints{std::make_shared<CombinedConstraint>(),
                                                                   std::make_shared<Clip>(),
                                                                   std::make_shared<MinRange>()};
    // ES: every component appears at least once (cyclic combination keeps the run short)
    for (size_t i = 0; i < 12; ++i)
        for (char op : {',', '+', '&'}) {
            auto es = std::make_shared<ES1xLambda>(30, 6, op, 5, origins[i % origins.size()], inits[i % inits.size()],
                                                   mutations[i % mutations.size()],
                                                   selections[i % selections.size()],
                                                   acceptances[i % acceptances.size()],
                                                   constraints[i % constraints.size()]);
            SupRB m = tiny(es);
            check_fit(m, X, y, "ES");
        }

    // NS: every novelty calculation x type x archive, with and without population archive
    const std::vector<std::shared_ptr<NoveltySearchType>> types{
        std::make_shared<NoveltySearchType>(), std::make_shared<MinimalCriteria>(5),
        std::make_shared<LocalCompetition>(5)};
    const std::vector<std::shared_ptr<Archive>> archives{std::make_shared<ArchiveNovel>(),
                                                         std::make_shared<ArchiveRandom>(),
                                                         std::make_shared<ArchiveNone>()};
    size_t k = 0;
    for (int calc = 0; calc < 4; ++calc)
        for (const auto& type : types)
            for (const auto& archive : archives) {
                std::shared_ptr<NoveltyCalculation> nc;
                if (calc == 0) nc = std::make_shared<NoveltyCalculation>(type, archive, 4);
                if (calc == 1) nc = std::make_shared<ProgressiveMinimalCriteria>(type, archive, 4);
                if (calc == 2) nc = std::make_shared<NoveltyFitnessPareto>(type, archive, 4);
                if (calc == 3) nc = std::make_shared<NoveltyFitnessBiased>(0.5, type, archive, 4);
                auto ns = std::make_shared<NoveltySearch>(
                    2, 6, 20, 4, 2, /*use_population_for_archive=*/(k % 2) == 1, origins[k % origins.size()],
                    inits[k % inits.size()], std::make_shared<UniformCrossover>(0.5), mutations[k % mutations.size()],
                    selections[k % selections.size()], acceptances[k % acceptances.size()],
                    constraints[k % constraints.size()], nc);
                ++k;
                SupRB m = tiny(ns);
                check_fit(m, X, y, "NS");
            }
}

// ---------------------------------------------------------------- threads
/// Throws inside the parallel part of ES (optimize_single runs on worker threads).
struct ThrowingMutation : rd::RuleMutation {
    ThrowingMutation() : rd::RuleMutation(0.1) {}
    void mutate(Rule&, Rng&, double) const override { throw std::runtime_error("boom"); }
    std::string class_name() const override { return "test.ThrowingMutation"; }
};

void test_parallel(const Matrix& X, const Vector& y) {
    // An exception in a worker thread reaches the caller.
    auto es = std::make_shared<rd::ES1xLambda>(20, 5, '&', 5);
    es->mutation = std::make_shared<ThrowingMutation>();
    SupRB m = tiny(es);
    m.n_jobs = 4;
    m.n_rules = 8;
    CHECK_THROWS(m.fit(X, y), std::runtime_error);
    // ... or ends in the graceful-exit state.
    m.rethrow_errors = false;
    {
        Capture c;
        m.fit(X, y);
        CHECK(c.err.str().find("boom") != std::string::npos);
    }
    CHECK(m.is_error() && m.predict(X) == Vector(X.rows, 0.0));

    // n_jobs <= 0 (joblib semantics) gives the same result as n_jobs = 1
    SupRB a = tiny(std::make_shared<rd::ES1xLambda>(30, 6, '&', 5));
    SupRB b = a;
    a.n_jobs = 1;
    b.n_jobs = -1;
    a.fit(X, y);
    b.fit(X, y);
    CHECK(a.predict(X) == b.predict(X));
}

// ---------------------------------------------------------------- SupRB validation and output
void test_validation(const Matrix& X, const Vector& y) {
    SupRB m = tiny(std::make_shared<rd::ES1xLambda>(20, 5, '&', 5));
    CHECK_THROWS(m.predict(X), std::logic_error);
    CHECK_THROWS(m.fit(Matrix(), Vector()), std::invalid_argument);
    CHECK_THROWS(m.fit(X, Vector(y.size() - 1, 0.0)), std::invalid_argument);
    m.fit(X, y);
    CHECK_THROWS(m.predict(Matrix(3, 2)), std::invalid_argument);

    // user-provided bounds with the wrong dimensionality
    auto es = std::make_shared<rd::ES1xLambda>(20, 5, '&', 5);
    es->init->bounds = std::make_shared<const Bounds>(box({-1, -1}, {1, 1}));
    SupRB bad = tiny(es);
    CHECK_THROWS(bad.fit(X, y), std::invalid_argument);
    // ... while user-provided matching bounds are kept
    auto es2 = std::make_shared<rd::ES1xLambda>(20, 5, '&', 5);
    es2->init->bounds = std::make_shared<const Bounds>(box({-2}, {2}));
    SupRB good = tiny(es2);
    good.fit(X, y);
    CHECK(good.input_space().lower[0] == -2.0);

    CHECK_THROWS(mean_squared_error({1.0}, {}), std::invalid_argument);
    CHECK_THROWS(estimate_bounds(Matrix()), std::invalid_argument);
    CHECK_THROWS(Matrix::from_rows({{1.0, 2.0}, {3.0}}), std::invalid_argument);
    CHECK_THROWS(make_rule(0, 1, Matrix(3, 2), Vector(3, 0.0)), std::invalid_argument);
}

void test_output(const Matrix& X, const Vector& y) {
    auto run = [&](int verbose, int patience = -1) {
        SupRB m = tiny(std::make_shared<rd::ES1xLambda>(20, 5, '&', 5));
        m.n_iter = 5;
        m.verbose = verbose;
        m.early_stopping_patience = patience;
        m.early_stopping_delta = 1e9;
        Capture c;
        m.fit(X, y);
        return c.out.str();
    };
    CHECK(run(0).empty());
    const std::string v1 = run(1);
    CHECK(count(v1, "Final training score: ") == 1 && count(v1, "Statistics") == 0);
    const std::string v2 = run(2);
    CHECK(count(v2, "Statistics: {'error': ") == 5 && count(v2, "[5/5] Statistics") == 1);
    CHECK(count(v2, "Generating") == 0);
    const std::string v4 = run(4);
    CHECK(count(v4, "Optimizing populations") == 5 && count(v4, "rules") == 6);  // incl. initial rules
    CHECK(count(run(1, 2), "Execution was stopped early after 2 cycles") == 1);
    CHECK(run(0, 2).empty());

    // multi-objective fitness is printed as list
    auto spea = std::make_shared<sc::StrengthParetoEvolutionaryAlgorithm2>(4, 8, 4);
    SupRB mo = tiny(std::make_shared<rd::ES1xLambda>(20, 5, '&', 5), spea);
    mo.verbose = 2;
    mo.early_stopping_patience = 1;  // ignored for multi-objective SC
    mo.early_stopping_delta = 1e9;
    size_t iterations = 0;
    mo.on_iteration = [&](const SupRB&, size_t) { ++iterations; };
    {
        Capture c;
        mo.fit(X, y);
        CHECK(count(c.out.str(), "'fitness': [") == 3);
    }
    CHECK(iterations == 3);

    // a rule acceptance that rejects everything leaves the pool empty -> warning
    auto es = std::make_shared<rd::ES1xLambda>(10, 5, '&', 5);
    es->acceptance = std::make_shared<rd::MaxError>(-1.0);
    SupRB empty = tiny(es);
    empty.rethrow_errors = false;
    Capture c;
    empty.fit(X, y);
    CHECK(c.err.str().find("population is empty") != std::string::npos);
    CHECK(empty.pool().empty() && finite(empty.predict(X)));
}

// ---------------------------------------------------------------- history / messages
void test_history(const Matrix& X, const Vector& y) {
    // single objective: one record per iteration, consistent with the fitted state
    SupRB m = tiny(std::make_shared<rd::ES1xLambda>(20, 5, '&', 5));
    m.n_iter = 4;
    m.fit(X, y);
    const auto& h = m.history();
    CHECK(h.size() == 4 && m.stop_reason() == "completed" && m.messages().empty());
    CHECK(m.initial_rules_accepted() <= 2);
    size_t expected_pool = m.initial_rules_accepted();
    double mean = 0.0, var = 0.0;
    for (double v : y) mean += v;
    mean /= static_cast<double>(y.size());
    for (double v : y) var += (v - mean) * (v - mean);
    var /= static_cast<double>(y.size());
    for (size_t i = 0; i < h.size(); ++i) {
        const auto& r = h[i];
        expected_pool += r.rules_accepted;
        CHECK(r.iteration == i && r.rules_requested == 3 && r.rules_accepted <= 3);
        CHECK(r.pool_size == expected_pool);
        CHECK(std::isfinite(r.fitness) && r.objectives.empty() && std::isnan(r.hypervolume) && r.pareto_front_size == 0);
        CHECK(std::abs(r.training_score - (1.0 - r.error / var)) < 1e-12);
        CHECK(r.coverage >= 0.0 && r.coverage <= 1.0);
        CHECK(r.rd_seconds >= 0.0 && r.sc_seconds >= 0.0);
        if (r.complexity) CHECK(r.mean_volume > 0.0 && r.mean_volume <= 1.0 + 1e-12 && r.mean_experience > 0.0);
    }
    const auto& last = h.back();
    CHECK(last.error == m.elitist().error && last.complexity == m.elitist().complexity);
    CHECK(last.fitness == m.elitist().fitness && last.pool_size == m.pool().size());

    // coverage and mean_volume recomputed independently from the elitist
    {
        size_t hit = 0;
        double vol = 0.0;
        size_t n_el = 0;
        for (size_t i = 0; i < m.pool().size(); ++i)
            if (m.elitist().genome[i]) vol += m.pool()[i]->volume() / m.input_space().volume(), ++n_el;
        for (size_t s = 0; s < X.rows; ++s) {
            bool any = false;
            for (size_t i = 0; i < m.pool().size(); ++i)
                if (m.elitist().genome[i] && m.pool()[i]->matches(X.row(s))) any = true;
            hit += any;
        }
        CHECK(std::abs(last.coverage - static_cast<double>(hit) / static_cast<double>(X.rows)) < 1e-12);
        if (n_el) CHECK(std::abs(last.mean_volume - vol / static_cast<double>(n_el)) < 1e-12);
    }

    // history is reset by a second fit; records are reproducible apart from timings
    const auto first = h;
    m.fit(X, y);
    CHECK(m.history().size() == first.size());
    for (size_t i = 0; i < first.size(); ++i)
        CHECK(m.history()[i].error == first[i].error && m.history()[i].coverage == first[i].coverage);

    // early stopping: counter in history, reason and info message
    SupRB es = tiny(std::make_shared<rd::ES1xLambda>(20, 5, '&', 5));
    es.n_iter = 10;
    es.early_stopping_patience = 2;
    es.early_stopping_delta = 1e9;
    es.fit(X, y);
    CHECK(es.stop_reason() == "early_stopping" && es.history().size() == 2);
    CHECK(es.history()[0].early_stopping_counter == 1 && es.history()[1].early_stopping_counter == 2);
    // (a second Info message may report training samples left to the default rule)
    CHECK(!es.messages().empty() && es.messages()[0].level == FitMessage::Level::Info);
    CHECK(es.messages()[0].text.find("stopped early after 2 cycles") != std::string::npos);
    for (const auto& msg : es.messages()) CHECK(msg.level == FitMessage::Level::Info);

    // request_stop from the callback; elitist stays usable
    SupRB st = tiny(std::make_shared<rd::ES1xLambda>(20, 5, '&', 5));
    st.n_iter = 10;
    st.verbose = 1;
    st.on_iteration = [](const SupRB& s, size_t i) {
        CHECK(s.history().size() == i + 1);
        if (i == 1) const_cast<SupRB&>(s).request_stop();
    };
    {
        Capture c;
        st.fit(X, y);
        CHECK(count(c.out.str(), "stopped by request after iteration 2 of 10") == 1);
    }
    CHECK(st.stop_reason() == "callback" && st.history().size() == 2 && st.step() == 1);
    CHECK(finite(st.predict(X)));
    st.on_iteration = nullptr;
    st.verbose = 0;
    st.fit(X, y);  // the stop request does not leak into the next fit
    CHECK(st.history().size() == 10 && st.stop_reason() == "completed");

    // multi-objective: objectives, hypervolume, front size
    SupRB mo = tiny(std::make_shared<rd::ES1xLambda>(20, 5, '&', 5),
                    std::make_shared<sc::StrengthParetoEvolutionaryAlgorithm2>(4, 8, 4));
    mo.fit(X, y);
    for (const auto& r : mo.history()) {
        CHECK(std::isnan(r.fitness) && r.objectives.size() == 2);
        CHECK(r.pareto_front_size >= 1 && r.hypervolume >= 0.0);
    }

    // warnings and errors are kept in messages(); print_warnings silences stderr
    auto rej = std::make_shared<rd::ES1xLambda>(10, 5, '&', 5);
    rej->acceptance = std::make_shared<rd::MaxError>(-1.0);
    SupRB empty = tiny(rej);
    empty.print_warnings = false;
    {
        Capture c;
        empty.fit(X, y);
        CHECK(c.err.str().empty());
    }
    CHECK(!empty.messages().empty() && empty.messages()[0].level == FitMessage::Level::Warning);
    CHECK(empty.history().size() == 3 && empty.history()[0].rules_accepted == 0 && empty.history()[0].pool_size == 0);
    CHECK(empty.history()[0].coverage == 0.0 && empty.initial_rules_accepted() == 0);

    struct FailingES : rd::ES1xLambda {
        size_t calls = 0;
        std::vector<RulePtr> optimize(const Matrix& X_, const Vector& y_, size_t n) override {
            if (++calls % 3 == 0) throw std::runtime_error("boom");
            return rd::ES1xLambda::optimize(X_, y_, n);
        }
    };
    SupRB bad = tiny(std::make_shared<FailingES>());
    bad.rethrow_errors = false;
    {
        Capture c;
        bad.fit(X, y);
        CHECK(c.err.str().find("an error has occurred (likely due to a bad configuration): boom") != std::string::npos);
    }
    CHECK(bad.is_error() && bad.stop_reason() == "error" && bad.history().size() == 1);
    CHECK(bad.messages().size() == 1 && bad.messages()[0].level == FitMessage::Level::Error);
    bad.rethrow_errors = true;
    CHECK_THROWS(bad.fit(X, y), std::runtime_error);
    CHECK(bad.stop_reason() == "error");
}

// ---------------------------------------------------------------- numerics
void test_ridge() {
    // duplicate feature and alpha = 0: singular normal equations (Gauss fallback)
    Matrix X(50, 2);
    Vector y(50);
    for (size_t i = 0; i < 50; ++i) {
        X(i, 0) = X(i, 1) = -1.0 + 0.04 * i;
        y[i] = 2.0 * X(i, 0) + 1.0;
    }
    std::vector<uint32_t> idx(50);
    for (uint32_t i = 0; i < 50; ++i) idx[i] = i;
    Ridge r(0.0);
    r.fit(X, y, idx);
    for (size_t i = 0; i < 50; ++i) CHECK(std::abs(r.predict_row(X.row(i)) - y[i]) < 1e-6);
    // constant target, a single sample
    Ridge c(0.01);
    c.fit(X, Vector(50, 3.0), {7});
    CHECK(std::abs(c.predict_row(X.row(0)) - 3.0) < 1e-12);
}

// ---------------------------------------------------------------- JSON
void test_json() {
    // Python repr(float) formatting
    CHECK(format_double_python(0.1) == "0.1");
    CHECK(format_double_python(123.0) == "123.0");
    CHECK(format_double_python(1e16) == "1e+16");
    CHECK(format_double_python(1e-5) == "1e-05");
    CHECK(format_double_python(0.0001) == "0.0001");
    CHECK(format_double_python(-0.0) == "-0.0");
    CHECK(format_double_python(1.0 / 3.0) == "0.3333333333333333");
    CHECK(format_double_python(INFINITY) == "Infinity");
    CHECK(format_double_python(-INFINITY) == "-Infinity");
    CHECK(format_double_python(NAN) == "NaN");

    // escapes and unicode (json.dumps uses ensure_ascii=True)
    const JsonValue s(std::string("a\"b\\c\n\t\x01 \xc3\xa4 \xf0\x9f\x98\x80"));
    const std::string dumped = s.dump();
    CHECK(dumped == "\"a\\\"b\\\\c\\n\\t\\u0001 \\u00e4 \\ud83d\\ude00\"");
    CHECK(JsonValue::parse(dumped).as_string() == s.as_string());
    CHECK(JsonValue::parse("\"\\/\\b\\f\\r\\u00E4\"").as_string() == "/\b\f\r\xc3\xa4");

    const JsonValue doc = JsonValue::parse(
        " {\"a\": [1, -2.5e3, true, false, null, {}], \"b\": {\"c\": []}, \"d\": NaN, \"e\": -Infinity} ");
    CHECK(doc.at("a").as_array().size() == 6);
    CHECK(doc.at("a").as_array()[0].as_int() == 1 && doc.at("a").as_array()[1].as_double() == -2500.0);
    CHECK(doc.at("a").as_array()[2].as_bool() && doc.at("a").as_array()[4].is_null());
    CHECK(std::isnan(doc.at("d").as_double()) && doc.at("e").as_double() == -INFINITY);
    CHECK(doc.contains("b") && !doc.contains("z"));
    CHECK(JsonValue::parse(doc.dump()).dump() == doc.dump());
    CHECK(JsonValue::parse(doc.dump(2)).dump() == doc.dump());
    CHECK(doc.dump() == "{\"a\": [1, -2500.0, true, false, null, {}], \"b\": {\"c\": []}, \"d\": NaN, \"e\": -Infinity}");

    for (const char* bad : {"", "{", "[1,", "[1 2]", "{\"a\" 1}", "{1: 2}", "\"abc", "\"\\x\"", "\"\\u12G4\"", "tru",
                            "1 2", "-", "[1,]x"})
        CHECK_THROWS(JsonValue::parse(bad), std::runtime_error);
    CHECK_THROWS(JsonValue(1).as_string(), std::runtime_error);
    CHECK_THROWS(JsonValue("x").as_double(), std::runtime_error);
    CHECK_THROWS(JsonValue("x").as_bool(), std::runtime_error);
    CHECK_THROWS(doc.at("missing"), std::exception);

    // model files
    CHECK_THROWS(json::load("/nonexistent/suprb.json"), std::exception);
    CHECK_THROWS(json::load_from_string("{}"), std::exception);
    SupRB unfitted;
    CHECK_THROWS(json::dump(unfitted, ""), std::logic_error);
}

void test_json_model_files(const Matrix& X, const Vector& y) {
    SupRB m = tiny(std::make_shared<rd::ES1xLambda>(20, 5, '&', 5));
    m.fit(X, y);
    const std::string text = json::dump(m, "").dump();
    const auto loaded = json::load_from_string(text);
    CHECK(loaded.predict(X).size() == X.rows);
    CHECK_THROWS(loaded.predict(Matrix(2, 3)), std::invalid_argument);

    // corrupt the coefficient dimension of the first rule
    JsonValue doc = JsonValue::parse(text);
    auto& rule = doc["pool"].as_array().at(0);
    rule["model"]["coef_"] = JsonValue("[1.0, 2.0]");
    CHECK_THROWS(json::load_from_string(doc.dump()), std::runtime_error);
}
}  // namespace

void test_scaling() {
    // MinMaxScaler: column-wise onto [-1, 1]; constant columns map to -1; no clipping.
    const Matrix X = Matrix::from_rows({{0.0, 5.0, 3.0}, {10.0, 5.0, -1.0}, {5.0, 5.0, 1.0}});
    scaling::MinMaxScaler xs;
    const Matrix Xs = xs.fit_transform(X);
    CHECK(Xs(0, 0) == -1.0 && Xs(1, 0) == 1.0 && Xs(2, 0) == 0.0);
    CHECK(Xs(0, 1) == -1.0 && Xs(1, 1) == -1.0);
    CHECK(Xs(0, 2) == 1.0 && Xs(1, 2) == -1.0 && Xs(2, 2) == 0.0);
    CHECK(xs.transform(Matrix::from_rows({{20.0, 5.0, 3.0}}))(0, 0) == 3.0);
    CHECK_THROWS(xs.transform(Matrix(1, 2)), std::invalid_argument);
    CHECK_THROWS(scaling::MinMaxScaler().fit(Matrix()), std::invalid_argument);
    CHECK_THROWS(scaling::MinMaxScaler().fit(Matrix::from_rows({{std::nan("")}})), std::invalid_argument);

    // StandardScaler: zero mean, unit population variance, exact inverse.
    const Vector y{1.0, 2.0, 3.0, 6.0};
    scaling::StandardScaler ys;
    const Vector z = ys.fit_transform(y);
    double m = 0, v = 0;
    for (double e : z) m += e;
    for (double e : z) v += e * e;
    CHECK(std::fabs(m) < 1e-12 && std::fabs(v / z.size() - 1.0) < 1e-12);
    const Vector back = ys.inverse_transform(z);
    for (size_t i = 0; i < y.size(); ++i) CHECK(std::fabs(back[i] - y[i]) < 1e-12);
    CHECK(scaling::StandardScaler().fit({4.0, 4.0}).scale == 1.0);
    CHECK_THROWS(scaling::StandardScaler().fit({}), std::invalid_argument);

    // Text round trip and malformed files.
    std::stringstream ss;
    scaling::write(ss, xs, ys);
    scaling::MinMaxScaler xr;
    scaling::StandardScaler yr;
    scaling::read(ss, xr, yr);
    CHECK(xr.data_min == xs.data_min && xr.data_max == xs.data_max && yr.mean == ys.mean && yr.scale == ys.scale);
    std::stringstream bad("not-a-scaling 1 0");
    CHECK_THROWS(scaling::read(bad, xr, yr), std::runtime_error);
    std::stringstream truncated("suprb-scaling 1 2\n0 1\n");
    CHECK_THROWS(scaling::read(truncated, xr, yr), std::runtime_error);
}

int main() {
    Matrix X;
    Vector y;
    make_data(300, 99, X, y);

    test_complexity_reference<ComplexityWu>();
    test_complexity_reference<ComplexityEmary>();
    test_mutations(X, y);
    test_support_volume();
    test_es_origin();
    test_es_and(X, y);
    test_inits();
    test_origins(X, y);
    test_selections(X, y);
    test_acceptance_constraints_crossover(X, y);
    test_novelty(X, y);
    test_rd_matrix(X, y);
    test_parallel(X, y);
    test_validation(X, y);
    test_output(X, y);
    test_history(X, y);
    test_ridge();
    test_json();
    test_json_model_files(X, y);
    test_scaling();

    if (failures) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "All component checks passed.\n";
    return 0;
}
