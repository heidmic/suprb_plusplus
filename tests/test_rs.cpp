// SupRB C++ — tests of the random search baseline: uninformed samplers,
// shared novelty selection, RandomSearch, ES1xLambda(archive_best) and the
// evaluation counter (search budget).
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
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

double quantile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    return v[static_cast<size_t>(q * static_cast<double>(v.size() - 1))];
}

/// Reference implementation of the novelty selection (the former inline code of NoveltySearch).
Pool reference_novel(Pool eligible, const Pool& pool, size_t n_rules) {
    std::stable_sort(eligible.begin(), eligible.end(),
                     [](const RulePtr& a, const RulePtr& b) { return a->fitness > b->fitness; });
    std::vector<double> nearest(eligible.size(), std::numeric_limits<double>::infinity());
    for (size_t i = 0; i < eligible.size(); ++i)
        for (const auto& p : pool) nearest[i] = std::min(nearest[i], eligible[i]->hamming(*p));
    Pool chosen;
    for (size_t slot = 0; slot < std::min(n_rules, eligible.size()); ++slot) {
        const auto it = std::max_element(nearest.begin(), nearest.end());
        if (*it <= 0.0) break;
        const size_t j = static_cast<size_t>(it - nearest.begin());
        chosen.push_back(eligible[j]);
        for (size_t i = 0; i < eligible.size(); ++i)
            nearest[i] = std::min(nearest[i], eligible[i]->hamming(*eligible[j]));
    }
    return chosen;
}

std::vector<size_t> select(const Pool& cands, const Pool& pool, size_t n_samples, size_t n, int jobs = 1) {
    std::vector<const std::vector<uint64_t>*> bits;
    std::vector<double> fit;
    for (const auto& c : cands) {
        bits.push_back(&c->match_bits);
        fit.push_back(c->fitness);
    }
    return rd::select_novel(bits, fit, pool, n_samples, n, jobs);
}

// ---------------------------------------------------------------- samplers
void test_target_volume_numeric() {
    for (size_t d : {1u, 2u, 5u, 10u}) {
        auto space = std::make_shared<Bounds>(d);
        for (size_t j = 0; j < d; ++j) {
            space->lower[j] = -1.0 - static_cast<double>(j);
            space->upper[j] = 2.0 + 0.5 * static_cast<double>(j);
        }
        rd::TargetVolumeInit init;
        init.bounds = space;
        Rng rng(11 + d);
        std::vector<double> shares;
        bool inside = true, contains = true;
        for (int s = 0; s < 20000; ++s) {
            Vector o(d);
            for (size_t j = 0; j < d; ++j) o[j] = rng.uniform(space->lower[j], space->upper[j]);
            if (s % 10 == 0) o[s % d] = (s % 20 == 0) ? space->lower[s % d] : space->upper[s % d];  // on the border
            auto r = init(rng, &o);
            for (size_t j = 0; j < d; ++j) {
                inside &= r->bounds.lower[j] >= space->lower[j] && r->bounds.upper[j] <= space->upper[j];
                contains &= r->bounds.lower[j] <= o[j] && o[j] <= r->bounds.upper[j];
            }
            shares.push_back(r->bounds.volume() / space->volume());
        }
        CHECK(inside && contains);
        // The covered share is c ~ U(0, 1] in every dimension (shifting keeps widths).
        const double mean = std::accumulate(shares.begin(), shares.end(), 0.0) / static_cast<double>(shares.size());
        CHECK(std::abs(mean - 0.5) < 0.01);
        CHECK(std::abs(quantile(shares, 0.25) - 0.25) < 0.015);
        CHECK(std::abs(quantile(shares, 0.75) - 0.75) < 0.015);
        CHECK(*std::max_element(shares.begin(), shares.end()) <= 1.0 + 1e-12);
    }
}

void test_target_volume_categorical() {
    const uint32_t k = 10;
    auto schema = std::make_shared<FeatureSchema>(3, std::vector<size_t>{1}, std::vector<uint32_t>{k});
    auto space = std::make_shared<Bounds>(3);
    space->lower = {-1.0, 0.0, -1.0};
    space->upper = {1.0, static_cast<double>(k - 1), 1.0};
    for (int which = 0; which < 2; ++which) {
        std::shared_ptr<rd::RuleInit> init;
        if (which == 0) init = std::make_shared<rd::TargetVolumeInit>();
        else init = std::make_shared<rd::UniformOffsetInit>();
        init->bounds = space;
        init->schema = schema;
        Rng rng(3);
        double mean_share = 0.0;
        std::vector<double> volume;
        bool origin_in = true, valid = true;
        std::set<uint32_t> counts;
        const int n = 20000;
        for (int s = 0; s < n; ++s) {
            Vector o{rng.uniform(-1, 1), static_cast<double>(rng.integers(k)), rng.uniform(-1, 1)};
            auto r = (*init)(rng, &o);
            const auto& m = r->categories.at(0);
            origin_in &= m.test(static_cast<uint32_t>(o[1]));
            valid &= m.count() >= 1 && m.count() <= k;
            counts.insert(m.count());
            mean_share += static_cast<double>(m.count()) / k / n;
            Matrix row(1, 3);
            std::copy(o.begin(), o.end(), row.row(0));
            Vector yy{0.0};
            r->fit(row, yy);
            origin_in &= r->experience == 1.0;  // the origin is matched
            volume.push_back(r->volume() / r->space_volume());
        }
        CHECK(origin_in && valid);
        CHECK(counts.count(1) && counts.count(k));  // every size is reachable
        // Stochastic rounding is unbiased (apart from the minimum of one category):
        // TargetVolumeInit with d = 3: p ~ Beta(1, 2), E[c^p] = E[1 / (1 + p)] = 2 (2 ln 2 - 1);
        // UniformOffsetInit: E[(u1 + u2) / 2] = 1/2.
        const double expected = which == 0 ? 2.0 * (2.0 * std::log(2.0) - 1.0) : 0.5;
        CHECK(mean_share >= expected - 0.006 && mean_share < expected + 0.01);
        if (which == 0) {
            // Volume share (numeric widths times admitted share) is still about U(0, 1).
            const double mv = std::accumulate(volume.begin(), volume.end(), 0.0) / n;
            CHECK(std::abs(mv - 0.5) < 0.03);
        }
    }
}

void test_uniform_offset_numeric() {
    auto space = std::make_shared<Bounds>(1);
    space->lower = {0.0};
    space->upper = {4.0};
    rd::UniformOffsetInit init;
    init.bounds = space;
    Rng rng(5);
    double width = 0.0;
    bool ok = true;
    const int n = 20000;
    for (int s = 0; s < n; ++s) {
        const Vector o{rng.uniform(0.0, 4.0)};
        auto r = init(rng, &o);
        ok &= r->bounds.lower[0] >= 0.0 && r->bounds.upper[0] <= 4.0;
        ok &= r->bounds.lower[0] <= o[0] && o[0] <= r->bounds.upper[0];
        ok &= r->bounds.upper[0] - r->bounds.lower[0] <= 4.0 + 1e-12;
        width += (r->bounds.upper[0] - r->bounds.lower[0]) / 4.0 / n;
    }
    CHECK(ok);
    CHECK(std::abs(width - 0.5) < 0.01);  // (u1 + u2) / 2 has mean 1/2 (shifting keeps widths)

    // Origin on the border: the interval is shifted inside and keeps the origin.
    const Vector lo{0.0};
    for (int s = 0; s < 100; ++s) {
        auto r = init(rng, &lo);
        CHECK(r->bounds.lower[0] == 0.0 && r->bounds.upper[0] > 0.0);
    }
    // sample_bounds (no schema) works and checks the dimensions.
    Bounds b(1);
    init.sample_bounds(b, lo, rng);
    CHECK(b.lower[0] == 0.0);
    CHECK_THROWS(init.sample_bounds(b, Vector{0.0, 1.0}, rng), std::invalid_argument);
    rd::TargetVolumeInit unset;
    CHECK_THROWS(unset.sample_bounds(b, lo, rng), std::logic_error);
}

// ---------------------------------------------------------------- shared novelty selection
void test_select_novel() {
    Matrix X;
    Vector y;
    make_data(300, 2, 21, X, y);
    auto space = std::make_shared<Bounds>(estimate_bounds(X));
    rd::TargetVolumeInit init;
    init.bounds = space;
    Rng rng(8);
    auto sample = [&](size_t n) {
        Pool out;
        while (out.size() < n) {
            const Vector o{X(rng.integers(X.rows), 0), X(rng.integers(X.rows), 1)};
            auto r = init(rng, &o);
            r->fit(X, y);
            if (r->is_fitted) out.push_back(r);
        }
        return out;
    };
    const Pool pool = sample(20);
    Pool cands = sample(400);
    cands.push_back(cands[3]);  // exact duplicate
    for (size_t n : {1u, 5u, 40u}) {
        for (const Pool* p : {&pool, static_cast<const Pool*>(nullptr)}) {
            const Pool base = p ? *p : Pool{};
            const Pool expected = reference_novel(cands, base, n);
            const auto idx = select(cands, base, X.rows, n);
            CHECK(idx.size() == expected.size());
            for (size_t i = 0; i < idx.size() && i < expected.size(); ++i) CHECK(cands[idx[i]] == expected[i]);
            CHECK(select(cands, base, X.rows, n, 4) == idx);  // independent of n_jobs
        }
    }
    // Empty pool: the first choice is the fittest candidate.
    const auto first = select(cands, {}, X.rows, 1);
    double best = -std::numeric_limits<double>::infinity();
    for (const auto& c : cands) best = std::max(best, c->fitness);
    CHECK(first.size() == 1 && cands[first[0]]->fitness == best);
    // Only match sets already in the pool: nothing is chosen.
    CHECK(select(pool, pool, X.rows, 5).empty());
    // Identical match sets are chosen at most once.
    const auto all = select(cands, pool, X.rows, cands.size());
    std::set<std::vector<uint64_t>> distinct;
    for (size_t i : all) CHECK(distinct.insert(cands[i]->match_bits).second);
    // Invalid input.
    std::vector<const std::vector<uint64_t>*> bits{&cands[0]->match_bits};
    CHECK_THROWS(rd::select_novel(bits, {}, pool, X.rows, 1), std::invalid_argument);
    CHECK_THROWS(rd::select_novel(bits, {1.0}, pool, X.rows + 64, 1), std::logic_error);
    CHECK(rd::select_novel({}, {}, pool, X.rows, 3).empty());
}

// ---------------------------------------------------------------- RandomSearch
std::shared_ptr<rd::RandomSearch> make_rs(const std::string& mode, size_t n_candidates, const Matrix& X,
                                          const Pool* pool, uint64_t seed) {
    auto rs = std::make_shared<rd::RandomSearch>(n_candidates, mode, std::make_shared<rd::UniformSamplesOrigin>());
    rs->set_bounds_if_missing(std::make_shared<const Bounds>(estimate_bounds(X)));
    rs->pool = pool;
    rs->seed = seed;
    return rs;
}

void test_random_search(const Matrix& X, const Vector& y) {
    // A pool to measure novelty against.
    Pool pool;
    {
        auto seed_rs = make_rs("fitness", 20, X, &pool, 1);
        pool = seed_rs->optimize(X, y, 6);
        CHECK(!pool.empty());
    }
    const size_t n_rules = 5, B = 60;
    for (const std::string mode : {"fitness", "novelty"}) {
        auto rs = make_rs(mode, B, X, &pool, 42);
        const auto out = rs->optimize(X, y, n_rules);
        CHECK(rs->counters.candidates == n_rules * B);
        CHECK(!out.empty() && out.size() <= n_rules);
        for (const auto& r : out) CHECK(r->is_fitted && (*rs->acceptance)(*r, X, y));

        // Independent of n_jobs.
        auto par = make_rs(mode, B, X, &pool, 42);
        par->n_jobs = 3;
        const auto out_par = par->optimize(X, y, n_rules);
        CHECK(out_par.size() == out.size());
        for (size_t i = 0; i < out.size() && i < out_par.size(); ++i)
            CHECK(out[i]->bounds.lower == out_par[i]->bounds.lower && out[i]->fitness == out_par[i]->fitness);

        // Replay the candidates by hand (same stream layout) and check the final selection.
        Rng rng(42);
        const auto seeds = rng.spawn_seeds(n_rules);
        const auto origins = (*rs->origin_generation)(n_rules, X, y, pool, nullptr, rng);
        Pool eligible;
        std::vector<RulePtr> best_per_origin(n_rules);
        for (size_t i = 0; i < n_rules; ++i) {
            Rng r(seeds[i]);
            for (size_t c = 0; c < B; ++c) {
                auto rule = (*rs->init)(r, &origins[i]);
                (*rs->constraint)(*rule);
                rule->fit(X, y);
                if (!rule->is_fitted || !(*rs->acceptance)(*rule, X, y)) continue;
                CHECK(rule->matches(origins[i].data()));  // sampler keeps the origin
                eligible.push_back(rule);
                if (!best_per_origin[i] || rule->fitness > best_per_origin[i]->fitness) best_per_origin[i] = rule;
            }
        }
        Pool expected;
        if (mode == "fitness") {
            for (const auto& b : best_per_origin)
                if (b) expected.push_back(b);
        } else {
            expected = reference_novel(eligible, pool, n_rules);
        }
        CHECK(expected.size() == out.size());
        for (size_t i = 0; i < out.size() && i < expected.size(); ++i) {
            CHECK(out[i]->bounds.lower == expected[i]->bounds.lower && out[i]->bounds.upper == expected[i]->bounds.upper);
            CHECK(out[i]->fitness == expected[i]->fitness && out[i]->match_bits == expected[i]->match_bits);
            CHECK(out[i]->pred == expected[i]->pred);
        }
        if (mode == "novelty") {
            std::set<std::vector<uint64_t>> distinct;
            for (const auto& r : out) CHECK(distinct.insert(r->match_bits).second);
        }
    }
    // Same origins as ES1xLambda for the same seed (paired comparisons).
    {
        auto rs = make_rs("fitness", 1, X, &pool, 7);
        rs->origin_generation = std::make_shared<rd::UniformSamplesOrigin>();
        Rng a(7), b(7);
        (void)a.spawn_seeds(4);
        (void)b.spawn_seeds(4);
        CHECK((*rs->origin_generation)(4, X, y, pool, nullptr, a) == rd::UniformSamplesOrigin()(4, X, y, pool, nullptr, b));
    }
    // n_rules = 0 and validation.
    auto rs = make_rs("novelty", 10, X, &pool, 1);
    CHECK(rs->optimize(X, y, 0).empty() && rs->counters.candidates == 0);
    CHECK_THROWS(rd::RandomSearch(10, "best"), std::invalid_argument);
    rs->final_selection = "other";
    CHECK_THROWS(rs->optimize(X, y, 2), std::invalid_argument);
    auto no_pool = make_rs("fitness", 10, X, nullptr, 1);
    CHECK_THROWS(no_pool->optimize(X, y, 2), std::logic_error);
}

// ---------------------------------------------------------------- ES archive
/// Delegates to `inner` and remembers every child (the ES fits them in place).
struct RecordingMutation : rd::RuleMutation {
    explicit RecordingMutation(std::shared_ptr<rd::RuleMutation> inner) : rd::RuleMutation(0.0), inner(std::move(inner)) {}
    RulePtr operator()(const Rule& rule, Rng& rng) const override {
        auto c = (*inner)(rule, rng);
        seen.push_back(c);
        return c;
    }
    void mutate(Rule& r, Rng& rng, double s) const override { inner->mutate(r, rng, s); }
    std::string class_name() const override { return "test.RecordingMutation"; }
    std::shared_ptr<rd::RuleMutation> inner;
    mutable Pool seen;
};

void test_es_archive(const Matrix& X, const Vector& y) {
    CHECK_THROWS(rd::ES1xLambda(10, 5, '&', 3, std::make_shared<rd::SquaredError>(), std::make_shared<rd::MeanInit>(),
                                std::make_shared<rd::HalfnormIncrease>(1.22), std::make_shared<rd::Fittest>(),
                                std::make_shared<rd::Variance>(), std::make_shared<rd::CombinedConstraint>(), true),
                 std::invalid_argument);
    auto make = [&](bool archive, std::shared_ptr<rd::RuleMutation> mutation = nullptr) {
        if (!mutation) mutation = std::make_shared<rd::HalfnormIncrease>(0.3);
        auto es = std::make_shared<rd::ES1xLambda>(40, 8, ',', 3, std::make_shared<rd::UniformSamplesOrigin>(),
                                                   std::make_shared<rd::MeanInit>(), mutation,
                                                   std::make_shared<rd::Fittest>(), std::make_shared<rd::Variance>(),
                                                   std::make_shared<rd::CombinedConstraint>(), archive);
        es->set_bounds_if_missing(std::make_shared<const Bounds>(estimate_bounds(X)));
        return es;
    };
    auto recorder = std::make_shared<RecordingMutation>(std::make_shared<rd::HalfnormIncrease>(0.3));
    auto plain = make(false), archived = make(true, recorder);
    size_t n_better = 0;
    for (uint64_t s = 0; s < 8; ++s) {
        const Vector origin(X.row(static_cast<size_t>(s) * 7), X.row(static_cast<size_t>(s) * 7) + X.cols);
        Rng r1(s), r2(s);
        rd::RdCounters e1, e2;
        recorder->seen.clear();
        auto start = archived->init->operator()(r2, &origin);
        auto last = plain->optimize_single(X, y, plain->init->operator()(r1, &origin), origin, r1, &e1);
        auto best = archived->optimize_single(X, y, start, origin, r2, &e2);
        CHECK(e1.candidates == 1 + 40 * 8 && e2.candidates == e1.candidates);  // ',': start rule and every child
        CHECK(e1.fits <= e1.candidates && e1.fits == e2.fits);                // cache hits are no new models
        CHECK(r1.next_u64() == r2.next_u64());          // the archive draws no random numbers
        CHECK(recorder->seen.size() == 40 * 8);
        // Brute force: fittest accepted rule among the start rule and all children (ties: earliest).
        RulePtr expected;
        Pool evaluated{start};
        evaluated.insert(evaluated.end(), recorder->seen.begin(), recorder->seen.end());
        for (const auto& r : evaluated)
            if (r->is_fitted && r->experience > 0 && (*archived->acceptance)(*r, X, y) &&
                (!expected || r->fitness > expected->fitness))
                expected = r;
        CHECK(best == expected);
        if (best && (*plain->acceptance)(*last, X, y)) {
            CHECK(best->fitness >= last->fitness);
            n_better += best->fitness > last->fitness;
        }
    }
    CHECK(n_better > 0);  // the last parent of ',' is usually not the best rule seen
    // In SupRB: history counts the evaluations.
    SupRB m(make(true), std::make_shared<sc::GeneticAlgorithm>(8, 8));
    m.n_iter = 2;
    m.n_rules = 3;
    m.n_initial_rules = 2;
    m.random_state = 1;
    m.verbose = 0;
    m.print_warnings = false;
    m.rethrow_errors = true;
    m.fit(X, y);
    CHECK(m.initial_rules_candidates() == 2 * (1 + 40 * 8));
    for (const auto& r : m.history()) CHECK(r.rd_candidates == 3 * (1 + 40 * 8));
    // archive_best is written to the config only if set.
    bool found = false;
    const Config cm = m.get_config();
    for (const auto& [k, v] : cm.entries())
        if (k == "rule_discovery__archive_best") found = v.as_bool();
    CHECK(found);
    SupRB d(make(false), std::make_shared<sc::GeneticAlgorithm>(8, 8));
    const Config cd = d.get_config();
    for (const auto& [k, v] : cd.entries()) CHECK(k != "rule_discovery__archive_best");
}

// ---------------------------------------------------------------- end to end
SupRB model(std::shared_ptr<rd::RuleDiscovery> rd_, int jobs = 1) {
    SupRB m(std::move(rd_), std::make_shared<sc::GeneticAlgorithm>(16, 16));
    m.n_iter = 5;
    m.n_rules = 4;
    m.n_initial_rules = 3;
    m.random_state = 9;
    m.verbose = 0;
    m.print_warnings = false;
    m.rethrow_errors = true;
    m.n_jobs = jobs;
    return m;
}

void test_end_to_end(const Matrix& X, const Vector& y) {
    for (const std::string mode : {"fitness", "novelty"})
        for (int which = 0; which < 3; ++which) {
            std::shared_ptr<rd::RuleInit> init;
            if (which == 0) init = std::make_shared<rd::TargetVolumeInit>();
            if (which == 1) init = std::make_shared<rd::UniformOffsetInit>();
            if (which == 2) init = std::make_shared<rd::HalfnormInit>();
            auto rs = std::make_shared<rd::RandomSearch>(50, mode, std::make_shared<rd::SquaredError>(), init);
            SupRB a = model(rs), b = model(std::make_shared<rd::RandomSearch>(*rs), 3);
            a.fit(X, y);
            b.fit(X, y);
            CHECK(a.is_fitted() && !a.is_error());
            CHECK(a.predict(X) == b.predict(X));
            CHECK(a.initial_rules_candidates() == 3 * 50);
            for (const auto& r : a.history()) CHECK(r.rd_candidates == 4 * 50 && r.rules_accepted <= 4);
            // JSON round trip of the model.
            auto loaded = json::load_from_string(json::dump(a, "").dump());
            loaded.print_warnings = false;
            CHECK(loaded.predict(X) == a.predict(X));
        }
    // Mixed numeric / categorical data.
    Matrix Xm;
    Vector ym;
    make_mixed(400, 8, 4, Xm, ym);
    for (const std::string mode : {"fitness", "novelty"})
        for (int which = 0; which < 2; ++which) {
            std::shared_ptr<rd::RuleInit> init;
            if (which == 0) init = std::make_shared<rd::TargetVolumeInit>();
            else init = std::make_shared<rd::UniformOffsetInit>();
            SupRB m = model(std::make_shared<rd::RandomSearch>(80, mode, std::make_shared<rd::SquaredError>(), init));
            m.categorical_features = {1};
            m.fit(Xm, ym);
            CHECK(m.is_fitted() && !m.is_error());
            bool multi = false;
            for (const auto& r : m.pool()) multi |= r->categories.at(0).count() > 1;
            CHECK(multi);  // categories are widened by the samplers
        }
    // Evaluations of ES and NS.
    {
        SupRB es = model(std::make_shared<rd::ES1xLambda>(30, 5, '&', 5));
        es.fit(X, y);
        for (const auto& r : es.history()) CHECK(r.rd_candidates >= 4 && r.rd_candidates <= 4 * (1 + 30 * 5));
        SupRB ns = model(std::make_shared<rd::NoveltySearch>(3, 8, 20, 5, 2));
        ns.fit(X, y);
        for (const auto& r : ns.history()) CHECK(r.rd_candidates > 8 && r.rd_candidates <= 8 + 3 * 20);
    }
    // Config keys mirror the Python signature.
    SupRB m = model(std::make_shared<rd::RandomSearch>(25, "novelty"));
    std::set<std::string> keys;
    const Config cfg = m.get_config();
    for (const auto& [k, v] : cfg.entries()) keys.insert(k);
    for (const char* k : {"rule_discovery", "rule_discovery__n_candidates", "rule_discovery__final_selection",
                          "rule_discovery__init", "rule_discovery__origin_generation", "rule_discovery__acceptance",
                          "rule_discovery__constraint", "rule_discovery__n_jobs", "rule_discovery__random_state"})
        CHECK(keys.count(k));
    CHECK(!keys.count("rule_discovery__n_iter"));
}

}  // namespace

int main() {
    Matrix X;
    Vector y;
    make_data(300, 3, 5, X, y);

    test_target_volume_numeric();
    test_target_volume_categorical();
    test_uniform_offset_numeric();
    test_select_novel();
    test_random_search(X, y);
    test_es_archive(X, y);
    test_end_to_end(X, y);

    if (failures) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "All random search checks passed.\n";
    return 0;
}
