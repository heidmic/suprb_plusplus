// SupRB C++ — end-to-end tests: fit ES/NS x GA/SPEA2, reproducibility,
// n_jobs independence, JSON round trip, unit checks of SC helpers, classification.
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <filesystem>

#include "suprb/json.hpp"
#include "suprb/scaling.hpp"
#include "suprb/suprb.hpp"

#ifndef SUPRB_TEST_DATA_DIR
#define SUPRB_TEST_DATA_DIR "tests/data"
#endif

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

/// Higdon & Gramacy–like 1D problem with X in [-1, 1] and a raw target; callers
/// standardise y with a scaler fitted on the training set (see test_quality).
void make_data(size_t n, uint64_t seed, Matrix& X, Vector& y) {
    Rng rng(seed);
    X = Matrix(n, 1);
    y.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        const double x = rng.uniform(-1.0, 1.0);
        X(i, 0) = x;
        y[i] = x < 0 ? std::sin(3.14159 * x) : 0.5 * x * x - 0.3 + rng.normal(0.0, 0.05);
    }
}

double mse(const Vector& a, const Vector& b) { return mean_squared_error(a, b); }

SupRB make_model(bool ns, bool spea2, uint64_t seed, int n_jobs) {
    std::shared_ptr<rd::RuleDiscovery> rd_;
    if (ns) rd_ = std::make_shared<rd::NoveltySearch>(4, 8, 40, 10, 4);
    else rd_ = std::make_shared<rd::ES1xLambda>(200, 10, '&', 20);
    std::shared_ptr<sc::SolutionComposition> sc_;
    if (spea2) sc_ = std::make_shared<sc::StrengthParetoEvolutionaryAlgorithm2>(16, 16, 16);
    else sc_ = std::make_shared<sc::GeneticAlgorithm>(16, 16);
    SupRB m(rd_, sc_);
    m.n_iter = 12;
    m.n_rules = 4;
    m.n_initial_rules = 4;
    m.random_state = seed;
    m.verbose = 0;
    m.n_jobs = n_jobs;
    m.rethrow_errors = true;
    return m;
}

/// FNV-1a over the raw bits of a double sequence.
uint64_t fingerprint(const Vector& v, uint64_t h = 0xcbf29ce484222325ULL) {
    for (double d : v) {
        uint64_t bits;
        std::memcpy(&bits, &d, sizeof bits);
        for (int i = 0; i < 8; ++i) {
            h ^= (bits >> (8 * i)) & 0xFF;
            h *= 0x100000001b3ULL;
        }
    }
    return h;
}

/// Golden values that must be identical on every platform and compiler
/// (Linux/GCC, Windows/MSVC, macOS/Clang). A mismatch means some floating-point
/// or RNG path became platform-dependent. Data uses only basic arithmetic, so
/// no libm function enters the inputs.
void test_cross_platform_fingerprint() {
    Rng rng(2024);
    Vector draws;
    for (int i = 0; i < 1000; ++i) {
        draws.push_back(rng.random());
        draws.push_back(rng.normal(0.5, 2.0));
        draws.push_back(rng.halfnormal(0.3));
        draws.push_back(static_cast<double>(rng.integers(1 + static_cast<uint64_t>(i) * 7919)));
    }
    for (double x : {1e-300, 0.1, 0.5, 1.0, 2.5, 10.0, 700.0}) {
        draws.push_back(pmath::log(x));
        draws.push_back(pmath::exp(-x));
        draws.push_back(pmath::log1p(x / 1000.0));
        draws.push_back(pmath::lgamma(x));
    }
    const uint64_t rng_fp = fingerprint(draws);

    Rng data_rng(7);
    Matrix X(300, 2);
    Vector y(300);
    for (size_t i = 0; i < X.rows; ++i) {
        const double a = data_rng.uniform(-1.0, 1.0), b = data_rng.uniform(-1.0, 1.0);
        X(i, 0) = a;
        X(i, 1) = b;
        y[i] = a * a * a - a + 0.5 * b * b + data_rng.normal(0.0, 0.05);
    }
    y = scaling::StandardScaler().fit_transform(y);  // X is already in [-1, 1]
    uint64_t model_fp = 0xcbf29ce484222325ULL;
    for (bool ns : {false, true})
        for (bool spea2 : {false, true}) {
            SupRB m = make_model(ns, spea2, 11, 1);
            if (spea2)  // NS+SPEA2 also covers the beta/lgamma path of paper_density
                std::dynamic_pointer_cast<sc::spea2::EnvironmentalArchive>(m.solution_composition->archive)
                    ->paper_density = ns;
            m.fit(X, y);
            model_fp = fingerprint(m.predict(X), model_fp);
            model_fp = fingerprint({static_cast<double>(m.elitist().complexity)}, model_fp);
        }
    std::printf("fingerprints: rng=%016llx model=%016llx\n", static_cast<unsigned long long>(rng_fp),
                static_cast<unsigned long long>(model_fp));
    CHECK(rng_fp == 0x4bcd4ea3afd403c4ULL);
    CHECK(model_fp == 0x2574df68f1e0db7eULL);
}

void test_helpers() {
    // dominance / sorting / crowding
    std::vector<Vector> pts{{0.1, 0.9}, {0.5, 0.5}, {0.9, 0.1}, {0.6, 0.6}, {1.0, 1.0}};
    const auto ranks = sc::fast_non_dominated_sort(pts);
    CHECK(ranks[0] == 0 && ranks[1] == 0 && ranks[2] == 0 && ranks[3] == 1 && ranks[4] == 2);
    const auto cd = sc::crowding_distances(pts, ranks);
    CHECK(std::isinf(cd[0]) && std::isinf(cd[2]) && std::abs(cd[1] - 2.0) < 1e-12);

    // SPEA2 raw fitness: (0.6,0.6) dominated by (0.5,0.5) whose strength is 2.
    const auto raw = sc::spea2::raw_internal_fitness(pts);
    CHECK(raw[0] == 0 && raw[1] == 0 && raw[2] == 0 && raw[3] == 2.0);
    CHECK(raw[4] == 1 + 2 + 1 + 1);  // dominated by all four; strengths 1,2,1,1

    // hypervolume of a single point (0.5, 0.5) w.r.t. (1, 1) is 0.25
    Solution s;
    s.objectives = {0.5, 0.5};
    CHECK(std::abs(sc::hypervolume({&s}, {1.0, 1.0}) - 0.25) < 1e-12);
    Solution s2;
    s2.objectives = {0.2, 0.8};
    CHECK(std::abs(sc::hypervolume({&s, &s2}, {1.0, 1.0}) - (0.25 + 0.3 * 0.2)) < 1e-12);

    // GA NPoint with n = len keeps the A[:i] + B[i:] semantics
    Pool pool(4);
    Solution A({1, 1, 1, 1}, &pool, nullptr, nullptr), B({0, 0, 0, 0}, &pool, nullptr, nullptr);
    Rng rng(1);
    sc::ga::NPoint np(1);
    for (int t = 0; t < 20; ++t) {
        const auto c = np.crossover(A, B, rng);
        size_t ones = 0;
        for (auto g : c.genome) ones += g;
        CHECK(c.genome.size() == 4);
        // a single cut yields a prefix of ones
        bool seen_zero = false, ok = true;
        for (auto g : c.genome) {
            if (!g) seen_zero = true;
            else if (seen_zero) ok = false;
        }
        CHECK(ok);
        (void)ones;
    }
}

void test_combination(bool ns, bool spea2, const Matrix& X, const Vector& y, const Matrix& Xt, const Vector& yt) {
    const std::string name = std::string(ns ? "NS" : "ES") + " + " + (spea2 ? "SPEA2" : "GA");
    SupRB m = make_model(ns, spea2, 42, 1);
    m.fit(X, y);
    CHECK(m.is_fitted() && !m.is_error());
    const Vector p = m.predict(Xt);
    const double test_mse = mse(yt, p);
    const double base = mse(yt, Vector(yt.size(), 0.0));
    std::printf("%-12s pool=%3zu complexity=%3zu train_err=%.4f test_mse=%.4f (zero model %.4f)\n", name.c_str(),
                m.pool().size(), m.elitist().complexity, m.elitist().error, test_mse, base);
    CHECK(test_mse < base);

    // reproducibility and independence of n_jobs
    SupRB m2 = make_model(ns, spea2, 42, 4);
    m2.fit(X, y);
    const Vector p2 = m2.predict(Xt);
    CHECK(p2 == p);
    CHECK(m2.elitist().genome == m.elitist().genome);

    // a different seed gives a different model (overwhelmingly likely)
    SupRB m3 = make_model(ns, spea2, 7, 1);
    m3.fit(X, y);
    CHECK(m3.predict(Xt) != p);

    // refitting the same object is reproducible as well
    m.fit(X, y);
    CHECK(m.predict(Xt) == p);

    // JSON round trip
    const std::string file =
        (std::filesystem::temp_directory_path() /
         ("suprb_" + std::string(ns ? "ns" : "es") + (spea2 ? "_spea2" : "_ga") + ".json"))
            .string();
    const JsonValue doc = json::dump(m, file);
    const auto loaded = json::load(file);
    const Vector pl = loaded.predict(Xt);
    double max_diff = 0;
    for (size_t i = 0; i < pl.size(); ++i) max_diff = std::max(max_diff, std::abs(pl[i] - p[i]));
    CHECK(max_diff < 1e-12);
    CHECK(static_cast<size_t>(loaded.elitist_complexity) == m.elitist().complexity);
    CHECK(loaded.pool.size() == m.elitist().complexity);
    CHECK(doc.at("config").contains("solution_composition__init__mixing__experience_weight"));
}

void test_edge_cases(const Matrix& X, const Vector& y) {
    // n_iter = 0 -> empty solution; predictions are zeros
    {
        SupRB m = make_model(false, false, 1, 1);
        m.n_iter = 0;
        m.n_initial_rules = 0;
        m.fit(X, y);
        CHECK(m.is_fitted());
        const auto p = m.predict(X);
        CHECK(p == Vector(X.rows, 0.0));
    }
    // error handling: RouletteWheel with negative PseudoBIC fitness throws -> graceful exit
    {
        auto init = std::make_shared<RandomInit>(nullptr, std::make_shared<PseudoBIC>());
        auto ga = std::make_shared<sc::GeneticAlgorithm>(4, 8, 0.17, std::make_shared<sc::ga::BitFlips>(),
                                                         std::make_shared<sc::ga::NPoint>(3),
                                                         std::make_shared<sc::ga::RouletteWheel>(), init);
        SupRB m(std::make_shared<rd::ES1xLambda>(50, 10, ',', 10), ga);
        m.n_iter = 3;
        m.random_state = 3;
        m.verbose = 0;
        m.fit(X, y);  // either works (all fitness positive) or exits gracefully
        CHECK(m.is_fitted());
        if (m.is_error()) CHECK(m.predict(X) == Vector(X.rows, 0.0));
    }
    // all GA selections run
    for (int sel = 0; sel < 4; ++sel) {
        std::shared_ptr<sc::ga::SolutionSelection> s;
        if (sel == 0) s = std::make_shared<sc::ga::Tournament>();
        if (sel == 1) s = std::make_shared<sc::ga::LinearRank>();
        if (sel == 2) s = std::make_shared<sc::ga::RandomSelection>();
        if (sel == 3) s = std::make_shared<sc::ga::RouletteWheel>();
        auto ga = std::make_shared<sc::GeneticAlgorithm>(8, 9 /* odd */, 0.17, std::make_shared<sc::ga::BitFlips>(),
                                                         std::make_shared<sc::ga::Uniform>(), s);
        SupRB m(std::make_shared<rd::ES1xLambda>(50, 10, '+', 10), ga);
        m.n_iter = 4;
        m.random_state = 5;
        m.verbose = 0;
        m.rethrow_errors = true;
        m.fit(X, y);
        CHECK(!m.is_error());
    }
    // SPEA2 variants: uniform crossover, diversity sampler, paper density, early stopping
    {
        auto spea = std::make_shared<sc::StrengthParetoEvolutionaryAlgorithm2>(
            32, 15, 8, std::make_shared<sc::spea2::BitFlips>(0.05), std::make_shared<sc::spea2::Uniform>(0.9),
            std::make_shared<sc::spea2::BinaryTournament>(), std::make_shared<sc::DiversitySolutionSampler>(), 2,
            std::make_shared<RandomInit>(nullptr, std::make_shared<NormalizedMOSolutionFitness>()), true, 3, 0.0);
        std::static_pointer_cast<sc::spea2::EnvironmentalArchive>(spea->archive)->paper_density = true;
        SupRB m(std::make_shared<rd::ES1xLambda>(50, 10, '&', 10), spea);
        m.n_iter = 4;
        m.random_state = 9;
        m.verbose = 0;
        m.rethrow_errors = true;
        m.fit(X, y);
        CHECK(!m.is_error());
        CHECK(spea->archive->population.size() <= 8);
    }
    // SupRB-level early stopping
    {
        SupRB m = make_model(false, false, 11, 1);
        m.n_iter = 40;
        m.early_stopping_patience = 2;
        m.early_stopping_delta = 1e9;  // nothing counts as an improvement
        size_t iterations = 0;
        m.on_iteration = [&](const SupRB&, size_t) { ++iterations; };
        m.fit(X, y);
        CHECK(iterations == 2);
    }
}
/// predict(X, &report): out-of-bounds and unmatched samples are reported
/// independently, identically for SupRB and the JSON-loaded model.
void test_prediction_report(const Matrix& X, const Vector& y) {
    SupRB m = make_model(false, false, 21, 1);
    m.n_iter = 3;  // few rules: some gaps between them
    m.print_warnings = false;
    m.fit(X, y);
    const auto rules = m.elitist().subpopulation();
    const double lo = m.input_space().lower[0], hi = m.input_space().upper[0];

    Matrix Xq(203, 1);
    for (size_t i = 0; i < 200; ++i) Xq(i, 0) = lo + (hi - lo) * static_cast<double>(i) / 199.0;
    Xq(200, 0) = hi + 0.5;
    Xq(201, 0) = lo - 1e-9;  // within the default tolerance: not reported, matched clamped
    Xq(202, 0) = std::nan("");
    PredictionReport rep;
    const Vector p = m.predict(Xq, &rep);

    CHECK(rep.n_samples == Xq.rows);
    CHECK((rep.out_of_bounds == std::vector<uint32_t>{200, 202}));
    CHECK(rep.out_of_bounds_per_feature == std::vector<size_t>{2});
    CHECK(rep.unknown_category.empty());
    std::vector<uint32_t> expected;
    for (size_t i = 0; i < Xq.rows; ++i) {
        bool any = false;
        double x = Xq(i, 0);
        if (i == 201) x = lo;  // clamped for matching
        for (const Rule* r : rules) any |= r->matches(&x);
        if (i == 200 || i == 202 || !any) expected.push_back(static_cast<uint32_t>(i));
    }
    CHECK(rep.unmatched == expected);
    for (uint32_t i : rep.unmatched) CHECK(p[i] == 0.0);
    CHECK(rep.summary().find("2 of 203 samples (1.0%) are outside the training input space") != std::string::npos);

    // Without a report the predictions are the same.
    CHECK(m.predict(Xq) == p);

    const auto loaded = json::load_from_string(json::dump(m, "").dump());
    PredictionReport rep2;
    auto quiet = loaded;
    quiet.print_warnings = false;
    CHECK(quiet.predict(Xq, &rep2) == p);
    CHECK(rep2.unmatched == rep.unmatched && rep2.out_of_bounds == rep.out_of_bounds);

    PredictionReport none;
    m.predict(X, &none);
    CHECK(none.out_of_bounds.empty());  // the training data defines the input space
    CHECK(PredictionReport{}.summary().empty());
}

/// default_rule: fitted once on all training data, used for every unmatched
/// sample in SC (error) and predict, exported to JSON only if not Zero.
void test_default_rule(const Matrix& X, const Vector& y) {
    // make_default_rule: constant and ridge variants
    const auto space = std::make_shared<const Bounds>(estimate_bounds(X));
    const auto zero = make_default_rule(DefaultRule::Zero, X, y, nullptr, space, 0.01);
    const auto mean = make_default_rule(DefaultRule::Mean, X, y, nullptr, space, 0.01);
    const auto lin = make_default_rule(DefaultRule::Linear, X, y, nullptr, space, 0.01);
    double y_mean = 0.0;
    for (double v : y) y_mean += v / static_cast<double>(y.size());
    CHECK(zero->model.intercept == 0.0 && zero->pred == Vector(X.rows, 0.0) && zero->match_idx.size() == X.rows);
    CHECK(std::abs(mean->model.intercept - y_mean) < 1e-12 && mean->experience == static_cast<double>(X.rows));
    Ridge ref(0.01);
    std::vector<uint32_t> all(X.rows);
    for (size_t i = 0; i < X.rows; ++i) all[i] = static_cast<uint32_t>(i);
    ref.fit(X, y, all);
    CHECK(std::abs(lin->model.coef[0] - ref.coef[0]) < 1e-12 && std::abs(lin->model.intercept - ref.intercept) < 1e-12);
    CHECK(lin->match_idx.size() == X.rows && lin->pred.size() == X.rows);
    CHECK(to_string(default_rule_from_string("linear")) == "linear");
    bool threw = false;
    try {
        default_rule_from_string("median");
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    for (DefaultRule kind : {DefaultRule::Zero, DefaultRule::Mean, DefaultRule::Linear}) {
        SupRB m = make_model(false, false, 21, 1);
        m.n_iter = 3;
        m.print_warnings = false;
        m.default_rule = kind;
        m.fit(X, y);
        const Rule* d = m.default_rule_model();
        CHECK(d != nullptr);
        // unmatched training samples get the default rule's prediction; the SC error includes them
        PredictionReport rep;
        const Vector p = m.predict(X, &rep);
        for (uint32_t i : rep.unmatched) CHECK(p[i] == d->predict_row(X.row(i)));
        CHECK(std::abs(m.elitist().error - std::max(mse(y, p), 1e-4)) < 1e-12);
        CHECK(m.elitist().complexity == m.elitist().subpopulation().size());  // the default rule is not counted
        if (!rep.unmatched.empty()) {
            CHECK(!m.messages().empty() &&
                  m.messages().back().text.find("predicted by the default rule ('" + to_string(kind) + "')") !=
                      std::string::npos);
        }
        // JSON: config entry and rule only for non-zero defaults; predictions identical after loading
        const JsonValue doc = json::dump(m, "");
        CHECK(doc.contains("default_rule") == (kind != DefaultRule::Zero));
        CHECK(doc.at("config").contains("default_rule") == (kind != DefaultRule::Zero));
        auto loaded = json::load_from_string(doc.dump());
        loaded.print_warnings = false;
        Matrix Xq(50, 1);
        for (size_t i = 0; i < Xq.rows; ++i) Xq(i, 0) = -1.2 + 2.4 * static_cast<double>(i) / 49.0;
        CHECK(loaded.predict(Xq) == m.predict(Xq));
    }

    // A linear default can replace rules: on a linear target SC needs (almost) none.
    Vector y_lin(X.rows);
    for (size_t i = 0; i < X.rows; ++i) y_lin[i] = 0.9 * X(i, 0);
    SupRB a = make_model(false, false, 5, 1), b = make_model(false, false, 5, 1);
    b.default_rule = DefaultRule::Linear;
    a.fit(X, y_lin);
    b.fit(X, y_lin);
    CHECK(b.elitist().complexity <= a.elitist().complexity);
    CHECK(b.elitist().error <= a.elitist().error);
}

std::vector<std::vector<double>> read_csv_rows(const std::string& path) {
    std::ifstream f(path);
    std::vector<std::vector<double>> rows;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::vector<double> r;
        std::stringstream ss(line);
        std::string cell;
        while (std::getline(ss, cell, ',')) r.push_back(std::stod(cell));
        rows.push_back(std::move(r));
    }
    return rows;
}

/// A model fitted and dumped by the Python reference (suprb.json.dump) must be
/// loadable here and must reproduce Python's predictions to machine precision.
/// oob_tolerance / out_of_bounds: near samples are matched clamped, far samples
/// follow the policy; all three policies survive a JSON round trip.
void test_out_of_bounds(const Matrix& X, const Vector& y) {
    SupRB m = make_model(false, false, 31, 1);
    m.n_iter = 5;
    m.default_rule = DefaultRule::Mean;
    m.print_warnings = false;
    m.fit(X, y);
    const double lo = m.input_space().lower[0], hi = m.input_space().upper[0], range = hi - lo;
    const double mean = m.default_rule_model()->model.intercept;
    const auto rules = m.elitist().subpopulation();
    // Mixing of the rules that match x_match, evaluated at x_eval (default rule if none).
    auto mix = [&](double x_match, double x_eval) {
        double num = 0.0, den = 0.0;
        for (const Rule* r : rules) {
            if (!r->matches(&x_match)) continue;
            const double tau = r->experience / r->error;
            num += tau * r->predict_row(&x_eval);
            den += tau;
        }
        return den > 0.0 ? num / den : mean;
    };
    Matrix Xq(4, 1);
    Xq(0, 0) = hi + 0.004 * range;  // near: within the default tolerance (0.5%)
    Xq(1, 0) = lo - 0.004 * range;
    Xq(2, 0) = hi + 0.5 * range;    // far
    Xq(3, 0) = lo - 0.5 * range;
    const double near_hi = mix(hi, Xq(0, 0)), near_lo = mix(lo, Xq(1, 0));
    auto close = [](double a, double b) { return std::abs(a - b) <= 1e-12 * std::max(1.0, std::abs(b)); };

    for (OutOfBounds mode : {OutOfBounds::Default, OutOfBounds::Clamp, OutOfBounds::Extrapolate}) {
        m.out_of_bounds = mode;
        PredictionReport rep;
        const Vector p = m.predict(Xq, &rep);
        CHECK((rep.out_of_bounds == std::vector<uint32_t>{2, 3}));
        CHECK(close(p[0], near_hi) && close(p[1], near_lo));
        double far_hi = mean, far_lo = mean;  // Default
        if (mode == OutOfBounds::Clamp) far_hi = mix(hi, hi), far_lo = mix(lo, lo);
        if (mode == OutOfBounds::Extrapolate) far_hi = mix(hi, Xq(2, 0)), far_lo = mix(lo, Xq(3, 0));
        CHECK(close(p[2], far_hi) && close(p[3], far_lo));

        const auto loaded = json::load_from_string(json::dump(m, "").dump());
        CHECK(loaded.bounds_policy.mode == mode && loaded.bounds_policy.tolerance == m.oob_tolerance);
        const Vector pl = loaded.predict(Xq);
        for (size_t i = 0; i < Xq.rows; ++i) CHECK(close(pl[i], p[i]));
    }

    // tolerance 0: the near samples are out of bounds as well (unmatched with Default)
    m.out_of_bounds = OutOfBounds::Default;
    m.oob_tolerance = 0.0;
    PredictionReport rep;
    const Vector p = m.predict(Xq, &rep);
    CHECK((rep.out_of_bounds == std::vector<uint32_t>{0, 1, 2, 3}));
    CHECK((rep.unmatched == std::vector<uint32_t>{0, 1, 2, 3}));
    for (double v : p) CHECK(v == mean);
    // ... but floating-point noise at the boundary is still absorbed
    Matrix Xb(1, 1);
    Xb(0, 0) = std::nextafter(hi, 2 * std::abs(hi) + 1.0);
    m.predict(Xb, &rep);
    CHECK(rep.out_of_bounds.empty());
    // non-default settings are written to the config; invalid tolerances are rejected
    m.oob_tolerance = 0.01;
    const JsonValue doc = json::dump(m, "");
    CHECK(doc.at("config").contains("oob_tolerance") && !doc.at("config").contains("out_of_bounds"));
    m.oob_tolerance = -0.1;
    bool threw = false;
    try { m.predict(Xq); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { m.fit(X, y); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

void test_python_interop() {
    const std::string dir = SUPRB_TEST_DATA_DIR;
    const auto Xrows = read_csv_rows(dir + "/python_X.csv");
    const auto prow = read_csv_rows(dir + "/python_pred.csv");
    CHECK(!Xrows.empty() && Xrows.size() == prow.size());
    if (Xrows.empty() || Xrows.size() != prow.size()) {
        std::cerr << "python fixture not found in " << dir << "\n";
        return;
    }
    auto model = json::load(dir + "/python_model.json");
    // Some fixture rows lie slightly outside the input space; the reference never matches them.
    model.bounds_policy.tolerance = 0.0;
    const Vector pred = model.predict(Matrix::from_rows(Xrows));
    double maxdiff = 0;
    for (size_t i = 0; i < pred.size(); ++i) maxdiff = std::max(maxdiff, std::abs(pred[i] - prow[i][0]));
    CHECK(maxdiff < 1e-12);
}

/// Imbalanced 3-class problem on [-1, 1]^2 (class 2 is a small corner, ~8%).
void make_class_data(size_t n, uint64_t seed, Matrix& X, Vector& y) {
    Rng rng(seed);
    X = Matrix(n, 2);
    y.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        const double a = rng.uniform(-1.0, 1.0), b = rng.uniform(-1.0, 1.0);
        X(i, 0) = a;
        X(i, 1) = b;
        y[i] = (a > 0.6 && b > 0.3) ? 2.0 : (a + b > 0.0 ? 1.0 : 0.0);
    }
}

void test_classification() {
    // ---- metrics
    {
        const Vector yt{0, 0, 0, 1, 2, 2}, yp{0, 0, 1, 1, 2, 0};
        CHECK(std::abs(balanced_accuracy(yt, yp, 3) - (2.0 / 3 + 1.0 + 0.5) / 3) < 1e-15);
        CHECK(std::abs(balanced_accuracy({0, 0, 2}, {0, 1, 2}, 4) - (0.5 + 1.0) / 2) < 1e-15);  // absent classes skipped
        Matrix P(2, 2);
        P(0, 0) = 0.75, P(0, 1) = 0.25, P(1, 0) = 0.5, P(1, 1) = 0.5;
        CHECK(std::abs(brier_score({0, 1}, P) - (2 * 0.0625 + 2 * 0.25) / 2) < 1e-15);
        CHECK(argmax_rows(P) == (Vector{0, 0}));  // tie: smallest code
    }

    Matrix X, Xt;
    Vector y, yt;
    make_class_data(600, 1, X, y);
    make_class_data(300, 2, Xt, yt);

    // ---- rule: class frequencies and Brier score
    {
        Bounds b(2);
        b.lower = {-1, -1};
        b.upper = {0, 0};
        auto in = std::make_shared<const Bounds>(estimate_bounds(X));
        Rule r(b, in, Ridge(), std::make_shared<PseudoAccuracy>());
        r.n_classes = 3;
        r.fit(X, y);
        Vector freq(3, 0.0);
        for (uint32_t i : r.match_idx) freq[static_cast<size_t>(y[i])] += 1.0;
        double sq = 0.0, brier = 0.0;
        for (double& f : freq) f /= static_cast<double>(r.match_idx.size()), sq += f * f;
        for (uint32_t i : r.match_idx)
            for (size_t k = 0; k < 3; ++k) brier += std::pow(freq[k] - (y[i] == k ? 1.0 : 0.0), 2);
        brier /= static_cast<double>(r.match_idx.size());
        CHECK(r.proba.size() == 3 && std::abs(r.proba[0] - freq[0]) < 1e-15 && std::abs(r.proba[2] - freq[2]) < 1e-15);
        CHECK(std::abs(r.error - std::max(brier, 1e-4)) < 1e-12 && std::abs(r.error - std::max(1 - sq, 1e-4)) < 1e-12);
        CHECK(r.pred.empty());
        CHECK(rd::Variance()(r, X, y));  // beats uniform probabilities
    }

    for (bool spea2 : {false, true}) {
        SupRB m = make_model(false, spea2, 7, 1);
        m.task = Task::classification();
        m.default_rule = DefaultRule::Mean;
        m.fit(X, y);
        CHECK(m.fitted_task().is_classification() && m.fitted_task().n_classes == 3);

        // SC error: 1 - balanced accuracy of the elitist on the training data
        const Vector p = m.predict(X);
        const double ba = balanced_accuracy(y, p, 3);
        CHECK(std::abs(m.elitist().error - std::max(1.0 - ba, 1e-4)) < 1e-12);
        // history: balanced accuracy of the elitist of that iteration (SPEA2 samples its
        // elitist from the Pareto front on every call, so compare within the record)
        CHECK(std::abs(m.history().back().training_score - (1.0 - m.history().back().error)) < 1e-12);
        CHECK(ba > 0.8);
        CHECK(balanced_accuracy(yt, m.predict(Xt), 3) > 0.75);

        // probabilities: rows sum to 1, predict = argmax
        const Matrix P = m.predict_proba(Xt);
        CHECK(P.rows == Xt.rows && P.cols == 3);
        double worst = 0.0;
        for (size_t i = 0; i < P.rows; ++i) {
            double s = 0.0;
            for (size_t k = 0; k < 3; ++k) s += P(i, k);
            worst = std::max(worst, std::abs(s - 1.0));
        }
        CHECK(worst < 1e-12);
        CHECK(argmax_rows(P) == m.predict(Xt));

        // default rule: training class frequencies for unmatched samples
        const Rule* d = m.default_rule_model();
        CHECK(d && d->proba.size() == 3);
        double n2 = 0.0;
        for (double v : y) n2 += v == 2.0;
        CHECK(std::abs(d->proba[2] - n2 / static_cast<double>(y.size())) < 1e-15);
        Matrix far(1, 2, 5.0);  // far outside: default rule (out_of_bounds = default)
        PredictionReport rep;
        m.print_warnings = false;
        const Matrix Pf = m.predict_proba(far, &rep);
        CHECK(rep.unmatched.size() == 1 && Pf(0, 2) == d->proba[2] && Pf(0, 0) == d->proba[0]);

        // JSON round trip
        const JsonValue doc = json::dump(m, "");
        CHECK(doc.contains("task") && doc.at("task").at("n_classes").as_int() == 3);
        auto L = json::load_from_string(doc.dump());
        L.print_warnings = false;
        CHECK(L.task.is_classification() && L.task.n_classes == 3);
        CHECK(L.predict(Xt) == m.predict(Xt));
        const Matrix PL = L.predict_proba(Xt);
        CHECK(PL.data == P.data);
    }

    // zero default for classification: uniform probabilities (also when absent from JSON)
    {
        SupRB m = make_model(false, false, 7, 1);
        m.task = Task::classification(4);  // class 3 never occurs
        m.print_warnings = false;
        m.fit(X, y);
        CHECK(m.fitted_task().n_classes == 4 && m.default_rule_model()->proba == Vector(4, 0.25));
        const JsonValue doc = json::dump(m, "");
        CHECK(!doc.contains("default_rule"));
        auto L = json::load_from_string(doc.dump());
        L.print_warnings = false;
        const Matrix Pf = L.predict_proba(Matrix(1, 2, 5.0));
        CHECK(Pf.data == Vector(4, 0.25));
    }

    // validation
    auto throws = [&](auto&& configure, const Vector& yy) {
        SupRB m = make_model(false, false, 7, 1);
        m.task = Task::classification();
        configure(m);
        try {
            m.fit(X, yy);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    CHECK(throws([](SupRB& m) { m.default_rule = DefaultRule::Linear; }, y));
    CHECK(throws([](SupRB& m) { m.task.n_classes = 2; }, y));  // code 2 out of range
    Vector bad = y;
    bad[3] = 0.5;
    CHECK(throws([](SupRB&) {}, bad));
    CHECK(throws([](SupRB&) {}, Vector(y.size(), 0.0)));  // a single class

    // regression models do not write a task and refuse predict_proba
    SupRB reg = make_model(false, false, 7, 1);
    reg.fit(X, y);
    CHECK(!json::dump(reg, "").contains("task"));
    bool refused = false;
    try {
        reg.predict_proba(X);
    } catch (const std::logic_error&) {
        refused = true;
    }
    CHECK(refused);
}
}  // namespace

int main() {
    Matrix X, Xt;
    Vector y, yt;
    make_data(400, 123, X, y);
    make_data(200, 456, Xt, yt);
    scaling::StandardScaler y_scaler;  // fitted on the training target only
    y = y_scaler.fit_transform(y);
    yt = y_scaler.transform(yt);

    test_helpers();
    test_cross_platform_fingerprint();
    for (bool ns : {false, true})
        for (bool spea2 : {false, true}) test_combination(ns, spea2, X, y, Xt, yt);
    test_edge_cases(X, y);
    test_prediction_report(X, y);
    test_default_rule(X, y);
    test_out_of_bounds(X, y);
    test_python_interop();
    test_classification();

    if (failures) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "All checks passed.\n";
    return 0;
}
