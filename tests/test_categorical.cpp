// SupRB C++ — tests of categorical features: category masks, feature schema,
// mixed matching, one-hot local models, categorical mutations, crossover,
// unknown categories, validation, JSON round trip and an end-to-end benefit check.
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>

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

/// x0 numeric in [-1, 1], x1 categorical with 12 categories. Even and odd
/// codes follow two different regimes: with ordinal codes an interval rule
/// can cover only one category of a regime, a category-set rule all six.
void make_mixed(size_t n, uint64_t seed, Matrix& X, Vector& y) {
    Rng rng(seed);
    X = Matrix(n, 2);
    y.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        const double x0 = rng.uniform(-1.0, 1.0);
        const auto c = static_cast<uint32_t>(rng.integers(12));
        X(i, 0) = x0;
        X(i, 1) = c;
        const bool a = (c % 2 == 0);
        y[i] = a ? 1.0 + 0.8 * x0 : -1.0 - 0.8 * x0;
        y[i] += rng.normal(0.0, 0.02);
    }
}

double mse(const Vector& a, const Vector& b) { return mean_squared_error(a, b); }

std::shared_ptr<rd::ES1xLambda> small_es() { return std::make_shared<rd::ES1xLambda>(300, 20, '&', 30); }

SupRB small_model(bool categorical, uint64_t seed = 3) {
    SupRB m(small_es(), std::make_shared<sc::GeneticAlgorithm>(32));
    m.n_iter = 12;
    m.n_rules = 4;
    m.verbose = 0;
    m.random_state = seed;
    if (categorical) m.categorical_features = {1};
    return m;
}

// ---------------------------------------------------------------- masks / schema
void test_mask_and_schema() {
    CategoryMask m(70);
    CHECK(m.none() && m.count() == 0 && m.words.size() == 2);
    m.set(0);
    m.set(69);
    CHECK(m.test(0) && m.test(69) && !m.test(1) && m.count() == 2);
    m.flip(69);
    CHECK(!m.test(69));
    m.set_all();
    CHECK(m.all() && m.count() == 70);  // the unused high bits of the last word stay 0
    m.reset(5);
    CHECK(!m.all() && m.count() == 69 && m.members().size() == 69);
    CHECK(CategoryMask(3, true) == CategoryMask(3, true) && CategoryMask(3, true) != CategoryMask(3));

    const FeatureSchema s(4, {3, 1}, {5, 2});
    CHECK(s.numeric == (std::vector<size_t>{0, 2}));
    CHECK(s.position[3] == 0 && s.position[1] == 1 && !s.is_categorical(0));
    CHECK(s.code(0, 4.0) == 4 && s.code(0, 5.0) == -1 && s.code(0, -1.0) == -1 && s.code(0, 1.5) == -1 &&
          s.code(0, std::nan("")) == -1);
    Bounds b(4);
    b.lower = {0, 0, -1, 0};
    b.upper = {2, 1, 1, 4};
    CHECK(s.numeric_volume(b) == 4.0 && space_volume(b, &s) == 4.0 && space_volume(b, nullptr) == 16.0);

    CHECK_THROWS(FeatureSchema(2, {2}, {3}), std::invalid_argument);
    CHECK_THROWS(FeatureSchema(2, {1, 1}, {3, 3}), std::invalid_argument);
    CHECK_THROWS(FeatureSchema(2, {1}, {0}), std::invalid_argument);
    CHECK_THROWS(FeatureSchema(2, {1}, {3, 4}), std::invalid_argument);
    CHECK(unknown_category_from_string("nomatch") == UnknownCategory::NoMatch);
    CHECK_THROWS(unknown_category_from_string("ignore"), std::invalid_argument);
}

// ---------------------------------------------------------------- matching / local model
Rule mixed_rule(const SchemaPtr& s, std::vector<uint32_t> admitted) {
    Bounds b(2);
    b.lower = {-0.5, 0};
    b.upper = {0.5, 5};
    Rule r(b, std::make_shared<const Bounds>(b), Ridge(1e-8), std::make_shared<VolumeWu>());
    r.schema = s;
    CategoryMask m(s->cardinality[0]);
    for (uint32_t c : admitted) m.set(c);
    r.categories = {m};
    return r;
}

void test_matching_and_model() {
    auto dc = std::make_shared<const FeatureSchema>(2, std::vector<size_t>{1}, std::vector<uint32_t>{6});
    auto nm = std::make_shared<const FeatureSchema>(2, std::vector<size_t>{1}, std::vector<uint32_t>{6},
                                                    UnknownCategory::NoMatch);
    Rule r = mixed_rule(dc, {0, 2, 5});
    Rule fixed = r;
    fixed.bounds.lower[0] = fixed.bounds.upper[0] = 0.0;
    fixed.input_space = std::make_shared<Bounds>(fixed.bounds);
    CHECK(fixed.space_volume() == 1 && fixed.volume() == 0.5 && fixed.volume_share() == 0.5);
    fixed.bounds.lower[0] = fixed.bounds.upper[0] = 1.0;
    CHECK(fixed.volume_share() == 0.0);
    const double in[2] = {0.1, 2}, wrong_cat[2] = {0.1, 1}, out_num[2] = {0.9, 2}, unknown[2] = {0.1, 7},
                 nan_cat[2] = {0.1, std::nan("")};
    CHECK(r.matches(in) && !r.matches(wrong_cat) && !r.matches(out_num));
    CHECK(!r.matches(unknown) && !r.matches(nan_cat));  // mask is not full
    Rule full = mixed_rule(dc, {0, 1, 2, 3, 4, 5});
    CHECK(full.matches(unknown) && full.matches(nan_cat));  // dontcare: full mask admits unknown
    Rule full_nm = mixed_rule(nm, {0, 1, 2, 3, 4, 5});
    CHECK(!full_nm.matches(unknown) && full_nm.matches(in));  // nomatch
    // Volume: numeric width 1 (of 1 in the rule's input space [-0.5, 0.5]) times 3/6.
    CHECK(std::abs(r.volume() - 0.5) < 1e-15 && r.space_volume() == 1.0);

    // One-hot local model: y = 2 x0 + effect[c] is reproduced (almost) exactly.
    const double effect[6] = {0.3, 9.0, -0.7, 9.0, 9.0, 1.1};
    Matrix X(120, 2);
    Vector y(120);
    Rng rng(5);
    for (size_t i = 0; i < X.rows; ++i) {
        X(i, 0) = rng.uniform(-0.5, 0.5);
        X(i, 1) = static_cast<double>(rng.integers(6));
        y[i] = 2.0 * X(i, 0) + effect[static_cast<int>(X(i, 1))];
    }
    r.fit(X, y);
    CHECK(r.is_fitted && r.error <= 1e-4 + 1e-12);
    CHECK(r.model.coef.size() == 2 && r.model.coef[1] == 0.0 && std::abs(r.model.coef[0] - 2.0) < 1e-6);
    CHECK(r.category_coef.size() == 1 && r.category_coef[0].size() == 6);
    CHECK(r.category_coef[0][1] == 0.0 && r.category_coef[0][3] == 0.0);  // not admitted
    for (uint32_t c : {0u, 2u, 5u}) {
        const double x[2] = {0.2, static_cast<double>(c)};
        CHECK(std::abs(r.predict_row(x) - (0.4 + effect[c])) < 1e-6);
    }
    CHECK(std::isfinite(full.fit(X, y).predict_row(nan_cat)));  // unknown: no one-hot contribution, no NaN
    // Bounds of the categorical column are canonicalised by fit().
    CHECK(r.bounds.lower[1] == 0.0 && r.bounds.upper[1] == 5.0);
    // The match set (3 of 6 categories) equals the one of the reference implementation's rule of
    // matched samples.
    size_t matched = 0;
    for (size_t i = 0; i < X.rows; ++i) {
        const int c = static_cast<int>(X(i, 1));
        matched += (c == 0 || c == 2 || c == 5);
    }
    CHECK(r.experience == static_cast<double>(matched));

    // Equivalent to a ridge fitted on an explicit design matrix [x0, onehot(c in mask)].
    Rule r2 = mixed_rule(dc, {0, 2, 5});
    r2.model = Ridge(0.5);
    r2.fit(X, y);
    Matrix Z(r2.match_idx.size(), 4);
    Vector yz;
    std::vector<uint32_t> all;
    for (size_t k = 0; k < r2.match_idx.size(); ++k) {
        const double* x = X.row(r2.match_idx[k]);
        Z(k, 0) = x[0];
        const int c = static_cast<int>(x[1]);
        Z(k, 1 + (c == 0 ? 0 : c == 2 ? 1 : 2)) = 1.0;
        yz.push_back(y[r2.match_idx[k]]);
        all.push_back(static_cast<uint32_t>(k));
    }
    Ridge ref(0.5);
    ref.fit(Z, yz, all);
    CHECK(std::abs(ref.intercept - r2.model.intercept) < 1e-12 && std::abs(ref.coef[0] - r2.model.coef[0]) < 1e-12);
    CHECK(std::abs(ref.coef[1] - r2.category_coef[0][0]) < 1e-12 && std::abs(ref.coef[3] - r2.category_coef[0][5]) < 1e-12);

    // Refit after adding a category without training samples reuses the model.
    Matrix X2 = X;
    for (size_t i = 0; i < X2.rows; ++i)
        if (X2(i, 1) == 4.0) X2(i, 1) = 3.0;
    Rule r3 = mixed_rule(dc, {0, 2});
    r3.fit(X2, y);
    const double before = r3.error;
    r3.categories[0].set(4);  // no sample has category 4 now
    r3.fit(X2, y);
    CHECK(r3.error == before && r3.category_coef[0][4] == 0.0);
}

// ---------------------------------------------------------------- operators
void test_operators() {
    auto s = std::make_shared<const FeatureSchema>(3, std::vector<size_t>{1, 2}, std::vector<uint32_t>{5, 130});
    const Vector origin{0.2, 3.0, 129.0};
    rd::MeanInit init;
    init.bounds = std::make_shared<const Bounds>(estimate_bounds(Matrix::from_rows({{-1, 0, 0}, {1, 4, 129}})));
    init.schema = s;
    Rng rng(1);
    RulePtr r = init(rng, &origin);
    CHECK(r->categories.size() == 2 && r->categories[0].members() == std::vector<uint32_t>{3} &&
          r->categories[1].members() == std::vector<uint32_t>{129});
    const Vector odd{0.0, 7.6, -3.0};  // out-of-range origins are clamped
    RulePtr r_odd = init(rng, &odd);
    CHECK(r_odd->categories[0].test(4) && r_odd->categories[1].test(0));

    // CategoryIncrease only grows; CategoryBitFlip grows and shrinks, never empties.
    rd::CategoryIncrease inc(2.0);
    rd::CategoryBitFlip flip(2.0);
    Rule g = *r;
    bool grew = false;
    for (int t = 0; t < 200; ++t) {
        const Rule before = g;
        inc.mutate(g, rng);
        for (size_t p = 0; p < 2; ++p)
            for (uint32_t c : before.categories[p].members()) CHECK(g.categories[p].test(c));
        grew |= g.categories[0].count() > before.categories[0].count();
    }
    CHECK(grew && g.categories[0].all());
    Rule f = *r;
    bool shrank = false, expanded = false;
    for (int t = 0; t < 500; ++t) {
        const uint32_t n0 = f.categories[0].count();
        flip.mutate(f, rng);
        CHECK(!f.categories[0].none() && !f.categories[1].none());
        shrank |= f.categories[0].count() < n0;
        expanded |= f.categories[0].count() > n0;
    }
    CHECK(shrank && expanded);
    Rule z = *r;
    rd::CategoryBitFlip(0.0).mutate(z, rng);
    rd::CategoryIncrease(0.0).mutate(z, rng);
    CHECK(z.categories == r->categories);
    CHECK_THROWS(rd::CategoryBitFlip(-1.0), std::invalid_argument);
    CHECK(rd::CategoryBitFlip(10.0).probability(4) == 1.0 && rd::CategoryBitFlip(1.0).probability(4) == 0.25);

    // Mutation operators apply the categorical mutation that RD received from SupRB.
    rd::Normal normal(0.1);
    normal.categorical = std::make_shared<rd::CategoryIncrease>(50.0);
    RulePtr child = normal(*r, rng);
    CHECK(child->categories[0].all() && r->categories[0].count() == 1);  // parent untouched
    rd::SigmaRange sr(std::make_shared<rd::Normal>(), 0.01, 0.02);
    sr.categorical = normal.categorical;
    CHECK(sr(*r, rng)->categories[0].all());

    // Defaults: growing numeric operators -> CategoryIncrease, others -> CategoryBitFlip.
    CHECK(dynamic_cast<rd::CategoryIncrease*>(rd::HalfnormIncrease().default_categorical().get()));
    CHECK(dynamic_cast<rd::CategoryIncrease*>(rd::UniformIncrease().default_categorical().get()));
    CHECK(dynamic_cast<rd::CategoryBitFlip*>(rd::Normal().default_categorical().get()));
    CHECK(dynamic_cast<rd::CategoryIncrease*>(
        rd::SigmaRange(std::make_shared<rd::HalfnormIncrease>()).default_categorical().get()));

    rd::ES1xLambda es;
    es.set_schema(s, nullptr);
    CHECK(es.init->schema == s && dynamic_cast<const rd::CategoryIncrease*>(es.mutation->categorical.get()));
    auto mine = std::make_shared<rd::CategoryBitFlip>(0.5);
    es.set_schema(s, mine);
    CHECK(es.mutation->categorical == mine);
    es.set_schema(nullptr, mine);
    CHECK(!es.init->schema && !es.mutation->categorical);
    rd::NoveltySearch ns;
    ns.set_schema(s, nullptr);
    CHECK(dynamic_cast<const rd::CategoryBitFlip*>(ns.mutation->categorical.get()));

    // UniformCrossover swaps category masks together with the column.
    Rule a = *r, b = *r;
    a.categories[0] = CategoryMask(5, true);
    b.categories[1] = CategoryMask(130, true);
    rd::UniformCrossover cx(1.0);
    bool swapped0 = false, swapped1 = false;
    for (int t = 0; t < 50; ++t) {
        auto [c1, c2] = cx.execute(a, b, rng);
        CHECK(c1->categories[0].all() != c2->categories[0].all());
        CHECK(c1->categories[1].all() != c2->categories[1].all());
        swapped0 |= !c1->categories[0].all();
        swapped1 |= c1->categories[1].all();
    }
    CHECK(swapped0 && swapped1);
}

// ---------------------------------------------------------------- end to end
void test_end_to_end() {
    Matrix X, Xt;
    Vector y, yt;
    make_mixed(600, 11, X, y);
    make_mixed(400, 12, Xt, yt);
    // x0 is already in [-1, 1] (category codes are not scaled); standardise the
    // target with the training statistics.
    scaling::StandardScaler y_scaler;
    y = y_scaler.fit_transform(y);
    yt = y_scaler.transform(yt);

    SupRB cat = small_model(true);
    cat.fit(X, y);
    SupRB ord = small_model(false);
    ord.fit(X, y);
    const double e_cat = mse(yt, cat.predict(Xt)), e_ord = mse(yt, ord.predict(Xt));
    std::cout << "categorical: test MSE " << e_cat << " (complexity " << cat.elitist().complexity
              << "), ordinal codes: " << e_ord << " (complexity " << ord.elitist().complexity << ")\n";
    CHECK(cat.schema() && !ord.schema());
    // Two category-set rules suffice; interval rules over ordinal codes need about one per category.
    CHECK(e_cat <= e_ord && e_cat < 1e-3);
    CHECK(cat.elitist().complexity <= 3 && ord.elitist().complexity >= 2 * cat.elitist().complexity);
    for (const auto& h : cat.history()) CHECK(h.mean_volume >= 0.0 && h.mean_volume <= 1.0);
    bool subset = false;
    for (const Rule* r : cat.elitist().subpopulation()) {
        CHECK(r->categories.size() == 1 && !r->categories[0].none());
        subset |= r->categories[0].count() > 1 && !r->categories[0].all();
    }
    CHECK(subset);  // at least one rule uses a genuine category set

    // Reproducible, and independent of n_jobs.
    SupRB again = small_model(true);
    again.n_jobs = 4;
    again.fit(X, y);
    CHECK(again.predict(Xt) == cat.predict(Xt));

    // NS with mixed rules and an explicit categorical mutation.
    SupRB ns(std::make_shared<rd::NoveltySearch>(5), std::make_shared<sc::GeneticAlgorithm>(16));
    ns.n_iter = 4;
    ns.verbose = 0;
    ns.random_state = 2;
    ns.categorical_features = {1};
    ns.categorical_mutation = std::make_shared<rd::CategoryBitFlip>(1.5);
    ns.rethrow_errors = true;
    ns.fit(X, y);
    CHECK(ns.is_fitted() && !ns.is_error() && std::isfinite(mse(yt, ns.predict(Xt))));

    // Unknown categories at predict: dontcare vs nomatch.
    Matrix Xu = Xt;
    for (size_t i = 0; i < Xu.rows; ++i) Xu(i, 1) = (i % 2) ? 17.0 : std::nan("");
    const Vector p_dc = cat.predict(Xu);
    SupRB nm = small_model(true);
    nm.unknown_category = UnknownCategory::NoMatch;
    nm.fit(X, y);
    const Vector p_nm = nm.predict(Xu);
    bool all_zero = true;
    for (double v : p_nm) all_zero &= (v == 0.0);
    CHECK(all_zero);
    for (double v : p_dc) CHECK(std::isfinite(v));
    // ... and both are reported: unknown categories are not out of bounds, nomatch leaves them unmatched.
    PredictionReport rep;
    nm.print_warnings = false;
    nm.predict(Xu, &rep);
    CHECK(rep.n_samples == Xu.rows && rep.unknown_category.size() == Xu.rows);
    CHECK(rep.unmatched.size() == Xu.rows);
    CHECK(rep.out_of_bounds_per_feature.size() == 2 && rep.out_of_bounds_per_feature[1] == 0);
    // Training is unaffected by the policy (it only applies to unseen categories).
    CHECK(nm.predict(Xt) == cat.predict(Xt));

    // Explicit cardinalities (more categories than present): the extra codes are known categories.
    SupRB card = small_model(true);
    card.categorical_cardinalities = {16};
    card.fit(X, y);
    CHECK(card.schema()->cardinality[0] == 16);
    {
        const JsonValue cfg = json::dump(card, "").at("config");
        CHECK(cfg.at("categorical_cardinalities").as_array().size() == 1 &&
              cfg.at("categorical_cardinalities").as_array()[0].as_int() == 16);
    }

    // ---- validation
    SupRB bad = small_model(true);
    bad.categorical_features = {2};
    CHECK_THROWS(bad.fit(X, y), std::invalid_argument);
    bad.categorical_features = {1};
    bad.categorical_cardinalities = {3};  // codes up to 11 present
    CHECK_THROWS(bad.fit(X, y), std::invalid_argument);
    bad.categorical_cardinalities = {6, 6};
    CHECK_THROWS(bad.fit(X, y), std::invalid_argument);
    bad.categorical_features = {};
    bad.categorical_cardinalities = {6};
    CHECK_THROWS(bad.fit(X, y), std::invalid_argument);
    Matrix Xf = X;
    Xf(3, 1) = 1.5;
    SupRB frac = small_model(true);
    CHECK_THROWS(frac.fit(Xf, y), std::invalid_argument);
    Xf(3, 1) = -1.0;
    CHECK_THROWS(frac.fit(Xf, y), std::invalid_argument);
    Xf(3, 1) = std::nan("");
    CHECK_THROWS(frac.fit(Xf, y), std::invalid_argument);

    // ---- JSON round trip
    const JsonValue doc = json::dump(cat, "");
    const std::string text = doc.dump();
    CHECK(doc.at("config").at("matching_type").as_string() == "class:suprb_cpp.rule.matching.MixedBound");
    CHECK(doc.at("config").at("unknown_category").as_string() == "dontcare");
    CHECK(doc.at("config").at("categorical_cardinalities").as_string() == "NoneType");
    CHECK(doc.contains("feature_schema"));
    const json::LoadedModel lm = json::load_from_string(text);
    CHECK(lm.schema && lm.schema->cardinality[0] == 12);
    CHECK(lm.predict(Xt) == cat.predict(Xt));
    CHECK(lm.predict(Xu) == p_dc);
    const json::LoadedModel lnm = json::load_from_string(json::dump(nm, "").dump());
    CHECK(lnm.predict(Xu) == p_nm);
    // Purely numeric models carry no categorical keys.
    const JsonValue num = json::dump(ord, "");
    CHECK(!num.contains("feature_schema") && !num.at("config").contains("categorical_features") &&
          num.at("config").at("matching_type").as_string() == "class:suprb.rule.matching.OrderedBound");
    // Explicit categorical mutation is part of the config.
    CHECK(json::dump(ns, "").at("config").at("categorical_mutation__rate").as_double() == 1.5);

    auto corrupt = [&](const std::string& from, const std::string& to) {
        std::string t = text;
        const auto pos = t.find(from);
        if (pos == std::string::npos) return std::string();
        return t.replace(pos, from.size(), to);
    };
    const std::string c1 = corrupt("\"cardinalities\": [12]", "\"cardinalities\": [0]");
    CHECK(!c1.empty());
    CHECK_THROWS(json::load_from_string(c1), std::runtime_error);
    const std::string c2 = corrupt("\"unknown_category\": \"dontcare\"}", "\"unknown_category\": \"maybe\"}");
    CHECK(!c2.empty());
    CHECK_THROWS(json::load_from_string(c2), std::runtime_error);
    const std::string c3 = corrupt("\"categories\": [[", "\"categories\": [[99, ");
    CHECK(!c3.empty());
    CHECK_THROWS(json::load_from_string(c3), std::runtime_error);
    const std::string c4 = corrupt("\"categorical_features\": [1], \"cardinalities\"", "\"categorical_features\": [5], \"cardinalities\"");
    CHECK(!c4.empty());
    CHECK_THROWS(json::load_from_string(c4), std::runtime_error);
}
}  // namespace

int main() {
    test_mask_and_schema();
    test_matching_and_model();
    test_operators();
    test_end_to_end();
    if (failures) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "All categorical checks passed.\n";
    return 0;
}
