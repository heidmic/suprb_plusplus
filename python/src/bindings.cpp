// SupRB C++ — Python bindings (module `suprb_cpp._core`).
//
// The Python layer (suprb_cpp/) holds the sklearn-compatible parameter objects.
// Before fitting it converts the component tree into a *spec*: a dict with
// "__class__" (the fully qualified name of the Python suprb class) plus the
// parameters, nested components again as specs. `build_component` turns a spec
// into the corresponding C++ object. Unknown classes or parameters are errors —
// nothing is silently ignored except the per-component `random_state` / `n_jobs`
// (both are set by SupRB itself, exactly as in the reference implementation).
#include <pybind11/iostream.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

#include "suprb/suprb.hpp"

namespace py = pybind11;
using namespace suprb;

namespace {

// ============================================================================ spec parsing
struct ConfigError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

class Spec;
using Factory = std::function<std::shared_ptr<Component>(Spec&)>;
const std::map<std::string, Factory>& registry();
std::shared_ptr<Component> build_component(const py::handle& value, const std::string& path);

std::string py_type(const py::handle& h) { return py::str(py::type::handle_of(h).attr("__name__")); }

bool is_int(const py::handle& h) { return PyLong_Check(h.ptr()) && !PyBool_Check(h.ptr()); }

/// "__class__" of a component spec; empty if `v` is not a spec.
std::string spec_class(const py::handle& v) {
    if (!py::isinstance<py::dict>(v)) return {};
    auto d = py::reinterpret_borrow<py::dict>(v);
    return d.contains("__class__") ? py::cast<std::string>(d["__class__"]) : std::string();
}

/// The only matching types: OrderedBound and MixedBound (OrderedBound plus category
/// sets; which columns are categorical is decided by SupRB.categorical_features).
bool is_supported_matching(const std::string& cls) {
    return cls == "suprb.rule.matching.OrderedBound" || cls == "suprb_cpp.rule.matching.MixedBound";
}
constexpr const char* kMatchingError =
    "only suprb.rule.matching.OrderedBound and suprb_cpp.rule.matching.MixedBound are supported";

class Spec {
public:
    Spec(py::dict d, std::string path) : d_(std::move(d)), path_(std::move(path)) {
        if (!d_.contains("__class__")) throw ConfigError(path_ + ": component spec without '__class__'");
        cls = py::cast<std::string>(d_["__class__"]);
        used_.insert("__class__");
    }

    std::string cls;

    // ---- scalars: missing key -> C++ default
    double real(const char* k, double def) {
        auto v = take(k);
        if (!v) return def;
        if (!(PyFloat_Check(v->ptr()) || is_int(*v))) fail(k, "expected a float, got " + py_type(*v));
        return py::cast<double>(*v);
    }
    long long integer(const char* k, long long def) {
        auto v = take(k);
        if (!v) return def;
        if (!is_int(*v)) fail(k, "expected an int, got " + py_type(*v));
        return py::cast<long long>(*v);
    }
    size_t count(const char* k, size_t def) {
        const long long v = integer(k, static_cast<long long>(def));
        if (v < 0) fail(k, "must be >= 0, got " + std::to_string(v));
        return static_cast<size_t>(v);
    }
    std::optional<size_t> optional_positive_count(const char* k) {
        auto v = take(k);
        if (!v || v->is_none()) return std::nullopt;
        if (!is_int(*v)) fail(k, "expected a positive int or None");
        int overflow = 0;
        const auto n = PyLong_AsLongLongAndOverflow(v->ptr(), &overflow);
        if (overflow || n < 1 || static_cast<unsigned long long>(n) > std::numeric_limits<size_t>::max())
            fail(k, "expected a positive, representable integer");
        return static_cast<size_t>(n);
    }
    /// A count (int >= 0) or the string "auto" (-> std::nullopt).
    std::optional<size_t> count_or_auto(const char* k, std::optional<size_t> def) {
        auto v = take(k);
        if (!v) return def;
        if (py::isinstance<py::str>(*v)) {
            if (py::cast<std::string>(*v) != "auto") fail(k, "expected an int >= 0 or 'auto'");
            return std::nullopt;
        }
        if (!is_int(*v)) fail(k, "expected an int >= 0 or 'auto', got " + py_type(*v));
        const long long n = py::cast<long long>(*v);
        if (n < 0) fail(k, "must be >= 0, got " + std::to_string(n));
        return static_cast<size_t>(n);
    }
    /// A count (int >= 0) or None (-> std::nullopt).
    std::optional<size_t> count_or_none(const char* k, std::optional<size_t> def) {
        auto v = take(k);
        if (!v) return def;
        if (v->is_none()) return std::nullopt;
        if (!is_int(*v)) fail(k, "expected an int >= 0 or None, got " + py_type(*v));
        const long long n = py::cast<long long>(*v);
        if (n < 0) fail(k, "must be >= 0, got " + std::to_string(n));
        return static_cast<size_t>(n);
    }
    bool boolean(const char* k, bool def) {
        auto v = take(k);
        if (!v) return def;
        if (!PyBool_Check(v->ptr())) fail(k, "expected a bool, got " + py_type(*v));
        return py::cast<bool>(*v);
    }
    std::string string(const char* k, std::string def) {
        auto v = take(k);
        if (!v) return def;
        if (!py::isinstance<py::str>(*v)) fail(k, "expected a str, got " + py_type(*v));
        return py::cast<std::string>(*v);
    }

    // ---- nested component: missing key or None -> C++ default (as Python's `x or Default()`)
    template <class T>
    std::shared_ptr<T> comp(const char* k, std::shared_ptr<T> def, const char* kind) {
        auto v = take(k);
        if (!v || v->is_none()) return def;
        auto c = build_component(*v, path_ + "__" + k);
        auto t = std::dynamic_pointer_cast<T>(c);
        if (!t) fail(k, std::string("expected ") + kind + ", got " + c->class_name());
        return t;
    }

    /// Input-space bounds, array-like of shape (n_features, 2) or None.
    std::shared_ptr<const Bounds> bounds(const char* k) {
        auto v = take(k);
        if (!v || v->is_none()) return nullptr;
        auto a = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(*v);
        if (!a || a.ndim() != 2 || a.shape(1) != 2) fail(k, "expected an array of shape (n_features, 2)");
        auto b = std::make_shared<Bounds>(static_cast<size_t>(a.shape(0)));
        auto r = a.unchecked<2>();
        for (py::ssize_t i = 0; i < a.shape(0); ++i) {
            b->lower[i] = r(i, 0);
            b->upper[i] = r(i, 1);
            if (b->lower[i] > b->upper[i]) fail(k, "lower bound > upper bound in row " + std::to_string(i));
        }
        return b;
    }

    /// sklearn.linear_model.Ridge (the local model of every rule).
    Ridge ridge(const char* k, Ridge def) {
        auto v = take(k);
        if (!v || v->is_none()) return def;
        if (!py::isinstance<py::dict>(*v)) fail(k, "expected sklearn.linear_model.Ridge");
        Spec s(py::reinterpret_borrow<py::dict>(*v), path_ + "__" + k);
        if (s.cls != "sklearn.linear_model._ridge.Ridge")
            fail(k, "only sklearn.linear_model.Ridge is supported as local model, got " + s.cls);
        Ridge r(s.real("alpha", def.alpha), s.boolean("fit_intercept", def.fit_intercept));
        if (s.boolean("positive", false)) s.fail("positive", "positive=True is not supported");
        const std::string solver = s.string("solver", "auto");
        if (solver != "auto" && solver != "cholesky" && solver != "svd")
            s.fail("solver", "only the direct solvers 'auto', 'cholesky', 'svd' are supported (C++ uses a direct solve)");
        for (const char* ignored : {"copy_X", "max_iter", "random_state", "tol"}) s.ignore(ignored);
        s.finish();
        return r;
    }

    /// `matching_type` of rule components: None or a supported matching type. The value
    /// itself carries no information (rule representation follows SupRB's schema).
    void matching_type(const char* k = "matching_type") {
        auto v = take(k);
        if (v && !v->is_none() && !is_supported_matching(spec_class(*v))) fail(k, kMatchingError);
    }

    /// Accept only the parameter-free base class `cls_name` (or None).
    void fixed_class(const char* k, const std::string& cls_name) {
        auto v = take(k);
        if (v && !v->is_none() && spec_class(*v) != cls_name) fail(k, "only " + cls_name + " is supported");
    }

    void ignore(const char* k) { used_.insert(k); }

    void finish() {
        for (auto item : d_) {
            const auto key = py::cast<std::string>(item.first);
            if (!used_.count(key))
                throw ConfigError(path_ + "__" + key + ": parameter '" + key + "' of " + cls +
                                  " is not supported by the C++ implementation");
        }
    }

    [[noreturn]] void fail(const std::string& k, const std::string& msg) const {
        throw ConfigError(path_ + "__" + k + " (" + cls + "): " + msg);
    }

private:
    std::optional<py::object> take(const char* k) {
        used_.insert(k);
        if (!d_.contains(k)) return std::nullopt;
        return py::reinterpret_borrow<py::object>(d_[py::str(k)]);
    }

    py::dict d_;
    std::string path_;
    std::set<std::string> used_;
};

std::shared_ptr<Component> build_component(const py::handle& value, const std::string& path) {
    if (!py::isinstance<py::dict>(value)) throw ConfigError(path + ": expected a component, got " + py_type(value));
    Spec s(py::reinterpret_borrow<py::dict>(value), path);
    const auto& reg = registry();
    auto it = reg.find(s.cls);
    if (it == reg.end())
        throw ConfigError(path + ": component " + s.cls +
                          " is not available in the C++ implementation (see suprb_cpp.available_components())");
    auto c = it->second(s);
    s.finish();
    return c;
}

/// Builds a top-level component and checks that it has the expected C++ base type.
template <class T>
std::shared_ptr<T> build_as(const py::handle& value, const std::string& path, const std::string& expected) {
    auto c = build_component(value, path);
    auto t = std::dynamic_pointer_cast<T>(c);
    if (!t) throw ConfigError(path + ": expected " + expected + ", got " + c->class_name());
    return t;
}

// ============================================================================ registry
template <class Init>
std::shared_ptr<Init> rule_init(Spec& s, std::shared_ptr<Init> o) {
    if (auto b = s.bounds("bounds")) {
        o->bounds = b;
        o->auto_bounds = false;
    }
    o->model = s.ridge("model", o->model);
    o->fitness = s.comp<RuleFitness>("fitness", o->fitness, "a rule fitness");
    s.matching_type();
    return o;
}

template <class Mut>
Factory rule_mutation() {
    return [](Spec& s) -> std::shared_ptr<Component> {
        s.matching_type();
        return std::make_shared<Mut>(s.real("sigma", Mut().sigma));
    };
}

template <class T>
Factory no_params() {
    return [](Spec&) -> std::shared_ptr<Component> { return std::make_shared<T>(); };
}

template <class NC>
std::shared_ptr<NC> novelty_calc(Spec& s, std::shared_ptr<NC> o) {
    o->novelty_search_type =
        s.comp<rd::NoveltySearchType>("novelty_search_type", o->novelty_search_type, "a novelty search type");
    o->archive = s.comp<rd::Archive>("archive", o->archive, "a novelty search archive");
    o->k_neighbor = s.count("k_neighbor", o->k_neighbor);
    return o;
}

template <class SI>
void solution_init(Spec& s, SI& o) {
    o.mixing = s.comp<MixingModel>("mixing", o.mixing, "a mixing model");
    o.fitness = s.comp<SolutionFitness>("fitness", o.fitness, "a solution fitness");
}

const std::map<std::string, Factory>& registry() {
    static const std::map<std::string, Factory> reg = [] {
        std::map<std::string, Factory> r;
        const std::string R = "suprb.optimizer.rule.";
        const std::string S = "suprb.optimizer.solution.";

        // ---------------------------------------------------------------- rule discovery: ES
        r[R + "es.es.ES1xLambda"] = [](Spec& s) -> std::shared_ptr<Component> {
            rd::ES1xLambda d;
            const std::string op = s.string("operator", std::string(1, d.op));
            if (op != "," && op != "+" && op != "&") s.fail("operator", "must be one of ',', '+', '&'");
            const size_t n_iter = s.count("n_iter", d.n_iter), lmbda = s.count("lmbda", d.lmbda),
                         delay = s.count("delay", d.delay);
            auto origin = s.comp<rd::RuleOriginGeneration>("origin_generation", d.origin_generation, "an origin generation");
            auto init = s.comp<rd::RuleInit>("init", d.init, "a rule initialization");
            auto mutation = s.comp<rd::RuleMutation>("mutation", d.mutation, "a rule mutation");
            auto selection = s.comp<rd::RuleSelection>("selection", d.selection, "a rule selection");
            auto acceptance = s.comp<rd::RuleAcceptance>("acceptance", d.acceptance, "a rule acceptance");
            auto constraint = s.comp<rd::RuleConstraint>("constraint", d.constraint, "a rule constraint");
            const bool archive_best = s.boolean("archive_best", d.archive_best);  // C++ extension
            s.ignore("random_state");
            s.ignore("n_jobs");
            if (lmbda == 0) s.fail("lmbda", "must be > 0");
            if (archive_best && op != ",") s.fail("archive_best", "requires operator ','");
            return std::make_shared<rd::ES1xLambda>(n_iter, lmbda, op[0], delay, origin, init, mutation, selection,
                                                    acceptance, constraint, archive_best);
        };
        // ---------------------------------------------------------------- rule discovery: RS (C++ extension)
        r["suprb_cpp.optimizer.rule.rs.RandomSearch"] = [](Spec& s) -> std::shared_ptr<Component> {
            rd::RandomSearch d;
            const size_t n_candidates = s.count("n_candidates", d.n_candidates);
            const std::string final_selection = s.string("final_selection", d.final_selection);
            if (final_selection != "fitness" && final_selection != "novelty")
                s.fail("final_selection", "must be 'fitness' or 'novelty'");
            auto origin = s.comp<rd::RuleOriginGeneration>("origin_generation", d.origin_generation, "an origin generation");
            auto init = s.comp<rd::RuleInit>("init", d.init, "a rule initialization");
            auto acceptance = s.comp<rd::RuleAcceptance>("acceptance", d.acceptance, "a rule acceptance");
            auto constraint = s.comp<rd::RuleConstraint>("constraint", d.constraint, "a rule constraint");
            s.ignore("random_state");
            s.ignore("n_jobs");
            if (n_candidates == 0) s.fail("n_candidates", "must be > 0");
            return std::make_shared<rd::RandomSearch>(n_candidates, final_selection, origin, init, acceptance,
                                                      constraint);
        };
        // ---------------------------------------------------------------- rule discovery: NS
        r[R + "ns.ns.NoveltySearch"] = [](Spec& s) -> std::shared_ptr<Component> {
            rd::NoveltySearch d;
            const size_t n_iter = s.count("n_iter", d.n_iter), mu = s.count("mu", d.mu),
                         lmbda = s.count("lmbda", d.lmbda), roh = s.count("roh", d.roh),
                         n_elitists = s.count("n_elitists", d.n_elitists);
            const bool use_pop = s.boolean("use_population_for_archive", d.use_population_for_archive);
            auto origin = s.comp<rd::RuleOriginGeneration>("origin_generation", d.origin_generation, "an origin generation");
            auto init = s.comp<rd::RuleInit>("init", d.init, "a rule initialization");
            auto crossover = s.comp<rd::RuleCrossover>("crossover", d.crossover, "a rule crossover");
            auto mutation = s.comp<rd::RuleMutation>("mutation", d.mutation, "a rule mutation");
            auto selection = s.comp<rd::RuleSelection>("selection", d.selection, "a rule selection");
            auto acceptance = s.comp<rd::RuleAcceptance>("acceptance", d.acceptance, "a rule acceptance");
            auto constraint = s.comp<rd::RuleConstraint>("constraint", d.constraint, "a rule constraint");
            auto novelty = s.comp<rd::NoveltyCalculation>("novelty_calculation", d.novelty_calculation,
                                                          "a novelty calculation");
            const auto budget = s.count_or_none("budget_per_rule", d.budget_per_rule);  // C++ extension
            s.ignore("random_state");
            s.ignore("n_jobs");
            if (mu == 0) s.fail("mu", "must be > 0");
            if (budget && *budget == 0) s.fail("budget_per_rule", "must be > 0 or None");
            if (budget && lmbda < 2) s.fail("budget_per_rule", "needs lmbda >= 2");
            return std::make_shared<rd::NoveltySearch>(n_iter, mu, lmbda, roh, n_elitists, use_pop, origin, init,
                                                       crossover, mutation, selection, acceptance, constraint, novelty,
                                                       budget);
        };
        // ---------------------------------------------------------------- origin generation
        r[R + "origin.UniformInputOrigin"] = no_params<rd::UniformInputOrigin>();
        r[R + "origin.UniformSamplesOrigin"] = no_params<rd::UniformSamplesOrigin>();
        r[R + "origin.Matching"] = [](Spec& s) -> std::shared_ptr<Component> {
            return std::make_shared<rd::Matching>(s.boolean("use_elitist", true));
        };
        r[R + "origin.SquaredError"] = [](Spec& s) -> std::shared_ptr<Component> {
            return std::make_shared<rd::SquaredError>(s.boolean("use_elitist", true));
        };
        // ---------------------------------------------------------------- rule initialization
        r["suprb.rule.initialization.MeanInit"] = [](Spec& s) -> std::shared_ptr<Component> {
            return rule_init(s, std::make_shared<rd::MeanInit>());
        };
        r["suprb.rule.initialization.NormalInit"] = [](Spec& s) -> std::shared_ptr<Component> {
            return rule_init(s, std::make_shared<rd::NormalInit>(s.real("sigma", rd::NormalInit().sigma)));
        };
        r["suprb.rule.initialization.HalfnormInit"] = [](Spec& s) -> std::shared_ptr<Component> {
            return rule_init(s, std::make_shared<rd::HalfnormInit>(s.real("sigma", rd::HalfnormInit().sigma)));
        };
        r["suprb_cpp.rule.initialization.TargetVolumeInit"] = [](Spec& s) -> std::shared_ptr<Component> {
            return rule_init(s, std::make_shared<rd::TargetVolumeInit>());
        };
        r["suprb_cpp.rule.initialization.UniformOffsetInit"] = [](Spec& s) -> std::shared_ptr<Component> {
            return rule_init(s, std::make_shared<rd::UniformOffsetInit>());
        };
        // ---------------------------------------------------------------- rule fitness
        r["suprb.rule.fitness.PseudoAccuracy"] = no_params<PseudoAccuracy>();
        r["suprb.rule.fitness.VolumeEmary"] = [](Spec& s) -> std::shared_ptr<Component> {
            return std::make_shared<VolumeEmary>(s.real("alpha", VolumeEmary().alpha));
        };
        r["suprb.rule.fitness.VolumeWu"] = [](Spec& s) -> std::shared_ptr<Component> {
            return std::make_shared<VolumeWu>(s.real("alpha", VolumeWu().alpha));
        };
        // ---------------------------------------------------------------- rule mutation
        r[R + "mutation.Normal"] = rule_mutation<rd::Normal>();
        r[R + "mutation.Halfnorm"] = rule_mutation<rd::Halfnorm>();
        r[R + "mutation.HalfnormIncrease"] = rule_mutation<rd::HalfnormIncrease>();
        r[R + "mutation.Uniform"] = rule_mutation<rd::Uniform>();
        r[R + "mutation.UniformIncrease"] = rule_mutation<rd::UniformIncrease>();
        // ---------------------------------------------------------------- categorical mutation (C++ extension)
        r["suprb_cpp.optimizer.rule.mutation.CategoryBitFlip"] = [](Spec& s) -> std::shared_ptr<Component> {
            const double rate = s.real("rate", rd::CategoryBitFlip().rate);
            if (!(rate >= 0.0)) s.fail("rate", "must be >= 0");
            return std::make_shared<rd::CategoryBitFlip>(rate);
        };
        r["suprb_cpp.optimizer.rule.mutation.CategoryIncrease"] = [](Spec& s) -> std::shared_ptr<Component> {
            const double rate = s.real("rate", rd::CategoryIncrease().rate);
            if (!(rate >= 0.0)) s.fail("rate", "must be >= 0");
            return std::make_shared<rd::CategoryIncrease>(rate);
        };
        r[R + "mutation.SigmaRange"] = [](Spec& s) -> std::shared_ptr<Component> {
            rd::SigmaRange d;
            auto m = s.comp<rd::RuleMutation>("mutation", d.mutation, "a rule mutation");
            const double low = s.real("low", d.low), high = s.real("high", d.high);
            if (low > high) s.fail("low", "low must be <= high");
            s.ignore("sigma");  // fixed to 0 by SigmaRange.__init__ in Python
            return std::make_shared<rd::SigmaRange>(m, low, high);
        };
        // ---------------------------------------------------------------- rule selection
        r[R + "selection.Fittest"] = no_params<rd::Fittest>();
        r[R + "selection.RouletteWheel"] = no_params<rd::RouletteWheel>();
        r[R + "selection.NondominatedSort"] = no_params<rd::NondominatedSort>();
        r[R + "selection.Random"] = no_params<rd::Random>();
        // ---------------------------------------------------------------- rule acceptance
        r[R + "acceptance.MaxError"] = [](Spec& s) -> std::shared_ptr<Component> {
            return std::make_shared<rd::MaxError>(s.real("max_error", rd::MaxError().max_error));
        };
        r[R + "acceptance.Variance"] = [](Spec& s) -> std::shared_ptr<Component> {
            return std::make_shared<rd::Variance>(s.real("beta", rd::Variance().beta));
        };
        // ---------------------------------------------------------------- rule constraint
        r[R + "constraint.MinRange"] = [](Spec& s) -> std::shared_ptr<Component> {
            return std::make_shared<rd::MinRange>(s.real("min_range", rd::MinRange().min_range));
        };
        r[R + "constraint.Clip"] = [](Spec& s) -> std::shared_ptr<Component> {
            auto c = std::make_shared<rd::Clip>(s.bounds("bounds"));
            return c;
        };
        r[R + "constraint.CombinedConstraint"] = [](Spec& s) -> std::shared_ptr<Component> {
            auto mr = s.comp<rd::MinRange>("min_range", std::make_shared<rd::MinRange>(), "MinRange");
            auto clip = s.comp<rd::Clip>("clip", std::make_shared<rd::Clip>(), "Clip");
            return std::make_shared<rd::CombinedConstraint>(mr, clip);
        };
        // ---------------------------------------------------------------- rule crossover
        r[R + "crossover.UniformCrossover"] = [](Spec& s) -> std::shared_ptr<Component> {
            s.matching_type();
            return std::make_shared<rd::UniformCrossover>(s.real("crossover_rate", rd::UniformCrossover().crossover_rate));
        };
        // ---------------------------------------------------------------- novelty search
        r[R + "ns.novelty_search_type.NoveltySearchType"] = no_params<rd::NoveltySearchType>();
        r[R + "ns.novelty_search_type.MinimalCriteria"] = [](Spec& s) -> std::shared_ptr<Component> {
            const rd::MinimalCriteria d;
            const auto minimum = s.count_or_auto("min_examples_matched", d.min_examples_matched);
            const double percentile = s.real("max_filtered_percentile", d.max_filtered_percentile);
            if (!(percentile >= 0.0 && percentile <= 100.0)) s.fail("max_filtered_percentile", "must be in [0, 100]");
            return std::make_shared<rd::MinimalCriteria>(minimum, percentile);
        };
        r[R + "ns.novelty_search_type.LocalCompetition"] = [](Spec& s) -> std::shared_ptr<Component> {
            return std::make_shared<rd::LocalCompetition>(
                static_cast<int>(s.integer("max_neighborhood_range", rd::LocalCompetition().max_neighborhood_range)));
        };
        r[R + "ns.archive.ArchiveNovel"] = no_params<rd::ArchiveNovel>();
        r[R + "ns.archive.ArchiveRandom"] = no_params<rd::ArchiveRandom>();
        r[R + "ns.archive.ArchiveNone"] = no_params<rd::ArchiveNone>();
        r[R + "ns.novelty_calculation.NoveltyCalculation"] = [](Spec& s) -> std::shared_ptr<Component> {
            return novelty_calc(s, std::make_shared<rd::NoveltyCalculation>());
        };
        r[R + "ns.novelty_calculation.ProgressiveMinimalCriteria"] = [](Spec& s) -> std::shared_ptr<Component> {
            return novelty_calc(s, std::make_shared<rd::ProgressiveMinimalCriteria>());
        };
        r[R + "ns.novelty_calculation.NoveltyFitnessPareto"] = [](Spec& s) -> std::shared_ptr<Component> {
            return novelty_calc(s, std::make_shared<rd::NoveltyFitnessPareto>());
        };
        r[R + "ns.novelty_calculation.NoveltyFitnessBiased"] = [](Spec& s) -> std::shared_ptr<Component> {
            auto o = std::make_shared<rd::NoveltyFitnessBiased>(s.real("novelty_bias", rd::NoveltyFitnessBiased().novelty_bias));
            return novelty_calc(s, o);
        };

        // ---------------------------------------------------------------- solution composition: GA
        r[S + "ga.base.GeneticAlgorithm"] = [](Spec& s) -> std::shared_ptr<Component> {
            sc::GeneticAlgorithm d;
            const size_t n_iter = s.count("n_iter", d.n_iter), pop = s.count("population_size", d.population_size);
            const double elitist_ratio = s.real("elitist_ratio", d.elitist_ratio);
            auto mutation = s.comp<sc::ga::SolutionMutation>("mutation", d.mutation, "a GA mutation");
            auto crossover = s.comp<sc::ga::SolutionCrossover>("crossover", d.crossover, "a GA crossover");
            auto selection = s.comp<sc::ga::SolutionSelection>("selection", d.selection, "a GA selection");
            auto init = s.comp<SolutionInit>("init", d.init, "a solution initialization");
            auto archive = s.comp<sc::SolutionArchive>("archive", d.archive, "a solution archive");
            const bool warm_start = s.boolean("warm_start", d.warm_start);
            const double mutation_rate = s.real("mutation_rate", d.mutation_rate),
                         crossover_rate = s.real("crossover_rate", d.crossover_rate);
            s.ignore("random_state");
            s.ignore("n_jobs");
            if (pop == 0) s.fail("population_size", "must be > 0");
            if (init->fitness->is_multi_objective())
                s.fail("init", "the GA needs a single-objective solution fitness (use SPEA2 for NormalizedMOSolutionFitness)");
            return std::make_shared<sc::GeneticAlgorithm>(n_iter, pop, elitist_ratio, mutation, crossover, selection,
                                                          init, archive, warm_start, mutation_rate, crossover_rate);
        };
        r[S + "ga.crossover.NPoint"] = [](Spec& s) -> std::shared_ptr<Component> {
            return std::make_shared<sc::ga::NPoint>(s.count("n", sc::ga::NPoint().n));
        };
        r[S + "ga.crossover.Uniform"] = no_params<sc::ga::Uniform>();
        r[S + "ga.mutation.BitFlips"] = no_params<sc::ga::BitFlips>();
        r[S + "ga.selection.Random"] = no_params<sc::ga::RandomSelection>();
        r[S + "ga.selection.RouletteWheel"] = no_params<sc::ga::RouletteWheel>();
        r[S + "ga.selection.LinearRank"] = no_params<sc::ga::LinearRank>();
        r[S + "ga.selection.Tournament"] = [](Spec& s) -> std::shared_ptr<Component> {
            const size_t k = s.count("k", sc::ga::Tournament().k);
            if (k == 0) s.fail("k", "must be > 0");
            return std::make_shared<sc::ga::Tournament>(k);
        };
        r[S + "archive.Elitist"] = no_params<sc::Elitist>();

        // ---------------------------------------------------------------- solution composition: SPEA2
        r[S + "spea2.base.StrengthParetoEvolutionaryAlgorithm2"] = [](Spec& s) -> std::shared_ptr<Component> {
            sc::StrengthParetoEvolutionaryAlgorithm2 d;
            const size_t n_iter = s.count("n_iter", d.n_iter), pop = s.count("population_size", d.population_size),
                         archive_size = s.count("archive_size", d.archive_size);
            auto mutation = s.comp<sc::spea2::SolutionMutation>("mutation", d.mutation, "a SPEA2 mutation");
            auto crossover = s.comp<sc::spea2::SolutionCrossover>("crossover", d.crossover, "a SPEA2 crossover");
            auto selection = s.comp<sc::spea2::SolutionSelection>("selection", d.selection, "a SPEA2 selection");
            auto sampler = s.comp<sc::SolutionSampler>("sampler", d.sampler, "a solution sampler");
            const double mutation_rate = s.real("mutation_rate", d.mutation_rate),
                         crossover_rate = s.real("crossover_rate", d.crossover_rate);
            const long long kth = s.integer("kth_nearest", d.kth_nearest);
            if (kth < -1) s.fail("kth_nearest", "must be -1 (auto) or >= 0");
            auto init = s.comp<SolutionInit>("init", d.init, "a solution initialization");
            const bool warm_start = s.boolean("warm_start", d.warm_start);
            const int patience = static_cast<int>(s.integer("early_stopping_patience", d.early_stopping_patience));
            const double delta = s.real("early_stopping_delta", d.early_stopping_delta);
            const bool paper_density = s.boolean("paper_density", false);  // C++ extension
            s.ignore("random_state");
            s.ignore("n_jobs");
            if (pop == 0) s.fail("population_size", "must be > 0");
            if (!init->fitness->is_multi_objective())
                s.fail("init", "SPEA2 needs a multi-objective solution fitness (NormalizedMOSolutionFitness)");
            auto o = std::make_shared<sc::StrengthParetoEvolutionaryAlgorithm2>(
                n_iter, pop, archive_size, mutation, crossover, selection, sampler, static_cast<long>(kth), init,
                warm_start, patience, delta, mutation_rate, crossover_rate);
            if (auto a = std::dynamic_pointer_cast<sc::spea2::EnvironmentalArchive>(o->archive))
                a->paper_density = paper_density;
            return o;
        };
        r[S + "spea2.crossover.NPoint"] = [](Spec& s) -> std::shared_ptr<Component> {
            sc::spea2::NPoint d;
            return std::make_shared<sc::spea2::NPoint>(s.real("crossover_rate", d.crossover_rate), s.count("n", d.n));
        };
        r[S + "spea2.crossover.Uniform"] = [](Spec& s) -> std::shared_ptr<Component> {
            return std::make_shared<sc::spea2::Uniform>(s.real("crossover_rate", sc::spea2::Uniform().crossover_rate));
        };
        r[S + "spea2.mutation.BitFlips"] = [](Spec& s) -> std::shared_ptr<Component> {
            return std::make_shared<sc::spea2::BitFlips>(s.real("mutation_rate", sc::spea2::BitFlips().mutation_rate));
        };
        r[S + "spea2.selection.BinaryTournament"] = no_params<sc::spea2::BinaryTournament>();
        r[S + "sampler.BetaSolutionSampler"] = [](Spec& s) -> std::shared_ptr<Component> {
            sc::BetaSolutionSampler d;
            return std::make_shared<sc::BetaSolutionSampler>(s.real("a", d.a), s.real("b", d.b),
                                                             s.boolean("projected", d.projected));
        };
        r[S + "sampler.DiversitySolutionSampler"] = no_params<sc::DiversitySolutionSampler>();

        // ---------------------------------------------------------------- solutions
        r["suprb.solution.fitness.PseudoBIC"] = no_params<PseudoBIC>();
        r["suprb.solution.fitness.ComplexityEmary"] = [](Spec& s) -> std::shared_ptr<Component> {
            return std::make_shared<ComplexityEmary>(s.real("alpha", ComplexityEmary().alpha),
                                                     s.optional_positive_count("complexity_reference"));
        };
        r["suprb.solution.fitness.ComplexityWu"] = [](Spec& s) -> std::shared_ptr<Component> {
            return std::make_shared<ComplexityWu>(s.real("alpha", ComplexityWu().alpha),
                                                  s.optional_positive_count("complexity_reference"));
        };
        r["suprb.solution.fitness.NormalizedMOSolutionFitness"] = no_params<NormalizedMOSolutionFitness>();
        r["suprb.solution.initialization.ZeroInit"] = [](Spec& s) -> std::shared_ptr<Component> {
            auto o = std::make_shared<ZeroInit>();
            solution_init(s, *o);
            return o;
        };
        r["suprb.solution.initialization.RandomInit"] = [](Spec& s) -> std::shared_ptr<Component> {
            auto o = std::make_shared<RandomInit>();
            solution_init(s, *o);
            o->p = s.real("p", o->p);
            if (o->p < 0.0 || o->p > 1.0) s.fail("p", "must be in [0, 1]");
            return o;
        };
        r["suprb.solution.mixing_model.ErrorExperienceHeuristic"] = [](Spec& s) -> std::shared_ptr<Component> {
            // Only the base FilterSubpopulation / ExperienceCalculation (identity) are implemented.
            s.fixed_class("filter_subpopulation", "suprb.solution.mixing_model.FilterSubpopulation");
            s.fixed_class("experience_calculation", "suprb.solution.mixing_model.ExperienceCalculation");
            return std::make_shared<ErrorExperienceHeuristic>(
                s.real("experience_weight", ErrorExperienceHeuristic().experience_weight));
        };
        return r;
    }();
    return reg;
}

// ============================================================================ helpers
Matrix to_matrix(const py::array_t<double, py::array::c_style | py::array::forcecast>& X) {
    if (X.ndim() != 2) throw std::invalid_argument("X must be 2-dimensional");
    Matrix m(static_cast<size_t>(X.shape(0)), static_cast<size_t>(X.shape(1)));
    std::copy(X.data(), X.data() + X.size(), m.data.begin());
    return m;
}

Vector to_vector(const py::array_t<double, py::array::c_style | py::array::forcecast>& y) {
    if (y.ndim() != 1) throw std::invalid_argument("y must be 1-dimensional");
    return Vector(y.data(), y.data() + y.size());
}

py::array_t<double> to_numpy(const Vector& v) {
    py::array_t<double> a(static_cast<py::ssize_t>(v.size()));
    std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
}

py::array_t<double> matrix_to_numpy(const Matrix& M) {
    py::array_t<double> a({static_cast<py::ssize_t>(M.rows), static_cast<py::ssize_t>(M.cols)});
    std::copy(M.data.begin(), M.data.end(), a.mutable_data());
    return a;
}

py::array_t<double> bounds_to_numpy(const Bounds& b) {
    py::array_t<double> a({static_cast<py::ssize_t>(b.dims()), static_cast<py::ssize_t>(2)});
    auto r = a.mutable_unchecked<2>();
    for (size_t i = 0; i < b.dims(); ++i) {
        r(i, 0) = b.lower[i];
        r(i, 1) = b.upper[i];
    }
    return a;
}

std::string config_to_json(const Config& cfg) {
    JsonValue o = JsonValue::object();
    for (const auto& [k, v] : cfg.entries()) o.as_object().emplace_back(k, v);
    return o.dump();
}

py::dict rule_to_dict(const Rule& r) {
    py::dict d;
    d["bounds"] = bounds_to_numpy(r.bounds);
    d["coef"] = to_numpy(r.model.coef);
    d["intercept"] = r.model.intercept;
    if (r.n_classes) d["proba"] = to_numpy(r.proba);
    d["error"] = r.error;
    d["fitness"] = r.fitness;
    d["experience"] = r.experience;
    d["is_fitted"] = r.is_fitted;
    if (r.schema) {
        py::list cats, coefs;
        for (const auto& m : r.categories) {
            const auto members = m.members();
            py::array_t<int64_t> a(static_cast<py::ssize_t>(members.size()));
            for (size_t i = 0; i < members.size(); ++i) a.mutable_data()[i] = members[i];
            cats.append(a);
        }
        if (!r.n_classes)
            for (const auto& v : r.category_coef) coefs.append(to_numpy(v));
        d["categories"] = py::tuple(cats);
        d["category_coef"] = py::tuple(coefs);
    }
    return d;
}

py::object schema_to_dict(const FeatureSchema* s) {
    if (!s) return py::none();
    py::dict d;
    d["categorical_features"] = s->categorical;
    d["cardinalities"] = s->cardinality;
    d["unknown_category"] = std::string(to_string(s->unknown));
    return d;
}

py::dict solution_to_dict(const Solution& s) {
    py::dict d;
    py::array_t<bool> g(static_cast<py::ssize_t>(s.genome.size()));
    for (size_t i = 0; i < s.genome.size(); ++i) g.mutable_data()[i] = s.genome[i] != 0;
    d["genome"] = g;
    d["error"] = s.error;
    d["complexity"] = s.complexity;
    if (s.fitness_fn && s.fitness_fn->is_multi_objective()) d["fitness"] = to_numpy(s.objectives);
    else d["fitness"] = s.fitness;
    return d;
}

py::dict record_to_dict(const IterationRecord& r) {
    py::dict d;
    d["iteration"] = r.iteration;
    d["error"] = r.error;
    d["fitness"] = r.fitness;
    d["complexity"] = r.complexity;
    d["training_score"] = r.training_score;
    d["coverage"] = r.coverage;
    d["mean_experience"] = r.mean_experience;
    d["mean_volume"] = r.mean_volume;
    d["pool_size"] = r.pool_size;
    d["rules_requested"] = r.rules_requested;
    d["rules_accepted"] = r.rules_accepted;
    d["rd_candidates"] = r.rd_candidates;
    d["rd_fits"] = r.rd_fits;
    d["rd_seconds"] = r.rd_seconds;
    d["sc_seconds"] = r.sc_seconds;
    d["early_stopping_counter"] = r.early_stopping_counter;
    d["hypervolume"] = r.hypervolume;
    d["pareto_front_size"] = r.pareto_front_size;
    if (!r.objectives.empty()) d["objectives"] = to_numpy(r.objectives);
    return d;
}

/// Raised from the iteration callback when a Python error is pending (Ctrl+C or
/// an exception of the user callback); the error indicator is already set.
struct Interrupted {};

// ============================================================================ model handle
class Model {
public:
    Model(py::object rule_discovery, py::object solution_composition, py::object matching_type, size_t n_iter,
          size_t n_initial_rules, size_t n_rules, std::optional<uint64_t> random_state, int verbose, int n_jobs,
          int early_stopping_patience, double early_stopping_delta, std::vector<size_t> categorical_features,
          std::vector<uint32_t> categorical_cardinalities, const std::string& unknown_category,
          py::object categorical_mutation, const std::string& default_rule, double oob_tolerance,
          const std::string& out_of_bounds, const std::string& task, uint32_t n_classes) {
        est_ = std::make_unique<SupRB>();
        try {
            est_->default_rule = default_rule_from_string(default_rule);
            est_->task.type = task_type_from_string(task);
            est_->task.n_classes = n_classes;
        } catch (const std::invalid_argument& e) {
            throw ConfigError(e.what());
        }
        set_bounds_policy(oob_tolerance, out_of_bounds);
        est_->categorical_features = std::move(categorical_features);
        est_->categorical_cardinalities = std::move(categorical_cardinalities);
        try {
            est_->unknown_category = unknown_category_from_string(unknown_category);
        } catch (const std::invalid_argument& e) {
            throw ConfigError(e.what());
        }
        // None keeps the C++ default (chosen in SupRB::fit, like the reference's `x or Default()`).
        if (!categorical_mutation.is_none())
            est_->categorical_mutation = build_as<rd::CategoricalMutation>(
                categorical_mutation, "categorical_mutation", "a categorical mutation (CategoryBitFlip, CategoryIncrease)");
        if (!rule_discovery.is_none())
            est_->rule_discovery = build_as<rd::RuleDiscovery>(rule_discovery, "rule_discovery", "a rule discovery");
        if (!solution_composition.is_none())
            est_->solution_composition = build_as<sc::SolutionComposition>(solution_composition, "solution_composition",
                                                                           "a solution composition");
        if (!matching_type.is_none()) {
            const std::string cls = spec_class(matching_type);
            if (!is_supported_matching(cls)) throw ConfigError(std::string("matching_type: ") + kMatchingError);
            if (cls == "suprb.rule.matching.OrderedBound" && !est_->categorical_features.empty())
                throw ConfigError("matching_type: OrderedBound cannot match categorical features; "
                                  "use None or suprb_cpp.rule.matching.MixedBound");
        }
        est_->n_iter = n_iter;
        est_->n_initial_rules = n_initial_rules;
        est_->n_rules = n_rules;
        est_->checked_rule_capacity();  // config errors must precede Python's graceful-exit fit handler
        est_->random_state = random_state;
        est_->verbose = verbose;
        est_->n_jobs = n_jobs;
        est_->early_stopping_patience = early_stopping_patience;
        est_->early_stopping_delta = early_stopping_delta;
        est_->rethrow_errors = true;  // the Python layer turns errors into warnings like suprb does
        est_->print_warnings = false;  // reported by the Python layer (warnings / logging)
    }

    static std::unique_ptr<Model> from_json(const std::string& text) {
        auto m = std::unique_ptr<Model>(new Model());
        m->loaded_ = std::make_unique<json::LoadedModel>(json::load_from_string(text));
        m->loaded_->print_warnings = false;  // reported by the Python layer
        m->json_ = text;
        return m;
    }

    void fit(const py::array_t<double, py::array::c_style | py::array::forcecast>& Xa,
             const py::array_t<double, py::array::c_style | py::array::forcecast>& ya, py::object callback) {
        if (!est_) throw std::logic_error("this model was restored from JSON/pickle and can only predict");
        const Matrix X = to_matrix(Xa);
        const Vector y = to_vector(ya);
        if (X.rows != y.size()) throw std::invalid_argument("X and y have inconsistent numbers of samples");

        est_->on_iteration = [this, &callback](const SupRB& s, size_t) {
            py::gil_scoped_acquire gil;
            if (PyErr_CheckSignals() != 0) throw Interrupted{};
            if (callback.is_none()) return;
            try {
                py::object stop = callback(record_to_dict(s.history().back()));
                if (!stop.is_none() && py::bool_(stop)) est_->request_stop();
            } catch (py::error_already_set& e) {
                e.restore();
                throw Interrupted{};
            }
        };
        py::object sys = py::module_::import("sys");
        py::scoped_ostream_redirect out(std::cout, sys.attr("stdout"));
        py::scoped_estream_redirect err(std::cerr, sys.attr("stderr"));
        try {
            py::gil_scoped_release nogil;
            est_->fit(X, y);
        } catch (const Interrupted&) {
            est_->on_iteration = nullptr;
            throw py::error_already_set();  // the KeyboardInterrupt set by PyErr_CheckSignals
        }
        est_->on_iteration = nullptr;
    }

    /// oob_tolerance / out_of_bounds of the estimator (fitted or loaded). Used at
    /// predict time, so the Python layer passes its current parameters before
    /// each predict(); unchanged values are not written (concurrent predicts).
    void set_bounds_policy(double tolerance, const std::string& mode) {
        BoundsPolicy p;
        try {
            p = {tolerance, out_of_bounds_from_string(mode)};
            p.validate();
        } catch (const std::invalid_argument& e) {
            throw ConfigError(e.what());
        }
        const BoundsPolicy cur = bounds_policy();
        if (cur.tolerance == p.tolerance && cur.mode == p.mode) return;
        if (loaded_) {
            loaded_->bounds_policy = p;
        } else {
            est_->oob_tolerance = p.tolerance;
            est_->out_of_bounds = p.mode;
        }
    }
    BoundsPolicy bounds_policy() const { return loaded_ ? loaded_->bounds_policy : est_->bounds_policy(); }
    py::tuple bounds_policy_tuple() const {
        const BoundsPolicy p = bounds_policy();
        return py::make_tuple(p.tolerance, to_string(p.mode));
    }

    /// Predictions (classification: class codes; with `proba`, the class
    /// probabilities); with `report`, a tuple (predictions, dict) where the dict
    /// holds the PredictionReport as int64 row-index arrays plus per-feature counts.
    py::object predict(const py::array_t<double, py::array::c_style | py::array::forcecast>& Xa, bool report,
                       bool proba) const {
        const Matrix X = to_matrix(Xa);
        Vector pred;
        Matrix P;
        PredictionReport r;
        {
            py::gil_scoped_release nogil;
            PredictionReport* rp = report ? &r : nullptr;
            if (proba) P = loaded_ ? loaded_->predict_proba(X, rp) : est_->predict_proba(X, rp);
            else pred = loaded_ ? loaded_->predict(X, rp) : est_->predict(X, rp);
        }
        py::object out = proba ? py::object(matrix_to_numpy(P)) : py::object(to_numpy(pred));
        if (!report) return out;
        auto rows = [](const std::vector<uint32_t>& v) {
            py::array_t<int64_t> a(static_cast<py::ssize_t>(v.size()));
            std::copy(v.begin(), v.end(), a.mutable_data());
            return a;
        };
        py::dict d;
        d["unmatched"] = rows(r.unmatched);
        d["out_of_bounds"] = rows(r.out_of_bounds);
        d["unknown_category"] = rows(r.unknown_category);
        py::array_t<int64_t> per(static_cast<py::ssize_t>(r.out_of_bounds_per_feature.size()));
        std::copy(r.out_of_bounds_per_feature.begin(), r.out_of_bounds_per_feature.end(), per.mutable_data());
        d["out_of_bounds_per_feature"] = per;
        return py::make_tuple(out, d);
    }

    std::string to_json(int indent) const {
        if (loaded_) {
            if (indent < 0) return json_;
            return JsonValue::parse(json_).dump(indent);
        }
        return json::dump(*est_, "", indent).dump(indent);
    }

    /// Keep only the elitist's rules (Python: SupRB._cleanup()); afterwards predict-only.
    void cleanup() {
        if (loaded_) return;
        const std::string text = to_json(-1);
        loaded_ = std::make_unique<json::LoadedModel>(json::load_from_string(text));
        loaded_->print_warnings = false;
        json_ = text;
        est_.reset();
    }

    bool is_loaded() const { return loaded_ != nullptr; }

    std::string config_json() const {
        if (loaded_) return loaded_->config.dump();
        return config_to_json(est_->get_config());
    }

    py::list pool() const {
        py::list l;
        if (loaded_) {
            for (const auto& r : loaded_->pool) l.append(rule_to_dict(*r));
        } else {
            for (const auto& r : est_->pool()) l.append(rule_to_dict(*r));
        }
        return l;
    }

    /// The fitted default rule; None for JSON files without one (default 0).
    py::object default_rule() const {
        const Rule* r = loaded_ ? loaded_->default_rule.get() : est_->default_rule_model();
        return r ? py::object(rule_to_dict(*r)) : py::none();
    }

    py::dict elitist() const {
        if (loaded_) {
            py::dict d;
            py::array_t<bool> g(static_cast<py::ssize_t>(loaded_->pool.size()));
            std::fill(g.mutable_data(), g.mutable_data() + g.size(), true);
            d["genome"] = g;
            d["error"] = loaded_->elitist_error;
            d["complexity"] = loaded_->elitist_complexity;
            d["fitness"] = py::module_::import("json").attr("loads")(loaded_->elitist_fitness.dump());
            return d;
        }
        return solution_to_dict(est_->elitist());
    }

    py::object pareto_front() const {
        if (loaded_ || !est_->solution_composition) return py::none();
        auto mo = std::dynamic_pointer_cast<sc::MOSolutionComposition>(est_->solution_composition);
        if (!mo) return py::none();
        py::list l;
        for (const Solution* s : mo->pareto_front()) l.append(solution_to_dict(*s));
        return l;
    }

    py::array_t<double> input_space() const {
        return bounds_to_numpy(loaded_ ? loaded_->input_space : est_->input_space());
    }
    size_t step() const { return loaded_ ? 0 : est_->step(); }
    /// Feature schema of the fitted model (None if all features are numeric).
    py::object schema() const { return schema_to_dict(loaded_ ? loaded_->schema.get() : est_->schema().get()); }

    py::list history() const {
        py::list l;
        if (!loaded_)
            for (const auto& r : est_->history()) l.append(record_to_dict(r));
        return l;
    }
    py::list messages() const {
        py::list l;
        if (loaded_) return l;
        for (const auto& m : est_->messages()) {
            const char* level = m.level == FitMessage::Level::Info      ? "info"
                                : m.level == FitMessage::Level::Warning ? "warning"
                                                                        : "error";
            l.append(py::make_tuple(level, m.text));
        }
        return l;
    }
    std::string stop_reason() const { return loaded_ ? std::string() : est_->stop_reason(); }
    size_t initial_rules_accepted() const { return loaded_ ? 0 : est_->initial_rules_accepted(); }
    size_t initial_rules_candidates() const { return loaded_ ? 0 : est_->initial_rules_candidates(); }
    size_t initial_rules_fits() const { return loaded_ ? 0 : est_->initial_rules_fits(); }
    size_t total_rd_candidates() const { return loaded_ ? 0 : est_->total_rd_candidates(); }
    size_t total_rd_fits() const { return loaded_ ? 0 : est_->total_rd_fits(); }
    size_t n_features_in() const { return loaded_ ? loaded_->input_space.dims() : est_->n_features_in(); }
    /// (type, n_classes) of the fitted or loaded model.
    py::tuple task() const {
        const Task& t = loaded_ ? loaded_->task : est_->fitted_task();
        return py::make_tuple(to_string(t.type), t.n_classes);
    }

private:
    Model() = default;
    std::unique_ptr<SupRB> est_;
    std::unique_ptr<json::LoadedModel> loaded_;
    std::string json_;
};

std::string default_config(const std::string& cls) {
    py::dict d;
    d["__class__"] = cls;
    auto c = build_component(d, "c");
    Config cfg;
    write_component(cfg, "c", c.get());
    return config_to_json(cfg);
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "SupRB C++ backend (use suprb_cpp.SupRB)";
    py::register_exception<ConfigError>(m, "ConfigError", PyExc_ValueError);

    py::class_<Model>(m, "Model")
        .def(py::init<py::object, py::object, py::object, size_t, size_t, size_t, std::optional<uint64_t>, int, int,
                      int, double, std::vector<size_t>, std::vector<uint32_t>, const std::string&, py::object,
                      const std::string&, double, const std::string&, const std::string&, uint32_t>(),
             py::arg("rule_discovery"), py::arg("solution_composition"), py::arg("matching_type"), py::arg("n_iter"),
             py::arg("n_initial_rules"), py::arg("n_rules"), py::arg("random_state"), py::arg("verbose"),
             py::arg("n_jobs"), py::arg("early_stopping_patience"), py::arg("early_stopping_delta"),
             py::arg("categorical_features") = std::vector<size_t>{},
             py::arg("categorical_cardinalities") = std::vector<uint32_t>{},
             py::arg("unknown_category") = "dontcare", py::arg("categorical_mutation") = py::none(),
             py::arg("default_rule") = "zero", py::arg("oob_tolerance") = BoundsPolicy{}.tolerance,
             py::arg("out_of_bounds") = "default", py::arg("task") = "regression", py::arg("n_classes") = 0)
        .def_static("from_json", &Model::from_json, py::arg("text"))
        .def("fit", &Model::fit, py::arg("X"), py::arg("y"), py::arg("callback") = py::none())
        .def("history", &Model::history)
        .def("messages", &Model::messages)
        .def_property_readonly("stop_reason", &Model::stop_reason)
        .def_property_readonly("initial_rules_accepted", &Model::initial_rules_accepted)
        .def_property_readonly("initial_rules_candidates", &Model::initial_rules_candidates)
        .def_property_readonly("initial_rules_fits", &Model::initial_rules_fits)
        .def_property_readonly("total_rd_candidates", &Model::total_rd_candidates)
        .def_property_readonly("total_rd_fits", &Model::total_rd_fits)
        .def("predict", &Model::predict, py::arg("X"), py::arg("report") = false, py::arg("proba") = false)
        .def("task", &Model::task)
        .def("to_json", &Model::to_json, py::arg("indent") = -1)
        .def("cleanup", &Model::cleanup)
        .def("config_json", &Model::config_json)
        .def("pool", &Model::pool)
        .def("elitist", &Model::elitist)
        .def("default_rule", &Model::default_rule)
        .def("set_bounds_policy", &Model::set_bounds_policy, py::arg("oob_tolerance"), py::arg("out_of_bounds"))
        .def("bounds_policy", &Model::bounds_policy_tuple)
        .def("pareto_front", &Model::pareto_front)
        .def("input_space", &Model::input_space)
        .def("schema", &Model::schema)
        .def_property_readonly("is_loaded", &Model::is_loaded)
        .def_property_readonly("step", &Model::step)
        .def_property_readonly("n_features_in", &Model::n_features_in)
        .def(py::pickle([](const Model& self) { return self.to_json(-1); },
                        [](const std::string& text) { return Model::from_json(text); }));

    m.def("available_components", [] {
        std::vector<std::string> names;
        for (const auto& [k, _] : registry()) names.push_back(k);
        return names;
    });
    m.def("default_config", &default_config, py::arg("class_name"),
          "Flat sklearn-style parameters of the C++ default instance of a component.");
}
