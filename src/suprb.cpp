#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>

#include "suprb/bits.hpp"
#include "suprb/suprb.hpp"

namespace suprb {

namespace {
double mean_of(const Vector& y) {
    double mean = 0.0;
    for (double v : y) mean += v;
    return mean / static_cast<double>(y.size());
}

/// Population variance; the baseline for the training score in the history.
double variance_of(const Vector& y) {
    const double mean = mean_of(y);
    double var = 0.0;
    for (double v : y) var += (v - mean) * (v - mean);
    return var / static_cast<double>(y.size());
}

double r2_score(const Vector& y, const Vector& pred) {
    const double mean = mean_of(y);
    double ss_res = 0.0, ss_tot = 0.0;
    for (size_t i = 0; i < y.size(); ++i) {
        ss_res += (y[i] - pred[i]) * (y[i] - pred[i]);
        ss_tot += (y[i] - mean) * (y[i] - mean);
    }
    if (ss_tot == 0.0) return ss_res == 0.0 ? 1.0 : 0.0;
    return 1.0 - ss_res / ss_tot;
}

std::string fitness_str(const Solution& s) {
    std::ostringstream os;
    if (s.fitness_fn && s.fitness_fn->is_multi_objective()) {
        os << '[';
        for (size_t i = 0; i < s.objectives.size(); ++i) os << (i ? ", " : "") << format_double_python(s.objectives[i]);
        os << ']';
    } else {
        os << format_double_python(s.fitness);
    }
    return os.str();
}
}  // namespace

void SupRB::message(FitMessage::Level level, const std::string& text) {
    messages_.push_back({level, text});
    if (level != FitMessage::Level::Info && print_warnings) std::cerr << "SupRB: " << text << std::endl;
}

// Appends one history entry describing the current SC elitist and the pool.
size_t SupRB::total_rd_candidates() const {
    size_t n = initial_counters_.candidates;
    for (const auto& r : history_) n += r.rd_candidates;
    return n;
}

size_t SupRB::total_rd_fits() const {
    size_t n = initial_counters_.fits;
    for (const auto& r : history_) n += r.rd_fits;
    return n;
}

void SupRB::record(const Vector& y, size_t requested, size_t accepted, const rd::RdCounters& counters, double rd_s,
                   double sc_s) {
    IterationRecord r;
    r.iteration = step_;
    r.pool_size = pool_->size();
    r.rules_requested = requested;
    r.rules_accepted = accepted;
    r.rd_candidates = counters.candidates;
    r.rd_fits = counters.fits;
    r.rd_seconds = rd_s;
    r.sc_seconds = sc_s;
    r.early_stopping_counter = early_stopping_counter_;
    if (const Solution* el = solution_composition->elitist()) {
        r.error = el->error;
        r.complexity = el->complexity;
        if (el->fitness_fn && el->fitness_fn->is_multi_objective()) r.objectives = el->objectives;
        else r.fitness = el->fitness;
        if (task_.is_classification()) r.training_score = 1.0 - el->error;
        else if (y_variance_ > 0.0) r.training_score = 1.0 - el->error / y_variance_;

        // Coverage = share of training samples matched by at least one selected rule
        // (union of the rules' match bitsets); volume is relative to the input space.
        const size_t n = y.size();
        std::vector<uint64_t> covered((n + 63) / 64, 0);
        const double space = space_volume(*input_space_, schema_.get());
        double exp_sum = 0.0, vol_sum = 0.0;
        size_t n_rules_el = 0;
        for (size_t i = 0; i < el->genome.size() && i < pool_->size(); ++i) {
            if (!el->genome[i]) continue;
            const Rule& rule = *(*pool_)[i];
            ++n_rules_el;
            exp_sum += rule.experience;
            vol_sum += rule.volume();
            for (size_t w = 0; w < covered.size() && w < rule.match_bits.size(); ++w) covered[w] |= rule.match_bits[w];
        }
        size_t hits = 0;
        for (uint64_t w : covered) hits += static_cast<size_t>(popcount64(w));
        r.coverage = n ? static_cast<double>(hits) / static_cast<double>(n) : 0.0;
        if (n_rules_el) {
            r.mean_experience = exp_sum / static_cast<double>(n_rules_el);
            if (space > 0.0) r.mean_volume = vol_sum / static_cast<double>(n_rules_el) / space;
        }
    }
    if (auto mo = std::dynamic_pointer_cast<sc::MOSolutionComposition>(solution_composition)) {
        r.pareto_front_size = mo->pareto_front().size();
        if (r.pareto_front_size) r.hypervolume = mo->hypervolume();
    }
    history_.push_back(std::move(r));
}

void SupRB::log(const std::string& msg, int priority) const {
    if (verbose >= priority) std::cout << '[' << (step_ + 1) << '/' << n_iter << "] " << msg << std::endl;
}

size_t SupRB::checked_rule_capacity() const {
    if (n_iter && n_rules > (std::numeric_limits<size_t>::max() - n_initial_rules) / n_iter)
        throw std::invalid_argument("configured rule capacity overflows size_t");
    const auto capacity = std::max<size_t>(1, n_initial_rules + n_iter * n_rules);
    if (solution_composition && solution_composition->init) {
        const auto* f = dynamic_cast<const ComplexitySolutionFitness*>(solution_composition->init->fitness.get());
        if (f && f->complexity_reference && *f->complexity_reference < capacity)
            throw std::invalid_argument("complexity_reference (" + std::to_string(*f->complexity_reference) +
                                        ") is smaller than configured rule capacity (" + std::to_string(capacity) + ")");
    }
    return capacity;
}

SupRB& SupRB::fit(const Matrix& X, const Vector& y) {
    if (X.rows == 0 || X.cols == 0) throw std::invalid_argument("SupRB::fit: X must be a non-empty 2D matrix");
    if (X.rows != y.size()) throw std::invalid_argument("SupRB::fit: X and y have inconsistent numbers of samples");
    if (X.rows > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("SupRB::fit: too many samples (match sets use 32-bit indices)");
    bounds_policy().validate();  // fail early rather than at the first predict()
    const size_t capacity = checked_rule_capacity();
    task_ = task;
    if (task.is_classification()) {
        if (!task_.n_classes) {
            double max_code = 0.0;
            for (double v : y)
                if (v > max_code && std::isfinite(v)) max_code = v;
            task_.n_classes = max_code < 4294967295.0 ? static_cast<uint32_t>(max_code) + 1 : 0;
        }
        if (task_.n_classes < 2) throw std::invalid_argument("SupRB::fit: classification needs at least 2 classes");
        check_class_codes(y, task_.n_classes, "SupRB::fit");
        if (default_rule == DefaultRule::Linear)
            throw std::invalid_argument("SupRB::fit: default_rule 'linear' is not available for classification");
    }

    // Graceful-exit state (mirrors the Python placeholder elitist).
    early_stopping_counter_ = 0;
    previous_fitness_ = 0.0;
    is_error_ = false;
    is_fitted_ = false;
    step_ = 0;
    stop_requested_ = false;
    history_.clear();
    messages_.clear();
    stop_reason_.clear();
    initial_rules_accepted_ = 0;
    initial_counters_ = {};
    last_counters_ = {};
    y_variance_ = variance_of(y);
    elitist_ = Solution({}, nullptr, std::make_shared<ErrorExperienceHeuristic>(), std::make_shared<PseudoBIC>());
    elitist_.fitness = 0.0;
    elitist_.error = 99999.0;
    elitist_.complexity = 99999;

    n_features_in_ = X.cols;

    // Random state: 2 * n_iter + 1 child seeds, laid out like the reference
    // (RD seeds at even, SC seeds at odd positions, initial-rule seed last).
    const uint64_t master = random_state ? *random_state : (static_cast<uint64_t>(std::random_device{}()) << 32) ^
                                                               std::random_device{}();
    Rng rng(master);
    const auto seeds = rng.spawn_seeds(2 * n_iter + 1);
    rule_discovery_seeds_.clear();
    solution_composition_seeds_.clear();
    for (size_t i = 0; i < n_iter; ++i) {
        rule_discovery_seeds_.push_back(seeds[2 * i]);
        solution_composition_seeds_.push_back(seeds[2 * i + 1]);
    }
    initial_rule_seed_ = seeds.back();

    // Components (defaults as in the reference).
    if (!rule_discovery) rule_discovery = std::make_shared<rd::ES1xLambda>();
    if (!solution_composition) solution_composition = std::make_shared<sc::GeneticAlgorithm>();
    rule_discovery->n_jobs = n_jobs;
    solution_composition->n_jobs = n_jobs;
    rule_discovery->reset();
    solution_composition->reset();

    // Bounds that were not provided are estimated from the data.
    schema_ = make_schema(X);
    rule_discovery->set_schema(schema_, categorical_mutation);
    rule_discovery->set_bounds_if_missing(std::make_shared<const Bounds>(estimate_bounds(X)));
    input_space_ = rule_discovery->init && rule_discovery->init->bounds ? rule_discovery->init->bounds
                                                                         : std::make_shared<const Bounds>(estimate_bounds(X));

    // The default rule is fitted once on all training data; every solution mixes it in.
    if (rule_discovery->init) rule_discovery->init->n_classes = task_.n_classes;
    default_rule_ = make_default_rule(default_rule, X, y, schema_, input_space_,
                                      rule_discovery->init ? rule_discovery->init->model.alpha : 0.01, task_.n_classes);
    solution_composition->init->mixing->default_rule = default_rule_;
    solution_composition->init->mixing->task = task_;

    // Fresh pool; solutions and optimizers refer to it by pointer.
    pool_ = std::make_shared<Pool>();
    solution_composition->pool = pool_.get();
    solution_composition->init->fitness->max_genome_length = capacity;
    rule_discovery->pool = pool_.get();

    // Runs one phase; on an exception either rethrows or, like the reference,
    // ends the fit gracefully with a model that predicts 0. Returns true on error.
    auto guarded = [&](auto&& fn) {
        try {
            fn();
            return false;
        } catch (const std::exception& e) {
            stop_reason_ = "error";
            if (rethrow_errors) throw;
            message(FitMessage::Level::Error,
                    std::string("an error has occurred (likely due to a bad configuration): ") + e.what());
            is_fitted_ = true;
            is_error_ = true;
            rule_discovery->elitist = nullptr;
            return true;
        }
    };

    using clock = std::chrono::steady_clock;
    auto seconds_since = [](clock::time_point t0) {
        return std::chrono::duration<double>(clock::now() - t0).count();
    };

    if (n_initial_rules > 0) {
        if (guarded([&] { discover_rules(X, y, /*initial=*/true); })) return *this;
        initial_rules_accepted_ = last_accepted_;
        initial_counters_ = last_counters_;
    }

    stop_reason_ = "completed";
    for (step_ = 0; step_ < n_iter; ++step_) {
        const auto t0 = clock::now();
        if (guarded([&] { discover_rules(X, y, /*initial=*/false); })) return *this;
        const double rd_s = seconds_since(t0);
        const auto t1 = clock::now();
        if (guarded([&] { compose_solution(X, y); })) return *this;
        const double sc_s = seconds_since(t1);

        if (verbose >= 2) {
            if (const Solution* el = solution_composition->elitist()) {
                std::ostringstream os;
                os << "Statistics: {'error': " << format_double_python(el->error) << ", 'fitness': " << fitness_str(*el)
                   << ", 'complexity': " << el->complexity << ", 'score': "
                   << format_double_python(training_score(y, el->predict(X, /*cache=*/true))) << ", 'pool': " << pool_->size()
                   << '}';
                log(os.str(), 2);
            }
        }
        // Counter is updated before recording, so history shows the state that decided the stop.
        const bool early = check_early_stopping();
        record(y, n_rules, last_accepted_, last_counters_, rd_s, sc_s);
        if (on_iteration) on_iteration(*this, step_);

        if (early) {
            stop_reason_ = "early_stopping";
            break;
        }
        if (stop_requested_) {
            stop_reason_ = "callback";
            message(FitMessage::Level::Info, "Execution was stopped by request after iteration " +
                                                 std::to_string(step_ + 1) + " of " + std::to_string(n_iter) + ".");
            if (verbose >= 1) std::cout << messages_.back().text << std::endl;
            break;
        }
        if (!solution_composition->is_multi_objective())
            if (const Solution* el = solution_composition->elitist()) previous_fitness_ = el->fitness;
    }

    if (const Solution* el = solution_composition->elitist()) {
        elitist_ = *el;
    } else {
        // n_iter == 0 and no initial rules composed: empty solution over the pool.
        const auto& init = solution_composition->init;
        elitist_ = Solution(std::vector<uint8_t>(pool_->size(), 0), pool_.get(), init->mixing, init->fitness);
        elitist_.fit(X, y);
    }
    // The pool may have grown after the last SC (cannot happen in the main loop, but be safe).
    elitist_.genome.resize(pool_->size(), 0);
    is_fitted_ = true;

    std::vector<uint8_t> matched;
    elitist_.predict(X, /*cache=*/true, &matched);
    const size_t n_default = static_cast<size_t>(std::count(matched.begin(), matched.end(), uint8_t{0}));
    if (n_default > 0) {
        std::ostringstream os;
        os << n_default << " of " << X.rows << " training samples are not matched by any rule of the elitist "
           << "and are predicted by the default rule ('" << to_string(default_rule) << "').";
        message(FitMessage::Level::Info, os.str());
    }

    if (verbose >= 1)
        std::cout << "Final training score: " << format_double_python(training_score(y, elitist_.predict(X, true)))
                  << " (error " << format_double_python(elitist_.error) << ", complexity " << elitist_.complexity
                  << ", pool size " << pool_->size() << ")" << std::endl;
    return *this;
}

void SupRB::discover_rules(const Matrix& X, const Vector& y, bool initial) {
    const size_t n = initial ? n_initial_rules : n_rules;
    log("Generating " + std::to_string(n) + " rules", 4);

    rule_discovery->elitist = solution_composition->elitist();
    rule_discovery->seed = initial ? initial_rule_seed_ : rule_discovery_seeds_.at(step_);
    rule_discovery->counters = {};
    rule_discovery->warnings.clear();
    std::vector<RulePtr> new_rules = rule_discovery->optimize(X, y, n);
    last_counters_ = rule_discovery->counters;
    for (const auto& w : rule_discovery->warnings) {
        // Budget warnings repeat in every iteration: report each text once per fit.
        const bool known = std::any_of(messages_.begin(), messages_.end(), [&](const FitMessage& m) {
            return m.level == FitMessage::Level::Warning && m.text == w;
        });
        if (!known) message(FitMessage::Level::Warning, w);
    }
    rule_discovery->elitist = nullptr;  // points into SC state that is about to change

    last_accepted_ = new_rules.size();
    pool_->insert(pool_->end(), new_rules.begin(), new_rules.end());
    if (pool_->empty())
        message(FitMessage::Level::Warning,
                "warning: the population is empty, even after generating rules. "
                "Solution optimization will be skipped.");
}

void SupRB::compose_solution(const Matrix& X, const Vector& y) {
    log("Optimizing populations", 4);
    solution_composition->seed = solution_composition_seeds_.at(step_);
    solution_composition->optimize(X, y);
}

bool SupRB::check_early_stopping() {
    if (early_stopping_patience <= 0 || solution_composition->is_multi_objective()) return false;
    const Solution* el = solution_composition->elitist();
    if (!el) return false;
    const double diff = el->fitness - previous_fitness_;
    if (diff > early_stopping_delta) {
        early_stopping_counter_ = 0;
    } else if (early_stopping_patience <= ++early_stopping_counter_) {
        std::ostringstream os;
        os << "Execution was stopped early after " << early_stopping_patience
           << " cycles with no significant changes.\nThe elitist fitness value was: "
           << format_double_python(previous_fitness_);
        message(FitMessage::Level::Info, os.str());
        if (verbose >= 1) std::cout << os.str() << std::endl;
        return true;
    }
    return false;
}

// Validates the categorical configuration against X and builds the feature schema
// (nullptr for purely numeric data). Cardinalities default to max code + 1.
SchemaPtr SupRB::make_schema(const Matrix& X) const {
    if (categorical_features.empty()) {
        if (!categorical_cardinalities.empty())
            throw std::invalid_argument("SupRB::fit: categorical_cardinalities given without categorical_features");
        return nullptr;
    }
    if (!categorical_cardinalities.empty() && categorical_cardinalities.size() != categorical_features.size())
        throw std::invalid_argument("SupRB::fit: categorical_cardinalities must have one entry per categorical feature");
    std::vector<uint32_t> k(categorical_features.size(), 0);
    for (size_t p = 0; p < categorical_features.size(); ++p) {
        const size_t j = categorical_features[p];
        if (j >= X.cols)
            throw std::invalid_argument("SupRB::fit: categorical feature index " + std::to_string(j) +
                                        " out of range (X has " + std::to_string(X.cols) + " features)");
        double max_code = -1.0;
        for (size_t i = 0; i < X.rows; ++i) {
            const double v = X(i, j);
            if (!(v >= 0.0) || v != std::floor(v) || v > 4294967294.0)
                throw std::invalid_argument("SupRB::fit: categorical feature " + std::to_string(j) +
                                            " must hold integer codes >= 0 (row " + std::to_string(i) + ")");
            max_code = std::max(max_code, v);
        }
        if (categorical_cardinalities.empty()) {
            k[p] = static_cast<uint32_t>(max_code) + 1;
        } else {
            k[p] = categorical_cardinalities[p];
            if (max_code >= static_cast<double>(k[p]))
                throw std::invalid_argument("SupRB::fit: categorical feature " + std::to_string(j) + " has code " +
                                            format_double_python(max_code) + " but only " + std::to_string(k[p]) +
                                            " categories");
        }
    }
    return std::make_shared<const FeatureSchema>(X.cols, categorical_features, k, unknown_category);
}

double SupRB::training_score(const Vector& y, const Vector& pred) const {
    return task_.is_classification() ? balanced_accuracy(y, pred, task_.n_classes) : r2_score(y, pred);
}

Matrix SupRB::predict_proba(const Matrix& X, PredictionReport* report) const {
    if (!task_.is_classification()) throw std::logic_error("SupRB::predict_proba: the model is not a classifier");
    Matrix P;
    if (is_error_) {
        predict(X, report);  // validation and report
        return Matrix(X.rows, task_.n_classes, 1.0 / static_cast<double>(task_.n_classes));
    }
    predict_impl(X, report, &P);
    return P;
}

Vector SupRB::predict(const Matrix& X, PredictionReport* report) const { return predict_impl(X, report, nullptr); }

Vector SupRB::predict_impl(const Matrix& X, PredictionReport* report, Matrix* proba) const {
    if (!is_fitted_) throw std::logic_error("SupRB::predict: model is not fitted");
    if (X.cols != n_features_in_)
        throw std::invalid_argument("SupRB::predict: X has " + std::to_string(X.cols) + " features, expected " +
                                    std::to_string(n_features_in_));
    if (is_error_) {
        // Graceful-exit model: no rules, every sample gets the default prediction 0.
        if (report) {
            check_inputs(X, *input_space_, schema_.get(), *report, bounds_policy().tolerance);
            report->unmatched = rows_of(std::vector<uint8_t>(X.rows, 1));
        }
        return Vector(X.rows, 0.0);
    }
    return predict_with_report(*elitist_.mixing, elitist_.subpopulation(), X, *input_space_, schema_.get(),
                               bounds_policy(), report, print_warnings, proba);
}

Config SupRB::get_config() const {
    Config cfg;
    // Written only when it differs from the reference behaviour, so that the
    // Python reference can still read the configuration of default models.
    if (default_rule != DefaultRule::Zero) cfg.add("default_rule", to_string(default_rule));
    cfg.add("early_stopping_delta", early_stopping_delta);
    // Like default_rule: only when not the C++ defaults (the loader falls back to them).
    const BoundsPolicy bp;
    if (oob_tolerance != bp.tolerance) cfg.add("oob_tolerance", oob_tolerance);
    if (out_of_bounds != bp.mode) cfg.add("out_of_bounds", to_string(out_of_bounds));
    cfg.add("early_stopping_patience", early_stopping_patience);
    // The C++ port always uses OrderedBound. Exporting it explicitly (instead of
    // Python's default None) is also what suprb.json.load() needs to restore rules.
    // With categorical features the rules are mixed (intervals + category sets),
    // which the Python reference cannot represent.
    cfg.add("matching_type__bounds", "class:numpy.ndarray");
    cfg.add("matching_type", categorical_features.empty() ? "class:suprb.rule.matching.OrderedBound"
                                                          : "class:suprb_cpp.rule.matching.MixedBound");
    if (!categorical_features.empty()) {
        JsonValue idx = JsonValue::array();
        for (size_t j : categorical_features) idx.push_back(static_cast<int64_t>(j));
        cfg.add("categorical_features", idx);
        if (categorical_cardinalities.empty()) {
            cfg.add("categorical_cardinalities", "NoneType");
        } else {
            JsonValue card = JsonValue::array();
            for (uint32_t k : categorical_cardinalities) card.push_back(static_cast<int64_t>(k));
            cfg.add("categorical_cardinalities", card);
        }
        if (categorical_mutation) write_component(cfg, "categorical_mutation", categorical_mutation.get());
        else cfg.add("categorical_mutation", "NoneType");
        cfg.add("unknown_category", to_string(unknown_category));
    }
    cfg.add("n_initial_rules", n_initial_rules);
    cfg.add("n_iter", n_iter);
    cfg.add("n_jobs", n_jobs);
    cfg.add("n_rules", n_rules);
    if (random_state) cfg.add("random_state", static_cast<unsigned long long>(*random_state));
    else cfg.add("random_state", "NoneType");
    write_component(cfg, "rule_discovery", rule_discovery.get());
    write_component(cfg, "solution_composition", solution_composition.get());
    cfg.add("verbose", verbose);
    Config sorted;
    detail::append_sorted_top_level(sorted, cfg);
    return sorted;
}

}  // namespace suprb
