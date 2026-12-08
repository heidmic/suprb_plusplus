// SupRB C++ — rule discovery via novelty search (Heider et al. 2023, SN Computer Science).
#pragma once

#include <optional>
#include <typeinfo>

#include "suprb/rule_discovery.hpp"

namespace suprb::rd {

// ================================================================ novelty search types
/// Basic NS: no filtering, no local competition.
struct NoveltySearchType : Component {
    virtual std::vector<RulePtr> filter_rules(const std::vector<RulePtr>& rules) const { return rules; }
    virtual double local_competition(const Rule& /*rule*/, const std::vector<RulePtr>& /*rules*/) const {
        return 0.0;
    }
    /// Does this type read fitness or error? False only for the basic type itself and
    /// for overrides that say so, so a new subclass requires fitness by default.
    virtual bool requires_fitness() const { return typeid(*this) != typeid(NoveltySearchType); }
    std::string class_name() const override {
        return "suprb.optimizer.rule.ns.novelty_search_type.NoveltySearchType";
    }
};

/// Minimal criteria NS (MCNS, default of NoveltySearch): only rules that match
/// enough training examples take part in the novelty computation and selection.
///
/// A rule r is kept if  |match set of r| >= min(P, minimum(r))  with
///  - minimum(r): the absolute minimum. `min_examples_matched` if set; with
///    "auto" (std::nullopt, the default) it is r.n_model_params(), the number
///    of parameters of the rule's local model (regression: features + intercept).
///    With fewer matched examples than parameters the local model is
///    underdetermined and fits its own match set (almost) perfectly, so its
///    error (and fitness) is overly optimistic. If a fixed value is preferred,
///    15 is a good catch-all.
///  - P: the `max_filtered_percentile`-th percentile (numpy linear interpolation)
///    of the match counts of the current population. It lowers the requirement
///    when many rules are small, so at most about max_filtered_percentile % of
///    the population is filtered out and the population never becomes empty.
struct MinimalCriteria : NoveltySearchType {
    explicit MinimalCriteria(std::optional<size_t> min_examples_matched = std::nullopt,
                             double max_filtered_percentile = 25.0);
    std::vector<RulePtr> filter_rules(const std::vector<RulePtr>& rules) const override;
    /// minimum(r) as described above.
    size_t minimum(const Rule& rule) const;
    bool requires_fitness() const override { return false; }  // match counts only
    std::string class_name() const override { return "suprb.optimizer.rule.ns.novelty_search_type.MinimalCriteria"; }
    void write_params(Config& cfg, const std::string& prefix) const override;
    std::optional<size_t> min_examples_matched;  // std::nullopt: "auto"
    double max_filtered_percentile;
};

/// Local competition NS: adds the share of the first `max_neighborhood_range`
/// archive rules that are fitter than the rule.
struct LocalCompetition : NoveltySearchType {
    explicit LocalCompetition(int max_neighborhood_range = 15) : max_neighborhood_range(max_neighborhood_range) {}
    double local_competition(const Rule& rule, const std::vector<RulePtr>& rules) const override;
    std::string class_name() const override { return "suprb.optimizer.rule.ns.novelty_search_type.LocalCompetition"; }
    void write_params(Config& cfg, const std::string& prefix) const override {
        cfg.add(prefix + "max_neighborhood_range", max_neighborhood_range);
    }
    int max_neighborhood_range;
};

// ================================================================ archives
struct Archive : Component {
    /// Add `n` of `rules` to the archive.
    virtual void add(std::vector<RulePtr>& archive, std::vector<RulePtr> rules, size_t n, Rng& rng) const = 0;
    /// Does adding read fitness or error? Default true (see NoveltySearchType).
    virtual bool requires_fitness() const { return true; }
};

/// Adds the n most novel rules (ties: higher experience).
struct ArchiveNovel : Archive {
    void add(std::vector<RulePtr>&, std::vector<RulePtr>, size_t, Rng&) const override;
    bool requires_fitness() const override { return false; }  // novelty and experience
    std::string class_name() const override { return "suprb.optimizer.rule.ns.archive.ArchiveNovel"; }
};

struct ArchiveRandom : Archive {
    void add(std::vector<RulePtr>&, std::vector<RulePtr>, size_t, Rng&) const override;
    bool requires_fitness() const override { return false; }
    std::string class_name() const override { return "suprb.optimizer.rule.ns.archive.ArchiveRandom"; }
};

struct ArchiveNone : Archive {
    void add(std::vector<RulePtr>&, std::vector<RulePtr>, size_t, Rng&) const override {}
    bool requires_fitness() const override { return false; }
    std::string class_name() const override { return "suprb.optimizer.rule.ns.archive.ArchiveNone"; }
};

// ================================================================ novelty calculation
/// novelty(r) = local_competition(r) + mean Hamming distance (of match sets) of r
/// to its k nearest neighbours in archive ∪ current rules (r itself included,
/// as in the reference implementation).
struct NoveltyCalculation : Component {
    explicit NoveltyCalculation(std::shared_ptr<NoveltySearchType> novelty_search_type =
                                    std::make_shared<NoveltySearchType>(),
                                std::shared_ptr<Archive> archive = std::make_shared<ArchiveNovel>(),
                                size_t k_neighbor = 15)
        : novelty_search_type(std::move(novelty_search_type)), archive(std::move(archive)), k_neighbor(k_neighbor) {}

    /// Sets rule->novelty_score and returns the rules that take part in selection.
    virtual std::vector<RulePtr> operator()(const std::vector<RulePtr>& rules,
                                            const std::vector<RulePtr>& archive_rules) const;
    virtual double novelty_from_distances(const Rule& rule, std::vector<double>& distances) const;
    /// Does the novelty calculation (incl. its type and archive) read fitness or error?
    /// The basic calculation does not; every subclass does unless it overrides this
    /// (ProgressiveMinimalCriteria, NoveltyFitnessPareto, NoveltyFitnessBiased do).
    virtual bool requires_fitness() const {
        return typeid(*this) != typeid(NoveltyCalculation) || novelty_search_type->requires_fitness() ||
               archive->requires_fitness();
    }

    std::string class_name() const override { return "suprb.optimizer.rule.ns.novelty_calculation.NoveltyCalculation"; }
    void write_params(Config& cfg, const std::string& prefix) const override;

    std::shared_ptr<NoveltySearchType> novelty_search_type;
    std::shared_ptr<Archive> archive;
    size_t k_neighbor;
};

/// Only rules with fitness >= median fitness take part.
struct ProgressiveMinimalCriteria : NoveltyCalculation {
    using NoveltyCalculation::NoveltyCalculation;
    std::vector<RulePtr> operator()(const std::vector<RulePtr>& rules,
                                    const std::vector<RulePtr>& archive_rules) const override;
    std::string class_name() const override {
        return "suprb.optimizer.rule.ns.novelty_calculation.ProgressiveMinimalCriteria";
    }
};

/// Returns only the (novelty, fitness) Pareto front.
struct NoveltyFitnessPareto : NoveltyCalculation {
    using NoveltyCalculation::NoveltyCalculation;
    std::vector<RulePtr> operator()(const std::vector<RulePtr>& rules,
                                    const std::vector<RulePtr>& archive_rules) const override;
    std::string class_name() const override {
        return "suprb.optimizer.rule.ns.novelty_calculation.NoveltyFitnessPareto";
    }
};

/// novelty = novelty_bias * novelty + (1 - novelty_bias) * fitness / 100
struct NoveltyFitnessBiased : NoveltyCalculation {
    explicit NoveltyFitnessBiased(double novelty_bias = 0.5,
                                  std::shared_ptr<NoveltySearchType> type = std::make_shared<NoveltySearchType>(),
                                  std::shared_ptr<Archive> archive = std::make_shared<ArchiveNovel>(),
                                  size_t k_neighbor = 15)
        : NoveltyCalculation(std::move(type), std::move(archive), k_neighbor), novelty_bias(novelty_bias) {}
    double novelty_from_distances(const Rule& rule, std::vector<double>& distances) const override;
    std::string class_name() const override {
        return "suprb.optimizer.rule.ns.novelty_calculation.NoveltyFitnessBiased";
    }
    void write_params(Config& cfg, const std::string& prefix) const override;
    double novelty_bias;
};

// ================================================================ optimizer
/// (mu + lambda)-style novelty search that returns the `n_rules` most novel children.
/// The default novelty calculation is minimal criteria NS (MinimalCriteria with the
/// "auto" minimum); pass NoveltyCalculation(std::make_shared<NoveltySearchType>()) for plain NS.
///
/// Children are created in pairs (crossover), so every generation produces
/// lambda_eff = 2 * floor(lmbda / 2) candidates; one call costs
/// rd_candidates = mu + n_iter * lambda_eff.
///
/// `budget_per_rule` (C++ extension, optional): fixes the number of candidates per
/// requested rule instead of n_iter. Every call computes
///     n_iter = max(1, ceil((n_rules * budget_per_rule - mu) / lambda_eff))
/// from its own n_rules (also the initial call with n_initial_rules); `n_iter` is
/// then ignored. The budget is met exactly up to rounding to whole generations
/// (at most lambda_eff - 1 more); a warning is issued if lmbda is odd or one
/// generation already exceeds n_rules * budget_per_rule.
///
/// Only matching: if no component requires fitness (requires_fitness() is false)
/// and use_population_for_archive is off, children are only matched (Rule::match),
/// not fitted; the rules offered to the final selection are fitted before it. The
/// result is identical to fitting every child; rd_fits is typically much lower. With
/// use_population_for_archive nearly every child is offered, and fitting them only
/// at the end would lose the reuse of their parents' models, so children are
/// fitted.
struct NoveltySearch : RuleDiscovery {
    NoveltySearch(size_t n_iter = 10, size_t mu = 16, size_t lmbda = 160, size_t roh = 15, size_t n_elitists = 10,
                  bool use_population_for_archive = false,
                  std::shared_ptr<RuleOriginGeneration> origin_generation = std::make_shared<SquaredError>(),
                  std::shared_ptr<RuleInit> init = std::make_shared<HalfnormInit>(),
                  std::shared_ptr<RuleCrossover> crossover = std::make_shared<UniformCrossover>(),
                  std::shared_ptr<RuleMutation> mutation = std::make_shared<Normal>(0.1),
                  std::shared_ptr<RuleSelection> selection = std::make_shared<Random>(),
                  std::shared_ptr<RuleAcceptance> acceptance = std::make_shared<Variance>(),
                  std::shared_ptr<RuleConstraint> constraint = std::make_shared<CombinedConstraint>(),
                  std::shared_ptr<NoveltyCalculation> novelty_calculation =
                      std::make_shared<NoveltyCalculation>(std::make_shared<MinimalCriteria>()),
                  std::optional<size_t> budget_per_rule = std::nullopt);

    std::vector<RulePtr> optimize(const Matrix& X, const Vector& y, size_t n_rules) override;

    /// Do selection or novelty calculation read fitness?
    bool requires_fitness() const;
    /// Are children only matched (see above)?
    bool only_matches() const { return !use_population_for_archive && !requires_fitness(); }
    /// Generations of a call that requests n_rules rules (n_iter or from budget_per_rule).
    size_t generations(size_t n_rules) const;
    /// Candidates per generation: 2 * floor(lmbda / 2).
    size_t lambda_eff() const { return 2 * (lmbda / 2); }

    std::string class_name() const override { return "suprb.optimizer.rule.ns.ns.NoveltySearch"; }
    RuleMutation* rule_mutation() const override { return mutation.get(); }
    void write_params(Config& cfg, const std::string& prefix) const override;

    size_t mu, lmbda, roh, n_elitists;
    bool use_population_for_archive;
    std::shared_ptr<RuleCrossover> crossover;
    std::shared_ptr<RuleMutation> mutation;
    std::shared_ptr<RuleSelection> selection;
    std::shared_ptr<NoveltyCalculation> novelty_calculation;
    std::optional<size_t> budget_per_rule;  // std::nullopt: use n_iter

private:
    /// Score `rules` by novelty, add `n_archive` of them to the archive (all of
    /// them with use_population_for_archive) and return the `n_rules` most novel.
    std::vector<RulePtr> rule_selection(const std::vector<RulePtr>& rules, size_t n_rules, size_t n_archive,
                                        std::vector<RulePtr>& archive, Rng& rng) const;
};

}  // namespace suprb::rd
