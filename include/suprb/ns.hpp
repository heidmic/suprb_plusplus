// SupRB C++ — rule discovery via novelty search (Heider et al. 2023, SN Computer Science).
#pragma once

#include "suprb/rule_discovery.hpp"

namespace suprb::rd {

// ================================================================ novelty search types
/// Basic NS: no filtering, no local competition.
struct NoveltySearchType : Component {
    virtual std::vector<RulePtr> filter_rules(const std::vector<RulePtr>& rules) const { return rules; }
    virtual double local_competition(const Rule& /*rule*/, const std::vector<RulePtr>& /*rules*/) const {
        return 0.0;
    }
    std::string class_name() const override {
        return "suprb.optimizer.rule.ns.novelty_search_type.NoveltySearchType";
    }
};

/// Minimal criteria NS: rules must match at least the min_examples_matched-th
/// percentile (capped at 25 examples) of matched examples.
struct MinimalCriteria : NoveltySearchType {
    explicit MinimalCriteria(int min_examples_matched = 15) : min_examples_matched(min_examples_matched) {}
    std::vector<RulePtr> filter_rules(const std::vector<RulePtr>& rules) const override;
    std::string class_name() const override { return "suprb.optimizer.rule.ns.novelty_search_type.MinimalCriteria"; }
    void write_params(Config& cfg, const std::string& prefix) const override {
        cfg.add(prefix + "min_examples_matched", min_examples_matched);
    }
    int min_examples_matched;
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
};

/// Adds the n most novel rules (ties: higher experience).
struct ArchiveNovel : Archive {
    void add(std::vector<RulePtr>&, std::vector<RulePtr>, size_t, Rng&) const override;
    std::string class_name() const override { return "suprb.optimizer.rule.ns.archive.ArchiveNovel"; }
};

struct ArchiveRandom : Archive {
    void add(std::vector<RulePtr>&, std::vector<RulePtr>, size_t, Rng&) const override;
    std::string class_name() const override { return "suprb.optimizer.rule.ns.archive.ArchiveRandom"; }
};

struct ArchiveNone : Archive {
    void add(std::vector<RulePtr>&, std::vector<RulePtr>, size_t, Rng&) const override {}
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
                  std::shared_ptr<NoveltyCalculation> novelty_calculation = std::make_shared<NoveltyCalculation>());

    std::vector<RulePtr> optimize(const Matrix& X, const Vector& y, size_t n_rules) override;

    std::string class_name() const override { return "suprb.optimizer.rule.ns.ns.NoveltySearch"; }
    RuleMutation* rule_mutation() const override { return mutation.get(); }
    void write_params(Config& cfg, const std::string& prefix) const override;

    size_t mu, lmbda, roh, n_elitists;
    bool use_population_for_archive;
    std::shared_ptr<RuleCrossover> crossover;
    std::shared_ptr<RuleMutation> mutation;
    std::shared_ptr<RuleSelection> selection;
    std::shared_ptr<NoveltyCalculation> novelty_calculation;

private:
    /// Score `rules` by novelty, add `n_archive` of them to the archive (all of
    /// them with use_population_for_archive) and return the `n_rules` most novel.
    std::vector<RulePtr> rule_selection(const std::vector<RulePtr>& rules, size_t n_rules, size_t n_archive,
                                        std::vector<RulePtr>& archive, Rng& rng) const;
};

}  // namespace suprb::rd
