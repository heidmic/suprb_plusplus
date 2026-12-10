// SupRB C++ — rule discovery via random search (C++ extension, baseline for ES / NS).
#pragma once

#include <string>

#include "suprb/rule_discovery.hpp"

namespace suprb::rd {

/// Random search over rules around chosen origins: a baseline that tells how
/// much of a rule discovery's quality comes from its search and how much from
/// the final selection of its candidates.
///
/// Per call, `n_rules` origins are drawn by `origin_generation` (on the same
/// random stream as ES1xLambda, so both see the same first origins), and
/// `n_candidates` rules are sampled around every origin with `init`, constrained
/// and fitted (rd_candidates = n_rules * n_candidates). Only candidates
/// that match at least one example and pass `acceptance` are eligible.
///
///  final_selection = "fitness": per origin the fittest eligible candidate
///      (ties: the earlier one) — the final selection of
///      ES1xLambda(operator=',', archive_best=true);
///  final_selection = "novelty": all eligible candidates of all origins form
///      one list; up to `n_rules` of them are chosen with select_novel()
///      against the pool — the final selection of NoveltySearch.
///
/// Origins are processed in parallel (n_jobs) with one pre-spawned random stream
/// each, so results do not depend on n_jobs. For "novelty" only the genotype and
/// match set of each eligible candidate is kept (one per distinct match set: the
/// fittest, which select_novel would prefer anyway); the chosen rules are
/// rebuilt and refitted. This refit is counted neither in rd_candidates nor in
/// rd_fits (it repeats a model already counted during the search), so
/// rd_fits does not depend on this memory saving.
struct RandomSearch : RuleDiscovery {
    RandomSearch(size_t n_candidates = 1000, std::string final_selection = "fitness",
                 std::shared_ptr<RuleOriginGeneration> origin_generation = std::make_shared<SquaredError>(),
                 std::shared_ptr<RuleInit> init = std::make_shared<TargetVolumeInit>(),
                 std::shared_ptr<RuleAcceptance> acceptance = std::make_shared<Variance>(),
                 std::shared_ptr<RuleConstraint> constraint = std::make_shared<CombinedConstraint>());

    std::vector<RulePtr> optimize(const Matrix& X, const Vector& y, size_t n_rules) override;

    std::string class_name() const override { return "suprb_cpp.optimizer.rule.rs.RandomSearch"; }
    void write_params(Config& cfg, const std::string& prefix) const override;

    size_t n_candidates;
    std::string final_selection;  // "fitness" or "novelty"
};

}  // namespace suprb::rd
