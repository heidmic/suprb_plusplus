// SupRB C++ — rule discovery via (1,lambda)/(1+lambda)/(1&lambda) evolution strategy.
#pragma once

#include "suprb/rule_discovery.hpp"

namespace suprb::rd {

/// The 1xLambda evolution strategy, x in {',', '+', '&'} (Heider et al. 2023).
///
/// One ES run per new rule; runs are independent and executed in parallel when
/// n_jobs > 1 (each run has its own pre-spawned random stream, so results do
/// not depend on n_jobs). Initial and mutated rules must cover the chosen origin;
/// a configured constraint that excludes it is an error.
///
///  ','  replace the parent by the best child in every generation
///  '+'  the parent competes with its children
///  '&'  like ',', but the last `delay` parents are archived. If the oldest of
///       them is at least as fit as all of its `delay` successors (the newer
///       parents and the child just selected), the run stops early and returns
///       that oldest parent. Without an early stop within n_iter generations,
///       the fittest parent of the run is returned (not the last one). In both
///       cases the result is the fittest parent the run produced.
///
/// `archive_best` (',' only, C++ extension): return the fittest rule that passed
/// `acceptance` among all rules evaluated in the run (start rule and every
/// child, ties: the earlier one) instead of the last parent; none if no rule
/// was accepted. This is the final selection of RandomSearch(final_selection=
/// "fitness"), so both differ only in how the candidates are generated.
struct ES1xLambda : RuleDiscovery {
    ES1xLambda(size_t n_iter = 10000, size_t lmbda = 20, char op = '&', size_t delay = 146,
               std::shared_ptr<RuleOriginGeneration> origin_generation = std::make_shared<SquaredError>(),
               std::shared_ptr<RuleInit> init = std::make_shared<MeanInit>(),
               std::shared_ptr<RuleMutation> mutation = std::make_shared<HalfnormIncrease>(1.22),
               std::shared_ptr<RuleSelection> selection = std::make_shared<Fittest>(),
               std::shared_ptr<RuleAcceptance> acceptance = std::make_shared<Variance>(),
               std::shared_ptr<RuleConstraint> constraint = std::make_shared<CombinedConstraint>(),
               bool archive_best = false);

    std::vector<RulePtr> optimize(const Matrix& X, const Vector& y, size_t n_rules) override;

    /// Constrain and fit the start rule, then evolve it without losing its original point.
    /// `counters` (optional) counts the start rule and every child (see RdCounters).
    RulePtr optimize_single(const Matrix& X, const Vector& y, RulePtr initial_rule, Vector origin, Rng& rng,
                            RdCounters* counters = nullptr) const;

    std::string class_name() const override { return "suprb.optimizer.rule.es.es.ES1xLambda"; }
    RuleMutation* rule_mutation() const override { return mutation.get(); }
    void write_params(Config& cfg, const std::string& prefix) const override;

    size_t lmbda;
    char op;
    size_t delay;
    bool archive_best;
    std::shared_ptr<RuleMutation> mutation;
    std::shared_ptr<RuleSelection> selection;
};

}  // namespace suprb::rd
