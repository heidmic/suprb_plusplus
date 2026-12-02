"""scikit-learn's estimator checks (sklearn.utils.estimator_checks) for SupRB and SupRBClassifier.

A small configuration keeps the run short (a few seconds instead of about a
minute with the defaults); the checks test the API, not model quality
(the estimators set the poor_score tag). Default construction is covered by
check_parameters_default_constructible regardless of the parameters below.
The set of checks depends on the installed scikit-learn version.
"""

from sklearn.utils.estimator_checks import parametrize_with_checks

from suprb_cpp import SupRB, SupRBClassifier
from suprb_cpp.optimizer.rule.es import ES1xLambda
from suprb_cpp.optimizer.solution.ga import GeneticAlgorithm


def small_params():
    return dict(
        rule_discovery=ES1xLambda(n_iter=50, delay=10),
        solution_composition=GeneticAlgorithm(n_iter=8),
        n_iter=2,
        verbose=0,
    )


@parametrize_with_checks([SupRB(**small_params()), SupRBClassifier(**small_params())])
def test_sklearn_estimator_checks(estimator, check):
    check(estimator)
