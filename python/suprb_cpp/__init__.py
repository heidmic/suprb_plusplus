"""SupRB C++ — sklearn-compatible Python interface to the C++ implementation of SupRB.

    from suprb_cpp import SupRB
    from suprb_cpp.optimizer.rule.ns import NoveltySearch
    from suprb_cpp.optimizer.rule.ns.novelty_search_type import MinimalCriteria
    from suprb_cpp.optimizer.solution.spea2 import StrengthParetoEvolutionaryAlgorithm2

All component classes live under the same module paths as in the Python
reference package ``suprb`` (``suprb.X.Y`` -> ``suprb_cpp.X.Y``).
"""

from __future__ import annotations

import sys
import types

from . import _core
from ._components import Component, registry
from ._suprb import (
    DefaultRuleWarning,
    OutOfBoundsWarning,
    PopulationEmptyWarning,
    PredictionWarning,
    Rule,
    Solution,
    SupRB,
    SupRBClassifier,
    SupRBRegressor,
    UnknownCategoryWarning,
    to_spec,
)

__version__ = "1.0.0"


def _install_modules() -> None:
    """Create the ``suprb_cpp.<path>`` modules that mirror ``suprb.<path>``."""
    root = sys.modules[__name__]

    def module(path: str) -> types.ModuleType:
        full = f"{__name__}.{path}" if path else __name__
        if full in sys.modules:
            return sys.modules[full]
        mod = types.ModuleType(full, f"Mirror of suprb.{path} (C++ backend).")
        mod.__all__ = []
        sys.modules[full] = mod
        parent_path, _, leaf = path.rpartition(".")
        setattr(module(parent_path) if parent_path else root, leaf, mod)
        return mod

    for name, cls in sorted(registry().items(), key=lambda kv: kv[0].count(".")):
        parts = name.split(".")[1:]  # drop "suprb"
        mod_path, cls_name = ".".join(parts[:-1]), parts[-1]
        mod = module(mod_path)
        cls.__module__ = mod.__name__
        setattr(mod, cls_name, cls)
        mod.__all__.append(cls_name)
        # Re-export in parent packages, as the reference does (e.g. optimizer.rule.es.ES1xLambda),
        # but never shadow a submodule or an existing name.
        p = mod_path
        while "." in p:
            p = p.rsplit(".", 1)[0]
            parent = module(p)
            if not hasattr(parent, cls_name):
                setattr(parent, cls_name, cls)
                parent.__all__.append(cls_name)

    # suprb.rule.matching.OrderedBound; suprb_cpp.json is a real module
    module("rule.matching")


_install_modules()

from . import json  # noqa: E402  (after the mirror modules)


def available_components() -> list[str]:
    """Fully qualified (suprb) names of all components the C++ backend implements."""
    return list(_core.available_components())


__all__ = ["SupRB", "SupRBRegressor", "SupRBClassifier", "Rule", "Solution", "PopulationEmptyWarning", "PredictionWarning", "OutOfBoundsWarning",
           "UnknownCategoryWarning", "DefaultRuleWarning", "Component", "available_components", "to_spec", "json", "__version__"]
