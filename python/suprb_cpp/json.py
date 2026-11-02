"""Save / load models in the JSON format of ``suprb.json`` (interchangeable with Python SupRB)."""

from __future__ import annotations

import json
import warnings

from sklearn.linear_model import Ridge

from . import _core
from ._components import registry
from ._suprb import SupRB

__all__ = ["dump", "load", "dumps", "loads"]


def dumps(suprb: SupRB, indent: int | None = None) -> str:
    return suprb.to_json(indent)


def dump(suprb: SupRB, filename: str) -> None:
    """Like ``suprb.json.dump``: also cleans up the estimator (only the elitist's rules remain)."""
    suprb._cleanup()
    with open(filename, "w") as f:
        f.write(suprb.to_json())


def _params_from_config(config: dict) -> dict:
    """Rebuild nested SupRB parameters from the flat config written by ``suprb.json``."""
    classes = registry()
    classes["sklearn.linear_model._ridge.Ridge"] = Ridge

    def build(prefix: str):
        params = {}
        depth = prefix.count("__") + 1 if prefix else 0
        for key, value in config.items():
            if prefix and not key.startswith(prefix + "__"):
                continue
            if key.count("__") != depth:
                continue
            name = key.rsplit("__", 1)[-1]
            if isinstance(value, str) and value.startswith("class:"):
                cls = classes.get(value[len("class:"):])
                if cls is None or value == "class:numpy.ndarray":
                    if value != "class:numpy.ndarray":
                        warnings.warn(f"{key}: {value[6:]} is not available in SupRB C++, parameter left at default")
                    continue
                params[name] = cls(**build(key))
            elif value == "NoneType":
                params[name] = None
            else:
                params[name] = value
        return params

    params = build("")
    valid = SupRB().get_params(deep=False)
    return {k: v for k, v in params.items() if k in valid}


def loads(text: str) -> SupRB:
    model = _core.Model.from_json(text)
    est = SupRB(**_params_from_config(json.loads(text)["config"]))
    est.model_ = model
    est.n_features_in_ = model.n_features_in
    est.is_error_ = False
    est.is_fitted_ = True
    est.history_ = SupRB._history_arrays([])  # not part of the JSON format
    est.stop_reason_ = ""
    est.initial_rules_accepted_ = 0
    return est


def load(filename: str) -> SupRB:
    """Load a model written by ``suprb.json.dump`` or SupRB C++ (predict-only)."""
    with open(filename) as f:
        return loads(f.read())
