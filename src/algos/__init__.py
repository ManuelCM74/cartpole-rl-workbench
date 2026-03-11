"""Algorithm package exports with lazy loading."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "train_dqn": (".dqn", "train_dqn"),
    "evaluate_dqn_greedy": (".dqn", "evaluate_greedy"),
    "train_reinforce": (".reinforce", "train_reinforce"),
    "evaluate_reinforce_greedy": (".reinforce", "evaluate_greedy"),
    "train_qlearn_discrete": (".qlearn_discrete", "train_qlearn_discrete"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attr_name = _EXPORTS[name]
    module = import_module(module_path, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
