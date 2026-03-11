"""UI helpers for the local Streamlit app.

This package uses lazy attribute loading to avoid importing heavy dependencies
until they are actually needed.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "ALGO_KEYS": (".adapters", "ALGO_KEYS"),
    "ALGO_LABELS": (".adapters", "ALGO_LABELS"),
    "RunInfo": (".adapters", "RunInfo"),
    "evaluate_policy": (".adapters", "evaluate_policy"),
    "format_run_label": (".adapters", "format_run_label"),
    "list_ui_runs": (".adapters", "list_ui_runs"),
    "load_default_config": (".adapters", "load_default_config"),
    "load_policy": (".adapters", "load_policy"),
    "rollout_policy": (".adapters", "rollout_policy"),
    "train_algorithm": (".adapters", "train_algorithm"),
    "get_algo_comparison_rows": (".academic", "get_algo_comparison_rows"),
    "build_param_change_rows": (".academic", "build_param_change_rows"),
    "build_study_notes_markdown": (".academic", "build_study_notes_markdown"),
    "get_failure_modes": (".academic", "get_failure_modes"),
    "get_algo_description": (".academic", "get_algo_description"),
    "get_algo_formulas": (".academic", "get_algo_formulas"),
    "get_metric_guide": (".academic", "get_metric_guide"),
    "get_policy_formulas": (".academic", "get_policy_formulas"),
    "get_policy_overview": (".academic", "get_policy_overview"),
    "get_algo_suggestions": (".academic", "get_algo_suggestions"),
    "get_training_steps": (".academic", "get_training_steps"),
    "render_change_table_markdown": (".academic", "render_change_table_markdown"),
    "save_study_notes": (".academic", "save_study_notes"),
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
