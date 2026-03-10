from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import streamlit as st
import yaml


@dataclass(frozen=True)
class FieldSpec:
    label: str
    help_text: str
    group: str
    widget: str = "auto"  # auto | select | list | text
    options: tuple[str, ...] | None = None
    min_value: float | None = None
    max_value: float | None = None
    step: float | None = None
    advanced: bool = False


GROUP_DESCRIPTIONS = {
    "Environment and Reproducibility": (
        "Core setup: which environment you train on and how reproducible the run is."
    ),
    "State Discretization": (
        "Only for Q-learning. Turns continuous CartPole states into table indices."
    ),
    "Training Budget and Learning": (
        "How long you train and how aggressively model updates are applied."
    ),
    "Exploration Strategy": (
        "How much the agent tries random actions versus using what it has learned."
    ),
    "Network and Optimizer": (
        "Neural network size and optimizer settings for REINFORCE and DQN."
    ),
    "Stability and Evaluation": (
        "Controls that make training steadier and define final evaluation quality."
    ),
    "Output Artifacts": (
        "Files saved at the end of training (checkpoints, tables)."
    ),
    "Other": "Fields without custom metadata.",
}

ALGO_GROUP_ORDER = {
    "qlearn": [
        "Environment and Reproducibility",
        "State Discretization",
        "Training Budget and Learning",
        "Exploration Strategy",
        "Stability and Evaluation",
        "Output Artifacts",
        "Other",
    ],
    "reinforce": [
        "Environment and Reproducibility",
        "Training Budget and Learning",
        "Network and Optimizer",
        "Stability and Evaluation",
        "Output Artifacts",
        "Other",
    ],
    "dqn": [
        "Environment and Reproducibility",
        "Training Budget and Learning",
        "Exploration Strategy",
        "Network and Optimizer",
        "Stability and Evaluation",
        "Output Artifacts",
        "Other",
    ],
}

ALGO_FIELD_SPECS: dict[str, dict[str, FieldSpec]] = {
    "qlearn": {
        "algo": FieldSpec(
            label="Algorithm",
            help_text=(
                "Which training backend is used. You usually keep this unchanged."
            ),
            group="Environment and Reproducibility",
        ),
        "env_id": FieldSpec(
            label="Environment ID",
            help_text=(
                "Gym environment name. `CartPole-v1` is the standard benchmark here."
            ),
            group="Environment and Reproducibility",
        ),
        "seed": FieldSpec(
            label="Seed",
            help_text=(
                "Random seed. Same seed means a more repeatable run."
            ),
            group="Environment and Reproducibility",
            min_value=0,
            step=1,
        ),
        "n_bins": FieldSpec(
            label="Bins per state dimension",
            help_text=(
                "How finely each state variable is split. More bins = more detail, "
                "but a much larger table."
            ),
            group="State Discretization",
            widget="list",
        ),
        "v_max": FieldSpec(
            label="Max cart velocity (clip)",
            help_text=(
                "Velocity range used for discretization. If too small, many values "
                "get clipped."
            ),
            group="State Discretization",
            min_value=0.1,
            step=0.1,
        ),
        "omega_max": FieldSpec(
            label="Max pole angular velocity (clip)",
            help_text=(
                "Angular velocity range used for discretization."
            ),
            group="State Discretization",
            min_value=0.1,
            step=0.1,
        ),
        "n_episodes": FieldSpec(
            label="Training episodes",
            help_text=(
                "How many full games the agent plays while learning."
            ),
            group="Training Budget and Learning",
            min_value=1,
            step=100,
        ),
        "alpha": FieldSpec(
            label="Alpha (learning rate)",
            help_text=(
                "How strongly new information overwrites old Q-table values."
            ),
            group="Training Budget and Learning",
            min_value=1e-6,
            max_value=1.0,
            step=0.01,
        ),
        "gamma": FieldSpec(
            label="Gamma (discount factor)",
            help_text=(
                "How much the agent values future rewards versus immediate rewards."
            ),
            group="Training Budget and Learning",
            min_value=0.0,
            max_value=0.9999,
            step=0.01,
        ),
        "eps_start": FieldSpec(
            label="Initial epsilon",
            help_text=(
                "Starting randomness in action choice. High means more early exploration."
            ),
            group="Exploration Strategy",
            min_value=0.0,
            max_value=1.0,
            step=0.01,
        ),
        "eps_min": FieldSpec(
            label="Minimum epsilon",
            help_text=(
                "Lowest randomness allowed later in training."
            ),
            group="Exploration Strategy",
            min_value=0.0,
            max_value=1.0,
            step=0.01,
        ),
        "eps_decay": FieldSpec(
            label="Epsilon decay rate",
            help_text=(
                "How quickly exploration drops each episode. Closer to 1.0 means slower decay."
            ),
            group="Exploration Strategy",
            min_value=0.0,
            max_value=1.0,
            step=0.0005,
        ),
        "eval_episodes": FieldSpec(
            label="Evaluation episodes",
            help_text=(
                "How many test episodes are run to report final performance."
            ),
            group="Stability and Evaluation",
            min_value=1,
            step=5,
        ),
        "save_q_table": FieldSpec(
            label="Save Q-table",
            help_text=(
                "If enabled, saves the learned table as `q_table.npy`."
            ),
            group="Output Artifacts",
        ),
    },
    "reinforce": {
        "algo": FieldSpec(
            label="Algorithm",
            help_text=(
                "Which training backend is used."
            ),
            group="Environment and Reproducibility",
        ),
        "env_id": FieldSpec(
            label="Environment ID",
            help_text=(
                "Gym environment name, usually `CartPole-v1`."
            ),
            group="Environment and Reproducibility",
        ),
        "seed": FieldSpec(
            label="Seed",
            help_text=(
                "Random seed for repeatable experiments."
            ),
            group="Environment and Reproducibility",
            min_value=0,
            step=1,
        ),
        "total_episodes": FieldSpec(
            label="Total episodes",
            help_text=(
                "Total number of episodes collected during training."
            ),
            group="Training Budget and Learning",
            min_value=1,
            step=100,
        ),
        "episodes_per_update": FieldSpec(
            label="Episodes per update",
            help_text=(
                "How many episodes are collected before one gradient update."
            ),
            group="Training Budget and Learning",
            min_value=1,
            step=1,
        ),
        "gamma": FieldSpec(
            label="Gamma (discount factor)",
            help_text=(
                "How much future rewards matter when computing returns."
            ),
            group="Training Budget and Learning",
            min_value=0.0,
            max_value=0.9999,
            step=0.01,
        ),
        "lr": FieldSpec(
            label="Learning rate",
            help_text=(
                "Optimizer step size. Too high can make training unstable."
            ),
            group="Network and Optimizer",
            min_value=1e-6,
            step=1e-4,
        ),
        "hidden_sizes": FieldSpec(
            label="Hidden layer sizes",
            help_text=(
                "Neural network width/depth. Example: `[128, 128]`."
            ),
            group="Network and Optimizer",
            widget="list",
        ),
        "activation": FieldSpec(
            label="Activation function",
            help_text=(
                "Non-linear function used in hidden layers (`tanh` or `relu`)."
            ),
            group="Network and Optimizer",
            widget="select",
            options=("tanh", "relu"),
        ),
        "use_running_mean_baseline": FieldSpec(
            label="Use running baseline",
            help_text=(
                "Subtracts a baseline to reduce noisy updates. Usually helps stability."
            ),
            group="Stability and Evaluation",
        ),
        "normalize_returns_within_batch": FieldSpec(
            label="Normalize advantages",
            help_text=(
                "Normalizes update values in each batch to keep gradients well-scaled."
            ),
            group="Stability and Evaluation",
        ),
        "max_grad_norm": FieldSpec(
            label="Gradient clip norm",
            help_text=(
                "Caps gradient size to prevent very large updates."
            ),
            group="Stability and Evaluation",
            min_value=0.0,
            step=0.1,
        ),
        "reseed_each_episode": FieldSpec(
            label="Reseed every episode",
            help_text=(
                "Resets environment seed each episode. More deterministic, but less variation."
            ),
            group="Stability and Evaluation",
            advanced=True,
        ),
        "eval_episodes": FieldSpec(
            label="Evaluation episodes",
            help_text=(
                "Number of test episodes used for final score."
            ),
            group="Stability and Evaluation",
            min_value=1,
            step=5,
        ),
        "device": FieldSpec(
            label="Device",
            help_text=(
                "Compute device, e.g. `cpu` or `cuda`."
            ),
            group="Output Artifacts",
            widget="text",
            advanced=True,
        ),
        "save_checkpoint": FieldSpec(
            label="Save checkpoint",
            help_text=(
                "If enabled, saves policy weights as `policy.pt`."
            ),
            group="Output Artifacts",
        ),
    },
    "dqn": {
        "algo": FieldSpec(
            label="Algorithm",
            help_text=(
                "Which training backend is used."
            ),
            group="Environment and Reproducibility",
        ),
        "env_id": FieldSpec(
            label="Environment ID",
            help_text=(
                "Gym environment name, usually `CartPole-v1`."
            ),
            group="Environment and Reproducibility",
        ),
        "seed": FieldSpec(
            label="Seed",
            help_text=(
                "Random seed for repeatable experiments."
            ),
            group="Environment and Reproducibility",
            min_value=0,
            step=1,
        ),
        "total_steps": FieldSpec(
            label="Total interaction steps",
            help_text=(
                "Total environment steps used for training."
            ),
            group="Training Budget and Learning",
            min_value=1,
            step=1000,
        ),
        "gamma": FieldSpec(
            label="Gamma (discount factor)",
            help_text=(
                "How much future rewards matter in TD targets."
            ),
            group="Training Budget and Learning",
            min_value=0.0,
            max_value=0.9999,
            step=0.01,
        ),
        "batch_size": FieldSpec(
            label="Batch size",
            help_text=(
                "How many replay samples are used per gradient update."
            ),
            group="Training Budget and Learning",
            min_value=1,
            step=8,
        ),
        "replay_capacity": FieldSpec(
            label="Replay buffer size",
            help_text=(
                "Maximum number of past transitions stored in memory."
            ),
            group="Training Budget and Learning",
            min_value=1,
            step=1000,
        ),
        "warmup_steps": FieldSpec(
            label="Warmup steps",
            help_text=(
                "Minimum steps collected before learning starts."
            ),
            group="Training Budget and Learning",
            min_value=0,
            step=100,
        ),
        "eps_start": FieldSpec(
            label="Initial epsilon",
            help_text=(
                "Starting exploration level (random actions)."
            ),
            group="Exploration Strategy",
            min_value=0.0,
            max_value=1.0,
            step=0.01,
        ),
        "eps_final": FieldSpec(
            label="Final epsilon",
            help_text=(
                "Lowest exploration level after decay."
            ),
            group="Exploration Strategy",
            min_value=0.0,
            max_value=1.0,
            step=0.01,
        ),
        "eps_decay_tau": FieldSpec(
            label="Epsilon decay tau",
            help_text=(
                "How quickly exploration decreases over steps. Larger value means slower decay."
            ),
            group="Exploration Strategy",
            min_value=1.0,
            step=500.0,
        ),
        "lr": FieldSpec(
            label="Learning rate",
            help_text=(
                "Optimizer step size for the Q-network."
            ),
            group="Network and Optimizer",
            min_value=1e-6,
            step=1e-4,
        ),
        "hidden_sizes": FieldSpec(
            label="Hidden layer sizes",
            help_text=(
                "Neural network width/depth. Example: `[128, 128]`."
            ),
            group="Network and Optimizer",
            widget="list",
        ),
        "target_sync_interval": FieldSpec(
            label="Target network sync interval",
            help_text=(
                "How often the stable target network is updated from the online network."
            ),
            group="Stability and Evaluation",
            min_value=1,
            step=50,
        ),
        "grad_clip_norm": FieldSpec(
            label="Gradient clip norm",
            help_text=(
                "Caps gradient size to reduce unstable updates."
            ),
            group="Stability and Evaluation",
            min_value=0.0,
            step=0.5,
        ),
        "eval_episodes": FieldSpec(
            label="Evaluation episodes",
            help_text=(
                "Number of test episodes used for the final score."
            ),
            group="Stability and Evaluation",
            min_value=1,
            step=5,
        ),
        "device": FieldSpec(
            label="Device",
            help_text=(
                "Compute device, e.g. `cpu` or `cuda`."
            ),
            group="Output Artifacts",
            widget="text",
            advanced=True,
        ),
        "save_checkpoint": FieldSpec(
            label="Save checkpoint",
            help_text=(
                "If enabled, saves Q-network weights as `q_net.pt`."
            ),
            group="Output Artifacts",
        ),
    },
}


def _list_to_inline_yaml(value: list[Any]) -> str:
    dumped = yaml.safe_dump(value, default_flow_style=True, sort_keys=False)
    return dumped.strip()


def _parse_list_value(raw: str, key: str) -> list[Any]:
    parsed = yaml.safe_load(raw)
    if not isinstance(parsed, list):
        raise ValueError(f"'{key}' must parse as a list.")
    return parsed


def _fmt_default(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _resolve_group(algo: str, key: str) -> str:
    spec = ALGO_FIELD_SPECS.get(algo, {}).get(key)
    return spec.group if spec else "Other"


def _label_for(algo: str, key: str) -> str:
    spec = ALGO_FIELD_SPECS.get(algo, {}).get(key)
    return spec.label if spec else key


def _help_for(algo: str, key: str) -> str | None:
    spec = ALGO_FIELD_SPECS.get(algo, {}).get(key)
    return spec.help_text if spec else None


def _is_advanced(algo: str, key: str) -> bool:
    spec = ALGO_FIELD_SPECS.get(algo, {}).get(key)
    return bool(spec.advanced) if spec else False


def _render_field(
    algo: str,
    key: str,
    value: Any,
    default_value: Any,
    widget_key: str,
) -> Any:
    spec = ALGO_FIELD_SPECS.get(algo, {}).get(key)
    label = _label_for(algo, key)
    help_text = _help_for(algo, key)

    if key == "algo":
        st.text_input(label, value=str(value), key=widget_key, disabled=True, help=help_text)
        st.caption(f"Default: `{_fmt_default(default_value)}`")
        return str(value)

    if spec and spec.widget == "select" and spec.options:
        options = list(spec.options)
        selected = str(value)
        if selected not in options:
            options = [selected, *options]
        selected_idx = options.index(selected)
        out = st.selectbox(label, options=options, index=selected_idx, key=widget_key, help=help_text)
        st.caption(f"Default: `{_fmt_default(default_value)}`")
        return out

    if spec and spec.widget == "list":
        raw = st.text_input(
            label,
            value=_list_to_inline_yaml(value if isinstance(value, list) else []),
            key=widget_key,
            help=help_text,
        )
        try:
            parsed = _parse_list_value(raw=raw, key=key)
        except ValueError as exc:
            st.warning(f"{exc} Reusing previous value for now.")
            parsed = value
        st.caption(f"Default: `{_fmt_default(default_value)}`")
        return parsed

    if isinstance(value, bool):
        out = st.toggle(label, value=value, key=widget_key, help=help_text)
        st.caption(f"Default: `{_fmt_default(default_value)}`")
        return bool(out)

    if isinstance(value, int):
        min_v = int(spec.min_value) if spec and spec.min_value is not None else None
        max_v = int(spec.max_value) if spec and spec.max_value is not None else None
        step = int(spec.step) if spec and spec.step is not None else 1
        out = st.number_input(
            label,
            value=int(value),
            min_value=min_v,
            max_value=max_v,
            step=step,
            key=widget_key,
            help=help_text,
        )
        st.caption(f"Default: `{_fmt_default(default_value)}`")
        return int(out)

    if isinstance(value, float):
        min_v = float(spec.min_value) if spec and spec.min_value is not None else None
        max_v = float(spec.max_value) if spec and spec.max_value is not None else None
        step = float(spec.step) if spec and spec.step is not None else 0.001
        out = st.number_input(
            label,
            value=float(value),
            min_value=min_v,
            max_value=max_v,
            step=step,
            key=widget_key,
            help=help_text,
            format="%.6f",
        )
        st.caption(f"Default: `{_fmt_default(default_value)}`")
        return float(out)

    out = st.text_input(
        label,
        value="" if value is None else str(value),
        key=widget_key,
        help=help_text,
    )
    st.caption(f"Default: `{_fmt_default(default_value)}`")
    return out


def render_config_editor(
    algo: str,
    config: dict[str, Any],
    default_config: dict[str, Any],
    widget_prefix: str,
    show_advanced: bool = False,
) -> dict[str, Any]:
    edited: dict[str, Any] = dict(config)
    grouped: dict[str, list[str]] = {}

    for key in config.keys():
        if _is_advanced(algo, key) and not show_advanced:
            continue
        group = _resolve_group(algo, key)
        grouped.setdefault(group, []).append(key)

    group_order = ALGO_GROUP_ORDER.get(algo, [])
    display_groups = [group for group in group_order if group in grouped]
    for group in grouped.keys():
        if group not in display_groups:
            display_groups.append(group)

    group_cols = st.columns(2)
    for idx, group in enumerate(display_groups):
        keys = grouped[group]
        with group_cols[idx % 2]:
            with st.container(border=True):
                st.markdown(f"**{group}**")
                st.caption(GROUP_DESCRIPTIONS.get(group, ""))
                field_cols = st.columns(2)
                for field_idx, key in enumerate(keys):
                    with field_cols[field_idx % 2]:
                        widget_key = f"{widget_prefix}_{key}"
                        edited[key] = _render_field(
                            algo=algo,
                            key=key,
                            value=config.get(key),
                            default_value=default_config.get(key, "<missing>"),
                            widget_key=widget_key,
                        )

    return edited


def dump_yaml(config: dict[str, Any]) -> str:
    return yaml.safe_dump(config, sort_keys=False).strip()
