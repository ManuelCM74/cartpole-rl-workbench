from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components

from src.ui.adapters import (
    ALGO_KEYS,
    ALGO_LABELS,
    evaluate_policy,
    format_run_label,
    list_ui_runs,
    load_default_config,
    load_policy,
    rollout_policy,
    train_algorithm,
)
from src.ui.academic import (
    get_algo_comparison_rows,
    build_param_change_rows,
    build_study_notes_markdown,
    get_failure_modes,
    get_algo_description,
    get_algo_formulas,
    get_metric_guide,
    get_policy_formulas,
    get_policy_overview,
    get_algo_suggestions,
    get_training_steps,
    render_change_table_markdown,
    save_study_notes,
)
from src.ui.cartpole_anim import build_cartpole_animation_html, build_state_traces_figure
from src.ui.config_editor import dump_yaml, render_config_editor
from src.ui.metrics import (
    build_eval_returns_figure,
    build_training_figure,
    latest_snapshot,
    load_metrics_rows,
)

RUNS_ROOT = Path("runs/ui")
ALGO_BY_LABEL = {label: key for key, label in ALGO_LABELS.items()}


def _format_value(value: Any) -> str:
    if isinstance(value, float):
        if value != value:  # NaN check
            return "nan"
        return f"{value:.4f}"
    return str(value)


def _init_state() -> None:
    if "ui_configs" not in st.session_state:
        st.session_state["ui_configs"] = {}
    if "last_trained_run" not in st.session_state:
        st.session_state["last_trained_run"] = None
    if "last_eval" not in st.session_state:
        st.session_state["last_eval"] = None
    if "last_rollout" not in st.session_state:
        st.session_state["last_rollout"] = None

    for algo in ALGO_KEYS:
        if algo not in st.session_state["ui_configs"]:
            st.session_state["ui_configs"][algo] = load_default_config(algo)
        version_key = f"cfg_version_{algo}"
        if version_key not in st.session_state:
            st.session_state[version_key] = 0


def _selected_run_index(runs: list, algo: str) -> int:
    last_run = st.session_state.get("last_trained_run")
    if not last_run:
        return 0
    for idx, run in enumerate(runs):
        if run.algo == algo and str(run.run_dir) == str(last_run):
            return idx
    return 0


st.set_page_config(page_title="CartPole RL UI", layout="wide")
st.title("CartPole RL Workbench")
st.caption(
    "Train, evaluate, and visualize Q-learning, REINFORCE, and DQN using the repository training code."
)
with st.expander("New to RL? Read this first", expanded=True):
    st.markdown(
        "This app is designed to be usable even if you are not from a technical background."
    )
    st.markdown("1. Pick an algorithm.")
    st.markdown("2. Adjust parameters in the cards. Each field explains what it does.")
    st.markdown("3. Click **Start Training**.")
    st.markdown("4. Check Metrics, Evaluation, and Rollout Animation.")
    st.markdown(
        "Tip: start with defaults, then change only 1-2 parameters at a time to learn cause and effect."
    )

_init_state()

algo_label = st.selectbox("Algorithm", options=[ALGO_LABELS[key] for key in ALGO_KEYS], index=0)
algo_key = ALGO_BY_LABEL[algo_label]
default_config = load_default_config(algo_key)

header_left, header_right = st.columns([1, 1])
with header_left:
    if st.button("Reload Default Config", key=f"reload_defaults_{algo_key}"):
        st.session_state["ui_configs"][algo_key] = default_config
        st.session_state[f"cfg_version_{algo_key}"] += 1
        st.rerun()
with header_right:
    st.write(f"Runs root: `{RUNS_ROOT}`")

st.subheader("Parameters")
param_controls = st.columns([1, 3])
with param_controls[0]:
    show_advanced = st.toggle(
        "Show advanced options",
        value=False,
        help="Show less common fields (device and fine-grained controls).",
    )
with param_controls[1]:
    st.caption(
        "Parameters are grouped for fast experimentation. Every field shows plain-English help and its default value."
    )
widget_prefix = f"cfg_{algo_key}_{st.session_state[f'cfg_version_{algo_key}']}"
edited_config = render_config_editor(
    algo=algo_key,
    config=st.session_state["ui_configs"][algo_key],
    default_config=default_config,
    widget_prefix=widget_prefix,
    show_advanced=show_advanced,
)
st.session_state["ui_configs"][algo_key] = edited_config

with st.expander("YAML Preview", expanded=False):
    st.code(dump_yaml(edited_config), language="yaml")

st.subheader("Academic View")
st.markdown(get_algo_description(algo_key))
with st.expander("Objective and Update Formulas", expanded=True):
    for formula in get_algo_formulas(algo_key):
        st.latex(formula)

with st.expander("Policy Explained (How actions are chosen)", expanded=True):
    st.markdown(get_policy_overview(algo_key))
    for formula in get_policy_formulas(algo_key):
        st.latex(formula)

with st.expander("Training Procedure (Step-by-step)", expanded=False):
    for idx, step in enumerate(get_training_steps(algo_key), start=1):
        st.markdown(f"{idx}. {step}")

with st.expander("Metric Interpretation Guide", expanded=False):
    metric_guide = get_metric_guide(algo_key)
    if metric_guide:
        st.table(
            [
                {"Metric": metric, "Interpretation": interpretation}
                for metric, interpretation in metric_guide.items()
            ]
        )
    else:
        st.info("No metric guide available for this algorithm.")

with st.expander("Common Failure Modes", expanded=False):
    for idx, issue in enumerate(get_failure_modes(algo_key), start=1):
        st.markdown(f"{idx}. {issue}")

with st.expander("Algorithm Comparison (Q-learning vs REINFORCE vs DQN)", expanded=False):
    st.table(get_algo_comparison_rows())

st.markdown("#### Parameters Modified vs Defaults")
change_rows = build_param_change_rows(
    algo=algo_key,
    current_config=edited_config,
    default_config=default_config,
)
if change_rows:
    st.markdown(render_change_table_markdown(change_rows))
else:
    st.info("No changes vs default config yet.")

st.markdown("#### Suggested Experiments")
for idx, suggestion in enumerate(get_algo_suggestions(algo_key), start=1):
    st.markdown(f"{idx}. {suggestion}")

st.subheader("Training")
train_cols = st.columns([1, 1, 2, 1])
with train_cols[0]:
    default_seed = int(edited_config.get("seed", 0))
    train_seed = int(
        st.number_input(
            "Seed",
            value=default_seed,
            step=1,
            key=f"train_seed_{algo_key}",
        )
    )
with train_cols[1]:
    smooth_window = int(
        st.number_input(
            "Smoothing window",
            value=20,
            min_value=1,
            step=1,
            key=f"smooth_{algo_key}",
        )
    )
with train_cols[2]:
    exp_suffix = st.text_input(
        "Optional run suffix (appended to timestamp)",
        value="ui",
        key=f"exp_suffix_{algo_key}",
    ).strip()
with train_cols[3]:
    train_now = st.button("Start Training", type="primary", key=f"train_button_{algo_key}")

if train_now:
    with st.spinner("Training... this may take a while."):
        try:
            summary = train_algorithm(
                algo=algo_key,
                config=edited_config,
                seed=train_seed,
                runs_root=RUNS_ROOT,
                exp_suffix=exp_suffix if exp_suffix else None,
            )
            study_notes = build_study_notes_markdown(
                algo_label=algo_label,
                algo_key=algo_key,
                run_dir=Path(summary["run_dir"]),
                current_config=edited_config,
                default_config=default_config,
                train_summary=summary,
            )
            study_notes_path = save_study_notes(
                path=Path(summary["run_dir"]) / "study_notes.md",
                content=study_notes,
            )
            st.session_state["last_trained_run"] = summary["run_dir"]
            st.success(f"Training completed. Run saved to `{summary['run_dir']}`.")
            st.caption(f"Study notes saved to `{study_notes_path}`.")
            st.json(summary)
        except Exception as exc:  # noqa: BLE001
            st.error("Training failed.")
            st.exception(exc)

runs = list_ui_runs(runs_root=RUNS_ROOT, algo=algo_key)

st.subheader("Run Selection")
if not runs:
    st.info("No runs found under `runs/ui/` for this algorithm yet.")
    st.stop()

default_idx = _selected_run_index(runs=runs, algo=algo_key)
selected_idx = st.selectbox(
    "Choose a run",
    options=list(range(len(runs))),
    index=default_idx,
    format_func=lambda idx: format_run_label(runs[idx], runs_root=RUNS_ROOT),
    key=f"run_selector_{algo_key}",
)
selected_run = runs[int(selected_idx)]
st.caption(f"Selected run directory: `{selected_run.run_dir}`")
study_notes_file = selected_run.run_dir / "study_notes.md"
if study_notes_file.exists():
    with st.expander("Run Notes (.md)", expanded=False):
        st.markdown(study_notes_file.read_text(encoding="utf-8"))

st.subheader("Metrics")
if selected_run.metrics_path is None:
    st.warning("This run has no `metrics.csv` yet.")
else:
    metrics_rows = load_metrics_rows(selected_run.metrics_path)
    snapshot = latest_snapshot(metrics_rows)

    metric_keys = ["episode", "step", "episode_return", "loss", "epsilon", "wall_time_sec"]
    cols = st.columns(len(metric_keys))
    for col, key in zip(cols, metric_keys):
        value = snapshot.get(key, "n/a")
        col.metric(label=key, value=_format_value(value))

    fig = build_training_figure(metrics_rows, smooth_window=smooth_window)
    if fig is not None:
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    else:
        st.info("No plottable numeric metrics found in this file.")

st.subheader("Evaluation")
eval_cols = st.columns([1, 1, 1])
with eval_cols[0]:
    eval_seed = int(st.number_input("Eval seed", value=0, step=1, key=f"eval_seed_{algo_key}"))
with eval_cols[1]:
    eval_episodes = int(
        st.number_input("Eval episodes", value=30, min_value=1, step=1, key=f"eval_eps_{algo_key}")
    )
with eval_cols[2]:
    evaluate_now = st.button("Evaluate Policy", key=f"eval_button_{algo_key}")

if evaluate_now:
    with st.spinner("Running greedy evaluation..."):
        try:
            policy = load_policy(selected_run.run_dir)
            result = evaluate_policy(policy=policy, n_episodes=eval_episodes, seed=eval_seed)
            st.session_state["last_eval"] = {
                "run_dir": str(selected_run.run_dir),
                "payload": result,
            }
        except Exception as exc:  # noqa: BLE001
            st.error("Evaluation failed.")
            st.exception(exc)

last_eval = st.session_state.get("last_eval")
if last_eval and last_eval.get("run_dir") == str(selected_run.run_dir):
    eval_result = last_eval["payload"]
    score_cols = st.columns(2)
    score_cols[0].metric("Mean return", _format_value(eval_result["mean_return"]))
    score_cols[1].metric("Std return", _format_value(eval_result["std_return"]))
    eval_fig = build_eval_returns_figure(eval_result["returns"])
    st.pyplot(eval_fig, width="stretch")
    plt.close(eval_fig)

st.subheader("Policy Rollout Animation")
roll_cols = st.columns([1, 1, 1])
with roll_cols[0]:
    rollout_seed = int(
        st.number_input("Rollout seed", value=0, step=1, key=f"rollout_seed_{algo_key}")
    )
with roll_cols[1]:
    max_steps = int(
        st.number_input(
            "Max rollout steps",
            value=500,
            min_value=1,
            step=1,
            key=f"rollout_max_steps_{algo_key}",
        )
    )
with roll_cols[2]:
    rollout_now = st.button("Run Rollout", key=f"rollout_button_{algo_key}")

if rollout_now:
    with st.spinner("Generating rollout and animation..."):
        try:
            policy = load_policy(selected_run.run_dir)
            rollout = rollout_policy(policy=policy, seed=rollout_seed, max_steps=max_steps)
            st.session_state["last_rollout"] = {
                "run_dir": str(selected_run.run_dir),
                "payload": rollout,
            }
        except Exception as exc:  # noqa: BLE001
            st.error("Rollout failed.")
            st.exception(exc)

last_rollout = st.session_state.get("last_rollout")
if last_rollout and last_rollout.get("run_dir") == str(selected_run.run_dir):
    rollout = last_rollout["payload"]
    st.write(
        f"Episode return: `{rollout['episode_return']:.2f}` | "
        f"Episode length: `{rollout['episode_length']}`"
    )
    html = build_cartpole_animation_html(
        states=rollout["states"],
        actions=rollout["actions"],
        interval_ms=40,
        max_frames=250,
    )
    components.html(html, height=420, scrolling=False)

    traces_fig = build_state_traces_figure(
        states=rollout["states"],
        actions=rollout["actions"],
    )
    st.pyplot(traces_fig, width="stretch")
    plt.close(traces_fig)
