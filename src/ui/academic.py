from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ParamNote:
    meaning: str
    expected_effect: str


ALGO_DESCRIPTIONS = {
    "qlearn": (
        "Q-learning uses a lookup table (`Q-table`) instead of a neural network. "
        "Because CartPole states are continuous, the state is first split into bins. "
        "In plain English: the agent memorizes a score for each (state-bin, action) pair."
    ),
    "reinforce": (
        "REINFORCE is a policy-gradient method. A neural network outputs action preferences, "
        "then actions are sampled from those probabilities during training. "
        "In plain English: the agent directly learns a behavior policy, not a value table."
    ),
    "dqn": (
        "DQN learns a neural network that predicts action values `Q(s,a)`. "
        "It improves stability using replay memory and a target network. "
        "In plain English: it learns a smart score function for each action from experience."
    ),
}

ALGO_FORMULAS = {
    "qlearn": [
        r"Q(s_t,a_t) \leftarrow Q(s_t,a_t) + \alpha\left[r_t + \gamma \max_{a'} Q(s_{t+1},a') - Q(s_t,a_t)\right]",
        r"\epsilon_k = \max\left(\epsilon_{\min},\; \epsilon_{\text{start}}\cdot \epsilon_{\text{decay}}^k\right)",
    ],
    "reinforce": [
        r"G_t = \sum_{k=t}^{T-1} \gamma^{k-t} r_k",
        r"\nabla_\theta J(\theta) = \mathbb{E}\left[\sum_t \nabla_\theta \log \pi_\theta(a_t|s_t)\,(G_t - b)\right]",
        r"L(\theta) = -\frac{1}{N}\sum_t \log \pi_\theta(a_t|s_t)\,\hat{A}_t",
    ],
    "dqn": [
        r"y_t = r_t + \gamma(1-d_t)\max_{a'}Q_{\theta^-}(s_{t+1},a')",
        r"L(\theta) = \mathbb{E}\left[\left(Q_\theta(s_t,a_t)-y_t\right)^2\right]",
        r"\epsilon_t = \epsilon_{\text{final}} + (\epsilon_{\text{start}}-\epsilon_{\text{final}})\exp(-t/\tau)",
    ],
}

PARAM_NOTES: dict[str, dict[str, ParamNote]] = {
    "qlearn": {
        "n_bins": ParamNote(
            meaning=(
                "How many buckets each state variable is split into before table lookup."
            ),
            expected_effect=(
                "More bins capture finer detail but explode table size and data needs."
            ),
        ),
        "alpha": ParamNote(
            meaning="Learning speed for table updates.",
            expected_effect="Higher values adapt faster, but can become noisy/unstable.",
        ),
        "gamma": ParamNote(
            meaning="How much future rewards matter.",
            expected_effect="Higher values favor long-term strategies.",
        ),
        "eps_start": ParamNote(
            meaning="Initial exploration level (randomness).",
            expected_effect="Higher value means broader early exploration.",
        ),
        "eps_min": ParamNote(
            meaning="Minimum exploration kept late in training.",
            expected_effect="Higher value keeps more randomness in final policy.",
        ),
        "eps_decay": ParamNote(
            meaning="How quickly exploration decreases per episode.",
            expected_effect="Closer to 1.0 means slower decay.",
        ),
        "v_max": ParamNote(
            meaning="Velocity clipping range for discretization.",
            expected_effect="Too small clips too much; too large reduces bin precision.",
        ),
        "omega_max": ParamNote(
            meaning="Angular velocity clipping range for discretization.",
            expected_effect="Changes how angle-speed states are represented.",
        ),
    },
    "reinforce": {
        "total_episodes": ParamNote(
            meaning="Total number of full episodes collected.",
            expected_effect="More episodes usually improve quality but cost more time.",
        ),
        "episodes_per_update": ParamNote(
            meaning="Episodes gathered before each gradient update.",
            expected_effect="Higher values reduce gradient noise but update less often.",
        ),
        "lr": ParamNote(
            meaning="Optimizer step size for policy updates.",
            expected_effect="Too high can diverge; too low can train very slowly.",
        ),
        "gamma": ParamNote(
            meaning="Discount factor for future rewards.",
            expected_effect="Controls short-term vs long-term focus.",
        ),
        "hidden_sizes": ParamNote(
            meaning="Policy network capacity (depth/width).",
            expected_effect="Larger network can learn richer patterns but is slower and can overfit.",
        ),
        "activation": ParamNote(
            meaning="Hidden-layer non-linearity (`tanh` or `relu`).",
            expected_effect="Affects optimization behavior and policy smoothness.",
        ),
        "use_running_mean_baseline": ParamNote(
            meaning="Subtracts a baseline to reduce update variance.",
            expected_effect="Usually improves training stability.",
        ),
        "normalize_returns_within_batch": ParamNote(
            meaning="Normalizes update targets within each batch.",
            expected_effect="Keeps gradients on a consistent scale.",
        ),
        "max_grad_norm": ParamNote(
            meaning="Gradient clipping threshold.",
            expected_effect="Prevents rare but destructive large updates.",
        ),
    },
    "dqn": {
        "total_steps": ParamNote(
            meaning="Total environment steps during training.",
            expected_effect="More steps typically improve performance until saturation.",
        ),
        "lr": ParamNote(
            meaning="Optimizer step size for the Q-network.",
            expected_effect="Higher values learn faster but can destabilize training.",
        ),
        "batch_size": ParamNote(
            meaning="Replay samples per update.",
            expected_effect="Larger batch reduces noise but increases compute cost.",
        ),
        "replay_capacity": ParamNote(
            meaning="Maximum transitions stored in replay memory.",
            expected_effect="Larger memory improves diversity but uses more RAM.",
        ),
        "warmup_steps": ParamNote(
            meaning="Steps collected before learning begins.",
            expected_effect="Higher warmup avoids learning from too little data.",
        ),
        "target_sync_interval": ParamNote(
            meaning="How often online weights are copied to target network.",
            expected_effect="Frequent sync adapts faster; slower sync is often more stable.",
        ),
        "eps_start": ParamNote(
            meaning="Initial exploration level.",
            expected_effect="Higher value explores more in early training.",
        ),
        "eps_final": ParamNote(
            meaning="Final exploration floor.",
            expected_effect="Sets how much randomness remains late in training.",
        ),
        "eps_decay_tau": ParamNote(
            meaning="Time constant controlling epsilon decay speed.",
            expected_effect="Larger value means slower exploration decay.",
        ),
        "grad_clip_norm": ParamNote(
            meaning="Gradient clipping threshold.",
            expected_effect="Improves robustness against unstable TD targets.",
        ),
    },
}

ALGO_EXPERIMENT_SUGGESTIONS = {
    "qlearn": [
        "Discretization study: compare `n_bins=[6,6,6,6]`, `[8,8,8,8]`, and `[12,12,12,12]`.",
        "Exploration schedule study: compare `eps_decay` values `0.99`, `0.995`, and `0.999`.",
        "Reliability check: run 5 seeds per setting and compare mean plus standard deviation.",
    ],
    "reinforce": [
        "Gradient stability study: compare `max_grad_norm` values `0.5`, `1.0`, and `5.0`.",
        "Variance reduction study: enable vs disable `use_running_mean_baseline`.",
        "Batching study: compare `episodes_per_update` values `5`, `10`, and `20`.",
    ],
    "dqn": [
        "Target network study: compare `target_sync_interval` values `250`, `1000`, and `5000`.",
        "Exploration study: vary `eps_decay_tau` to test early vs late exploration.",
        "Learning-rate study: compare `lr` values `1e-4`, `5e-4`, and `1e-3` across 5 seeds.",
    ],
}

ALGO_POLICY_OVERVIEW = {
    "qlearn": (
        "Training policy: epsilon-greedy (mix of random action and best known action). "
        "Evaluation policy: greedy only (always picks action with highest Q value). "
        "Plain language: while learning, the agent explores; when tested, it uses what it learned."
    ),
    "reinforce": (
        "Training policy: stochastic sampling from network probabilities. "
        "Evaluation policy in this repository: greedy action from policy logits. "
        "Plain language: training is exploratory by design because actions are sampled."
    ),
    "dqn": (
        "Training policy: epsilon-greedy using Q-network predictions. "
        "Evaluation policy: greedy argmax action. "
        "Plain language: DQN learns scores for actions, then usually picks the highest score."
    ),
}

ALGO_POLICY_FORMULAS = {
    "qlearn": [
        r"\pi_{\text{greedy}}(s)=\arg\max_a Q(s,a)",
        r"\pi_{\epsilon}(a|s)=\begin{cases}1-\epsilon+\epsilon/|\mathcal{A}|,& a=\arg\max_{a'}Q(s,a')\\ \epsilon/|\mathcal{A}|,& \text{otherwise}\end{cases}",
    ],
    "reinforce": [
        r"\pi_{\theta}(a|s)=\mathrm{softmax}(f_{\theta}(s))_a",
        r"a_t \sim \pi_\theta(\cdot|s_t)\;(\text{training}),\quad a_t=\arg\max_a f_\theta(s_t)_a\;(\text{evaluation in this repo})",
    ],
    "dqn": [
        r"a_t=\arg\max_a Q_\theta(s_t,a)\;(\text{exploitation})",
        r"\pi_{\epsilon}(a|s)=\epsilon\cdot \mathcal{U}(\mathcal{A}) + (1-\epsilon)\cdot \delta\!\left(a=\arg\max_{a'}Q_\theta(s,a')\right)",
    ],
}

ALGO_TRAINING_STEPS = {
    "qlearn": [
        "Convert each continuous state into a discrete table index.",
        "Choose an action with epsilon-greedy exploration.",
        "Update one Q-table entry using the TD target.",
        "Log episode return and epsilon to `metrics.csv`.",
    ],
    "reinforce": [
        "Roll out full episodes with the current policy.",
        "Compute discounted returns for each time step.",
        "Build policy-gradient loss from log-probabilities and advantages.",
        "Run backpropagation and optimizer step (with optional gradient clipping).",
    ],
    "dqn": [
        "Interact with the environment and store transitions in replay memory.",
        "Sample minibatches once warmup is complete.",
        "Compute TD targets with the target network and update online network.",
        "Periodically sync target network and log episode metrics.",
    ],
}

ALGO_METRIC_GUIDE = {
    "qlearn": {
        "episode_return": (
            "Main performance signal. A healthy run usually trends upward over episodes."
        ),
        "epsilon": (
            "Exploration level. Should gradually decrease toward `eps_min`."
        ),
        "loss": (
            "Not used for this implementation (logged as NaN)."
        ),
    },
    "reinforce": {
        "episode_return": (
            "Primary quality signal for policy learning."
        ),
        "loss": (
            "Optimization objective. Can be noisy; return trend matters more."
        ),
        "entropy_mean": (
            "Policy randomness. If it collapses too early, exploration may be too low."
        ),
        "running_return_mean": (
            "Smoothed long-term performance indicator."
        ),
    },
    "dqn": {
        "episode_return": (
            "Observed control quality during training."
        ),
        "loss": (
            "TD error proxy. Large spikes can indicate instability."
        ),
        "epsilon": (
            "Exploration level. Should decay smoothly toward `eps_final`."
        ),
    },
}

ALGO_FAILURE_MODES = {
    "qlearn": [
        "Too few bins: state representation is too coarse, so policy quality plateaus early.",
        "Too many bins: table becomes sparse, making learning very slow.",
        "Exploration decays too quickly: agent may lock into a weak strategy.",
    ],
    "reinforce": [
        "High gradient variance: returns look very noisy and unstable.",
        "Learning rate too high: large oscillations or collapse.",
        "Too few episodes per update: updates become overly noisy.",
    ],
    "dqn": [
        "Replay buffer too small or warmup too short: overfits early transitions.",
        "Poor target sync setting: unstable or drifting TD targets.",
        "Insufficient exploration: weak state coverage and poor final policy.",
    ],
}

ALGO_COMPARISON_ROWS = [
    {
        "algorithm": "Q-learning",
        "plain_summary": "Table-based trial-and-error learner",
        "policy_type": "Mostly deterministic after training",
        "data_regime": "Off-policy tabular",
        "best_when": "You want interpretability and a simple baseline",
        "watch_out_for": "Discretization quality strongly affects results",
    },
    {
        "algorithm": "REINFORCE",
        "plain_summary": "Directly learns the behavior policy",
        "policy_type": "Stochastic during training",
        "data_regime": "On-policy",
        "best_when": "You want a clean policy-gradient reference",
        "watch_out_for": "Can be sample-inefficient and high-variance",
    },
    {
        "algorithm": "DQN",
        "plain_summary": "Neural value learner with replay memory",
        "policy_type": "Epsilon-greedy then mostly deterministic",
        "data_regime": "Off-policy with function approximation",
        "best_when": "You want stronger sample efficiency than REINFORCE",
        "watch_out_for": "More hyperparameters and stability tuning",
    },
]


def _fmt_value(value: Any) -> str:
    if isinstance(value, float):
        if value != value:
            return "nan"
        return f"{value:.6g}"
    return str(value)


def get_algo_description(algo: str) -> str:
    return ALGO_DESCRIPTIONS.get(algo, "")


def get_algo_formulas(algo: str) -> list[str]:
    return list(ALGO_FORMULAS.get(algo, []))


def get_algo_suggestions(algo: str) -> list[str]:
    return list(ALGO_EXPERIMENT_SUGGESTIONS.get(algo, []))


def get_policy_overview(algo: str) -> str:
    return ALGO_POLICY_OVERVIEW.get(algo, "")


def get_policy_formulas(algo: str) -> list[str]:
    return list(ALGO_POLICY_FORMULAS.get(algo, []))


def get_training_steps(algo: str) -> list[str]:
    return list(ALGO_TRAINING_STEPS.get(algo, []))


def get_metric_guide(algo: str) -> dict[str, str]:
    return dict(ALGO_METRIC_GUIDE.get(algo, {}))


def get_failure_modes(algo: str) -> list[str]:
    return list(ALGO_FAILURE_MODES.get(algo, []))


def get_algo_comparison_rows() -> list[dict[str, str]]:
    return list(ALGO_COMPARISON_ROWS)


def build_param_change_rows(
    algo: str, current_config: dict[str, Any], default_config: dict[str, Any]
) -> list[dict[str, str]]:
    keys = sorted(set(default_config.keys()) | set(current_config.keys()))
    param_notes = PARAM_NOTES.get(algo, {})
    rows: list[dict[str, str]] = []

    for key in keys:
        default_value = default_config.get(key, "<missing>")
        current_value = current_config.get(key, "<missing>")
        if default_value == current_value:
            continue

        note = param_notes.get(key)
        rows.append(
            {
                "parameter": key,
                "default": _fmt_value(default_value),
                "current": _fmt_value(current_value),
                "meaning": note.meaning if note else "No note available.",
                "expected_effect": (
                    note.expected_effect
                    if note
                    else "No expected-effect note available."
                ),
            }
        )
    return rows


def render_change_table_markdown(rows: list[dict[str, str]]) -> str:
    header = (
        "| Parameter | Default | Current | Meaning (plain English) | Expected effect |\n"
        "|---|---|---|---|---|"
    )
    lines = [header]
    for row in rows:
        line = (
            f"| {row['parameter']} | {row['default']} | {row['current']} | "
            f"{row['meaning']} | {row['expected_effect']} |"
        )
        lines.append(line)
    return "\n".join(lines)


def build_study_notes_markdown(
    algo_label: str,
    algo_key: str,
    run_dir: Path,
    current_config: dict[str, Any],
    default_config: dict[str, Any],
    train_summary: dict[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# RL Run Study Notes")
    lines.append("")
    lines.append(f"- Algorithm: **{algo_label}** (`{algo_key}`)")
    lines.append(f"- Run directory: `{run_dir}`")
    lines.append(f"- Seed: `{current_config.get('seed', '?')}`")
    lines.append(f"- Train steps: `{train_summary.get('train_steps', '?')}`")
    lines.append(f"- Greedy mean return: `{train_summary.get('greedy_mean', 'n/a')}`")
    lines.append(f"- Greedy std return: `{train_summary.get('greedy_std', 'n/a')}`")
    lines.append("")

    lines.append("## Plain-English Algorithm Summary")
    lines.append("")
    desc = get_algo_description(algo_key)
    if desc:
        lines.append(desc)
    lines.append("")

    lines.append("## Core Equations")
    lines.append("")
    for formula in get_algo_formulas(algo_key):
        lines.append("$$")
        lines.append(formula)
        lines.append("$$")
        lines.append("")

    lines.append("## Policy: How Actions Are Chosen")
    lines.append("")
    lines.append(get_policy_overview(algo_key))
    lines.append("")
    for formula in get_policy_formulas(algo_key):
        lines.append("$$")
        lines.append(formula)
        lines.append("$$")
        lines.append("")

    lines.append("## Training Procedure (Step by Step)")
    lines.append("")
    for idx, step in enumerate(get_training_steps(algo_key), start=1):
        lines.append(f"{idx}. {step}")
    lines.append("")

    lines.append("## Parameters Changed vs Defaults")
    lines.append("")
    changed = build_param_change_rows(
        algo=algo_key,
        current_config=current_config,
        default_config=default_config,
    )
    if changed:
        lines.append(render_change_table_markdown(changed))
    else:
        lines.append("No parameter changes vs default config.")
    lines.append("")

    lines.append("## Suggested Next Experiments")
    lines.append("")
    for idx, suggestion in enumerate(get_algo_suggestions(algo_key), start=1):
        lines.append(f"{idx}. {suggestion}")
    lines.append("")

    lines.append("## Metric Interpretation Guide")
    lines.append("")
    metric_guide = get_metric_guide(algo_key)
    if metric_guide:
        lines.append("| Metric | How to read it |")
        lines.append("|---|---|")
        for metric, interpretation in metric_guide.items():
            lines.append(f"| {metric} | {interpretation} |")
    else:
        lines.append("No metric guide available for this algorithm.")
    lines.append("")

    lines.append("## Common Failure Modes")
    lines.append("")
    for idx, issue in enumerate(get_failure_modes(algo_key), start=1):
        lines.append(f"{idx}. {issue}")
    lines.append("")

    lines.append("## Full Config Used")
    lines.append("")
    lines.append("```yaml")
    lines.append(yaml.safe_dump(current_config, sort_keys=False).strip())
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def save_study_notes(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path
