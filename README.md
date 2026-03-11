# CartPole RL Workbench

Train and compare **Q-learning**, **REINFORCE**, and **DQN** on `CartPole-v1`, with:

- reusable backend algorithms in `src/algos`
- CLI training/evaluation scripts
- a local Streamlit app for non-technical experimentation

The Streamlit app uses the repository backend code directly (not notebook logic).

## What You Can Do

- Choose an algorithm: Q-learning, REINFORCE, or DQN
- Load default configs from `configs/*.yaml`
- Edit parameters in grouped cards with plain-English explanations
- Train models and save outputs under `runs/ui/`
- Evaluate trained policies
- Visualize CartPole behavior with custom animation from state trajectories
- Inspect metrics and plots from `metrics.csv`
- Auto-generate per-run `study_notes.md` with formulas, config changes, and experiment ideas

## Project Structure

```text
project8-cartpole/
├── app.py                     # Streamlit app
├── configs/                   # Default YAML configs (qlearn/reinforce/dqn)
├── scripts/                   # CLI scripts for train/eval/plot
├── src/
│   ├── algos/                 # Core algorithm implementations
│   ├── common/                # Utilities, logger, seeding, eval helpers
│   ├── nets/                  # Neural network modules
│   ├── replay/                # Replay buffer
│   └── ui/                    # Streamlit adapters/helpers
└── runs/                      # Generated outputs (ignored by git)
```

## Quick Start

### Option A (recommended): `uv`

```bash
uv sync
uv run streamlit run app.py
```

Open:

`http://localhost:8501`

### Option B: `pip`

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
streamlit run app.py
```

## Streamlit App

Run:

```bash
uv run streamlit run app.py
```

Inside the app:

1. Pick an algorithm.
2. Start from default config.
3. Change only 1-2 parameters at a time for clear comparisons.
4. Train.
5. Review metrics, evaluation, and rollout animation.

Training outputs are saved in:

`runs/ui/<algo>/<timestamp>_<suffix>/seed_<seed>/`

Typical files per run:

- `config.yaml`
- `metrics.csv`
- `q_table.npy` (Q-learning) or `policy.pt` (REINFORCE) or `q_net.pt` (DQN)
- `study_notes.md`

## CLI Usage

### Q-learning

```bash
uv run python scripts/qlearn_train.py --config configs/qlearn.yaml --seed 0
```

### REINFORCE

```bash
uv run python scripts/reinforce_train.py --config configs/reinforce.yaml --seed 0
```

### DQN

```bash
uv run python scripts/dqn_train.py --config configs/dqn.yaml --seed 0
```

### DQN multi-seed

```bash
uv run python scripts/dqn_train.py --config configs/dqn.yaml --seeds 0 1 2 3 4
```

### Evaluate trained DQN checkpoint

```bash
uv run python scripts/eval.py --config configs/dqn.yaml --checkpoint runs/dqn/<exp_id>/seed_<seed>/q_net.pt --episodes 30
```

### Plot learning curves

```bash
uv run python scripts/plot_runs.py --input runs --window 20 --show-raw
```

## Run Tests

```bash
uv run python -m unittest discover -s tests -v
```

## Reproducibility Notes

- Seeds are configurable in YAML and UI.
- `src/common/seeding.py` sets deterministic seeds for Python, NumPy, and PyTorch.
- For fair comparisons, keep the same seed set across algorithms.

## GitHub Publish Checklist

Before pushing:

```bash
git add .
git status
git commit -m "Prepare CartPole RL workbench for release"
```

If this is a new remote:

```bash
git branch -M main
git remote add origin <your-github-repo-url>
git push -u origin main
```
