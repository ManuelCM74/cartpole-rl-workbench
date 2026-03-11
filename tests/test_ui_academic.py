from __future__ import annotations

from pathlib import Path
import unittest

from src.ui.academic import (
    build_param_change_rows,
    build_study_notes_markdown,
    get_algo_comparison_rows,
    get_algo_description,
    get_failure_modes,
    get_metric_guide,
    get_policy_overview,
    get_training_steps,
)


class TestUIAcademic(unittest.TestCase):
    def test_core_content_exists_for_each_algo(self) -> None:
        for algo in ("qlearn", "reinforce", "dqn"):
            self.assertTrue(get_algo_description(algo))
            self.assertTrue(get_policy_overview(algo))
            self.assertTrue(get_training_steps(algo))
            self.assertTrue(get_metric_guide(algo))
            self.assertTrue(get_failure_modes(algo))

    def test_param_change_rows_detects_modified_field(self) -> None:
        default_config = {"algo": "dqn", "lr": 0.001, "gamma": 0.99}
        current_config = {"algo": "dqn", "lr": 0.0005, "gamma": 0.99}
        rows = build_param_change_rows(
            algo="dqn",
            current_config=current_config,
            default_config=default_config,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["parameter"], "lr")

    def test_study_notes_contains_expected_sections(self) -> None:
        text = build_study_notes_markdown(
            algo_label="DQN",
            algo_key="dqn",
            run_dir=Path("runs/ui/dqn/demo/seed_0"),
            current_config={"algo": "dqn", "seed": 0, "lr": 0.001},
            default_config={"algo": "dqn", "seed": 0, "lr": 0.001},
            train_summary={"train_steps": 1000, "greedy_mean": 10.0, "greedy_std": 2.0},
        )
        self.assertIn("Plain-English Algorithm Summary", text)
        self.assertIn("Policy: How Actions Are Chosen", text)
        self.assertIn("Training Procedure (Step by Step)", text)
        self.assertIn("Metric Interpretation Guide", text)
        self.assertIn("Common Failure Modes", text)

    def test_algo_comparison_table_has_all_algorithms(self) -> None:
        rows = get_algo_comparison_rows()
        algos = {row["algorithm"] for row in rows}
        self.assertEqual(algos, {"Q-learning", "REINFORCE", "DQN"})


if __name__ == "__main__":
    unittest.main()
