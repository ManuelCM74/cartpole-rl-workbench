from __future__ import annotations

import unittest

import numpy as np

from src.algos.qlearn_discrete import Discretizer, _build_bins, epsilon_by_episode


class TestQLearnDiscrete(unittest.TestCase):
    def test_build_bins_shape(self) -> None:
        low = np.array([-1.0, -2.0, -0.5, -1.5], dtype=np.float32)
        high = np.array([1.0, 2.0, 0.5, 1.5], dtype=np.float32)
        n_bins = np.array([4, 6, 8, 10], dtype=np.int32)
        bins = _build_bins(low=low, high=high, n_bins=n_bins)

        self.assertEqual(len(bins), 4)
        self.assertEqual(bins[0].shape[0], 3)  # n-1 edges
        self.assertEqual(bins[1].shape[0], 5)
        self.assertEqual(bins[2].shape[0], 7)
        self.assertEqual(bins[3].shape[0], 9)

    def test_discretizer_n_states(self) -> None:
        low = np.array([-1.0, -1.0, -1.0, -1.0], dtype=np.float32)
        high = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        n_bins = np.array([2, 3, 4, 5], dtype=np.int32)
        discretizer = Discretizer(
            low=low,
            high=high,
            n_bins=n_bins,
            bins=_build_bins(low=low, high=high, n_bins=n_bins),
        )
        self.assertEqual(discretizer.n_states, 2 * 3 * 4 * 5)

    def test_epsilon_schedule_is_non_increasing(self) -> None:
        eps = [
            epsilon_by_episode(
                episode_idx=i,
                eps_start=1.0,
                eps_min=0.05,
                eps_decay=0.9,
            )
            for i in range(20)
        ]
        self.assertTrue(all(eps[i] >= eps[i + 1] for i in range(len(eps) - 1)))
        self.assertGreaterEqual(eps[-1], 0.05)


if __name__ == "__main__":
    unittest.main()
