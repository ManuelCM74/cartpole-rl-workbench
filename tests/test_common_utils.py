from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.common.utils import config_hash, load_config, resolve_seeds, save_config


class TestCommonUtils(unittest.TestCase):
    def test_save_and_load_config_roundtrip(self) -> None:
        config = {
            "algo": "qlearn",
            "seed": 7,
            "n_bins": [8, 8, 8, 8],
            "alpha": 0.1,
        }
        with TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "config.yaml"
            save_config(config, config_path)
            loaded = load_config(config_path)
        self.assertEqual(config, loaded)

    def test_resolve_seeds_priority(self) -> None:
        self.assertEqual(resolve_seeds(seed=None, seeds=[1, 2], default_seed=0), [1, 2])
        self.assertEqual(resolve_seeds(seed=5, seeds=None, default_seed=0), [5])
        self.assertEqual(resolve_seeds(seed=None, seeds=None, default_seed=9), [9])

    def test_config_hash_is_order_invariant(self) -> None:
        a = {"lr": 0.001, "gamma": 0.99, "seed": 0}
        b = {"seed": 0, "gamma": 0.99, "lr": 0.001}
        self.assertEqual(config_hash(a), config_hash(b))


if __name__ == "__main__":
    unittest.main()
