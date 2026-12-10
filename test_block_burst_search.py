"""CPU smoke tests for block-wise burst cmax search utilities."""
import itertools
import tempfile
import unittest
from pathlib import Path

from phase.block_burst_budget import save_budget_json, load_budget_json, apply_budget_ratio
from phase.block_burst_search import _cmax_candidates
from phase.block_burst_util import (
    alpha_from_cmax,
    uniform_block_cmax,
    DEFAULT_TARGET_OPS,
)


class TestAlphaFromCmax(unittest.TestCase):
    def test_values(self):
        self.assertAlmostEqual(alpha_from_cmax(8), 0.125)
        self.assertAlmostEqual(alpha_from_cmax(1), 1.0)
        self.assertAlmostEqual(alpha_from_cmax(4), 0.25)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            alpha_from_cmax(0)

    def test_uniform_cmax_accepts_free_alpha(self):
        import inspect
        from phase.block_burst_util import apply_burst_uniform_cmax

        self.assertIn("alpha", inspect.signature(apply_burst_uniform_cmax).parameters)


class TestUniformBlockCmax(unittest.TestCase):
    def test_shape(self):
        m = uniform_block_cmax(3, ["q", "silu"], 8)
        self.assertEqual(m[3], {"q": 8, "silu": 8})


class TestBruteComboCount(unittest.TestCase):
    def test_cartesian_size(self):
        ops = ["q", "silu", "softmax"]
        cands = _cmax_candidates(1, 8)
        self.assertEqual(len(cands), 8)
        n = len(list(itertools.product(cands, repeat=len(ops))))
        self.assertEqual(n, 512)


class TestBudgetJson(unittest.TestCase):
    def test_roundtrip(self):
        budget = {
            "meta": {"T": 4, "cmax_min": 1, "cmax_max": 8},
            "blocks": {"0": {"base_spikes": 1.0, "target_budget": 2.0}},
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "budget.json"
            save_budget_json(path, budget)
            loaded = load_budget_json(path)
        self.assertEqual(loaded["blocks"]["0"]["target_budget"], 2.0)


class TestApplyBudgetRatio(unittest.TestCase):
    def test_recompute_target(self):
        budget = {
            "meta": {"budget_ratio": 0.5},
            "blocks": {
                "0": {"base_spikes": 100.0, "comp_spikes": 300.0, "roof_budget": 200.0, "target_budget": 200.0},
                "1": {"base_spikes": 50.0, "comp_spikes": 150.0, "target_budget": 100.0},
            },
        }
        apply_budget_ratio(budget, 0.25)
        self.assertAlmostEqual(budget["blocks"]["0"]["target_budget"], 150.0)
        self.assertAlmostEqual(budget["blocks"]["1"]["roof_budget"], 100.0)
        self.assertAlmostEqual(budget["blocks"]["1"]["target_budget"], 75.0)
        self.assertAlmostEqual(budget["meta"]["budget_ratio"], 0.25)


class TestDefaultTargetOps(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(DEFAULT_TARGET_OPS, frozenset({"q", "silu", "softmax"}))


if __name__ == "__main__":
    unittest.main()
