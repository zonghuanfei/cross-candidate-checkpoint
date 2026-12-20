"""Regression checks for the measured and modeled full-batch timing contrasts."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import table2_attribution as timing


class Table2Attribution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = timing.analyze()

    def test_published_widths(self):
        # Repeats, measured E2E reduction, equal-generation and pause-only reductions.
        expected = {
            16: (5, 0.29607, 0.27722, 0.30109),
            32: (5, 1.23523, 1.05055, 1.02076),
            128: (3, 4.47835, 2.71148, 2.69308),
        }
        for width, (reps, measured, equal_gen, pause_only) in expected.items():
            with self.subTest(width=width):
                result = self.results[str(width)]
                obs, model = result["observed"], result["counterfactual"]
                self.assertEqual(result["full_batch_records"], 2 * 6 * reps)
                self.assertEqual([q["question"] for q in result["by_question"]],
                                 [1, 5, 9, 13, 17, 25])
                self.assertAlmostEqual(obs["e2e_reduction_pct"], measured, places=5)
                self.assertAlmostEqual(model["equal_gen"]["reduction_pct"], equal_gen, places=5)
                self.assertAlmostEqual(model["pause_only"]["reduction_pct"], pause_only, places=5)
                self.assertAlmostEqual(model["pause_only"]["saving_ms"],
                                       obs["pace_minus_cross"]["pause_ms"])

    def test_width128_stage_gaps(self):
        obs = self.results["128"]["observed"]
        self.assertAlmostEqual(obs["mean_of_medians"]["pace"]["e2e_ms"], 3913.01236, places=5)
        self.assertAlmostEqual(obs["mean_of_medians"]["pacex"]["e2e_ms"], 3737.77379, places=5)
        self.assertAlmostEqual(obs["pace_minus_cross"]["gen_ms"], 69.13814, places=5)
        self.assertAlmostEqual(obs["pace_minus_cross"]["pause_ms"], 105.38059, places=5)
        self.assertAlmostEqual(obs["summary_remainder_ms"], 0.71983, places=5)

    def test_generation_shift_affects_only_observed_saving(self):
        rows = timing.load_width(128)
        shift = 120.0
        for row in rows:
            if row["tag"] == "pacex" and row["keep"] == 128:
                row["gen_ms"] += shift
                row["e2e_ms"] += shift
        before, after = self.results["128"], timing.analyze_width(rows, 128)
        self.assertAlmostEqual(after["observed"]["pace_minus_cross"]["e2e_ms"],
                               before["observed"]["pace_minus_cross"]["e2e_ms"] - shift)
        for key in ("equal_gen", "pause_only"):
            self.assertAlmostEqual(after["counterfactual"][key]["saving_ms"],
                                   before["counterfactual"][key]["saving_ms"])

    def test_full_batch_filter_and_pairing(self):
        full = [r for r in timing.load_width(128) if r["keep"] == 128]
        self.assertEqual(timing.analyze_width(full[::-1], 128), self.results["128"])
        for invalid in (full[1:], full + full[:1], [dict(full[0], keep=2)] + full[1:]):
            with self.assertRaises(ValueError):
                timing.analyze_width(invalid, 128)

    def test_independent_medians_precede_substitution(self):
        groups = {}
        for tag, trials in {
            "pace": [(10, 10, 50), (20, 3, 25), (30, 5, 40)],
            "pacex": [(8, 1, 30), (14, 4, 19), (21, 2, 50)],
        }.items():
            groups[1, tag] = {
                i: dict(gen_ms=g, pause_ms=p, e2e_ms=e)
                for i, (g, p, e) in enumerate(trials)
            }
        modeled = timing.summarize_question(1, groups)["modeled"]
        self.assertEqual(modeled["cross_e2e_equal_gen_ms"], 30 - 14 + 20)
        self.assertEqual(modeled["cross_e2e_pause_only_ms"], 40 - 5 + 2)


if __name__ == "__main__":
    unittest.main()
