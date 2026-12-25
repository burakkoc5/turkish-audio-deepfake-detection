"""Bootstrap EER, correction, planned matrix and comparisons, and the guard before scoring."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "src")]
import evaluate_final as final  # noqa: E402
from data_common import read_csv, write_csv  # noqa: E402
from models.metrics import ClusterBootstrap, equal_error_rate  # noqa: E402


def sample(seed=0, n=60, ties=False):
    rng = np.random.default_rng(seed)
    labels = np.repeat([0, 1], n)
    scores = rng.normal(size=2 * n) + labels
    return labels, np.round(scores, 1) if ties else scores, [f"{y}_{rng.integers(12)}" for y in labels]


class BootstrapTest(unittest.TestCase):
    def test_eer_of_every_draw_equals_the_eer_of_the_repeated_clips(self):
        for ties in (False, True):
            labels, scores, groups = sample(1, ties=ties)
            boot = final.Bootstrap(labels, groups, 40, 42)
            weight = np.empty((40, len(labels)), int)
            for label, (codes, _, w) in enumerate(boot.sides):
                weight[:, labels == label] = w[:, codes]
            want = [equal_error_rate(np.repeat(labels, w), np.repeat(scores, w)) for w in weight]
            np.testing.assert_allclose(boot.eers(scores, chunk=7), want, atol=1e-12)

    def test_perfect_and_reversed_scores(self):
        labels, _, groups = sample()
        boot = final.Bootstrap(labels, groups, 20, 42)
        np.testing.assert_allclose(boot.eers(labels * 1.0), 0)
        np.testing.assert_allclose(boot.eers(-labels * 1.0), 1)

    def test_draws_equal_those_of_the_earlier_phases(self):
        labels, scores, groups = sample(3)
        np.testing.assert_array_equal(final.Bootstrap(labels, groups, 50, 42).aucs(scores), ClusterBootstrap(labels, groups, 50, 42).aucs(scores))

    def test_p_value_and_holm(self):
        self.assertAlmostEqual(final.p_value(np.ones(999)), 2 / 1000)
        self.assertEqual(final.p_value(np.zeros(999)), 1.0)
        np.testing.assert_allclose(final.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])


def inventory():
    """The published model list; the local registries exist only after training."""
    return [{**r, "seed": int(r["seed"])} for r in read_csv(ROOT / "results" / "tables" / "final_model_inventory.csv")]


class PlanTest(unittest.TestCase):
    def test_only_clean_and_augmented_models_see_xtts(self):
        for m in inventory():
            seen = any("xtts" in final.subsets_of(m, a) for a in final.arms_of(m))
            self.assertEqual(seen, m["trained"] in ("clean", "E05"))

    def test_primary_comparison(self):
        main = [c for c in final.comparisons(inventory()) if c[0] == "primary"]
        self.assertEqual(len(main), 1)
        self.assertEqual(main[0][2], [("E05_M6_A_seed42", a, "common") for a in ("g711", "gsm", "noise")])
        self.assertEqual(main[0][3], [("E05_M5_A_seed42", a, "common") for a in ("g711", "gsm", "noise")])

    def test_mms_is_marked_as_seen_only_for_dataset_a(self):
        self.assertIn("seen", final.exposure("mms", "A").split())
        self.assertIn("unseen", final.exposure("mms", "B"))
        self.assertIn("VoxCPM2", final.exposure("xtts", "A"))

    def test_scoring_stops_after_a_change_or_a_failed_check(self):
        with tempfile.TemporaryDirectory() as folder:
            seal, checks = Path(folder) / "seal.json", Path(folder) / "checks.csv"
            good = "configs/final_evaluation.yaml"
            for digest, result, fine in ((final.file_hash(ROOT / good), "pass", True), ("0", "pass", False), (final.file_hash(ROOT / good), "fail", False)):
                write_csv(checks, [{"check": "x", "violations": 0, "result": result}])
                seal.write_text(json.dumps({"sha256": {good: digest}, "checks_sha256": final.file_hash(checks)}), encoding="utf-8")
                with mock.patch.object(final, "SEAL", seal), mock.patch.object(final, "CHECKS", checks):
                    if fine:
                        final.sealed()
                    else:
                        self.assertRaises(SystemExit, final.sealed)


if __name__ == "__main__":
    unittest.main()
