"""Tests for the SVM pipeline, the metrics and the shared inference function."""
import inspect
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import run_e01  # noqa: E402
import svm_data  # noqa: E402
from features import feature_names, select_columns  # noqa: E402
from features import load_config as feature_config  # noqa: E402
from models import inference, svm  # noqa: E402
from models.metrics import ClusterBootstrap, at_threshold, equal_error_rate, equal_error_threshold  # noqa: E402

RNG = np.random.default_rng(42)
Y = np.repeat([0, 1], 200)
X = RNG.normal(size=(400, 6)) * [1, 5, 0.1, 1, 1, 1] + Y[:, None] * [1.5, 0, 0, 0, 0, 0] + 3
CONFIG = svm.load_config()


class SvmTest(unittest.TestCase):
    def test_fixed_parameters(self):
        p = svm.make_svm(CONFIG)["svm"].get_params()
        self.assertEqual((p["C"], p["gamma"], p["kernel"], p["class_weight"]), (1.0, "scale", "rbf", None))
        self.assertIn(p["probability"], (False, "deprecated"))
        self.assertEqual(CONFIG["main_model"], "SVM-7")
        self.assertLessEqual(len(CONFIG["sensitivity"]["C"]) * len(CONFIG["sensitivity"]["gamma_times_d"]), 9)

    def test_scale_equals_one_over_d(self):
        a, b = svm.make_svm(CONFIG).fit(X, Y), svm.make_svm(CONFIG, gamma=1 / 6).fit(X, Y)
        self.assertAlmostEqual(a["svm"]._gamma, 1 / 6, places=12)
        self.assertTrue(np.allclose(svm.scores(a, X), svm.scores(b, X), atol=1e-6))

    def test_scaler_uses_training_data_only(self):
        model = svm.make_svm(CONFIG).fit(X[::2], Y[::2])
        before = model["scaler"].mean_.copy()
        svm.scores(model, X[1::2] + 100)
        self.assertTrue(np.allclose(before, X[::2].mean(axis=0)))
        self.assertTrue(np.array_equal(before, model["scaler"].mean_))

    def test_direction_and_label_order(self):
        model = svm.make_svm(CONFIG).fit(X, Y)
        found = svm.scores(model, X)
        self.assertGreater(found[Y == 1].mean(), found[Y == 0].mean())
        self.assertTrue(np.array_equal(found > 0, model.predict(X) == 1))
        with self.assertRaises(ValueError):
            svm.scores(svm.make_svm(CONFIG).fit(X, Y + 1), X)

    def test_save_and_reload(self):
        model = svm.make_svm(CONFIG).fit(X, Y)
        with tempfile.TemporaryDirectory() as folder:
            svm.save(Path(folder) / "m.joblib", model, {"model_id": "m"})
            again, metadata = svm.load(Path(folder) / "m.joblib")
        self.assertEqual(metadata, {"model_id": "m"})
        self.assertTrue(np.array_equal(svm.scores(model, X), svm.scores(again, X)))

    def test_feature_set_sizes(self):
        names = feature_names(feature_config())
        self.assertEqual([size for _, _, size in CONFIG["feature_sets"].values()], [40, 120, 40, 120, 32, 10, 282, 268])
        for group, exclude, size in CONFIG["feature_sets"].values():
            self.assertEqual(len(select_columns(names, group, exclude)), size)


class MetricsTest(unittest.TestCase):
    scores = RNG.normal(size=400) + 1.2 * Y

    def test_eer_matches_e01_and_known_cases(self):
        self.assertEqual(equal_error_rate(Y, self.scores), run_e01.equal_error_rate(Y, self.scores))
        self.assertEqual(equal_error_rate(Y, Y.astype(float)), 0)
        self.assertEqual(equal_error_rate(Y, 1.0 - Y), 1)

    def test_threshold(self):
        found = at_threshold(Y, self.scores, equal_error_threshold(Y, self.scores))
        self.assertLessEqual(abs(found["fpr"] - found["fnr"]), 1 / 200 + 1e-12)
        self.assertAlmostEqual((found["fpr"] + found["fnr"]) / 2, equal_error_rate(Y, self.scores), delta=1 / 200)
        self.assertEqual(equal_error_threshold(Y, Y * 2.0), 1.0)

    def test_counts_against_sklearn(self):
        found, guess = at_threshold(Y, self.scores, 0.3), self.scores >= 0.3
        self.assertEqual([found[k] for k in ("true_human", "false_alarm", "miss", "true_synthetic")], confusion_matrix(Y, guess).ravel().tolist())
        self.assertAlmostEqual(found["f1"], f1_score(Y, guess))
        self.assertAlmostEqual(found["balanced_accuracy"], 1 - (found["fpr"] + found["fnr"]) / 2)

    def test_bootstrap_matches_direct_resampling(self):
        clusters = np.array([f"{y}-{i % 23}" for i, y in enumerate(Y)])
        tool, scores = ClusterBootstrap(Y, clusters, 20, 1), np.round(self.scores, 1)
        found = tool.aucs(scores)
        for draw in range(20):
            index = []
            for label, (codes, _, weights) in enumerate(tool.sides):
                index.append(np.repeat(np.flatnonzero(Y == label), weights[draw][codes]))
            index = np.concatenate(index)
            self.assertAlmostEqual(found[draw], roc_auc_score(Y[index], scores[index]), places=12)

    def test_paired_difference_of_equal_models_is_zero(self):
        self.assertEqual(ClusterBootstrap(Y, np.arange(400), 50, 1).interval(self.scores, self.scores), (0.0, 0.0))

    def test_clusters_widen_the_interval(self):
        names = np.repeat(np.arange(20), 20)
        scores = RNG.normal(size=400) + Y + RNG.normal(0, 1.5, 20)[names]
        width = [np.subtract(*ClusterBootstrap(Y, c, 1000, 1).interval(scores)[::-1]) for c in (names, np.arange(400))]
        self.assertGreater(width[0], 1.3 * width[1])


class SafetyTest(unittest.TestCase):
    def test_test_clips_are_refused(self):
        with self.assertRaises(ValueError):
            svm_data.pick([{"split": "test"}], "test")

    def test_inference_takes_only_audio_and_model(self):
        self.assertEqual(list(inspect.signature(inference.classify_file).parameters), ["path", "model_path", "policy"])

    def test_inference_refuses_other_settings(self):
        with self.assertRaises(ValueError):
            inference.feature_row("unused.wav", {"preprocessing_version": "0.9", "feature_config_hash": "x", "feature_names": []})


if __name__ == "__main__":
    unittest.main()
