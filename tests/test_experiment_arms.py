"""Filters, room alignment, selection rules, registry and paired comparisons."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "src")]
import build_arms  # noqa: E402
import evaluate_arms  # noqa: E402
import filter_rooms  # noqa: E402
import report_inventory  # noqa: E402
import train_arms  # noqa: E402
from audio_prep import distort  # noqa: E402
from data_common import write_csv  # noqa: E402


def tone(hz, seconds=1.0):
    return np.sin(2 * np.pi * hz * np.arange(int(seconds * 16000)) / 16000)


def level(samples):
    return 10 * np.log10(np.mean(samples[4000:-4000] ** 2) + 1e-30)


class FilterTest(unittest.TestCase):
    def test_low_pass_keeps_speech_and_removes_the_top(self):
        s = build_arms.CONFIG["arms"]["lowpass"]
        run = lambda x: distort.low_pass(x, s["cutoff_hz"], s["transition_hz"], s["attenuation_db"])  # noqa: E731
        for hz in (100, 1000, 6200):
            np.testing.assert_allclose(run(tone(hz))[2000:-2000], tone(hz)[2000:-2000], atol=1e-4)  # No delay, no gain.
        for hz in (6800, 7500):
            self.assertLess(level(run(tone(hz))) - level(tone(hz)), -98)
        self.assertEqual(len(run(np.ones(777))), 777)

    def test_room_filter_is_causal_and_spares_speech(self):
        impulse = np.r_[np.zeros(100), 1.0, np.zeros(8000)]
        out = filter_rooms.filtered(impulse)
        self.assertEqual(float(np.abs(out[:100]).max()), 0.0)
        self.assertGreater(level(filter_rooms.filtered(tone(150, 3))) - level(tone(150, 3)), -0.05)
        self.assertLess(level(filter_rooms.filtered(tone(20, 3))) - level(tone(20, 3)), -35)

    def test_change_cannot_move_time_zero(self):
        response = np.zeros(3000)
        response[500], response[530] = 1.0, 0.99
        seen = []
        distort.add_room(tone(300), response, lambda h: seen.append(h.copy()) or h * np.r_[0.5, np.ones(len(h) - 1)])
        self.assertEqual((seen[0][0], seen[0][30]), (1.0, 0.99))
        clean = np.random.default_rng(1).normal(size=8000)
        np.testing.assert_allclose(distort.add_room(clean, response), distort.add_room(clean, response, lambda h: h))

    def test_accepted_filter_is_the_configured_one(self):
        import json
        gate = json.loads((ROOT / "results" / "tables" / "room_filter_decision.json").read_text(encoding="utf-8"))
        self.assertEqual(gate, {"accepted": True, "filter": filter_rooms.CONFIG})


def small_arm(name):
    arm = train_arms.Arm.__new__(train_arms.Arm)
    arm.name = name
    arm.rows = [{"source": s, "sample_id": f"{s}{split}{i}", "split": split, "role": role, "label": int(s != "common_voice"), "pair_id": f"{split}{role[-4:]}{i}", "speaker": f"{s}{i}"}
                for split in ("validation", "train") for i in range(3) for s, role in (("common_voice", "real_core"), ("alania", "alania_core"), ("common_voice", "real_swap"), ("mms", "mms"), ("alania", "alania_replacement"))]
    return arm


class SelectionTest(unittest.TestCase):
    def test_e05_uses_both_versions_with_equal_weight_and_no_mms(self):
        arms = {n: small_arm(n) for n in ("clean", "distorted")}
        train, select = train_arms.parts("E05", "A", arms)
        self.assertEqual([a.name for a, _ in train], ["clean", "distorted"])
        ids = [[a.rows[i]["sample_id"] for i in index] for a, index in train]
        self.assertEqual(ids[0], ids[1])
        self.assertTrue(any("mms" in i for i in ids[0]))
        self.assertEqual(len(select[0][1]), len(select[1][1]))
        self.assertTrue(all(a.rows[i]["source"] != "mms" and a.rows[i]["split"] == "validation" for a, index in select for i in index))
        self.assertFalse(any(a.rows[i]["source"] == "mms" for a, index in train_arms.parts("E05", "B", arms)[0] for i in index))

    def test_test_clips_cannot_be_picked(self):
        with self.assertRaises(ValueError):
            small_arm("clean").pick("test")
        with mock.patch.object(build_arms, "read_csv", return_value=[{"split": "test", "source": "alania"}]), self.assertRaises(SystemExit):
            build_arms.load_arm("lowpass")

    def test_every_experiment_selects_in_its_own_condition(self):
        for name, e in train_arms.EXPERIMENTS.items():
            self.assertEqual(e["train"], e["select"], name)

    def test_optimizer_steps_count_the_last_small_batch(self):
        self.assertEqual((train_arms.steps(16000, 32, 3), train_arms.steps(8001, 64, 2)), (1500, 252))

    def test_registered_model_is_never_replaced(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "m.pt"
            file.write_bytes(b"x")
            m = {"model_id": "E05_M5_A_seed42", "experiment": "E05", "model": "M5", "dataset": "A", "seed": 42, "training_clips": 1, "selection_clips": 1, "selection_bce": 0.1, "selection_auc": 1.0,
                 "selection_eer": 0.0, "train_seconds": 1.0, "decision_thresholds": {"common_validation_eer": 0.5}}
            with mock.patch.object(train_arms, "REGISTRY", Path(folder) / "r.csv"):
                train_arms.register(file, m)
                with self.assertRaises(SystemExit):
                    train_arms.register(file, m)

    def test_new_models_have_their_own_folder(self):
        self.assertEqual(train_arms.MODELS.name, "phase6c")
        self.assertFalse(any(train_arms.MODELS in p.parents for *_, p in evaluate_arms.frozen("E07")))


class InventoryTest(unittest.TestCase):
    def test_plan_has_108_models(self):
        rows = report_inventory.inventory()
        self.assertEqual((len(rows), len({r["model_id"] for r in rows})), (108, 108))

    def test_status_follows_registry_and_attempts(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "E07_CNN_A_seed42.pt").write_bytes(b"x")
            registry, log = folder / "r.csv", folder / "a.tsv"
            write_csv(registry, [{"model_id": "E07_CNN_A_seed42", "file_sha256": train_arms.file_hash(folder / "E07_CNN_A_seed42.pt"), "train_seconds": "60", "checkpoint_epoch": "3", "epochs_run": "8", "optimizer_steps": "2000"}])
            log.write_text("E07_CNN_A_seed42\t1\t\t\t\nE07_CNN_A_seed42\t1\t2\t0\t\nE07_CNN_B_seed42\t2\t\t\t\nE07_CNN_B_seed42\t2\t3\t1\tError in C:\\Users\\someone\\a.py\nE07_CNN_A_seed43\t4\t\t\t\nE07_CNN_B_seed43\t5\t\t\t\n", encoding="utf-8")
            with mock.patch.multiple(report_inventory, REGISTRY=registry, LOG=log, MODELS=folder, ROOT=folder):
                found = {r["model_id"]: r for r in report_inventory.inventory()}
        state = [found[f"E07_CNN_{k}"]["status"] for k in ("A_seed42", "B_seed42", "A_seed43", "B_seed43", "A_seed44")]
        self.assertEqual(state, ["completed", "failed", "interrupted", "running", "pending"])
        self.assertEqual(found["E07_CNN_B_seed42"]["failure_reason"], "Error in a.py")

    def test_registered_cnn_is_not_trained_again(self):
        with tempfile.TemporaryDirectory() as folder:
            registry = Path(folder) / "r.csv"
            write_csv(registry, [{"model_id": "E07_CNN_A_seed42"}])
            with mock.patch.object(train_arms, "REGISTRY", registry), mock.patch.object(train_arms, "fit_cnn") as fit, self.assertRaises(SystemExit):
                train_arms.train_cnn("E07", "A", 42)
            fit.assert_not_called()


class UnmatchedTest(unittest.TestCase):
    def test_draw_repeats_and_stays_in_its_zone(self):
        pool = [{"sample_id": f"{s}{z}{i:05d}", "source": s, "e08_zone": z, "exclusion_reason": "" if i % 9 else "trimmed_duration_below_1_s", "speaker": "v", "text_group": "g"}
                for z, n in (("train", 5000), ("validation", 700), ("test", 50)) for s in ("common_voice", "alania", "mms") for i in range(n)]
        table = lambda p: pool if p.name == "candidate_pool.csv" else [{"id": r["sample_id"], "path": r["sample_id"] + ".mp3"} for r in pool]  # noqa: E731
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(build_arms, "read_csv", side_effect=table), \
                mock.patch.object(build_arms, "ROOT", Path(folder)):
            (Path(folder) / "data/raw/common_voice/cv-corpus-28.0-2026-12-04/tr/clips").mkdir(parents=True)  # Empty; only paths are built.
            first, again = build_arms.unmatched(), build_arms.unmatched()
        self.assertEqual(first, again)
        self.assertEqual(len({(r["source"], r["sample_id"]) for r in first}), 10100)
        self.assertTrue(all(r["split"] in r["sample_id"] and int(r["sample_id"][-5:]) % 9 for r in first))


if __name__ == "__main__":
    unittest.main()
