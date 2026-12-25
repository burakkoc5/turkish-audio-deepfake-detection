"""Distortions, pairing, reproducible plans and separate collections. No model is needed."""
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "src")]
import build_leading_silence  # noqa: E402
import build_robustness as robust  # noqa: E402
from audio_prep import distort, load_config  # noqa: E402
from audio_prep.codec_history import find_ffmpeg  # noqa: E402

SHARED, CONFIG = load_config(), robust.load_settings()


def speech(seconds=2.0):
    t = np.arange(int(seconds * 16000)) / 16000
    return 0.2 * np.sin(2 * np.pi * 300 * t) * (0.55 + 0.45 * np.sin(2 * np.pi * 3 * t))


class DistortTest(unittest.TestCase):
    def test_snr_is_reached_against_active_speech(self):
        clean = np.r_[np.zeros(8000), speech(), np.zeros(8000)]  # Silence must not count as speech level.
        noise = np.random.default_rng(1).normal(0, 0.01, len(clean))
        for target in CONFIG["snr_db"]:
            mixture, measured = distort.add_noise(clean, noise, target, SHARED["activity"])
            self.assertAlmostEqual(measured, target, places=6)
            independent = distort.active_level(clean, SHARED["activity"]) - 10 * np.log10(np.var(mixture - clean) + np.mean(mixture - clean) ** 2)
            self.assertAlmostEqual(independent, target, places=3)

    def test_short_noise_is_repeated(self):
        self.assertEqual(distort.take_segment(np.arange(4), 3, 6).tolist(), [3, 0, 1, 2, 3, 0])

    def test_room_keeps_time_and_length(self):
        response = np.zeros(4000)
        response[700], response[1500] = -0.5, 0.1
        clean = np.random.default_rng(3).normal(0, 0.1, 32000)
        wet = distort.add_room(clean, response)
        self.assertEqual(len(wet), len(clean))
        self.assertAlmostEqual(distort.envelope_match(clean, wet)[0], 0, places=6)
        only = distort.add_room(clean, np.r_[np.zeros(50), 0.3])
        np.testing.assert_allclose(only, clean, atol=1e-12)

    def test_align_removes_delay_and_fixes_length(self):
        self.assertEqual(distort.align(np.arange(10), 3, 4).tolist(), [3, 4, 5, 6])
        self.assertEqual(distort.align(np.arange(5), 3, 4).tolist(), [3, 4, 0, 0])

    def test_every_codec_is_aligned_and_repeatable(self):
        rng = np.random.default_rng(2)  # Changing tone and noise, so that the delay is unambiguous.
        clean = speech() + 0.02 * rng.normal(size=32000) * (np.arange(32000) > 9000)
        for kind, codec in CONFIG["codecs"].items():
            kbps = next(c[kind] for p in CONFIG["parts"].values() for c in [p["conditions"]] if kind in c)[0]
            first, size, over = distort.through_codec(clean, codec, kbps, find_ffmpeg(), SHARED["resampling"])
            again = distort.through_codec(clean, codec, kbps, find_ffmpeg(), SHARED["resampling"])[0]
            np.testing.assert_array_equal(first, again)
            fixed = distort.align(first, codec["delay_samples"], len(clean))
            delay, match = distort.envelope_match(clean, fixed)
            self.assertLessEqual(abs(delay), 0.2, kind)
            self.assertGreater(match, 0.9, kind)
            self.assertTrue(size > 0 and over == 0)


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.rows = [{"sample_id": f"{s}{i}", "source": s, "split": p, "role": "x", "pair_id": f"{p}{i}", "output_file": f"{s}{i}", "output_audio_hash": "h"}
                     for p in CONFIG["parts"] for i in range(32) for s in ("common_voice", "alania") + (("mms",) if i < 16 else ())]
        self.files = {p: {"noise": [ROOT / f"{p}_n{i}.wav" for i in range(5)], "rooms": [ROOT / f"{p}_r{i}.wav" for i in range(5)]} for p in CONFIG["parts"]}

    def plan(self):
        noise = np.random.default_rng(0).normal(0, 0.1, 90000)
        with mock.patch.object(robust, "read_mono", return_value=noise), mock.patch.object(robust.sf, "info", return_value=mock.Mock(frames=40000)):
            return robust.make_plan(CONFIG, self.rows, self.files)

    def test_pairs_share_all_parameters_and_plans_repeat(self):
        plan = self.plan()
        self.assertEqual(plan, self.plan())
        fixed = {}
        for r in plan:
            values = {k: v for k, v in r.items() if k not in ("sample_id", "source", "clean_file")}
            self.assertEqual(fixed.setdefault((r["split"], r["pair_id"], r["condition"]), values), values)

    def test_conditions_are_balanced_and_test_kinds_are_held_out(self):
        plan = self.plan()
        for part, copies in (("train", 1), ("validation", 1), ("test", 4)):
            own = [r for r in plan if r["split"] == part]
            self.assertEqual(len(own), 80 * copies)
            for source in ("common_voice", "alania", "mms"):
                counts = [sum(r["condition"] == c and r["source"] == source for r in own) for c in CONFIG["parts"][part]["conditions"]]
                self.assertEqual(len(set(counts)), 1)
        kinds = {p: {r["condition"] for r in plan if r["split"] == p} for p in CONFIG["parts"]}
        self.assertEqual(kinds["train"] & kinds["test"], {"noise", "reverb"})
        self.assertEqual(kinds["train"], kinds["validation"])

    def test_changed_plan_row_is_not_reused(self):
        row = {"sample_id": "a", "source": "mms", "split": "test", "condition": "noise", "snr_db": "5"}
        record = {**row, "status": "pass", "robustness_fingerprint": CONFIG["fingerprint"]}
        with mock.patch.object(robust, "output_path", return_value=robust.CONFIG):
            self.assertTrue(robust.reusable(record, row, CONFIG))
            self.assertFalse(robust.reusable(record, {**row, "snr_db": "10"}, CONFIG))
            self.assertFalse(robust.reusable({**record, "status": "fail"}, row, CONFIG))

    def test_held_out_rooms_and_units(self):
        names = [f"n{i}" for i in range(100)]
        held = robust.hold_out(names, 0.15, CONFIG)
        self.assertEqual((len(held), held), (15, robust.hold_out(names[::-1], 0.15, CONFIG)))
        self.assertEqual(robust.room_of(Path("x/simulated_rirs/smallroom/Room001/Room001-00001.wav")), "smallroom/Room001")


class LeadingSilenceTest(unittest.TestCase):
    def test_stored_onset_is_used(self):
        self.assertEqual(build_leading_silence.onset_samples({"speech_start_s": "0.81", "trimmed_start_s": "0.71"}, 16000), 1600)
        self.assertEqual(build_leading_silence.onset_samples({"speech_start_s": "0.04", "trimmed_start_s": "0.0"}, 16000), 640)

    def test_speech_in_the_removed_part_is_flagged(self):
        rule = build_leading_silence.SETTINGS["onset_check"]
        wave = np.r_[np.zeros(1600), speech(1.0)]
        self.assertEqual(build_leading_silence.onset_risk(wave, 16000, 1600, rule), 0)
        self.assertGreaterEqual(build_leading_silence.onset_risk(wave, 16000, 3200, rule), rule["min_frames"])


if __name__ == "__main__":
    unittest.main()
