"""Seeds, retries, quality rules, manifests and gates. No model is needed."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "src")]
import generate_xtts  # noqa: E402
import preprocess_dataset  # noqa: E402
import preprocess_xtts  # noqa: E402
import train_hybrid  # noqa: E402
from xtts_common import load_config, quality, samples_hash, seed_of, with_retries  # noqa: E402

TEXT = "Bu sabah çayı fazla demlemişim."


def speech(seconds=2.0, rate=24000, level=0.2):
    t = np.arange(int(seconds * rate)) / rate
    return (level * np.sin(2 * np.pi * 220 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)


class SeedTest(unittest.TestCase):
    def test_seeds_are_fixed_and_differ_by_clip_and_attempt(self):
        config = load_config()
        seeds = [seed_of(config, s, a) for s in ("x", "y") for a in range(3)]
        self.assertEqual(seeds, [seed_of(config, s, a) for s in ("x", "y") for a in range(3)])
        self.assertEqual(len(set(seeds)), 6)

    def test_config_hash_covers_generation_but_not_runtime(self):
        import yaml
        first = load_config()["generation_config_hash"]
        raw = yaml.safe_load((ROOT / "configs" / "xtts_generation.yaml").read_text(encoding="utf-8"))
        for change, same in ((lambda c: c["runtime"].update(processes=9), True), (lambda c: c["runtime"].update(threads=1), False), (lambda c: c["generation"]["inference"].update(temperature=0.1), False)):
            changed = json.loads(json.dumps(raw))
            change(changed)
            with mock.patch("xtts_common.yaml.safe_load", return_value=changed):
                self.assertEqual(load_config()["generation_config_hash"] == first, same)


class RetryTest(unittest.TestCase):
    def run_with(self, outcomes):
        config, seen = load_config(), []

        def once(attempt, seed):
            seen.append(seed)
            return {"attempt": attempt, "qc_status": outcomes[attempt]}
        records = with_retries(config, "clip", once)
        self.assertEqual(seen, [seed_of(config, "clip", a) for a in range(len(seen))])
        return records

    def test_first_pass_is_used_and_nothing_more_is_generated(self):
        self.assertEqual([r["attempt"] for r in self.run_with(["pass", "pass", "pass"])], [0])
        self.assertEqual([r["attempt"] for r in self.run_with(["fail", "pass", "pass"])], [0, 1])

    def test_attempts_are_limited(self):
        self.assertEqual(self.run_with(["fail"] * 3)[-1], {"attempt": 2, "qc_status": "fail"})


class QualityTest(unittest.TestCase):
    def check(self, wave, text=TEXT, **more):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.wav"
            sf.write(str(path), wave, 24000, subtype="FLOAT")
            return quality(path, text, load_config()["quality"], **more)[1]

    def test_rules(self):
        good, quiet = speech(), np.zeros(48000, dtype=np.float32)
        loud = good.copy()
        loud[100] = 1.0
        self.assertEqual(self.check(good), "")
        self.assertEqual(self.check(loud), "clipping")
        self.assertIn("near_silent", self.check(speech(level=0.001)))
        self.assertIn("unreadable_or_silent", self.check(quiet))
        self.assertIn("too_fast_missing_words", self.check(speech(0.6)))
        self.assertIn("too_slow_repeats", self.check(speech(12)))
        self.assertIn("long_edge_silence", self.check(np.concatenate([good, quiet])))
        self.assertIn("mostly_silent", self.check(np.concatenate([quiet[:30000], good, quiet[:30000]])))
        self.assertEqual(self.check(good, codes=604, code_limit=604), "token_limit_truncation")
        self.assertEqual(self.check(good, codes=60, code_limit=604), "")


class ProductionTest(unittest.TestCase):
    plan = [{"planned_sample_id": f"xtts_{i}", "pair_id": f"p{i}", "paired_alania_id": f"a{i}", "test_text": TEXT, "text_group": f"g{i}", "reference_id": "r", "voice_id": "v"} for i in range(3)]

    def record(self, i, status="pass", attempt=0):
        return {"sample_id": f"xtts_{i}", "attempt": attempt, "qc_status": status, "qc_reasons": "" if status == "pass" else "clipping", "output_file": f"x{i}.wav", "reference_audio_hash": "h", "generation_config_hash": "c"}

    def made(self):
        done = {"xtts_0": [self.record(0)], "xtts_1": [self.record(1, "fail"), self.record(1, "pass", 1)], "xtts_2": [self.record(2, "fail", a) for a in range(3)]}
        return generate_xtts.manifest_rows(self.plan, done, load_config())

    def test_failed_clips_stay_in_the_manifest(self):
        rows = self.made()
        self.assertEqual([(r["qc_status"], r["retry_count"]) for r in rows], [("pass", 0), ("pass", 1), ("fail", 2)])
        for field in ("target_text_id", "text_group", "synthetic_reference_id", "synthetic_reference_voice_id", "reference_audio_hash", "generator", "model_revision", "generation_config_hash"):
            self.assertIn(field, rows[0])

    def test_interrupted_log(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "log.jsonl"
            log.write_text(json.dumps([self.record(0)]) + "\n" + json.dumps([{**self.record(1), "generation_config_hash": "old"}]) + '\n[{"sample_id": "xtts_2", "qc', encoding="utf-8")
            self.assertEqual(list(generate_xtts.read_log(log, "c")), ["xtts_0"])

    def test_gates(self):
        with mock.patch.object(generate_xtts, "load_config", return_value={**load_config(), "production_approved": False}), \
                mock.patch.object(generate_xtts, "read_csv", return_value=[]), self.assertRaisesRegex(SystemExit, "not approved"):
            generate_xtts.generate()  # The local plan is not needed to test the gate.
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(generate_xtts, "ACCEPTANCE", Path(folder) / "none.json"):
            with self.assertRaises(SystemExit):
                generate_xtts.download(False)
            with self.assertRaises(SystemExit):
                generate_xtts.Synthesizer(1)

    def test_preprocessing_jobs_keep_the_pairs(self):
        master = [{"sample_id": f"cv{i}", "source": "common_voice", "split": "test", "pair_id": f"p{i}", "codec_profile": "32kHz_48kbps"} for i in range(3)]
        master += [{"sample_id": f"a{i}", "source": "alania", "split": "test", "pair_id": f"p{i}", "codec_profile": ""} for i in range(3)]
        found = preprocess_xtts.jobs(self.plan, self.made(), master)
        self.assertEqual([(j["pair_id"], j["paired_real_id"], j["paired_alania_id"], j["assigned_codec_profile"]) for j in found], [("p0", "cv0", "a0", "32kHz_48kbps"), ("p1", "cv1", "a1", "32kHz_48kbps")])
        with self.assertRaises(SystemExit):
            preprocess_xtts.jobs(self.plan, self.made()[:2], master)

    def test_a_generated_clip_passes_the_shared_chain(self):
        (ROOT / "data" / "interim").mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "data" / "interim") as folder:
            folder = Path(folder)
            sf.write(str(folder / "x.wav"), np.concatenate([np.zeros(12000), speech(), np.zeros(12000)]), 24000, subtype="FLOAT")
            job = {"sample_id": "x", "source": "xtts", "split": "test", "pair_id": "p", "file": (folder / "x.wav").relative_to(ROOT).as_posix(), "assigned_codec_profile": "48kHz_64kbps", "codec_origin": "added"}
            with mock.patch.object(preprocess_dataset, "INTERIM", folder / "i"), mock.patch.object(preprocess_dataset, "PROCESSED", folder / "p"):
                record = preprocess_dataset.process(job)
            self.assertEqual((record["quality_control_status"], record["preprocessing_version"], record["source_sample_rate"]), ("pass", "1.0.0", 24000))
            self.assertLess(sf.info(str(ROOT / record["output_file"])).duration, 2.3)  # 100 ms margins, not 500 ms.


class HybridGateTest(unittest.TestCase):
    def test_failed_data_checks_stop_selection_and_training(self):
        with mock.patch.object(train_hybrid.subprocess, "run", return_value=mock.Mock(returncode=1)):
            with self.assertRaises(SystemExit):
                train_hybrid.require_valid_data()


if __name__ == "__main__":
    unittest.main()
