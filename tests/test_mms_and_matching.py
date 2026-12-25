"""Tests for MMS text handling, text groups and the matching simulation. No model weights."""
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import generate_mms as mms  # noqa: E402
import matching_simulation as sim  # noqa: E402
from data_common import band_share_db, normalize_text  # noqa: E402
from text_groups import group_texts, shingles  # noqa: E402

# Vocabulary of facebook/mms-tts-tur; "d" has ID 0 and is also the padding token.
VOCABULARY = {" ": 12, "'": 23, "-": 42, "0": 27, "1": 40, "2": 29, "3": 16, "4": 35, "6": 26,
              "_": 14, "a": 31, "b": 10, "c": 19, "d": 0, "e": 2, "f": 15, "g": 28, "h": 1,
              "i": 11, "j": 33, "k": 32, "l": 36, "m": 20, "n": 5, "o": 39, "p": 22, "r": 17,
              "s": 41, "t": 38, "u": 30, "v": 21, "y": 37, "z": 18, "â": 13, "ç": 34, "î": 8,
              "ö": 24, "û": 7, "ü": 6, "ğ": 25, "ı": 9, "ş": 3, "\u0307": 4}


class TextTest(unittest.TestCase):
    def test_turkish_case_and_marks(self):
        self.assertEqual(mms.synthesis_text("IŞIK, İzmir’de!"), "ışık izmir'de")
        self.assertNotIn("\u0307", mms.synthesis_text("İSTANBUL"))

    def test_unsupported_characters(self):
        self.assertEqual(mms.unsupported("taxi 5", VOCABULARY), ["5", "x"])
        self.assertEqual(mms.unsupported("0", VOCABULARY), ["0"])  # In vocabulary, still refused.
        self.assertEqual(mms.unsupported("düdük çaldı", VOCABULARY), [])

    def test_encoding_matches_original_recipe(self):
        from transformers import VitsTokenizer
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vocab.json"
            path.write_text(json.dumps(VOCABULARY), encoding="utf-8")
            tokenizer = VitsTokenizer(str(path), pad_token="d", unk_token="<unk>", language="tur",
                                      add_blank=True, normalize=True, phonemize=False, is_uroman=False)
        for text in ("düdük", "bir dede geldi", "addan", "evde", "ad"):
            ids = [VOCABULARY[c] for c in text]
            expected = [0] * (2 * len(ids) + 1)
            expected[1::2] = ids
            self.assertEqual(mms.encode(tokenizer, text), expected, text)

    def test_seeds_and_ids_are_stable(self):
        self.assertEqual(mms.sample_seed("a"), mms.sample_seed("a"))
        self.assertNotEqual(mms.sample_seed("a"), mms.sample_seed("b"))
        self.assertEqual(mms.text_id(normalize_text("Işık!")), mms.text_id(normalize_text("ışık")))

    def test_log_survives_a_cut_off_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "log.jsonl"
            good = json.dumps({"sample_id": "a", "model_revision": mms.REVISION})
            log.write_text(good + "\n" + '{"sample_id": "b", "mod', encoding="utf-8")
            with mock.patch.object(mms, "LOG", log):
                self.assertEqual(set(mms.read_log()), {"a"})


class MeasurementTest(unittest.TestCase):
    def test_band_share_and_audio_hash(self):
        rng = np.random.default_rng(0)
        spectrum = np.fft.rfft(rng.normal(0, 0.1, 32000))
        spectrum[int(6000 / 8000 * len(spectrum)):] = 0
        with tempfile.TemporaryDirectory() as tmp:
            white, low = Path(tmp) / "white.wav", Path(tmp) / "low.wav"
            sf.write(str(white), rng.normal(0, 0.1, 32000), 16000, subtype="FLOAT")
            sf.write(str(low), np.fft.irfft(spectrum), 16000, subtype="FLOAT")
            self.assertAlmostEqual(band_share_db(white), 0, delta=0.5)
            self.assertLess(band_share_db(low), -40)
            before = mms.audio_sha256(white)
            samples = sf.read(str(white), dtype="float32")[0]
            sf.write(str(low), samples, 16000, subtype="FLOAT")
            self.assertEqual(before, mms.audio_sha256(low))


class GroupTest(unittest.TestCase):
    def test_near_duplicates_share_a_group(self):
        texts = ["senin mor bisikletin nerede kaldı", "mor bisikletin nerede kaldı", "yarın hava güzel olacak", "evet", "eve"]
        groups, _ = group_texts(texts)
        self.assertEqual(groups[texts[0]], groups[texts[1]])
        self.assertEqual(len(set(groups.values())), 4)
        self.assertEqual(groups, group_texts(texts[::-1])[0])

    def test_join_equals_brute_force(self):
        rng = random.Random(0)
        words = "ev su ne bir iki yol gel git kuş taş kitap masa".split()
        texts = sorted({" ".join(rng.choices(words, k=rng.randint(4, 7))) for _ in range(300)})
        texts = [t for t in texts if len(t) >= 15]
        found = {frozenset(p[:2]) for p in group_texts(texts)[1]}
        sets = {t: shingles(t) for t in texts}
        brute = {frozenset((a, b)) for i, a in enumerate(texts) for b in texts[i + 1:]
                 if len(sets[a] & sets[b]) >= 0.7 * len(sets[a] | sets[b])}
        self.assertTrue(brute)
        self.assertEqual(found, brute)


class SimulationTest(unittest.TestCase):
    def pools(self, real=6000):
        rng = random.Random(3)

        def rows(prefix, count, speakers, groups):
            return [{"id": f"{prefix}{i}", "speaker": f"{prefix}{rng.randrange(speakers)}",
                     "trimmed_duration": rng.uniform(1, 6), "text_chars": rng.randint(20, 90),
                     "text_group": f"{rng.randrange(groups)}"} for i in range(count)]
        # All sources draw from the same text groups, so conflicts between parts are common.
        return rows("r", real, 500, 9000), {"alania": rows("a", 4000, 600, 9000), "mms": rows("m", 800, 1, 9000)}

    targets = {"train": {"alania": 300, "mms": 100}, "validation": {"alania": 40, "mms": 10},
               "test": {"alania": 40, "mms": 10}}

    def test_targets_and_separation(self):
        result = sim.trial(*self.pools(), self.targets, seed=1)
        sim.check(result)
        self.assertEqual(len(result["train"]["real"]), 400)
        self.assertEqual(len(result["test"]["mms"]), 10)

    def test_shortage_is_reported_not_hidden(self):
        result = sim.trial(*self.pools(real=150), self.targets, seed=1)
        sim.check(result)
        self.assertLess(len(result["train"]["real"]), 400)

    def test_check_detects_leakage(self):
        result = sim.trial(*self.pools(), self.targets, seed=1)
        result["test"]["real"][0]["text_group"] = result["train"]["real"][0]["text_group"]
        with self.assertRaises(AssertionError):
            sim.check(result)


if __name__ == "__main__":
    unittest.main()
