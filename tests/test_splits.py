"""Tests for the MMS token IDs, the joint split builder and the leakage checks."""
import json
from collections import Counter
from pathlib import Path
import random
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_splits as splits  # noqa: E402
import generate_mms as mms  # noqa: E402
import validate_splits as checks  # noqa: E402
from data_common import normalize_text  # noqa: E402
from test_mms_and_matching import VOCABULARY  # noqa: E402

# Produced by Meta's own TextMapper and VITS intersperse (tools/verify_mms_tokenizer.py).
GOLDEN = json.loads((ROOT / "tests/fixtures/mms_reference_ids.json").read_text(encoding="utf-8"))["cases"]
NORMALIZED = {"d": "d", "dede": "dede", "düdük": "düdük", "dondurma": "dondurma", "iddia": "iddia",
              "reddetmek": "reddetmek", "ad": "ad", "IŞIK": "ışık", "İstanbul": "istanbul"}


class OfficialTokenizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import VitsTokenizer
        cls.folder = tempfile.TemporaryDirectory()
        path = Path(cls.folder.name) / "vocab.json"
        path.write_text(json.dumps(VOCABULARY), encoding="utf-8")
        cls.tokenizer = VitsTokenizer(str(path), pad_token="d", unk_token="<unk>", language="tur",
                                      add_blank=True, normalize=True, phonemize=False, is_uroman=False)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_ids_equal_official_ids(self):
        self.assertEqual(set(GOLDEN), set(NORMALIZED))
        for raw, expected in NORMALIZED.items():
            with self.subTest(raw):
                text = mms.synthesis_text(raw)
                self.assertEqual((normalize_text(raw), text), (expected, expected))
                ids = mms.encode(self.tokenizer, text)
                self.assertEqual(ids, GOLDEN[raw]["reference_ids"])
                self.assertEqual(len(ids), 2 * len(expected) + 1)
                self.assertTrue(all(ids[i] == 0 for i in range(0, len(ids), 2)))
                self.assertEqual(ids[1::2], [VOCABULARY[c] for c in expected])  # Every letter, "d" included.

    def test_attention_mask_keeps_letter_d(self):
        import torch
        seen = {}

        class Model:
            def __call__(self, input_ids, attention_mask):
                seen.update(ids=input_ids, mask=attention_mask)
                return type("Output", (), {"waveform": torch.zeros(1, 10)})

        speaker = object.__new__(mms.Synthesizer)
        speaker.torch, speaker.tokenizer, speaker.model = torch, self.tokenizer, Model()
        speaker.vocabulary = set(VOCABULARY)
        for raw in NORMALIZED:
            speaker(mms.synthesis_text(raw), 1)
            self.assertEqual(seen["ids"][0].tolist(), GOLDEN[raw]["reference_ids"])
            self.assertTrue(bool((seen["mask"] == 1).all()), raw)

    def test_digit_rule_is_a_project_rule(self):
        self.assertIn("2", VOCABULARY)       # The tokenizer would accept 0, 1, 2, 3, 4 and 6,
        self.assertNotIn("5", VOCABULARY)    # and would drop 5, 7, 8 and 9 silently.
        self.assertEqual(mms.unsupported("2 5", VOCABULARY), ["2", "5"])


def fake_sources(seed=0):
    rng = random.Random(seed)

    def rows(source, count, speakers):
        made = []
        for i in range(count):
            long = source == "alania" and i % 4 == 0
            made.append({"id": f"{source}{i:05d}", "source": source, "speaker": f"{source}{rng.randrange(speakers)}",
                         "trimmed_duration": rng.uniform(7.5, 12) if long else rng.uniform(1, 5),
                         "duration": 9.0, "text_chars": rng.randint(20, 60), "text_spoken": "x", "file": "f",
                         "text_group": f"g{rng.randrange(4000)}", "exclusion_reason": "bad" if i % 50 == 0 else ""})
        return made
    return {"common_voice": rows("common_voice", 5000, 300), "alania": rows("alania", 3000, 500),
            "mms": rows("mms", 600, 1)}


class SplitTest(unittest.TestCase):
    targets = {"train": (300, 100), "validation": (40, 10), "test": (40, 10)}

    def setUp(self):
        self.sources = fake_sources()
        self.chosen, self.plan, self.zones, self.owner = splits.make_splits(self.sources, self.targets)

    def test_counts_and_pairs(self):
        roles = Counter((r["split"], r["role"]) for r in self.chosen)
        self.assertEqual(roles["train", "real_core"], 300)
        self.assertEqual(roles["train", "mms"], 100)
        self.assertEqual(roles["test", "alania_replacement"], 10)
        for row in self.chosen:
            row["cell"] = splits.cell(row)
        self.assertEqual(checks.pair_problems(self.chosen), [])

    def test_no_leakage(self):
        for source in ("common_voice", "alania"):
            self.assertEqual(checks.overlaps([r for r in self.chosen if r["source"] == source], "speaker"), {})
        self.assertEqual(checks.overlaps(self.chosen, "text_group"), {})
        self.assertFalse(any(r["exclusion_reason"] for r in self.chosen))
        real = Counter(r["speaker"] for r in self.chosen if r["source"] == "common_voice")
        self.assertLessEqual(max(real.values()), 20)

    def test_input_order_does_not_matter(self):
        shuffled = fake_sources()
        for rows in shuffled.values():
            random.Random(9).shuffle(rows)
        again = splits.make_splits(shuffled, self.targets)
        key = lambda rows: [(r["id"], r["split"], r["role"], r["pair_id"]) for r in rows]
        self.assertEqual(key(self.chosen), key(again[0]))
        self.assertEqual(self.plan, again[1])

    def test_references_stay_out_of_training(self):
        self.assertTrue(self.plan)
        train = [r for r in self.chosen if r["split"] != "test"]
        self.assertFalse({r["voice_id"] for r in self.plan} & {r["speaker"] for r in train})
        self.assertFalse({r["reference_text_group"] for r in self.plan} & {r["text_group"] for r in train})
        self.assertFalse({r["reference_id"] for r in self.plan} & {r["id"] for r in self.chosen})

    def test_shortage_lowers_counts_only(self):
        chosen, *_ = splits.make_splits(self.sources, {**self.targets, "train": (30000, 100)})
        self.assertLess(sum(r["split"] == "train" for r in chosen), 30000)
        self.assertEqual(checks.overlaps(chosen, "text_group"), {})

    def test_checks_detect_problems(self):
        rows = [{"split": "train", "speaker": "a"}, {"split": "test", "speaker": "a"}]
        self.assertEqual(list(checks.overlaps(rows, "speaker")), ["a"])
        broken = [r for r in self.chosen if r["role"] != "alania_replacement"]
        for row in broken:
            row["cell"] = splits.cell(row)
        self.assertTrue(checks.pair_problems(broken))

    def test_allocation(self):
        self.assertEqual(sum(splits.allocate({1: 5, 2: 50, 3: 1}, 40).values()), 40)
        self.assertEqual(splits.allocate({1: 5, 2: 1}, 40), {1: 5, 2: 1})


if __name__ == "__main__":
    unittest.main()
