"""Standard-library tests for the data tools. No network; audio is generated."""
import io
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import acquire_alania as alania  # noqa: E402
import acquire_common_voice as cv  # noqa: E402
from data_common import describe, measure, normalize_text  # noqa: E402


def make_archive(path, members):
    with tarfile.open(path, "w:gz") as tar:
        for name, data, kind in members:
            info = tarfile.TarInfo(name)
            info.type, info.size = kind, len(data) if kind == tarfile.REGTYPE else 0
            info.linkname = "../../outside" if kind == tarfile.SYMTYPE else ""
            tar.addfile(info, io.BytesIO(data) if kind == tarfile.REGTYPE else None)


class ExtractionTest(unittest.TestCase):
    base = f"{cv.CORPUS}/{cv.LOCALE}"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_good_archive(self):
        make_archive(self.root / "a.tar.gz", [
            (f"{self.base}/clips/x.mp3", b"abc", tarfile.REGTYPE),
            (f"{self.base}/validated.tsv", b"path\n", tarfile.REGTYPE)])
        self.assertEqual(cv.extract(self.root / "a.tar.gz", self.root)["files"], 2)
        self.assertEqual((self.root / self.base / "clips/x.mp3").read_bytes(), b"abc")

    def test_unsafe_members_are_refused(self):
        for name, kind in (("../evil.mp3", tarfile.REGTYPE), ("/abs.mp3", tarfile.REGTYPE),
                           (f"{self.base}/clips/../../../e.mp3", tarfile.REGTYPE),
                           (f"{self.base}/run.exe", tarfile.REGTYPE),
                           (f"{self.base}/clips/l.mp3", tarfile.SYMTYPE)):
            with self.subTest(name=name):
                make_archive(self.root / "b.tar.gz", [(name, b"x", kind)])
                with self.assertRaises(ValueError):
                    cv.extract(self.root / "b.tar.gz", self.root)
                self.assertFalse((self.root / cv.CORPUS).exists())

    def test_truncated_archive_fails(self):
        path = self.root / "c.tar.gz"
        noise = np.random.default_rng(0).bytes(200_000)
        make_archive(path, [(f"{self.base}/clips/x.mp3", noise, tarfile.REGTYPE)])
        path.write_bytes(path.read_bytes()[:100_000])
        with self.assertRaises((EOFError, OSError, tarfile.TarError)):
            cv.extract(path, self.root)
        self.assertFalse((self.root / cv.CORPUS).exists())


class TextTest(unittest.TestCase):
    def test_turkish_rules(self):
        self.assertEqual(normalize_text("IŞIK, İstanbul'da!"), "ışık istanbulda")
        self.assertEqual(normalize_text("Go\u0308ru\u0308s\u0327"), "görüş")
        self.assertEqual(normalize_text("Hâlâ  kâr"), "hâlâ kâr")


class MeasureTest(unittest.TestCase):
    def test_known_signal(self):
        rate = 16000
        tone = 0.1 * np.sin(2 * np.pi * 1000 * np.arange(rate) / rate)
        signal = np.concatenate([np.zeros(3200), tone, np.zeros(1600)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.wav"
            sf.write(path, signal, rate, subtype="PCM_16")
            result = measure(path)
        self.assertAlmostEqual(result["leading_silence_s_40db"], 0.2, places=2)
        self.assertAlmostEqual(result["trailing_silence_s_40db"], 0.1, places=2)
        self.assertAlmostEqual(result["active_speech_s_40db"], 1.0, places=2)
        self.assertAlmostEqual(result["peak_dbfs"], -20, places=1)

    def test_bandwidth_of_low_passed_noise(self):
        rate = 48000
        spectrum = np.fft.rfft(np.random.default_rng(0).normal(size=rate * 3))
        spectrum[np.fft.rfftfreq(rate * 3, 1 / rate) > 7000] = 0
        noise = np.fft.irfft(spectrum)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "n.wav"
            sf.write(path, 0.03 * noise / noise.std(), rate, subtype="PCM_16")
            self.assertAlmostEqual(measure(path)["bandwidth_hz"], 7000, delta=150)

    def test_describe(self):
        self.assertEqual(describe([1, 2, 3, 4, 5])["median"], 3)
        self.assertIsNone(describe([]))


class SelectionTest(unittest.TestCase):
    def rows(self):
        rng = np.random.default_rng(1)
        return [{"id": f"r{i}", "voice_id": None if i % 50 == 0 else f"v{i % 40}",
                 "voice_type": "designed-identity", "duration": float(rng.uniform(1, 14)),
                 "text_spoken": f"metin {i // 2 if i < 100 else i}", "render_mode": "reference",
                 "text_source": "domain" if i % 3 else "fineweb2"} for i in range(1000)]

    def test_selection_rules(self):
        chosen = alania.choose_clips(self.rows(), 400)
        self.assertEqual([r["id"] for r, _ in chosen],
                         [r["id"] for r, _ in alania.choose_clips(self.rows(), 400)])
        self.assertEqual(len(chosen), 400)
        self.assertEqual(sum(c == "natural" for _, c in chosen), 200)
        self.assertTrue(all(r["voice_id"] for r, _ in chosen))
        self.assertEqual(len({r["text_spoken"] for r, _ in chosen}), 400)

    def test_budget_persists_and_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger.json"
            limit = alania.EARLIER_TRANSFER + 100
            alania.Ledger(path, limit).book(60)
            with self.assertRaises(alania.BudgetExceeded):
                alania.Ledger(path, limit).book(60)
            self.assertEqual(alania.Ledger(path, limit).used, limit - 40)


if __name__ == "__main__":
    unittest.main()
