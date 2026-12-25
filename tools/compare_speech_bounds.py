"""Choose the speech-bound rule on training clips only.

Clean synthetic training clips are cut at their -40 dB bounds, padded with 0.6 s on both
sides and mixed with pink noise. The bounds are then known, so each rule can be scored.
The reference bounds come from the -40 dB rule itself, which favours it at high SNR.
"""
from pathlib import Path
import random
import sys

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from audio_prep import load_config  # noqa: E402
from audio_prep.preprocess import activity, frame_levels, resample  # noqa: E402
from data_common import read_csv, write_csv  # noqa: E402

RATE, PAD, SEED = 16000, 0.6, 42
OLD = {"noise_margin_db": -200.0, "min_run_frames": 1}
RULES = {"peak - 40 dB (first rule)": OLD, "+ click rule": {"noise_margin_db": -200.0},
         "+ click rule + noise margin 6 dB": {"noise_margin_db": 6.0}, "+ click rule + noise margin 10 dB (used)": {}}


def bounds(wave, rule):
    levels, _ = frame_levels(wave, RATE, 0.01)
    active = np.flatnonzero(activity(levels, {**load_config()["activity"], **rule})[0])
    return active[0] * 0.01, (active[-1] + 1) * 0.01


def pink(count, rng):
    spectrum = np.fft.rfft(rng.normal(size=count))
    wave = np.fft.irfft(spectrum / np.sqrt(np.maximum(np.arange(len(spectrum)), 1)), count)
    return wave / wave.std()


def main():
    rows = [r for r in read_csv(ROOT / "data/manifests/split_master.csv") if r["split"] == "train"]
    picker, rng, clean, table = random.Random(SEED), np.random.default_rng(SEED), [], []
    for source in ("alania", "mms"):
        for row in picker.sample([r for r in rows if r["source"] == source], 120):
            samples, rate = sf.read(str(ROOT / row["file"]))
            wave = resample(samples, rate, RATE)
            start, stop = bounds(wave, OLD)
            clean.append(wave[int(start * RATE):int(stop * RATE)])
    for snr in (60, 40, 30, 20):
        noisy = []
        for wave in clean:
            padded = np.pad(wave, round(PAD * RATE))
            noisy.append(padded + pink(len(padded), rng) * np.sqrt((wave ** 2).mean()) * 10 ** (-snr / 20))
        for name, rule in RULES.items():
            found = [(bounds(n, rule), len(w) / RATE) for n, w in zip(noisy, clean)]
            error = np.array([[(b[0] - PAD) * 1000, (PAD + d - b[1]) * 1000] for b, d in found])
            table.append({"snr_db": snr, "rule": name, "clips": len(clean),
                          "speech_cut_over_100ms_start_pct": round(100 * float((error[:, 0] > 100).mean()), 1),
                          "speech_cut_over_100ms_end_pct": round(100 * float((error[:, 1] > 100).mean()), 1),
                          "silence_left_over_100ms_start_pct": round(100 * float((error[:, 0] < -100).mean()), 1),
                          "silence_left_over_100ms_end_pct": round(100 * float((error[:, 1] < -100).mean()), 1)})
    write_csv(ROOT / "reports" / "speech_bounds.csv", table)
    for row in table:
        print(*row.values(), sep=" | ")


if __name__ == "__main__":
    main()
