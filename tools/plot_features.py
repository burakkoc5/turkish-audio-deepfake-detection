"""Figures of the feature chain on fixed training clips.

Clip rule, fixed before any figure was drawn: the first pilot clip of each source (seed 42).
Frame rule: the frame with the highest power. Axes and colour scales are shared.
"""
from pathlib import Path
import sys

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import load_config  # noqa: E402
from features.filterbanks import triangular_filters  # noqa: E402
from features.lpc import envelope  # noqa: E402
from features.pipeline import analyse  # noqa: E402
from features.stft import hann  # noqa: E402
import analyze_datasets as base  # noqa: E402
from data_common import read_csv  # noqa: E402
from extract_features import MANIFESTS, SOURCES  # noqa: E402

FIGURES = ROOT / "reports" / "figures"
COLORS = {"common_voice": ("#257de0", "Common Voice (real)"), "alania": ("#f47230", "Alania (synthetic)"),
          "mms": ("#00b894", "MMS-TTS (synthetic)")}
DIVERGING = LinearSegmentedColormap.from_list("diverging", ["#1c5cab", "#86b6ef", "#f0efec", "#f0a184", "#b5401f"])
INK = "#191919"


def save(plt, figure, name):
    figure.savefig(FIGURES / f"features_{name}.png", dpi=300)
    plt.close(figure)


def heatmaps(plt, clips, rows, name, height):
    """rows: (matrix function, y values, y label, colour label, colormap, low, high)."""
    span = max(c["seconds"] for c in clips)
    figure, axes = plt.subplots(len(rows), 3, figsize=(13, height), sharex=True, sharey="row", squeeze=False, layout="constrained")
    for line, (get, y, y_label, label, colours, low, high) in zip(axes, rows):
        for axis, clip in zip(line, clips):
            if get is None:
                axis.plot(np.arange(len(clip["wave"])) / clip["rate"], clip["wave"], color=COLORS[clip["source"]][0], linewidth=0.4)
                axis.set(ylim=(-1, 1))
            else:
                mesh = axis.pcolormesh(clip["stft"].times, y, get(clip).T, cmap=colours, vmin=low, vmax=high, shading="nearest", rasterized=True)
                axis.grid(False)
            axis.set(xlim=(0, span))
        line[0].set_ylabel(y_label)
        if y_label.endswith("index"):
            line[0].set_yticks([1, 5, 10, 15, 19])
        if get is not None:
            figure.colorbar(mesh, ax=line, label=label, pad=0.01)
    for axis, clip in zip(axes[0], clips):
        axis.set_title(COLORS[clip["source"]][1], loc="left")
    for axis in axes[-1]:
        axis.set_xlabel("Time (s)")
    save(plt, figure, name)


def draw_framing(plt, clip, s):
    length, shift, rate, window = s["frame_length"], s["frame_shift"], clip["rate"], hann(s["frame_length"])
    start = max(0, clip["loudest"] - 2) * shift
    count = length + 4 * shift
    time = (start + np.arange(count)) / rate * 1000
    figure, axes = plt.subplots(3, 1, figsize=(9, 7.5), layout="constrained")
    axes[0].plot(np.arange(length) / rate * 1000, window, color=COLORS["common_voice"][0], linewidth=2)
    axes[0].set(xlabel="Time in frame (ms)", ylabel="Weight", xlim=(0, 25), ylim=(0, 1.05))
    axes[0].set_title("Periodic Hann window, 25 ms = 400 samples", loc="left")
    axes[1].plot(time, clip["wave"][start:start + count], color=INK, linewidth=0.8)
    peak = np.abs(clip["wave"][start:start + count]).max()
    for i in range(5):
        axes[1].plot(time[i * shift:i * shift + length], peak * window, color=COLORS["common_voice"][0], linewidth=1.5)
        axes[1].annotate(f"frame {i + 1}", (time[i * shift + length // 2], peak * 1.04), ha="center", fontsize=8)
    axes[1].set(xlabel="Time in clip (ms)", ylabel="Amplitude", xlim=(time[0], time[-1]), ylim=(-1.15 * peak, 1.2 * peak))
    axes[1].set_title("Overlapping frames, 10 ms = 160 samples shift (Common Voice training clip)", loc="left")
    third = clip["wave"][start + 2 * shift:start + 2 * shift + length]
    axes[2].plot(np.arange(length) / rate * 1000, third, color="#c4c4c4", linewidth=1.2, label="Frame 3")
    axes[2].plot(np.arange(length) / rate * 1000, third * window, color=COLORS["common_voice"][0], linewidth=1.5, label="Frame 3 times window")
    axes[2].set(xlabel="Time in frame (ms)", ylabel="Amplitude", xlim=(0, 25), ylim=(-peak * 1.1, peak * 1.6))
    axes[2].set_title("Windowed frame that enters the FFT", loc="left")
    axes[2].legend(fontsize=8, loc="upper right", ncols=2)
    save(plt, figure, "framing")


def draw_filters(plt, frequencies, c):
    figure, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, layout="constrained")
    for axis, scale, title in zip(axes, ("mel", "linear"), ("Mel filter bank (MFCC)", "Linear filter bank (LFCC)")):
        for i, weights in enumerate(triangular_filters(frequencies, c["filters"], c["low_hz"], c["high_hz"], scale)):
            axis.plot(frequencies / 1000, weights, color=("#257de0", "#8a8a8a")[i % 2], linewidth=1)
        axis.set(ylabel="Weight", ylim=(0, 1.05), xlim=(0, 8))
        axis.set_title(f"{title}: 40 triangular filters at the 257 FFT bins", loc="left")
    axes[1].set_xlabel("Frequency (kHz)")
    save(plt, figure, "filter_banks")


def draw_lpc(plt, clips, s):
    energy = (hann(s["frame_length"]) ** 2).sum()
    figure, axes = plt.subplots(3, 3, figsize=(13, 8.5), sharey="row", layout="constrained")
    for column, clip in zip(axes.T, clips):
        i, prediction, colour = clip["loudest"], clip["lpc"], COLORS[clip["source"]][0]
        frequencies = clip["stft"].frequencies / 1000
        shape = envelope(prediction.polynomial[i], prediction.error[i], s["fft_size"], energy)
        column[0].plot(frequencies, 10 * np.log10(clip["stft"].power[i] + 1e-14), color="#a8a8a8", linewidth=1, label="Power spectrum")
        column[0].plot(frequencies, 10 * np.log10(shape), color=colour, linewidth=2, label="LPC envelope, order 16")
        column[0].set(xlabel="Frequency (kHz)", xlim=(0, 8))
        column[0].set_title(COLORS[clip["source"]][1], loc="left")
        column[0].legend(fontsize=8, loc="lower left")
        time = np.arange(s["frame_length"]) / clip["rate"] * 1000
        frame = clip["wave"][i * s["frame_shift"]:i * s["frame_shift"] + s["frame_length"]] * hann(s["frame_length"])
        column[1].plot(time, frame, color=INK, linewidth=1)
        residual = prediction.residual[i]
        column[2].plot(np.arange(len(residual)) / clip["rate"] * 1000, residual, color=colour, linewidth=1)
        for axis in column[1:]:
            axis.set(xlabel="Time in frame (ms)", xlim=(0, len(residual) / clip["rate"] * 1000))
    for axis, label in zip(axes[:, 0], ("Power (dB)", "Windowed frame", "LPC residual")):
        axis.set_ylabel(label)
    axes[2, 0].set_ylim(axes[1, 0].get_ylim())
    save(plt, figure, "lpc")


def main():
    plt, config = base.setup_plots(), load_config()
    pilot, clips = read_csv(MANIFESTS / "features_pilot.csv"), []
    for source in SOURCES:
        row = next(r for r in pilot if r["source"] == source)
        wave, rate = sf.read(str(ROOT / row["audio_file"]), dtype="float64")
        result = analyse(wave, rate, config)
        clips.append({"source": source, "wave": wave, "rate": rate, "seconds": len(wave) / rate,
                      "loudest": int(result["stft"].power.sum(axis=1).argmax()), **result})
        print(source, row["sample_id"], "loudest frame", clips[-1]["loudest"])
    decibel = lambda x: 20 * np.log10(np.maximum(x, 1e-7))
    kilohertz = clips[0]["stft"].frequencies / 1000
    top = max(decibel(c["stft"].magnitude).max() for c in clips)
    high = max(c["log_mel"].max() for c in clips)
    heatmaps(plt, clips, [(None, None, "Amplitude", None, None, None, None),
                          (lambda c: decibel(c["stft"].magnitude), kilohertz, "Frequency (kHz)", "STFT magnitude (dB)", "Blues", top - 90, top),
                          (lambda c: c["log_mel"], np.arange(1, 81), "Mel band", "Log-Mel (ln power)", "Blues", high - 20, high)],
             "spectrograms", 8)
    limit = max(np.percentile(np.abs(c[k][:, 1:]), 99.5) for c in clips for k in ("mfcc", "lfcc"))
    order = np.arange(1, config["cepstrum"]["coefficients"])
    heatmaps(plt, clips, [(lambda c, k=k: c[k][:, 1:], order, f"{k.upper()} index", "Coefficient", DIVERGING, -limit, limit) for k in ("mfcc", "lfcc")],
             "cepstra", 5.6)
    draw_framing(plt, clips[0], config["stft"])
    draw_filters(plt, clips[0]["stft"].frequencies, config["cepstrum"])
    draw_lpc(plt, clips, config["stft"])


if __name__ == "__main__":
    main()
