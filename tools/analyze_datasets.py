"""Exploratory analysis of real and synthetic candidate pools.

Reads the local manifests, measures audio without changing it, and writes aggregate
tables and figures only. The matching section simulates speaker- and text-disjoint
capacity in memory. It does not create or save a split.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

import numpy as np

from data_common import describe, normalize_text, read_csv, safe_measure, write_csv

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "data" / "manifests"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
CV_CLIPS = ROOT / "data/raw/common_voice/cv-corpus-28.0-2026-12-04/tr/clips"
ALANIA = ROOT / "data/raw/alania"
SEED = 42
BALANCED = 5_000       # Extra Common Voice view that takes clips speaker by speaker.
EDGE = 0.1             # Seconds of edge silence kept by the planned preprocessing.
MIN_TRIMMED = 1.0      # Usability flags; flagged clips are reported, never deleted.
MIN_RMS_DBFS = -50.0
WORKERS = 8
TEXT_KEYS = ("duration", "text_chars", "text_words", "chars_per_s")
AUDIO_KEYS = ("trimmed_duration", "chars_per_trimmed_s", "rms_dbfs", "peak_dbfs", "leading_silence_s_40db", "trailing_silence_s_40db",
              "edge_silence_s_40db", "edge_silence_s_30db", "active_speech_s_40db",
              "active_speech_s_30db", "chars_per_active_s_40db", "chars_per_active_s_30db",
              "bandwidth_hz", "rolloff99_hz", "bitrate_kbps")


def load():
    real = read_csv(MANIFESTS / "common_voice_candidates.csv")
    fake = read_csv(MANIFESTS / "alania_candidates.csv")
    for row in real:
        row["audio"] = str(CV_CLIPS / row["path"])
    for row in fake:
        row["audio"], row["speaker"] = str(ALANIA / row["file"]), row["voice_id"]
    fake = [row for row in fake if Path(row["audio"]).exists()]
    for row in real + fake:
        row["duration"] = float(row["duration"])
        row["text_chars"] = len(row["normalized_text"])
        row["text_words"] = len(row["normalized_text"].split())
        row["chars_per_s"] = row["text_chars"] / row["duration"]
    return real, fake


def round_robin(rows, count, rng):
    """Take clips speaker by speaker, so that rare speakers are represented."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["speaker"]].append(row)
    queues = [groups[k] for k in sorted(groups)]
    rng.shuffle(queues)
    for queue in queues:
        rng.shuffle(queue)
    picked = []
    while queues and len(picked) < count:
        for queue in queues:
            if len(picked) < count:
                picked.append(queue.pop())
        queues = [q for q in queues if q]
    return picked


def add_measurements(rows, cache):
    """Measure files once; the cache makes the step resumable and repeatable."""
    known = {r["id"]: r for r in read_csv(cache)} if cache.exists() else {}
    todo = [(r["id"], r["audio"]) for r in rows if r["id"] not in known]
    if todo:
        with ProcessPoolExecutor(WORKERS) as pool:
            for start in range(0, len(todo), 20_000):  # Save between blocks.
                for key, result in pool.map(safe_measure, todo[start:start + 20_000], chunksize=100):
                    known[key] = {"id": key, **result}
                write_csv(cache, [known[k] for k in sorted(known)])
                print(f"measured {min(start + 20_000, len(todo))}/{len(todo)}", flush=True)
    texts = {"format", "subtype", "error", "id", "readable"}
    for row in rows:
        for key, value in known[row["id"]].items():
            if key not in texts:
                row[key] = float(value) if value not in ("", None) else None
        row.update({k: known[row["id"]].get(k) for k in ("format", "subtype", "error")})
        row["readable"] = str(known[row["id"]]["readable"]) == "True"
        if not row["readable"]:
            continue
        row["bitrate_kbps"] = Path(row["audio"]).stat().st_size * 8 / row["measured_duration_s"] / 1000
        for tag in ("40db", "30db"):
            row[f"edge_silence_s_{tag}"] = row[f"leading_silence_s_{tag}"] + row[f"trailing_silence_s_{tag}"]
            row[f"chars_per_active_s_{tag}"] = row["text_chars"] / row[f"active_speech_s_{tag}"]
        row["trimmed_duration"] = row["measured_duration_s"] - sum(
            max(row[f"{side}_silence_s_40db"] - EDGE, 0) for side in ("leading", "trailing"))
        row["chars_per_trimmed_s"] = row["text_chars"] / row["trimmed_duration"]
        row["usable"] = row["trimmed_duration"] >= MIN_TRIMMED and row["rms_dbfs"] >= MIN_RMS_DBFS


def values(rows, key):
    return np.array([r[key] for r in rows if r.get(key) is not None], dtype=float)


def summarise(name, rows, samples):
    """Long table: counts first, then distributions for each named sample."""
    speakers = Counter(r["speaker"] for r in rows)
    texts = Counter(r["normalized_text"] for r in rows)
    counts = {"candidate_clips": len(rows), "hours": round(sum(r["duration"] for r in rows) / 3600, 2),
              "unique_speakers": len(speakers), "unique_normalized_texts": len(texts),
              "clips_repeating_a_text": len(rows) - len(texts),
              "texts_with_digits": sum(any(c.isdigit() for c in r["normalized_text"]) for r in rows),
              "share_of_clips_from_top_10_speakers":
                  round(sum(c for _, c in speakers.most_common(10)) / len(rows), 4)}
    table = [{"dataset": name, "sample": "all_candidates", "metric": k, "value": v}
             for k, v in counts.items()]
    table.append({"dataset": name, "sample": "all_candidates", "metric": "clips_per_speaker",
                  **describe(list(speakers.values()))})
    table += [{"dataset": name, "sample": "all_candidates", "metric": k, **describe(values(rows, k))}
              for k in TEXT_KEYS]
    for label, part in samples.items():
        good = [r for r in part if r["readable"]]
        table.append({"dataset": name, "sample": label, "metric": "measured_clips", "value": len(good)})
        table.append({"dataset": name, "sample": label, "metric": "unreadable_clips",
                      "value": len(part) - len(good)})
        table.append({"dataset": name, "sample": label, "value": sum(r["usable"] for r in good),
                      "metric": f"usable (trimmed >= {MIN_TRIMMED} s, RMS >= {MIN_RMS_DBFS} dBFS)"})
        table.append({"dataset": name, "sample": label, "metric": "decoded_peak_at_or_above_0_dbfs",
                      "value": sum(r["peak_dbfs"] >= 0 for r in good)})
        for key in ("format", "subtype", "sample_rate_hz", "channels"):
            found = Counter(str(r[key]) for r in good)
            table.append({"dataset": name, "sample": label, "metric": key,
                          "value": "; ".join(f"{k}: {v}" for k, v in found.most_common())})
        table += [{"dataset": name, "sample": label, "metric": k, **describe(values(good, k))}
                  for k in TEXT_KEYS + AUDIO_KEYS]
        gaps = [abs(r["measured_duration_s"] - r["duration"]) for r in good]
        table.append({"dataset": name, "sample": label, "metric": "abs_duration_metadata_error_s",
                      **describe(gaps)})
    return table


def distance(a, b):
    """Kolmogorov-Smirnov distance and standardised mean difference (real minus synthetic)."""
    grid = np.sort(np.concatenate([a, b]))
    ks = np.abs(np.searchsorted(np.sort(a), grid, "right") / len(a)
                - np.searchsorted(np.sort(b), grid, "right") / len(b)).max()
    spread = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return round(float(ks), 4), round(float((a.mean() - b.mean()) / spread), 4) if spread else None


def compare(real, fake, label):
    table = []
    for key in TEXT_KEYS + AUDIO_KEYS:
        a, b = values(real, key), values(fake, key)
        if len(a) < 2 or len(b) < 2:
            continue
        ks, smd = distance(a, b)
        da, db = describe(a), describe(b)
        table.append({"comparison": label, "metric": key, "ks_distance": ks,
                      "standardised_mean_difference": smd,
                      **{f"real_{k}": v for k, v in da.items()},
                      **{f"synthetic_{k}": v for k, v in db.items()}})
    return table


# --- Matching feasibility -------------------------------------------------------------

def cell(row, basis="trimmed_duration"):
    return int(row[basis]), min(row["text_chars"] // 10, 15)  # 1 s x 10 characters


def pool_with_limits(rows, cap, rng):
    """One clip per text and at most `cap` clips per speaker, in random order."""
    texts, speakers, kept = set(), Counter(), []
    for row in rng.sample(rows, len(rows)):
        if row["normalized_text"] in texts or (cap and speakers[row["speaker"]] >= cap):
            continue
        texts.add(row["normalized_text"])
        speakers[row["speaker"]] += 1
        kept.append(row)
    return kept


def part_speakers(rows, shares, rng):
    """Random speaker-disjoint parts whose clip totals follow `shares`."""
    sizes = Counter(r["speaker"] for r in rows)
    order = sorted(sizes)
    rng.shuffle(order)
    order.sort(key=lambda s: -sizes[s])  # Large speakers first; ties stay random.
    load, home = [0] * len(shares), {}
    for speaker in order:
        index = max(range(len(shares)), key=lambda i: shares[i] * len(rows) - load[i])
        home[speaker] = index
        load[index] += sizes[speaker]
    parts = [[] for _ in shares]
    for row in rows:
        parts[home[row["speaker"]]].append(row)
    return parts


def match(real, fake, rng, basis="trimmed_duration"):
    """Equal numbers per duration x text-length cell. Returns temporary pairs of lists."""
    cells = [defaultdict(list), defaultdict(list)]
    for rows, table in ((real, cells[0]), (fake, cells[1])):
        for row in rows:
            table[cell(row, basis)].append(row)
    pairs = []
    for key in sorted(set(cells[0]) & set(cells[1])):
        count = min(len(cells[0][key]), len(cells[1][key]))
        pairs += zip(rng.sample(cells[0][key], count), rng.sample(cells[1][key], count))
    return [a for a, _ in pairs], [b for _, b in pairs]


def scanned_rows():
    """All eligible rows of the metadata scan: what a larger download could offer.

    Metadata duration stands in for trimmed duration, because the publisher already trims.
    """
    import pyarrow.parquet as pq
    from acquire_alania import CONTEXT, is_eligible
    rows = pq.read_table(CONTEXT, columns=["id", "voice_id", "voice_type", "duration",
                                           "text_spoken"]).to_pylist()
    return [{"speaker": r["voice_id"], "trimmed_duration": r["duration"],
             "normalized_text": (text := normalize_text(r["text_spoken"])), "text_chars": len(text)}
            for r in rows if is_eligible(r)]


def feasibility(real, fake, scenario, runs=5):
    fake_texts = {r["normalized_text"] for r in fake}
    clean = [r for r in real if r["normalized_text"] not in fake_texts]
    shares, table = (0.75, 0.125, 0.125), []
    for cap in (5, 10, 20, 50, 100, None):
        results = []
        for run in range(runs):
            rng = random.Random(SEED + run)
            a, b = pool_with_limits(clean, cap, rng), pool_with_limits(fake, None, rng)
            whole = len(match(a, b, rng)[0])
            split = [len(match(x, y, rng)[0]) for x, y in
                     zip(part_speakers(a, shares, rng), part_speakers(b, shares, rng))]
            results.append((len(a), whole, *split))
        low = np.min(results, axis=0)
        table.append({"scenario": scenario, "max_real_clips_per_speaker": cap or "none", "runs": runs,
                      "real_pool_min": int(low[0]), "synthetic_pool": len(fake),
                      "matched_pairs_no_split_min": int(low[1]), "train_pairs_min": int(low[2]),
                      "validation_pairs_min": int(low[3]), "test_pairs_min": int(low[4])})
    return table, len(real) - len(clean)


def supply_grid(real, fake):
    grid = defaultdict(lambda: [0, 0])
    unique = pool_with_limits(real, None, random.Random(SEED))
    for index, rows in enumerate((unique, fake)):
        for row in rows:
            grid[cell(row)][index] += 1
    return [{"duration_s": f"{d}-{d + 1}", "text_chars": f"{c * 10}-{c * 10 + 9}" if c < 15 else "150+",
             "real_unique_text_clips": a, "synthetic_clips": b, "smaller_side": min(a, b)}
            for (d, c), (a, b) in sorted(grid.items())]


# --- Figures --------------------------------------------------------------------------

REAL, FAKE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def setup_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": GRID, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 300,
        "savefig.bbox": "tight", "figure.constrained_layout.use": True})
    return plt


def histogram(axis, series, bins, xlabel, title=None):
    """Share of clips per bin. Values outside the range are counted in the end bins."""
    for data, color, label in series:
        clipped = np.clip(data, bins[0], bins[-1] - 1e-9)
        share = 100 * np.histogram(clipped, bins)[0] / len(data)
        axis.stairs(share, bins, color=color, alpha=0.12, fill=True)
        axis.stairs(share, bins, color=color, linewidth=1.6,
                    label=f"{label} (n = {len(data):,}, median {np.median(data):.4g})")
    if any((data >= bins[-1]).any() for data, _, _ in series):
        xlabel += f"\nlast bin includes all values above {bins[-1]:g}"
    axis.set(xlabel=xlabel, ylabel="Clips (%)", xlim=(bins[0], bins[-1]))
    # With a shared axis, the limit must cover every panel drawn so far.
    top = max(patch.get_path().vertices[:, 1].max()
              for a in axis.get_shared_y_axes().get_siblings(axis) for patch in a.patches)
    axis.set_ylim(0, 1.05 * top)
    axis.grid(axis="x", visible=False)
    if title:
        axis.set_title(title, loc="left")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=8)


def draw(real_all, fake_natural):
    plt = setup_plots()
    FIGURES.mkdir(parents=True, exist_ok=True)

    def two(key):
        return [(values(real_all, key), REAL, "Common Voice (real)"),
                (values(fake_natural, key), FAKE, "Alania (synthetic)")]

    def save(figure, name):
        figure.savefig(FIGURES / f"{name}.png")
        plt.close(figure)

    figure, axis = plt.subplots(figsize=(5.6, 3.6))
    histogram(axis, two("duration"), np.arange(0, 20.5, 0.5), "Clip duration (s)")
    save(figure, "duration_distribution")

    figure, axis = plt.subplots(figsize=(5.6, 3.6))
    histogram(axis, two("text_chars"), np.arange(0, 255, 5), "Spoken text length (characters)")
    save(figure, "text_length_distribution")

    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    histogram(axes[0], two("chars_per_s"), np.arange(0, 31, 1), "Characters per second", "Whole clip")
    histogram(axes[1], two("chars_per_active_s_40db"), np.arange(0, 31, 1),
              "Characters per second", "Active speech only")
    axes[1].set_ylabel("")
    save(figure, "speaking_rate_distribution")

    figure, axis = plt.subplots(figsize=(5.6, 3.6))
    histogram(axis, two("rms_dbfs"), np.arange(-60, 1, 1), "Clip RMS level (dBFS)")
    save(figure, "rms_distribution")

    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    for axis, key, title in ((axes[0], "leading_silence_s_40db", "Leading"),
                             (axes[1], "trailing_silence_s_40db", "Trailing")):
        histogram(axis, two(key), np.arange(0, 2.05, 0.05), "Silence (s)", title)
    axes[1].set_ylabel("")
    save(figure, "silence_distribution")

    figure, axis = plt.subplots(figsize=(5.6, 3.6))
    histogram(axis, [(d / 1000, c, n) for d, c, n in two("bandwidth_hz")],
              np.arange(0, 24.5, 0.5), "Estimated bandwidth (kHz)")
    save(figure, "bandwidth_distribution")

    figure, axis = plt.subplots(figsize=(5.6, 3.6))
    for rows, color, label in ((real_all, REAL, "Common Voice (real)"),
                               (fake_natural, FAKE, "Alania (synthetic)")):
        sizes = np.sort(list(Counter(r["speaker"] for r in rows).values()))[::-1]
        axis.plot(100 * np.arange(1, len(sizes) + 1) / len(sizes), 100 * np.cumsum(sizes) / sizes.sum(),
                  color=color, linewidth=2, label=f"{label} ({len(sizes):,} speakers)")
    axis.set(xlabel="Speakers, most frequent first (%)", ylabel="Cumulative share of clips (%)",
             xlim=(0, 100), ylim=(0, 101))
    axis.legend(loc="lower right", fontsize=8)
    save(figure, "speaker_frequency_distribution")

    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharex=True, sharey=True)
    for axis, rows, color, title in ((axes[0], real_all, REAL, "Common Voice (real)"),
                                     (axes[1], fake_natural, FAKE, "Alania (synthetic)")):
        shown = random.Random(SEED).sample(rows, min(3000, len(rows)))
        axis.scatter(values(shown, "duration"), values(shown, "text_chars"), s=7, color=color,
                     alpha=0.35, linewidths=0)
        outside = sum(r["duration"] > 20 or r["text_chars"] > 250 for r in shown)
        axis.set(xlabel="Clip duration (s)", xlim=(0, 20), ylim=(0, 250))
        axis.set_title(f"{title}, {len(shown):,} random clips, {outside} outside range", loc="left", fontsize=9)
    axes[0].set_ylabel("Spoken text length (characters)")
    save(figure, "duration_vs_text_length")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    real, fake = load()
    add_measurements(real, MANIFESTS / "common_voice_audio.csv")
    add_measurements(fake, MANIFESTS / "alania_audio.csv")
    natural = [r for r in fake if r["component"] == "natural"]
    balanced = round_robin(real, BALANCED, random.Random(SEED))
    write_csv(REPORTS / "common_voice_summary.csv", summarise(
        "common_voice_28_tr", real, {"audio_all": real, "audio_speaker_balanced": balanced}))
    write_csv(REPORTS / "alania_summary.csv", summarise(
        "alania_cc_by_v1.3", fake,
        {"audio_natural": natural, "audio_all": fake}))
    real, balanced, natural, fake = ([r for r in rows if r["readable"]]
                                     for rows in (real, balanced, natural, fake))
    comparison = compare(real, natural, "A uncontrolled: all real vs natural synthetic")
    comparison += compare(balanced, natural, "B speaker-balanced real vs natural synthetic")
    usable_real, usable_fake = ([r for r in rows if r["usable"]] for rows in (real, fake))
    for label, basis in (("C simulated match: total duration x text length", "duration"),
                         ("D simulated match: trimmed duration x text length", "trimmed_duration")):
        rng = random.Random(SEED)
        a, b = match(pool_with_limits(usable_real, 20, rng), pool_with_limits(usable_fake, None, rng),
                     rng, basis)
        comparison += compare(a, b, label)
    write_csv(REPORTS / "dataset_comparison.csv", comparison)
    capacity, shared = feasibility(usable_real, usable_fake, "downloaded pool")
    capacity += feasibility(usable_real, scanned_rows(), "hypothetical: all scanned metadata rows")[0]
    write_csv(REPORTS / "matching_capacity.csv", capacity)
    write_csv(REPORTS / "matching_supply_grid.csv", supply_grid(usable_real, usable_fake))
    if not args.no_figures:
        draw(real, natural)
    print(json.dumps({"real": len(real), "synthetic": len(fake), "usable_real": len(usable_real),
                      "usable_synthetic": len(usable_fake), "matched_simulation": len(a),
                      "real_clips_sharing_a_text_with_synthetic": shared, "capacity": capacity}, indent=2))
    for row in comparison:
        print(row["comparison"][0], "|", row["metric"], "| KS", row["ks_distance"], "| SMD",
              row["standardised_mean_difference"], "| real", row["real_p5"], row["real_median"], row["real_p95"],
              "| synth", row["synthetic_p5"], row["synthetic_median"], row["synthetic_p95"])


if __name__ == "__main__":
    main()
