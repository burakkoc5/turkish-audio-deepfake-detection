"""What remains of the upper four log-Mel bands after the 6.5 kHz low-pass?

    separation   distributions, extreme z-values and separating power
    source       same validation clips filtered with 100 and 160 dB: does the residue pass the filter?

Diagnostic only; it changes neither the filter nor the training protocol. Bands 76-79 are normalised
as the CNN does it: mean and standard deviation per band over all training frames. The statistics and
the logistic regressions use training clips only; validation clips are only scored. Balanced sets:
4000 real + 4000 synthetic for training, 400 + 400 (common) and 100 + 100 (MMS) for validation.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import soundfile as sf
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_arms import CACHE, CONFIG, MANIFESTS, REPORTS, ROOT, load_arm, sealed
from audio_prep import distort
from data_common import read_csv, write_csv
from features import extract, load_config
from models.metrics import ClusterBootstrap, auc, equal_error_rate
from svm_data import MEMBER, SUBSETS

BANDS, FLOOR = (76, 77, 78, 79), float(np.log(load_config()["log_mel"]["log_floor"]))
STATISTICS = ("mean", "std", "max", "share_above_floor")


def top_bands(arm):
    """Rows and one (frames, 4) matrix per clip."""
    rows = load_arm(arm)
    full, offsets = np.load(CACHE / arm / "log_mel.npy", mmap_mode="r"), np.load(CACHE / arm / "offsets.npy")
    part = np.array(full[:, BANDS[0]:], dtype=np.float64)
    return rows, [part[offsets[i]:offsets[i + 1]] for i in range(len(rows))]


def clean_bands(rows):
    files = {(r["source"], r["sample_id"]): r["feature_file"] for r in read_csv(MANIFESTS / "features_full.csv")}
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(lambda r: np.load(ROOT / files[r["source"], r["sample_id"]])["log_mel"][:, BANDS[0]:].astype(np.float64), rows))


def clip_statistics(m, raw):
    return np.concatenate([m.mean(axis=0), m.std(axis=0), m.max(axis=0), (raw > FLOOR + 1e-4).mean(axis=0)])


def two_filters(row):
    """Share of frames above the floor and band mean after a 100 dB and a 160 dB filter, same clip."""
    clean, rate = sf.read(str(ROOT / row["clean_file"]), dtype="float64")
    c, found = CONFIG["arms"]["lowpass"], []
    for attenuation in (c["attenuation_db"], 160):
        wave = distort.low_pass(clean, c["cutoff_hz"], c["transition_hz"], attenuation).astype(np.float32)
        m = extract(wave, rate, load_config())[1][:, BANDS[0]:]
        found.append([m.mean(axis=0), (m > FLOOR + 1e-4).mean(axis=0)])
    return np.array(found, dtype=np.float64)


def source():
    rows = [r for r in sealed() if r["split"] == "validation" and r["role"] in SUBSETS["common"]]
    pairs = sorted({r["pair_id"] for r in rows})[::2]
    rows = [r for r in rows if r["pair_id"] in set(pairs)]
    y = np.array([r["label"] for r in rows])
    assert y.sum() * 2 == len(y) == 400
    with ProcessPoolExecutor(4) as pool:
        a = np.array(list(pool.map(two_filters, rows, chunksize=8)))
    table = []
    for k, name in enumerate(("mean", "share_above_floor")):
        for b, band in enumerate(BANDS):
            x, z = a[:, 0, k, b], a[:, 1, k, b]
            table.append({"measure": name, "band": band, "real": int((y == 0).sum()), "synthetic": int(y.sum()), "auc_100_db": round(auc(y, x), 4), "auc_160_db": round(auc(y, z), 4), "correlation_real": round(float(np.corrcoef(x[y == 0], z[y == 0])[0, 1]), 4),
                          "correlation_synthetic": round(float(np.corrcoef(x[y == 1], z[y == 1])[0, 1]), 4), **{f"average_{d}_{n}": round(float(v[y == l].mean()), 5) for d, v in (("100_db", x), ("160_db", z)) for n, l in (("real", 0), ("synthetic", 1))}})
    write_csv(REPORTS / "phase6c_top_bands_source.csv", table)
    for r in table:
        print(*r.values(), sep=" | ")


def separation():
    rows, filtered = top_bands("lowpass")
    labels = np.array([int(r["label"]) for r in rows])
    distribution, extremes, power = [], [], []
    for arm, clips in (("clean", clean_bands(rows)), ("lowpass", filtered)):
        for dataset in "AB":
            train = [i for i, r in enumerate(rows) if r["split"] == "train" and MEMBER[dataset](r)]
            assert len(train) == 8000 and labels[train].sum() == 4000
            stacked = np.concatenate([clips[i] for i in train])
            mean, std = stacked.mean(axis=0), stacked.std(axis=0)  # Training frames only.
            normal = [(m - mean) / std for m in clips]
            table = np.array([clip_statistics(z, m) for z, m in zip(normal, clips)])
            groups = {("train", s): [i for i in train if rows[i]["source"] == s] for s in ("common_voice", "alania", "mms")}
            groups.update({("validation", s): [i for i, r in enumerate(rows) if r["split"] == "validation" and r["source"] == s] for s in ("common_voice", "alania", "mms")})
            for (split, source), index in groups.items():
                if not index:
                    continue
                raw, z = np.concatenate([clips[i] for i in index]), np.concatenate([normal[i] for i in index])
                peak = np.array([np.abs(normal[i]).max(axis=0) for i in index])
                for b, band in enumerate(BANDS):
                    key = {"arm": arm, "statistics_from": f"train {dataset}", "split": split, "source": source, "band": band}
                    distribution.append({**key, "clips": len(index), "frames": len(raw), "train_mean": round(mean[b], 5), "train_std": round(std[b], 5), "share_above_floor": round(float((raw[:, b] > FLOOR + 1e-4).mean()), 5),
                                         **{f"{n}_{q}": round(float(np.percentile(v[:, b], p)), 4) for n, v in (("raw", raw), ("z", z)) for q, p in (("median", 50), ("p99", 99), ("p999", 99.9))}, "raw_max": round(float(raw[:, b].max()), 3)})
                    extremes.append({**key, "clips": len(index), "largest_abs_z": round(float(peak[:, b].max()), 1), **{f"{u}_abs_z_over_{t}": round(float(v), 6) for t in (5, 10, 50) for u, v in (("frames", (np.abs(z[:, b]) > t).mean()), ("clips", (peak[:, b] > t).mean()))}})
            for subset in ("common", "mms"):
                index = [i for i, r in enumerate(rows) if r["split"] == "validation" and r["role"] in SUBSETS[subset]]
                y = labels[index]
                boot = ClusterBootstrap(y, [rows[i]["sample_id"] if rows[i]["source"] == "mms" else rows[i]["speaker"] for i in index], CONFIG["bootstrap"]["draws"], CONFIG["bootstrap"]["seed"])

                def add(kind, band, scores):
                    low, high = boot.interval(scores)
                    power.append({"arm": arm, "trained_on": dataset, "evaluated_on": subset, "clips": len(y), "score": kind, "band": band, "auc": round(auc(y, scores), 4), "auc_ci_low": round(low, 4), "auc_ci_high": round(high, 4), "eer": round(equal_error_rate(y, scores), 4)})
                for j, name in enumerate(STATISTICS):
                    for b, band in enumerate(BANDS):
                        add(f"single {name}", band, table[index, 4 * j + b])
                for name, x in (("LR on 16 clip statistics", table), ("LR on 4 band means", table[:, :4]), ("LR on 4 band maxima", table[:, 8:12])):
                    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(x[train], labels[train])
                    add(name, "76-79", model.decision_function(x[index]))
    write_csv(REPORTS / "phase6c_top_bands_distribution.csv", distribution)
    write_csv(REPORTS / "phase6c_top_bands_extremes.csv", extremes)
    write_csv(REPORTS / "phase6c_top_bands_separation.csv", power)
    show = lambda t, keep: [print(*r.values(), sep=" | ") for r in t if keep(r)]  # noqa: E731
    show(distribution, lambda r: r["statistics_from"] == "train A" and r["split"] == "validation")
    show(extremes, lambda r: r["arm"] == "lowpass" and r["statistics_from"] == "train A")
    show(power, lambda r: r["score"].startswith("LR") or (r["trained_on"] == "A" and r["evaluated_on"] == "common"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("separation", "source"))
    {"separation": separation, "source": source}[parser.parse_args().stage]()
