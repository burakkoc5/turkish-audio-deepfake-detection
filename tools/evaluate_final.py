"""Final test scores and results (docs/FINAL_EVALUATION_PROTOCOL.md, configs/final_evaluation.yaml).

    rehearse   the same code on validation clips; must reproduce the stored results of the earlier phases
    score      raw scores of every planned model on every planned arm; finished scores are kept
    report     metrics, intervals, paired comparisons, seed spread and the E09b tables

`score` needs an intact protocol seal and passed checks. Nothing is trained, tuned, dropped or selected here.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import lru_cache
import json
import os
import traceback

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # Many processes; PyTorch gets its own number below.

import numpy as np

from build_arms import REPORTS, ROOT
from data_common import read_csv, write_csv
from evaluate_arms import score_model
from features import load_config as feature_config
from features import wavlm
from final_arms import ARMS, CACHE, CONFIG, load_arm, manifest
from models import mlp, svm
from models.metrics import ClusterBootstrap, at_threshold, auc, equal_error_rate
from svm_data import PREDICTIONS, file_hash
from train_arms import LAYER

SCORES, MODELS = PREDICTIONS / "final", ROOT / "artifacts" / "models"
SEAL, CHECKS = REPORTS / "final_protocol_seal.json", REPORTS / "final_checks_before.csv"
ROLES = {"common": ("real_core", "alania_core"), "own_A": ("real_core", "alania_core", "real_swap", "mms"), "own_B": ("real_core", "alania_core", "real_swap", "alania_replacement"),
         "mms": ("real_swap", "mms"), "xtts": ("real_core", "xtts")}
LINEAR = ("M1", "M2", "M3")
MEAN = tuple(CONFIG["primary"]["arms"])
SEEDS = (CONFIG["seeds"]["primary"], *CONFIG["seeds"]["repeats"])
MAIN = CONFIG["main_models"]
BOOT = CONFIG["bootstrap"]
SNR = (5, 10, 15, 20)


# Models -------------------------------------------------------------------------------------------

def inventory():
    """Every model of the evaluation with its file, recorded hash and frozen threshold."""
    found = []
    add = lambda trained, name, d, seed, path, digest, t: found.append({"model_id": f"{trained}_{name}_{d}_seed{seed}", "trained": trained, "model": name, "dataset": d, "seed": int(seed),  # noqa: E731
                                                                        "file": path.relative_to(ROOT).as_posix(), "sha256": digest, "threshold_natural": 0.0, "threshold_frozen_eer": t})
    for r in read_csv(REPORTS / "svm_model_registry.csv"):
        if "tuned" not in r["model_id"]:
            add("clean", r["model_id"].split("_")[0], r["dataset"], 42, MODELS / "svm" / f"{r['model_id']}.joblib", r["file_sha256"], float(r["threshold_common_validation_eer"]))
    for r in read_csv(REPORTS / "hybrid_model_registry.csv"):
        add("clean", r["model_id"].split("_")[0], r["dataset"], r["seed"], MODELS / "hybrid" / f"{r['model_id']}{'.pt' if r['family'] == 'MLP' else '.joblib'}", r["file_sha256"], float(r["threshold_common_validation_eer"]))
    frozen = {r["file"]: r["sha256"] for r in read_csv(REPORTS / "phase6c_frozen_files.csv")}
    old = {k: float(v) for e in ("E07",) for k, v in np.load(PREDICTIONS / f"phase6c_{e}_validation.npz").items() if k.endswith("|threshold")}
    for d in "AB":
        for s in SEEDS:
            path = MODELS / "cnn" / f"CNN_{d}_seed{s}.pt"
            add("clean", "CNN", d, s, path, frozen[path.relative_to(ROOT).as_posix()], old[f"clean_CNN_{d}_seed{s}|threshold"])
    for r in read_csv(REPORTS / "phase6c_model_registry.csv"):
        path = next((MODELS / "phase6c").glob(f"{r['model_id']}.[jp][ot]*"))
        add(r["experiment"], r["model"], r["dataset"], r["seed"], path, r["file_sha256"], float(r["threshold_common_validation_eer"]))
    return found


def arms_of(m):
    plan = CONFIG["matrix"][m["trained"]]
    return [*plan["all"], *(plan.get("E07_models", []) if m["model"] in CONFIG["E07_models"] else []), *(plan.get("main_models", []) if m["model"] in MAIN else [])]


def score_file(m, arm, index, cache):
    """Raw scores of one stored model; the scoring code of evaluate_arms.py, plus the linear models M1 to M3."""
    path = ROOT / m["file"]
    if m["model"] not in LINEAR:
        return score_model(path, m["model"], arm, index, cache)
    pipeline, stored = svm.load(path)
    inputs = mlp.load_config()["models"][m["model"]][1]
    if inputs not in cache:
        cache[inputs] = arm.matrix(index, inputs)
    return np.asarray(svm.scores(pipeline, cache[inputs]), dtype=np.float64), stored["decision_thresholds"]["common_validation_eer"]


# Test clips ---------------------------------------------------------------------------------------

class TestArm:
    """Rows and features of one final test arm, with the interface of the validation arms."""

    def __init__(self, name):
        self.name, self.rows, self.folder = name, load_arm(name), CACHE / name
        stamp = json.loads((self.folder / "classical.json").read_text(encoding="utf-8"))
        if stamp["config_hash"] != feature_config()["config_hash"] or stamp["audio"] != [r["input_audio_hash"] for r in self.rows]:
            raise SystemExit(f"{name}: the feature cache belongs to other audio or settings")
        self.vectors = np.load(self.folder / "vectors.npy")
        self.log_mel, self.offsets = np.load(self.folder / "log_mel.npy", mmap_mode="r"), np.load(self.folder / "offsets.npy")
        self.embeddings = np.load(self.folder / "wavlm" / "embeddings.npy", mmap_mode="r")
        self.layer = wavlm.load_config()["layers"].index(LAYER)

    def matrix(self, index, inputs):
        blocks = {"classical": lambda: self.vectors[index], "wavlm": lambda: np.array(self.embeddings[index, self.layer])}
        return np.hstack([blocks[b]().astype(np.float64) for b in mlp.load_config()["inputs"][inputs]])

    def log_mels(self, index):
        return [self.log_mel[self.offsets[i]:self.offsets[i + 1]] for i in index]


def subset_index(rows, subset):
    """Row numbers of one subset, sorted by pair, so that arms with the same clips have the same order."""
    name, _, level = subset.partition("_snr")
    found = [i for i, r in enumerate(rows) if r["role"] in ROLES[name] and (not level or float(r["snr_db"]) == float(level))]
    return sorted(found, key=lambda i: (rows[i]["pair_id"], rows[i]["label"], rows[i]["source"]))


def clusters(rows, index):
    return [rows[i]["sample_id"] if rows[i]["source"] == "mms" else rows[i]["speaker"] for i in index]


def sealed():
    """Stops unless the protocol, configuration, manifests, models and code are the frozen ones and all checks passed."""
    seal = json.loads(SEAL.read_text(encoding="utf-8"))
    changed = [f for f, h in seal["sha256"].items() if file_hash(ROOT / f) != h]
    if changed:
        raise SystemExit(f"changed after the protocol was frozen: {changed}")
    checks = read_csv(CHECKS)
    if not checks or any(r["result"] != "pass" for r in checks) or seal["checks_sha256"] != file_hash(CHECKS):
        raise SystemExit("the checks before the final test did not all pass")


def score_arm(name):
    import torch
    torch.set_num_threads(3)
    folder, ledger = SCORES / name, []
    folder.mkdir(parents=True, exist_ok=True)
    arm, caches = TestArm(name), {}
    for m in inventory():
        if name not in arms_of(m):
            continue
        target = folder / f"{m['model_id']}.npy"
        line = {"arm": name, "model_id": m["model_id"], "time": datetime.now().isoformat(timespec="seconds"), "status": "kept", "error": ""}
        if not target.exists():
            try:
                with_xtts = m["trained"] in CONFIG["xtts_scored_by"]
                order = [i for i, r in enumerate(arm.rows) if with_xtts or r["source"] != "xtts"]
                if file_hash(ROOT / m["file"]) != m["sha256"]:
                    raise ValueError("model file differs from its registry")
                found, threshold = score_file(m, arm, order, caches.setdefault(with_xtts, {}))
                if not np.isfinite(found).all() or abs(threshold - m["threshold_frozen_eer"]) > 1e-9:
                    raise ValueError("non-finite score or changed threshold")
                full = np.full(len(arm.rows), np.nan)
                full[order] = found
                with open(target.with_suffix(".part"), "wb") as handle:
                    np.save(handle, full)
                os.replace(target.with_suffix(".part"), target)
                line["status"] = "scored"
            except Exception as error:  # Recorded; the other models continue.
                line.update(status="failed", error=f"{type(error).__name__}: {error}"[:200])
                traceback.print_exc()
        line["sha256"] = file_hash(target) if target.exists() else ""
        ledger.append(line)
    return ledger


def score():
    sealed()
    SCORES.mkdir(parents=True, exist_ok=True)
    path = REPORTS / "final_scoring_log.csv"
    ledger = read_csv(path) if path.exists() else []
    with ProcessPoolExecutor(3) as pool:
        for lines in pool.map(score_arm, ARMS):
            ledger += lines
            write_csv(path, ledger)
            print(lines[0]["arm"], {s: sum(r["status"] == s for r in lines) for s in ("scored", "kept", "failed")}, flush=True)
    import final_e01
    if not (SCORES / "e01.npz").exists():
        np.savez(SCORES / "e01.npz", **final_e01.score())
    if any(r["status"] == "failed" for r in ledger[-sum(len(arms_of(m)) for m in inventory()):]):
        raise SystemExit("some scores failed; see reports/final_scoring_log.csv")


# Metrics ------------------------------------------------------------------------------------------

class Bootstrap(ClusterBootstrap):
    """Adds the equal error rate of every draw, with the same rule as `equal_error_rate`."""

    def eers(self, scores, chunk=1000):
        scores, found = np.asarray(scores), []
        values = np.unique(scores)[::-1]
        place = np.searchsorted(-values, -scores)
        steps = []
        for label, (codes, size, _) in enumerate(self.sides):
            table = np.zeros((len(size), len(values)))
            np.add.at(table, (codes, place[self.labels == label]), 1)
            steps.append((table, size))
        for start in range(0, len(self.sides[0][2]), chunk):
            rates = []
            for (table, size), (_, _, weight) in zip(steps, self.sides):
                w = weight[start:start + chunk].astype(np.float64)
                rates.append(np.c_[np.zeros(len(w)), np.cumsum(w @ table, axis=1) / (w @ size)[:, None]])
            alarm, miss = rates[0], 1 - rates[1]
            i = np.argmax(alarm >= miss, axis=1)
            row = np.arange(len(i))
            before, after = (miss - alarm)[row, i - 1], (miss - alarm)[row, i]
            weight = before / (before - after)
            found.append(alarm[row, i - 1] + weight * (alarm[row, i] - alarm[row, i - 1]))
        return np.concatenate(found)


MEASURES = ("auc", "eer", "fpr_natural", "fnr_natural", "fpr_frozen", "fnr_frozen")


def measure(boot, scores, natural, frozen):
    """Point values and bootstrap draws of the six main measures."""
    labels = boot.labels
    point, drawn = {"auc": auc(labels, scores), "eer": equal_error_rate(labels, scores)}, {"auc": boot.aucs(scores), "eer": boot.eers(scores)}
    for policy, t in (("natural", natural), ("frozen", frozen)):
        a = at_threshold(labels, scores, t)
        point.update({f"fpr_{policy}": a["fpr"], f"fnr_{policy}": a["fnr"]})
        drawn[f"fpr_{policy}"], drawn[f"fnr_{policy}"] = boot.rates(scores, t)
    return point, np.array([drawn[k] for k in MEASURES])


def interval(draws):
    return tuple(float(v) for v in np.percentile(draws, [2.5, 97.5]))


def p_value(draws):
    n = len(draws) + 1
    return min(1.0, 2 * min(int((draws <= 0).sum()) + 1, int((draws >= 0).sum()) + 1) / n)


def holm(values):
    """Adjusted p values in input order."""
    order, found, top = np.argsort(values, kind="stable"), np.empty(len(values)), 0.0
    for rank, i in enumerate(order):
        top = max(top, min(1.0, (len(values) - rank) * values[i]))
        found[i] = top
    return found.tolist()


def subsets_of(m, arm):
    found = ["common"]
    if arm != "onset":
        found.append("mms")
    if arm == "clean":
        found.append(f"own_{m['dataset']}")
    if arm in ("clean", "onset") and m["trained"] in CONFIG["xtts_scored_by"]:
        found.append("xtts")
    if arm == "noise":
        found += [f"common_snr{s}" for s in SNR]
    return found


def exposure(subset, dataset):
    """What the training set contained of the generator that a subset tests."""
    if subset.startswith("own"):
        return "mixed"
    return {"common": "Alania generator seen, test voices unseen", "xtts": "XTTS unseen; its reference clips were made by VoxCPM2, the generator of Alania",
            "mms": "MMS generator and its only voice seen" if dataset == "A" else "MMS generator unseen"}[subset.split("_")[0]]


@lru_cache(maxsize=None)
def resampled(arm, subset, draws):
    """Clip order and bootstrap draws of one cell; the same for every model."""
    rows = load_arm(arm)
    index = subset_index(rows, subset)
    return index, Bootstrap(np.array([rows[i]["label"] for i in index]), clusters(rows, index), draws, BOOT["seed"])


def job(task):
    m, arm, subset, draws, folder = task
    index, boot = resampled(arm, subset, draws)
    labels, scores = boot.labels, np.load(folder / arm / f"{m['model_id']}.npy")[index]
    point, drawn = measure(boot, scores, m["threshold_natural"], m["threshold_frozen_eer"])
    lines = []
    for policy, t in (("natural", m["threshold_natural"]), ("frozen", m["threshold_frozen_eer"])):
        ends = {k: interval(drawn[MEASURES.index(k if k in ("auc", "eer") else f"{k}_{policy}")]) for k in ("auc", "eer", "fpr", "fnr")}
        lines.append({"trained": m["trained"], "model": m["model"], "dataset": m["dataset"], "seed": m["seed"], "arm": arm, "subset": subset, "generator_exposure": exposure(subset, m["dataset"]),
                      "real_clips": int((labels == 0).sum()), "synthetic_clips": int(labels.sum()), "auc": point["auc"], "auc_ci_low": ends["auc"][0], "auc_ci_high": ends["auc"][1],
                      "eer": point["eer"], "eer_ci_low": ends["eer"][0], "eer_ci_high": ends["eer"][1], "threshold_policy": policy, "threshold": t, **at_threshold(labels, scores, t),
                      "fpr_ci_low": ends["fpr"][0], "fpr_ci_high": ends["fpr"][1], "fnr_ci_low": ends["fnr"][0], "fnr_ci_high": ends["fnr"][1], "bootstrap_draws": draws})
    return (m["model_id"], arm, subset, draws), lines, point, drawn


# Comparisons --------------------------------------------------------------------------------------

def comparisons(models):
    """The full list of paired comparisons, fixed by the protocol: (family, group, left cells, right cells).

    A cell is (model id, arm, subset). Several cells on one side are averaged with equal weights.
    """
    known, found = {m["model_id"] for m in models}, []
    unseen = [("clean", "common"), ("clean", "mms"), ("clean", "xtts"), *((a, "common") for a in (*MEAN, "reverb")), *((a, "mms") for a in (*MEAN, "reverb")),
              (MEAN, "common"), (MEAN, "mms"), *(("noise", f"common_snr{s}") for s in SNR)]
    cells = lambda model, arm, subset: [(model, a, subset) for a in (arm if isinstance(arm, tuple) else (arm,))]  # noqa: E731

    def add(group, left, right, family=""):
        if all(c[0] in known for c in left + right):
            found.append((family, group, left, right))

    def models_with(trained, names, seeds=SEEDS):
        return [(f"{trained}_{n}_{d}_seed{s}", n, d, s) for n in names for d in "AB" for s in seeds]

    for trained in ("E05", "clean"):
        for left, _, d, s in models_with(trained, ("M6",)):
            for arm, subset in unseen:
                main = (trained, d, s) == ("E05", "A", 42) and subset == "common"
                family = "" if not main else "primary" if arm == MEAN else "S1" if arm in (*MEAN, "reverb") else ""
                add("M6 against M5", cells(left, arm, subset), cells(left.replace("_M6_", "_M5_"), arm, subset), family)
        for a, b in (("M5", "SVM-7"), ("CNN", "SVM-7"), ("M6", "SVM-7"), ("M6", "CNN"), ("M6", "M4")):
            for left, _, d, _ in models_with(trained, (a,), (42,)):
                for arm, subset in unseen:
                    add(f"{a} against {b}", cells(left, arm, subset), cells(left.replace(f"_{a}_", f"_{b}_"), arm, subset))
    for left, n, d, s in models_with("E05", MAIN):
        for arm, subset in unseen:
            add("E05 against clean training", cells(left, arm, subset), cells(left.replace("E05_", "clean_"), arm, subset), "S2" if (d, s, arm, subset) == ("A", 42, MEAN, "common") else "")
    for trained in ("clean", "E05"):
        for name, n, d, s in models_with(trained, MAIN):
            add("XTTS against Alania", [(name, "clean", "xtts")], [(name, "clean", "common")], "S3" if (d, s) == ("A", 42) else "")
            for arm in (*MEAN, "reverb", MEAN):
                for subset in ("common", "mms"):
                    add("changed audio against clean audio", cells(name, arm, subset), [(name, "clean", subset)])
            if d == "A":
                for arm, subset in unseen:
                    add("training with MMS (A) against without (B)", cells(name, arm, subset), cells(name.replace("_A_", "_B_"), arm, subset))
            for subset in ("common", "xtts"):
                add("E09b: without leading silence against main test", [(name, "onset", subset)], [(name, "clean", subset)])
    for a, b in (("SVM-3", "SVM-1"), ("SVM-4", "SVM-2")):
        for left, _, d, _ in models_with("clean", (a,), (42,)):
            for arm, subset in unseen:
                add("E02: LFCC against MFCC", cells(left, arm, subset), cells(left.replace(a, b), arm, subset))
    for trained, arm, names in (("E07", "lowpass", CONFIG["E07_models"]), ("E09", "margin0", MAIN), ("E08M", "matched_raw", MAIN), ("E08U", "matched_raw", MAIN)):
        for name, n, d, s in models_with(trained, names):
            frozen = f"clean_{n}_{d}_seed{s}"
            for subset in ("common", "mms"):
                add(f"{trained}: new against clean-trained model, controlled test", [(name, "clean", subset)], [(frozen, "clean", subset)])
                add(f"{trained}: new against clean-trained model, {arm} test", [(name, arm, subset)], [(frozen, arm, subset)])
                add(f"{trained}: new model, {arm} against controlled test", [(name, arm, subset)], [(name, "clean", subset)])
                if trained != "E08U":
                    add(f"{trained}: clean-trained model, {arm} against controlled test", [(frozen, arm, subset)], [(frozen, "clean", subset)])
                if trained in ("E07", "E09"):
                    add(f"{trained}: each model in its own condition", [(name, arm, subset)], [(frozen, "clean", subset)])
    return found


def e09b_tables(models):
    """Score and decision changes of the same clips after the leading silence is removed."""
    table, clean, onset = [], load_arm("clean"), load_arm("onset")
    before = {(r["source"], r["sample_id"]): i for i, r in enumerate(clean)}
    for m in models:
        if "onset" not in arms_of(m):
            continue
        s, u = (np.load(SCORES / a / f"{m['model_id']}.npy") for a in ("clean", "onset"))
        for source in ("common_voice", "alania", "xtts"):
            new = [i for i, r in enumerate(onset) if r["source"] == source]
            x, y = s[[before[onset[i]["source"], onset[i]["sample_id"]] for i in new]], u[new]
            line = {"trained": m["trained"], "model": m["model"], "dataset": m["dataset"], "seed": m["seed"], "source": source, "clips": len(new),
                    **{f"score_change_{k}": float(v) for k, v in zip(("p5", "p25", "median", "p75", "p95"), np.percentile(y - x, [5, 25, 50, 75, 95]))}}
            for policy, t in (("natural", 0.0), ("frozen", m["threshold_frozen_eer"])):
                a, b = x >= t, y >= t
                wrong = (lambda g: int(g.sum())) if source == "common_voice" else (lambda g: int((~g).sum()))
                line.update({f"errors_before_{policy}": wrong(a), f"errors_after_{policy}": wrong(b), f"to_synthetic_{policy}": int((~a & b).sum()), f"to_human_{policy}": int((a & ~b).sum())})
            table.append(line)
    return table


def rounded(rows, digits=6):
    return [{k: round(v, digits) if isinstance(v, float) else v for k, v in r.items()} for r in rows]


def report():
    sealed()
    models = inventory()
    tasks = [(m, arm, s, BOOT["e09b_draws"] if arm == "onset" else BOOT["draws"], SCORES) for m in models for arm in arms_of(m) for s in subsets_of(m, arm)]
    tasks += [(m, "clean", s, BOOT["e09b_draws"], SCORES) for m in models if "onset" in arms_of(m) for s in ("common", "xtts")]  # Same draws on both sides of E09b.
    cells, results = {}, []
    tasks.sort(key=lambda t: (t[1], t[2], t[3]))  # Neighbouring tasks share their draws.
    with ProcessPoolExecutor(11) as pool:
        for key, lines, point, drawn in pool.map(job, tasks, chunksize=12):
            cells[key] = (point, drawn)
            if key[1] == "onset" or key[3] == BOOT["draws"]:
                results += lines
    results.sort(key=lambda r: (r["trained"], r["model"], r["dataset"], r["seed"], ARMS.index(r["arm"]), r["subset"], r["threshold_policy"]))
    write_csv(REPORTS / "final_results.csv", rounded(results))

    rows, order = {a: load_arm(a) for a in ARMS}, {}
    for a, subset in {(k[1], k[2]) for k in cells}:
        order[a, subset] = subset_index(rows[a], subset)
    ids = {k: [(rows[k[0]][i]["source"], rows[k[0]][i]["sample_id"]) for i in v] for k, v in order.items()}
    groups = {k: (sorted(set(clusters(rows[k[0]], [i for i in v if not rows[k[0]][i]["label"]]))), sorted(set(clusters(rows[k[0]], [i for i in v if rows[k[0]][i]["label"]])))) for k, v in order.items()}
    values = {}
    limits = {m["model_id"]: (0.0, m["threshold_frozen_eer"]) for m in models}

    def read(c):
        if c[:2] not in values:
            values[c[:2]] = np.load(SCORES / c[1] / f"{c[0]}.npy")
        return values[c[:2]][order[c[1], c[2]]]

    table = []
    for family, group, left, right in comparisons(models):
        draws = BOOT["e09b_draws"] if group.startswith("E09b") else BOOT["draws"]
        if any(groups[c[1:]] != groups[left[0][1:]] for c in left + right):
            raise SystemExit(f"{group}: the compared cells have other speakers or voices")
        side = [[cells[(*c, draws)] for c in part] for part in (left, right)]
        point = [{k: float(np.mean([p[k] for p, _ in part])) for k in MEASURES} for part in side]
        change = np.mean([d for _, d in side[0]], axis=0) - np.mean([d for _, d in side[1]], axis=0)
        trained, model, d, seed = left[0][0].split("_")
        line = {"family": family, "comparison": group, "trained": trained, "model": model, "dataset": d, "seed": int(seed[4:]), "arm": "+".join(c[1] for c in left), "subset": left[0][2],
                "right_model": right[0][0], "right_arm": "+".join(c[1] for c in right), "right_subset": right[0][2], "generator_exposure": exposure(left[0][2], d)}
        for i, k in enumerate(MEASURES):
            low, high = interval(change[i])
            line.update({f"{k}_left": point[0][k], f"{k}_right": point[1][k], f"{k}_difference": point[0][k] - point[1][k], f"{k}_ci_low": low, f"{k}_ci_high": high})
        line["auc_p"] = p_value(change[0])
        line["auc_p_holm"] = ""
        if len(left) == 1 and ids[left[0][1:]] == ids[right[0][1:]]:
            s, u = read(left[0]), read(right[0])
            for policy, k in (("natural", 0), ("frozen", 1)):
                line[f"changed_decisions_{policy}"] = int(((s >= limits[left[0][0]][k]) != (u >= limits[right[0][0]][k])).sum())
        else:
            line.update({"changed_decisions_natural": "", "changed_decisions_frozen": ""})
        table.append({**line, "bootstrap_draws": draws})
    for family in ("S1", "S2", "S3"):
        some = [r for r in table if r["family"] == family]
        for r, p in zip(some, holm([r["auc_p"] for r in some])):
            r["auc_p_holm"] = p
    write_csv(REPORTS / "final_comparisons.csv", rounded(table))
    main = [r for r in table if r["family"] == "primary"]
    if len(main) != 1 or [sum(r["family"] == f for r in table) for f in ("S1", "S2", "S3")] != [4, 4, 8]:
        raise SystemExit("the planned comparisons are not complete")
    write_csv(REPORTS / "final_primary.csv", rounded([{**main[0], "supported": int(main[0]["auc_ci_low"] > 0)}]))

    spread, seen = [], defaultdict(list)
    for r in results:
        seen[r["trained"], r["model"], r["dataset"], r["arm"], r["subset"], r["threshold_policy"]].append(r)
    for key, some in seen.items():
        line = {**dict(zip(("trained", "model", "dataset", "arm", "subset", "threshold_policy"), key)), "seeds": len(some)}
        for k in ("auc", "eer", "false_alarm", "miss", "f1"):
            v = np.array([r[k] for r in some], dtype=float)
            line.update({f"{k}_seed42": next(r[k] for r in some if r["seed"] == 42), f"{k}_mean": float(v.mean()), f"{k}_sd": float(v.std(ddof=1)) if len(v) > 1 else "", f"{k}_min": float(v.min()), f"{k}_max": float(v.max())})
        spread.append(line)
    write_csv(REPORTS / "final_seed_spread.csv", rounded(spread))
    write_csv(REPORTS / "final_e09b.csv", rounded(e09b_tables(models)))

    e01, clean = [], rows["clean"]
    for name, scores in np.load(SCORES / "e01.npz").items():
        features, d = name.split("_")
        for subset in ("common", f"own_{d}", "mms", "xtts"):
            index = subset_index(clean, subset)
            y, s = np.array([clean[i]["label"] for i in index]), scores[index]
            boot = Bootstrap(y, clusters(clean, index), BOOT["draws"], BOOT["seed"])
            low, high = boot.interval(s)
            e01.append({"features": features.split("-")[0], "preprocessing": features.split("-")[1], "dataset": d, "subset": subset, "generator_exposure": exposure(subset, d), "auc": auc(y, s), "auc_ci_low": low, "auc_ci_high": high,
                        "eer": equal_error_rate(y, s), "threshold": 0.5, **at_threshold(y, s, 0.5)})
    write_csv(REPORTS / "final_e01.csv", rounded(e01))
    print(len(results), "result rows,", len(table), "comparisons,", len(cells), "cells")


# Rehearsal on validation clips --------------------------------------------------------------------

def rehearse_part(task):
    """Scores and measures of one validation arm against the values stored by the earlier evaluations."""
    import torch
    from evaluate_arms import EVALUATE
    from train_arms import Arm
    torch.set_num_threads(3)
    name, experiments = task
    arm, cache = Arm(name), {}
    index = arm.pick("validation")
    rows = [arm.rows[i] for i in index]
    stored = {e: dict(np.load(PREDICTIONS / f"phase6c_{e}_validation.npz")) for e in experiments}
    linear = dict(np.load(PREDICTIONS / "hybrid_validation_scores.npz"))
    old = {(r["experiment"], r["trained"], r["model"], r["dataset"], r["seed"], r["subset"]): r for r in read_csv(REPORTS / "phase6c_results.csv") if r["evaluated"] == name}
    worst = dict(score=0.0, auc=0.0, eer=0.0, interval=0.0, counts=0, threshold=0.0)
    compared = measured = 0
    boots = {}
    for m in inventory():
        known = [s[f"{m['model_id']}|{name}"] for s in stored.values() if f"{m['model_id']}|{name}" in s]
        if m["model"] in LINEAR and name == "clean":
            ids = [r["sample_id"] for r in rows]
            from hybrid_data import load_rows, pick
            all_rows = load_rows()
            place = {all_rows[i]["sample_id"]: k for k, i in enumerate(pick(all_rows, "validation"))}
            known = [linear[f"{m['model']}_{m['dataset']}"][[place[i] for i in ids]]]
        if not known:
            continue
        scores, t = score_file(m, arm, index, cache)
        worst["threshold"] = max(worst["threshold"], abs(t - m["threshold_frozen_eer"]))
        worst["score"] = max([worst["score"], *(float(np.abs(scores - k).max()) for k in known)])
        compared += 1
        for e in experiments:
            for subset in ("common", "mms"):
                r = old.get((e, m["trained"], m["model"], m["dataset"], str(m["seed"]), subset))
                if r is None or m["seed"] != 42:
                    continue
                at = subset_index(rows, subset)
                y = np.array([rows[i]["label"] for i in at])
                if subset not in boots:
                    boots[subset] = Bootstrap(y, clusters(rows, at), 2000, BOOT["seed"])
                point, drawn = measure(boots[subset], scores[at], 0.0, m["threshold_frozen_eer"])
                worst["auc"], worst["eer"] = max(worst["auc"], abs(point["auc"] - float(r["auc"]))), max(worst["eer"], abs(point["eer"] - float(r["eer"])))
                worst["interval"] = max(worst["interval"], *(abs(a - float(r[f"auc_ci_{k}"])) for a, k in zip(interval(drawn[0]), ("low", "high"))))
                worst["counts"] += sum(abs(point[f"{a}_{p}"] - float(r[f"{a}_{q}"])) > 2e-5 for a in ("fpr", "fnr") for p, q in (("natural", "0"), ("frozen", "eer")))
                measured += 1
    return name, compared, measured, worst


def rehearse():
    from evaluate_arms import EVALUATE
    parts = {n: [e for e, arms in EVALUATE.items() if n in arms] for n in ("clean", "distorted", "lowpass", "margin0", "matched_raw", "unmatched_raw")}
    table = []
    with ProcessPoolExecutor(3) as pool:
        for name, compared, measured, worst in pool.map(rehearse_part, parts.items()):
            bad = worst["score"] > 1e-3 or max(worst["auc"], worst["eer"], worst["interval"]) > 2e-5 or worst["counts"] or worst["threshold"] > 1e-9
            table.append({"arm": name, "models": compared, "measured_cells": measured, **{f"largest_{k}_difference": float(f"{v:.3g}") for k, v in worst.items()}, "result": "fail" if bad else "pass"})
            print(*table[-1].values(), sep=" | ", flush=True)
    write_csv(REPORTS / "final_rehearsal.csv", table)
    raise SystemExit(any(r["result"] == "fail" for r in table))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("rehearse", "score", "report"))
    {"rehearse": rehearse, "score": score, "report": report}[parser.parse_args().stage]()
