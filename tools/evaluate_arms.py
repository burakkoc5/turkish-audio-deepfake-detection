"""Validation results of the frozen clean models and the models of E05, E07, E08 and E09.

    score EXPERIMENT     raw scores of all validation clips, MMS included, for registered models only
    report               result tables, paired differences and seed spread

Nothing is trained or tuned here. Final test clips and XTTS clips are never loaded.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from build_arms import CONFIG, REPORTS, ROOT
from data_common import read_csv, write_csv
from models import cnn, mlp, svm
from models.metrics import ClusterBootstrap, at_threshold, auc, equal_error_rate
from svm_data import PREDICTIONS, SUBSETS, file_hash, stored_names
from train_arms import MODELS, REGISTRY, Arm

ARTIFACTS = ROOT / "artifacts" / "models"
EVALUATE = {"E07": ("clean", "lowpass"), "E05": ("clean", "distorted"), "E09": ("clean", "margin0"), "E08M": ("clean", "matched_raw", "unmatched_raw"), "E08U": ("clean", "matched_raw", "unmatched_raw")}
KINDS = ("mp3", "opus", "noise", "reverb")
SEEDS = (CONFIG["seeds"]["primary"], *CONFIG["seeds"]["repeats"])


def frozen(experiment):
    """Clean-trained models that an experiment is compared with: (id, name, dataset, seed, path)."""
    pick = lambda family: CONFIG["models"][family].get(experiment, CONFIG["models"][family]["default"])  # noqa: E731
    found = [(f"clean_{s}_{d}_seed42", s, d, 42, ARTIFACTS / "svm" / f"{s}_{d}.joblib") for s in pick("svm") for d in "AB"]
    found += [(f"clean_{m}_{d}_seed{s}", m, d, s, ARTIFACTS / "hybrid" / f"{m}_{d}_seed{s}.pt") for m in pick("mlp") for d in "AB" for s in SEEDS]
    return found + [(f"clean_CNN_{d}_seed{s}", "CNN", d, s, ARTIFACTS / "cnn" / f"CNN_{d}_seed{s}.pt") for d in "AB" for s in SEEDS]


def stored_hashes():
    """Hashes that the earlier phases recorded for their models."""
    table = {}
    for name in ("svm_model_registry", "hybrid_model_registry"):
        table.update({r["model_id"]: r["file_sha256"] for r in read_csv(REPORTS / f"{name}.csv")})
    return table


def score_model(path, name, arm, index, cache):
    """Raw scores and thresholds of one stored model on chosen clips of one arm."""
    if name.startswith("SVM"):
        model, m = svm.load(path)
        position = {n: i for i, n in enumerate(stored_names())}
        found = svm.scores(model, cache.setdefault("classical", arm.matrix(index, "classical"))[:, [position[n] for n in m["feature_names"]]])
    elif name == "CNN":
        model, m = cnn.load(path)
        if "log_mel" not in cache:
            cache["log_mel"] = arm.log_mels(index)
        found = cnn.logits(model, cache["log_mel"], (m["band_mean"], m["band_std"]))
    else:
        model, m = mlp.load(path)
        inputs = mlp.load_config()["models"][name][1]
        if inputs not in cache:
            cache[inputs] = arm.matrix(index, inputs)
        found = mlp.logits(model, cache[inputs], m["scaler_mean"], m["scaler_scale"])
    return np.asarray(found, dtype=np.float64), m["decision_thresholds"]["common_validation_eer"]


def score(experiment):
    hashes, models = stored_hashes(), frozen(experiment)
    for _, name, d, s, path in models:
        key = f"{name}_{d}" if name.startswith("SVM") else f"{name}_{d}_seed{s}"
        if key in hashes and hashes[key] != file_hash(path):
            raise SystemExit(f"{key} differs from its registry")
    for r in read_csv(REGISTRY):
        if r["experiment"] == experiment:
            path = next(MODELS.glob(f"{r['model_id']}.[jp][ot]*"))
            if file_hash(path) != r["file_sha256"]:
                raise SystemExit(f"{r['model_id']} differs from its registry")
            models.append((r["model_id"], r["model"], r["dataset"], int(r["seed"]), path))
    result = {}
    for name in EVALUATE[experiment]:
        arm, cache = Arm(name), {}
        index = arm.pick("validation")
        for model_id, kind, _, _, path in models:
            result[f"{model_id}|{name}"], threshold = score_model(path, kind, arm, index, cache)
            result[f"{model_id}|threshold"] = np.array(threshold)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    np.savez(PREDICTIONS / f"phase6c_{experiment}_validation.npz", **result)
    print(experiment, len(models), "models scored on", EVALUATE[experiment])


def subsets(rows, name):
    """Index lists per subset, in the shared pair order; distortion kinds only for the distorted arm."""
    found = {s: [i for i, r in enumerate(rows) if r["role"] in SUBSETS[s]] for s in ("common", "mms")}
    if name == "distorted":
        for s in ("common", "mms"):
            found.update({f"{s}_{k}": [i for i in found[s] if rows[i]["condition"] == k] for k in KINDS})
    return found


def clusters(rows, index):
    """Speaker or voice; every MMS clip is its own cluster because there is one voice."""
    return [rows[i]["sample_id"] if rows[i]["source"] == "mms" else rows[i]["speaker"] for i in index]


def evaluate(experiment):
    stored = dict(np.load(PREDICTIONS / f"phase6c_{experiment}_validation.npz"))
    ids = sorted({k.split("|")[0] for k in stored})
    results, differences, draws = [], [], CONFIG["bootstrap"]
    place, boots, rates = {}, {}, {}
    for name in EVALUATE[experiment]:
        arm = Arm(name)
        rows = [arm.rows[i] for i in arm.pick("validation")]
        for subset, index in subsets(rows, name).items():
            place[name, subset] = (index, np.array([rows[i]["label"] for i in index]), [(rows[i]["source"], rows[i]["sample_id"]) for i in index])
            boots[name, subset] = ClusterBootstrap(place[name, subset][1], clusters(rows, index), draws["draws"], draws["seed"])
    for model_id in ids:
        trained, model, dataset, seed = model_id.split("_")
        threshold = float(stored[f"{model_id}|threshold"])
        for (name, subset), (index, labels, _) in place.items():
            s = stored[f"{model_id}|{name}"][index]
            low, high = boots[name, subset].interval(s)
            line = {"experiment": experiment, "trained": trained, "model": model, "dataset": dataset, "seed": int(seed[4:]), "evaluated": name, "subset": subset, "clips": len(labels), "auc": auc(labels, s), "auc_ci_low": low, "auc_ci_high": high, "eer": equal_error_rate(labels, s)}
            for policy, t in (("0", 0.0), ("eer", threshold)):
                a = at_threshold(labels, s, t)
                line.update({f"false_alarms_{policy}": a["false_alarm"], f"misses_{policy}": a["miss"], f"fpr_{policy}": a["fpr"], f"fnr_{policy}": a["fnr"], f"f1_{policy}": a["f1"]})
            line.update({"threshold": threshold, "median_score_real": float(np.median(s[labels == 0])), "median_score_synthetic": float(np.median(s[labels == 1]))})
            results.append(line)
            rates[model_id, name, subset] = (s, threshold)

    def compare(kind, left, right):
        """left and right: (model id, arm, subset) over the same clips in the same order."""
        a, b = place[left[1:]], place[right[1:]]
        if a[2] != b[2]:
            raise SystemExit("the compared clips differ")
        boot, (s, t), (u, v) = boots[left[1:]], rates[left], rates[right]
        low, high = boot.interval(s, u)
        line = {"experiment": experiment, "comparison": kind, "left": f"{left[0]} on {left[1]}", "right": f"{right[0]} on {right[1]}", "subset": left[2], "clips": len(a[1]), "auc_difference": auc(a[1], s) - auc(a[1], u), "auc_ci_low": low, "auc_ci_high": high}
        for policy, x, y in (("0", 0.0, 0.0), ("eer", t, v)):
            for label, p, q in zip(("fpr", "fnr"), boot.rates(s, x), boot.rates(u, y)):
                side = a[1] == (label == "fnr")
                real = np.mean((s[side] >= x) != (label == "fnr")) - np.mean((u[side] >= y) != (label == "fnr"))
                line.update({f"{label}_{policy}_difference": float(real), f"{label}_{policy}_ci_low": float(np.percentile(p - q, 2.5)), f"{label}_{policy}_ci_high": float(np.percentile(p - q, 97.5))})
            line[f"changed_decisions_{policy}"] = int(((s >= x) != (u >= y)).sum())
        differences.append(line)

    other = EVALUATE[experiment][1]
    for model_id in ids:
        trained, model, dataset, seed = model_id.split("_")
        for subset in ("common", "mms"):
            if trained == "clean":
                compare("frozen model, changed input", (model_id, other, subset), (model_id, "clean", subset))
            else:
                reference = f"clean_{model}_{dataset}_{seed}"
                own = "unmatched_raw" if experiment == "E08U" else other
                for name in EVALUATE[experiment]:
                    compare("new model against frozen model, same input", (model_id, name, subset), (reference, name, subset))
                if own != "unmatched_raw":
                    compare("each model in its own condition", (model_id, own, subset), (reference, "clean", subset))
        if model == "M6":
            for name in EVALUATE[experiment]:
                for subset in subsets_of(place, name):
                    compare("M6 against M5", (model_id, name, subset), (f"{trained}_M5_{dataset}_{seed}", name, subset))
        if experiment == "E07" and model in ("SVM-3", "SVM-4"):
            for name in EVALUATE[experiment]:
                for subset in ("common", "mms"):
                    compare("LFCC against MFCC", (model_id, name, subset), (f"{trained}_SVM-{int(model[-1]) - 2}_{dataset}_{seed}", name, subset))
    return results, differences


def subsets_of(place, name):
    return [s for n, s in place if n == name and (s in ("common", "mms") or s.startswith("common_"))]


def spread(results):
    """Seed 42 next to the smallest and largest value over the seeds."""
    groups, table = defaultdict(list), []
    for r in results:
        groups[tuple(r[k] for k in ("experiment", "trained", "model", "dataset", "evaluated", "subset", "clips"))].append(r)
    for key, some in groups.items():
        line = dict(zip(("experiment", "trained", "model", "dataset", "evaluated", "subset", "clips"), key))
        main = next(r for r in some if r["seed"] == 42)
        line["seeds"] = len(some)
        for m in ("auc", "eer", "false_alarms_0", "misses_0", "false_alarms_eer", "misses_eer"):
            line.update({m: main[m], f"{m}_min": min(r[m] for r in some), f"{m}_max": max(r[m] for r in some)})
        table.append(line)
    return table


def report():
    done = [e for e in EVALUATE if (PREDICTIONS / f"phase6c_{e}_validation.npz").exists()]
    with ProcessPoolExecutor(len(done)) as pool:
        found = list(pool.map(evaluate, done))
    neat = lambda rows: [{k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in rows]  # noqa: E731
    results = [r for a, _ in found for r in a]
    write_csv(REPORTS / "phase6c_results.csv", neat(results))
    write_csv(REPORTS / "phase6c_differences.csv", neat([r for _, b in found for r in b]))
    write_csv(REPORTS / "phase6c_summary.csv", neat(spread(results)))
    print("reported", done, len(results), "rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("score", "report"))
    parser.add_argument("experiment", nargs="?", choices=tuple(EVALUATE))
    args = parser.parse_args()
    score(args.experiment) if args.stage == "score" else report()
