"""Independent checks of the models of E05, E07, E08 and E09.

    snapshot   record the hashes of everything the phase must not change (run once, before training)
    models     reload every registered model, recompute its threshold, scores and step counts
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.metrics import roc_auc_score

from build_arms import CONFIG, MANIFESTS, REPORTS, ROOT
from data_common import read_csv, write_csv
from evaluate_arms import EVALUATE, score_model
from models import cnn, mlp, svm
from models.metrics import equal_error_threshold
from svm_data import PREDICTIONS, file_hash
from train_arms import EXPERIMENTS, HISTORY, MODELS, REGISTRY, Arm, parts, planned, steps
from validate_svm import report

FROZEN = REPORTS / "phase6c_frozen_files.csv"


def protected():
    """Clean models, sealed splits, frozen settings, frozen code and earlier materials."""
    files = [p for p in (ROOT / "artifacts" / "models").rglob("*") if p.is_file() and MODELS not in p.parents]
    files += [MANIFESTS / n for n in ("split_master.csv", "split_dataset_a.csv", "split_dataset_b.csv", "processed_full.csv", "features_full.csv", "robustness.csv", "robustness_plan.csv", "leading_silence.csv", "robustness_v1.2.0.csv")]
    files += [p for p in (ROOT / "configs").glob("*") if p.is_file()] + list((ROOT / "src" / "features").rglob("*.py")) + list((ROOT / "src" / "models").rglob("*.py"))
    files += [REPORTS / n for n in ("split_seal.json", "wavlm_layer_selection.json", "svm_model_registry.csv", "hybrid_model_registry.csv")]
    return sorted(p for p in files if p.exists())


def snapshot():
    if FROZEN.exists():
        raise SystemExit("the snapshot exists; it is not replaced")
    write_csv(FROZEN, [{"file": p.relative_to(ROOT).as_posix(), "sha256": file_hash(p)} for p in protected()])
    print(len(protected()), "files recorded")


def check_experiment(experiment):
    registry = [r for r in read_csv(REGISTRY) if r["experiment"] == experiment]
    names = dict.fromkeys(("registered models missing or extra", "file hash", "threshold or selection AUC not reproduced", "stored MMS or common score not reproduced", "metadata: classes, arms or clip counts", "step count", "MMS clip in the selection"), 0)
    arms = {a: Arm(a) for a in dict.fromkeys((*EXPERIMENTS[experiment]["train"], *EXPERIMENTS[experiment]["select"], *EVALUATE[experiment]))}
    stored = dict(np.load(PREDICTIONS / f"phase6c_{experiment}_validation.npz"))
    names["registered models missing or extra"] = len({r["model_id"] for r in registry} ^ set(planned(experiment))) + len(registry) - len({r["model_id"] for r in registry})
    caches = {}
    for r in registry:
        path = next(MODELS.glob(f"{r['model_id']}.[jp][ot]*"))
        names["file hash"] += file_hash(path) != r["file_sha256"]
        train, select = parts(experiment, r["dataset"], arms)
        names["MMS clip in the selection"] += sum(a.rows[i]["source"] == "mms" for a, index in select for i in index)
        found, labels = [], []
        for a, index in select:
            s, threshold = score_model(path, r["model"], a, index, caches.setdefault(("select", a.name), {}))
            found.append(s)
            labels.append(a.labels(index))
        s, y = np.concatenate(found), np.concatenate(labels)
        names["threshold or selection AUC not reproduced"] += abs(equal_error_threshold(y, s) - threshold) > 1e-4 or abs(roc_auc_score(y, s) - float(r["selection_auc"])) > 1e-6
        last = EVALUATE[experiment][-1]
        index = arms[last].pick("validation")
        again, _ = score_model(path, r["model"], arms[last], index, caches.setdefault(("all", last), {}))
        names["stored MMS or common score not reproduced"] += np.abs(again - stored[f"{r['model_id']}|{last}"]).max() > 1e-3
        m = (svm if r["model"].startswith("SVM") else cnn if r["model"] == "CNN" else mlp).load(path)[1]
        expected = 8000 * len(EXPERIMENTS[experiment]["train"])
        names["metadata: classes, arms or clip counts"] += (m["positive_class"], m["training_arms"], m["training_clips"], sum(len(i) for _, i in train), m["phase6c_version"]) != ("synthetic", EXPERIMENTS[experiment]["train"], expected, expected, CONFIG["version"])
        if not r["model"].startswith("SVM"):
            batch = (cnn.load_config()["training"] if r["model"] == "CNN" else mlp.load_config()["mlp"])["batch_size"]
            names["step count"] += int(r["optimizer_steps"]) != steps(expected, batch, int(r["epochs_run"])) or int(r["checkpoint_epoch"]) > int(r["epochs_run"])
    return [(f"{experiment}: {k}", int(v)) for k, v in names.items()]


def models():
    changed = [r["file"] for r in read_csv(FROZEN) if not (ROOT / r["file"]).exists() or file_hash(ROOT / r["file"]) != r["sha256"]]
    checks = [("frozen files changed or missing", len(changed))]
    history = read_csv(HISTORY)
    for r in read_csv(REGISTRY):
        if not r["model"].startswith("SVM"):
            mine = [h for h in history if h["model_id"] == r["model_id"]]
            checks.append((f"history {r['model_id']}", int(len(mine) != int(r["epochs_run"]) or sum(int(h["selected"]) for h in mine) != 1)))
    checks = [checks[0], ("training histories incomplete", sum(v for _, v in checks[1:]))]
    test = {(r["source"], r["sample_id"]) for r in read_csv(MANIFESTS / "split_master.csv") if r["split"] == "test"}
    rows = [k for a in ("lowpass", "distorted", "margin0", "matched_raw", "unmatched_raw") for r in read_csv(MANIFESTS / f"arm_{a}.csv") for k in [(r["source"], r["sample_id"])]]
    checks.append(("test or XTTS clips in an arm", sum(k in test or k[0] == "xtts" for k in rows)))
    with ProcessPoolExecutor(3) as pool:
        for part in pool.map(check_experiment, EXPERIMENTS):
            checks += part
    if changed:
        print("changed:", changed)
    report(checks, "phase6c_checks_models")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("snapshot", "models"))
    {"snapshot": snapshot, "models": models}[parser.parse_args().stage]()
