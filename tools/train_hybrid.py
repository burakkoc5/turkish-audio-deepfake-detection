"""Layer selection and training of the classical, WavLM and hybrid classifiers.

    layers    eight WavLM-only probes; writes and locks the selected layer
    train     M1-M6 on A and B (MLPs with three seeds); needs the locked layer

Only training clips and common validation are loaded. MMS validation is scored later by
evaluate_hybrid.py, once every model and threshold is in the registry. No test clip is read.
Both stages first run `validate_hybrid.py data` and stop if a check fails.
"""
import argparse
from importlib.metadata import version
import json
import platform
import subprocess
import sys
import time

import numpy as np
import torch

from hybrid_data import MODELS, Features, common_rows, labels_of, names_of, training_rows
from svm_data import REPORTS, ROOT, file_hash, load_rows
from data_common import write_csv
from features import load_config as feature_config
from features import wavlm
from models import linear, mlp, svm
from models.metrics import at_threshold, auc, equal_error_rate, equal_error_threshold
from train_cnn import state_hash

SELECTION, REGISTRY = REPORTS / "wavlm_layer_selection.json", REPORTS / "hybrid_model_registry.csv"


def require_valid_data():
    """Integrity checks come before any selection or training; a failed check stops the run."""
    if subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "tools" / "validate_hybrid.py"), "data"]).returncode:
        raise SystemExit("the data checks failed; nothing was selected or trained")


def selected_layer():
    if not SELECTION.exists():
        raise SystemExit("run `train_hybrid.py layers` first")
    return json.loads(SELECTION.read_text(encoding="utf-8"))["selected_layer"]


def describe(model_id, family, inputs, dataset, seed, layer, train_seconds, common_labels, common_scores, **more):
    f, w = feature_config(), wavlm.load_config()
    seal = json.loads((REPORTS / "split_seal.json").read_text(encoding="utf-8"))["sha256"]
    names, uses_wavlm = names_of(inputs, layer), inputs != "classical"
    return {"model_id": model_id, "family": family, "inputs": inputs, "dataset": dataset, "seed": seed, "wavlm_layer": layer if uses_wavlm else None,
            "feature_names": names, "feature_blocks": {"wavlm": 1536 * uses_wavlm, "classical": len(names) - 1536 * uses_wavlm},
            "preprocessing_version": w["preprocessing_version"], "feature_extraction_version": f["version"], "feature_config_hash": f["config_hash"],
            "wavlm_version": w["version"], "wavlm_revision": w["model"]["revision"], "wavlm_config_hash": w["config_hash"], "wavlm_code_version": wavlm.code_hash(),
            "training_split_sha256": seal[f"split_dataset_{dataset.lower()}.csv"], "positive_class": "synthetic", "train_seconds": train_seconds,
            "decision_thresholds": {"default": 0.0, "common_validation_eer": equal_error_threshold(common_labels, common_scores)},
            "common_validation_bce": mlp.bce(common_labels, common_scores),
            "library_versions": {"python": platform.python_version(), **{p: version(p) for p in ("torch", "transformers", "scikit-learn", "numpy")}}, **more}


def fit_lr(model_id, inputs, dataset, layer, x, y, x_valid, y_valid):
    config = mlp.load_config()
    pipeline, start = linear.make_lr(config["logistic_regression"], config["primary_seed"]), time.perf_counter()
    pipeline.fit(x, y)
    seconds = time.perf_counter() - start
    if not linear.converged(pipeline):
        raise RuntimeError(f"{model_id} did not converge")
    found = svm.scores(pipeline, x_valid)
    metadata = describe(model_id, "LR", inputs, dataset, config["primary_seed"], layer, seconds, y_valid, found, hyperparameters=config["logistic_regression"],
                        iterations=int(pipeline["lr"].n_iter_[0]), parameters=x.shape[1] + 1, largest_gradient=linear.largest_gradient(pipeline, x, y))
    return pipeline, metadata, found


def layers():
    config, rows, features, table, mean = mlp.load_config(), load_rows(), Features(), [], {}
    s, common = config["layer_selection"], common_rows(rows)
    y_valid = labels_of(common)
    for layer in s["candidates"]:
        x_valid = features.matrix(common, "wavlm", layer)
        for d in "AB":
            train = training_rows(rows, d)
            pipeline, m, found = fit_lr(f"probe_l{layer}_{d}", "wavlm", d, layer, features.matrix(train, "wavlm", layer), labels_of(train), x_valid, y_valid)
            svm.save(MODELS / f"probe_l{layer}_{d}.joblib", pipeline, m)
            at = at_threshold(y_valid, found, 0.0)
            table.append({"layer": layer, "trained_on": d, "common_bce": m["common_validation_bce"], "common_auc": auc(y_valid, found), "common_eer": equal_error_rate(y_valid, found),
                          "false_alarms_at_0": at["false_alarm"], "misses_at_0": at["miss"], "iterations": m["iterations"], "largest_gradient": m["largest_gradient"], "train_seconds": round(m["train_seconds"], 2)})
            print(*table[-1].values(), sep=" | ", flush=True)
        mean[layer] = sum(r["common_bce"] for r in table if r["layer"] == layer) / 2
    chosen = min(s["tie_order"], key=lambda k: mean[k])  # min keeps the first of equal values, so the tie order holds.
    result = {"selected_layer": chosen, "reference_layer": s["reference"], "criterion": s["criterion"], "mean_common_bce": {str(k): v for k, v in mean.items()},
              "tie_order": s["tie_order"], "embedding_config_hash": wavlm.load_config()["config_hash"], "mms_validation_loaded": False}
    if SELECTION.exists() and json.loads(SELECTION.read_text(encoding="utf-8")) != result:
        raise SystemExit("the locked layer selection differs from this run")
    SELECTION.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    write_csv(REPORTS / "wavlm_layer_selection.csv", [{**r, "mean_common_bce": mean[r["layer"]], "selected": int(r["layer"] == chosen), "reference": int(r["layer"] == s["reference"])} for r in table])
    print("mean BCE", mean, "-> selected layer", chosen)


def train():
    config, rows, features, layer = mlp.load_config(), load_rows(), Features(), selected_layer()
    if REGISTRY.exists():
        raise SystemExit("the registry exists; trained models and thresholds are fixed")
    torch.set_num_threads(config["threads"])
    common, registry, histories = common_rows(rows), [], []
    y_valid, start = labels_of(common), time.perf_counter()

    def register(path, m):
        registry.append({**{k: m[k] for k in ("model_id", "family", "inputs", "dataset", "seed", "wavlm_layer", "parameters", "common_validation_bce", "train_seconds")},
                         "iterations_or_epoch": m.get("iterations", m.get("checkpoint_epoch")), "epochs_run": m.get("epochs_run", ""), "initial_state_sha256": m.get("initial_state_sha256", ""),
                         "threshold_common_validation_eer": repr(m["decision_thresholds"]["common_validation_eer"]), "file_sha256": file_hash(path)})
        print(*[v if not isinstance(v, float) else round(v, 5) for v in list(registry[-1].values())[:11]], sep=" | ", flush=True)

    for name, (family, inputs) in config["models"].items():
        x_valid = features.matrix(common, inputs, layer)
        for d in "AB":
            some = training_rows(rows, d)
            x, y = features.matrix(some, inputs, layer), labels_of(some)
            if family == "LR":
                if inputs == "wavlm":  # The probe of the selected layer has the same settings and data.
                    pipeline, m = svm.load(MODELS / f"probe_l{layer}_{d}.joblib")
                    m = {**m, "model_id": f"{name}_{d}", "reused_probe": m["model_id"]}
                else:
                    pipeline, m, _ = fit_lr(f"{name}_{d}", inputs, d, layer, x, y, x_valid, y_valid)
                svm.save(MODELS / f"{name}_{d}.joblib", pipeline, m)
                register(MODELS / f"{name}_{d}.joblib", m)
                continue
            for seed in (config["primary_seed"], *config["extra_seeds"]):
                model_id, begin, initial = f"{name}_{d}_seed{seed}", time.perf_counter(), []
                model, scaler, history, best = mlp.fit(x, y, x_valid, y_valid, config["mlp"], seed, lambda m: initial.append(state_hash(m.state_dict())))
                seconds = time.perf_counter() - begin
                found = mlp.logits(model, x_valid, scaler.mean_, scaler.scale_)
                m = describe(model_id, "MLP", inputs, d, seed, layer, seconds, y_valid, found, architecture=config["mlp"], parameters=sum(p.numel() for p in model.parameters()),
                             scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(), checkpoint_epoch=best, epochs_run=len(history), history=history,
                             initial_state_sha256=initial[0], threads=config["threads"])
                torch.save({"state_dict": model.state_dict(), "metadata": m}, MODELS / f"{model_id}.pt")
                register(MODELS / f"{model_id}.pt", m)
                histories += [{"model_id": model_id, "inputs": inputs, "dataset": d, "seed": seed, **{k: round(v, 6) if isinstance(v, float) else v for k, v in h.items()}, "selected": int(h["epoch"] == best)} for h in history]
    write_csv(REPORTS / "hybrid_training_history.csv", histories)
    write_csv(REGISTRY, registry)
    print(f"{len(registry)} models and thresholds registered in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("layers", "train"))
    stage = {"layers": layers, "train": train}[parser.parse_args().stage]
    require_valid_data()
    stage()
