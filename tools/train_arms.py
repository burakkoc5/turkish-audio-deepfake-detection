"""Train the models of E05, E07, E08 and E09 as separate artifacts.

    data                          checks before any training (needs all caches of the experiment)
    fast EXPERIMENT               SVM and MLP models with their thresholds
    cnn  EXPERIMENT --dataset --seed    one CNN; resumable

Architectures and hyperparameters come from the unchanged configs. Checkpoint and threshold use the
common-validation clips of the experiment's `select` arms only. MMS validation clips are not loaded
here. The clean models of the earlier phases are never written.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import subprocess
import sys
import time

import numpy as np
import torch

from build_arms import CACHE, CONFIG, MANIFESTS, REPORTS, ROOT, load_arm
from data_common import read_csv, write_csv
from extract_wavlm import layer_hashes, read_log
from features import load_config as feature_config, select_columns
from features import wavlm
from hybrid_data import Features
from models import cnn, mlp, svm
from models.metrics import auc, equal_error_rate, equal_error_threshold
from svm_data import MEMBER, SUBSETS, file_hash, load_matrix, load_rows, stored_names
from train_cnn import fit as fit_cnn, load_log_mels, state_hash

MODELS = ROOT / "artifacts" / "models" / "phase6c"
REGISTRY, HISTORY = REPORTS / "phase6c_model_registry.csv", REPORTS / "phase6c_training_history.csv"
SELECTION = REPORTS / "wavlm_layer_selection.json"  # Written by train_hybrid.py layers.
if not SELECTION.exists():
    SELECTION = ROOT / "results" / "tables" / "wavlm_layer_selection.json"  # The published selection, layer 3.
EXPERIMENTS, LAYER = CONFIG["experiments"], json.loads(SELECTION.read_text(encoding="utf-8"))["selected_layer"]


class Arm:
    """Rows and features of one audio condition; `clean` is the cache of the undistorted clips."""

    def __init__(self, name):
        self.name = name
        if name == "clean":
            self.rows, self.vectors, self.store = load_rows(), load_matrix(), Features()
            return
        self.folder, self.rows = CACHE / name, load_arm(name)
        for r in self.rows:
            r["label"] = int(r["label"])
        stamp = json.loads((self.folder / "classical.json").read_text(encoding="utf-8"))
        if stamp["config_hash"] != feature_config()["config_hash"] or stamp["audio"] != [r["input_audio_hash"] for r in self.rows]:
            raise SystemExit(f"{name}: the feature cache belongs to other audio or settings")
        self.vectors = np.load(self.folder / "vectors.npy")
        self.log_mel, self.offsets = np.load(self.folder / "log_mel.npy", mmap_mode="r"), np.load(self.folder / "offsets.npy")
        self.layer = wavlm.load_config()["layers"].index(LAYER)
        self.embeddings = np.load(self.folder / "wavlm" / "embeddings.npy", mmap_mode="r")

    def pick(self, split, dataset=None, subset=None):
        """Indices sorted by pair, so A and B differ only where MMS was replaced."""
        if split not in ("train", "validation"):
            raise ValueError("test clips are not used here")
        found = [i for i, r in enumerate(self.rows) if r["split"] == split and (dataset is None or MEMBER[dataset](r)) and (subset is None or r["role"] in SUBSETS[subset])]
        return sorted(found, key=lambda i: (self.rows[i]["pair_id"], self.rows[i]["label"], self.rows[i]["source"]))

    def matrix(self, index, inputs):
        blocks = {"classical": lambda: self.vectors[index],
                  "wavlm": lambda: self.store.wavlm([self.rows[i] for i in index], LAYER) if self.name == "clean" else np.array(self.embeddings[index, self.layer])}
        return np.hstack([blocks[b]().astype(np.float64) for b in mlp.load_config()["inputs"][inputs]])

    def log_mels(self, index):
        """Views of the file on disk, not copies, so that Windows can release the memory."""
        if self.name == "clean":
            full, place = clean_log_mels(self.rows)
            keys = [place[self.rows[i]["source"], self.rows[i]["sample_id"]] for i in index]
            return [full[a:b] for a, b in keys]
        return [self.log_mel[self.offsets[i]:self.offsets[i + 1]] for i in index]

    def labels(self, index):
        return np.array([self.rows[i]["label"] for i in index])


def planned(experiment):
    """Every model id the protocol asks for, fixed before training."""
    which = lambda family: CONFIG["models"][family].get(experiment, CONFIG["models"][family]["default"])  # noqa: E731
    every = (CONFIG["seeds"]["primary"], *CONFIG["seeds"]["repeats"])
    cnn_seeds = every if experiment in ("E07", "E05") else every[:1]
    return [f"{experiment}_{m}_{d}_seed{s}" for models, seeds in ((which("svm"), every[:1]), (which("mlp"), every), (("CNN",), cnn_seeds)) for m in models for d in "AB" for s in seeds]


def clean_log_mels(rows):
    """The clean training and validation matrices in one memory-mapped file with unchanged values."""
    rows, folder = [r for r in rows if r["split"] in ("train", "validation")], CACHE / "clean"
    data, stamp = folder / "log_mel.npy", folder / "log_mel.json"
    keys = [[r["source"], r["sample_id"]] for r in rows]
    if not stamp.exists():
        folder.mkdir(parents=True, exist_ok=True)
        found = load_log_mels(rows)  # Checks every clip against its stored hash.
        offsets = np.cumsum([0, *(len(m) for m in found)])
        np.save(data, np.concatenate(found))
        stored = np.load(data, mmap_mode="r")
        if not all(np.array_equal(stored[a:b], m) for a, b, m in zip(offsets, offsets[1:], found)):
            raise SystemExit("the copied matrices differ")
        stamp.write_text(json.dumps({"clips": keys, "offsets": offsets.tolist(), "sha256": file_hash(data)}), encoding="utf-8")
    known = json.loads(stamp.read_text(encoding="utf-8"))
    if known["clips"] != keys or known["sha256"] != file_hash(data):
        raise SystemExit("the clean log-Mel copy is out of date")
    return np.load(data, mmap_mode="r"), {tuple(k): (a, b) for k, a, b in zip(keys, known["offsets"], known["offsets"][1:])}


def parts(experiment, dataset, arms):
    """(arm, indices) for training and for selection. Selection never sees an MMS clip."""
    e = EXPERIMENTS[experiment]
    train = [(arms[a], arms[a].pick("train", dataset)) for a in e["train"]]
    select = [(arms[a], arms[a].pick("validation", subset="common")) for a in e["select"]]
    if any(a.rows[i]["source"] == "mms" for a, index in select for i in index):
        raise SystemExit("MMS validation clips must not enter the selection")
    return train, select


def stack(chosen, inputs):
    return np.vstack([a.matrix(i, inputs) for a, i in chosen]), np.concatenate([a.labels(i) for a, i in chosen])


def common_fields(experiment, model, dataset, seed, train, y, found, seconds):
    f, w = feature_config(), wavlm.load_config()
    return {"model_id": f"{experiment}_{model}_{dataset}_seed{seed}", "experiment": experiment, "model": model, "dataset": dataset, "seed": seed, "training_arms": EXPERIMENTS[experiment]["train"],
            "selection_arms": EXPERIMENTS[experiment]["select"], "training_clips": sum(len(i) for _, i in train), "selection_clips": len(y), "wavlm_layer": LAYER if model in ("M5", "M6") else None,
            "decision_thresholds": {"default": 0.0, "common_validation_eer": equal_error_threshold(y, found)}, "selection_bce": mlp.bce(y, np.asarray(found, dtype=np.float64)),
            "selection_auc": auc(y, found), "selection_eer": equal_error_rate(y, found), "train_seconds": seconds, "positive_class": "synthetic",
            "preprocessing_version": w["preprocessing_version"], "feature_extraction_version": f["version"], "feature_config_hash": f["config_hash"],
            "wavlm_config_hash": w["config_hash"], "wavlm_code_version": wavlm.code_hash(), "phase6c_version": CONFIG["version"],
            "arm_manifests": {a.name: file_hash(MANIFESTS / ("features_full.csv" if a.name == "clean" else f"arm_{a.name}.csv")) for a, _ in train}}


def register(path, m, history=()):
    """Adds one model. An already registered model is never replaced."""
    known = read_csv(REGISTRY) if REGISTRY.exists() else []
    if any(r["model_id"] == m["model_id"] for r in known):
        raise SystemExit(f"{m['model_id']} is already registered")
    keep = ("model_id", "experiment", "model", "dataset", "seed", "training_clips", "selection_clips", "selection_bce", "selection_auc", "selection_eer", "train_seconds")
    row = {**{k: m[k] for k in keep}, **{k: m.get(k, "") for k in ("checkpoint_epoch", "epochs_run", "optimizer_steps", "steps_to_checkpoint", "support_vectors", "initial_state_sha256")},
           "threshold_common_validation_eer": repr(m["decision_thresholds"]["common_validation_eer"]), "file_sha256": file_hash(path)}
    if history:
        old = read_csv(HISTORY) if HISTORY.exists() else []
        write_csv(HISTORY, old + [{"model_id": m["model_id"], **{k: round(v, 6) if isinstance(v, float) else v for k, v in h.items()}, "selected": int(h["epoch"] == m["checkpoint_epoch"])} for h in history])
    write_csv(REGISTRY, known + [row])
    print(*[round(v, 5) if isinstance(v, float) else v for v in row.values()][:15], sep=" | ", flush=True)


def steps(clips, batch, epochs):
    return -(-clips // batch) * epochs


def fit_svm(job):
    experiment, model, dataset = job
    config, names = svm.load_config(), stored_names()
    group, exclude, size = config["feature_sets"][model]
    columns = select_columns(names, group, exclude)
    assert len(columns) == size
    arms = {a: Arm(a) for a in {*EXPERIMENTS[experiment]["train"], *EXPERIMENTS[experiment]["select"]}}
    train, select = parts(experiment, dataset, arms)
    (x, y), (v, w) = stack(train, "classical"), stack(select, "classical")
    pipeline, start = svm.make_svm(config), time.perf_counter()
    pipeline.fit(x[:, columns], y)
    seconds = time.perf_counter() - start
    m = {**common_fields(experiment, model, dataset, config["seed"], train, w, svm.scores(pipeline, v[:, columns]), seconds), "family": "SVM", "feature_names": [names[i] for i in columns],
         "hyperparameters": pipeline["svm"].get_params(), "gamma_used": float(pipeline["svm"]._gamma), "support_vectors": int(pipeline["svm"].n_support_.sum())}
    path = MODELS / f"{m['model_id']}.joblib"
    svm.save(path, pipeline, m)
    return path, m


def fast(experiment):
    config = mlp.load_config()
    torch.set_num_threads(config["threads"])
    which = lambda family: CONFIG["models"][family].get(experiment, CONFIG["models"][family]["default"])  # noqa: E731
    known = {r["model_id"] for r in read_csv(REGISTRY)} if REGISTRY.exists() else set()
    with ProcessPoolExecutor(4) as pool:
        for path, m in pool.map(fit_svm, [(experiment, s, d) for s in which("svm") for d in "AB" if f"{experiment}_{s}_{d}_seed42" not in known]):
            register(path, m)
    arms = {a: Arm(a) for a in {*EXPERIMENTS[experiment]["train"], *EXPERIMENTS[experiment]["select"]}}
    for model in which("mlp"):
        inputs = config["models"][model][1]
        for dataset in "AB":
            train, select = parts(experiment, dataset, arms)
            (x, y), (v, w) = stack(train, inputs), stack(select, inputs)
            for seed in (CONFIG["seeds"]["primary"], *CONFIG["seeds"]["repeats"]):
                if f"{experiment}_{model}_{dataset}_seed{seed}" in known:
                    continue
                initial, start = [], time.perf_counter()
                net, scaler, history, best = mlp.fit(x, y, v, w, config["mlp"], seed, lambda n: initial.append(state_hash(n.state_dict())))
                seconds = time.perf_counter() - start
                found, size = mlp.logits(net, v, scaler.mean_, scaler.scale_), config["mlp"]["batch_size"]
                blocks = {"classical": stored_names(), "wavlm": wavlm.column_names(LAYER)}
                m = {**common_fields(experiment, model, dataset, seed, train, w, found, seconds), "family": "MLP", "inputs": inputs, "feature_names": [n for b in config["inputs"][inputs] for n in blocks[b]],
                     "architecture": config["mlp"], "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(), "checkpoint_epoch": best, "epochs_run": len(history), "history": history,
                     "initial_state_sha256": initial[0], "optimizer_steps": steps(len(y), size, len(history)), "steps_to_checkpoint": steps(len(y), size, best), "threads": config["threads"]}
                path = MODELS / f"{m['model_id']}.pt"
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": net.state_dict(), "metadata": m}, path)
                register(path, m, history)


def train_cnn(experiment, dataset, seed):
    config = cnn.load_config()
    if seed not in (CONFIG["seeds"]["primary"], *CONFIG["seeds"]["repeats"]):
        raise SystemExit("unplanned seed")
    if REGISTRY.exists() and any(r["model_id"] == f"{experiment}_CNN_{dataset}_seed{seed}" for r in read_csv(REGISTRY)):
        raise SystemExit("this model is already registered; its file is not touched")
    torch.set_num_threads(config["threads"])
    arms = {a: Arm(a) for a in {*EXPERIMENTS[experiment]["train"], *EXPERIMENTS[experiment]["select"]}}
    train, select = parts(experiment, dataset, arms)
    data = {}
    for name, chosen in (("train", train), ("valid", select)):
        data[name] = [m for a, i in chosen for m in a.log_mels(i)]
        data[f"{name}_labels"] = np.concatenate([a.labels(i) for a, i in chosen])
    model_id = f"{experiment}_CNN_{dataset}_seed{seed}"
    state, statistics = fit_cnn(data, config, seed, MODELS / model_id)
    model = cnn.make_cnn(config)
    model.load_state_dict(state["best_state"])
    found, size = cnn.logits(model, data["valid"], statistics), config["training"]["batch_size"]
    clips = len(data["train"])
    m = {**common_fields(experiment, "CNN", dataset, seed, train, data["valid_labels"], found, sum(r["epoch_seconds"] for r in state["history"])), "family": "CNN",
         "architecture": config["architecture"], "training": config["training"], "threads": config["threads"], "band_mean": statistics[0].tolist(), "band_std": statistics[1].tolist(),
         "checkpoint_epoch": state["best_epoch"], "epochs_run": state["epoch"], "history": state["history"], "initial_state_sha256": state["initial_hash"],
         "optimizer_steps": steps(clips, size, state["epoch"]), "steps_to_checkpoint": steps(clips, size, state["best_epoch"])}
    path = MODELS / f"{model_id}.pt"
    torch.save({"state_dict": state["best_state"], "metadata": m}, path)
    register(path, m, state["history"])


def check(experiment):
    """Integrity of every arm an experiment uses, before anything is trained."""
    from validate_svm import report
    checks, reference = [], {(r["source"], r["sample_id"]): r for r in load_rows()}
    test = {(r["source"], r["sample_id"]) for r in read_csv(MANIFESTS / "split_master.csv") if r["split"] == "test"}
    test_speakers = {r["speaker"] for r in read_csv(MANIFESTS / "split_master.csv") if r["split"] == "test" and r["source"] != "mms"}
    test_texts = {r["text_group"] for r in read_csv(MANIFESTS / "split_master.csv") if r["split"] == "test"}
    seal = subprocess.run([sys.executable, str(ROOT / "tools" / "validate_splits.py"), "--verify-seal"], capture_output=True)
    checks.append(("split seal broken", int(seal.returncode != 0)))
    place = {}
    for name in dict.fromkeys(EXPERIMENTS[experiment]["train"] + EXPERIMENTS[experiment]["select"]):
        arm = Arm(name)
        ids = [(r["source"], r["sample_id"]) for r in arm.rows]
        side = lambda key, split: {r[key] for r in arm.rows if r["split"] == split and r["source"] != "mms"}  # noqa: E731, B023
        checks += [(f"{name}: test clips, test speakers or test texts", len(set(ids) & test) + sum(r["speaker"] in test_speakers or r["text_group"] in test_texts for r in arm.rows if r["source"] != "mms")),
                   (f"{name}: clips listed twice", len(ids) - len(set(ids))),
                   (f"{name}: speakers in training and validation", len(side("speaker", "train") & side("speaker", "validation"))),
                   (f"{name}: texts in training and validation", len({r["text_group"] for r in arm.rows if r["split"] == "train"} & {r["text_group"] for r in arm.rows if r["split"] == "validation"})),
                   (f"{name}: wrong label", sum(r["label"] != (r["source"] != "common_voice") for r in arm.rows)),
                   (f"{name}: wrong size or balance", sum(len(i := arm.pick(s, d)) != n or arm.labels(i).sum() * 2 != n for s, n in (("train", 8000), ("validation", 1000)) for d in "AB") + (len(arm.pick("validation", subset="common")) != 800)),
                   (f"{name}: vectors with NaN or infinity", int((~np.isfinite(arm.vectors)).any(axis=1).sum()))]
        for r, k in zip(arm.rows, ids):
            place.setdefault(k, set()).add(r["split"])
        if name != "unmatched_raw":
            checks.append((f"{name}: clip, part or pair differs from the sealed split", len(set(ids) ^ set(reference)) + sum(reference[k]["split"] != r["split"] or reference[k]["pair_id"] != r["pair_id"] for r, k in zip(arm.rows, ids))))
        if name != "clean":
            log = read_log(arm.folder / "wavlm" / "records.jsonl")
            position = wavlm.load_config()["layers"].index(LAYER)
            bad = sum(log[k]["status"] != "pass" or log[k]["row"] != i or log[k]["input_audio_hash"] != r["input_audio_hash"] or layer_hashes(np.array(arm.embeddings[i, position:position + 1]))[0] != log[k]["output_hash"][position]
                      for i, (r, k) in enumerate(zip(arm.rows, ids)))
            checks.append((f"{name}: WavLM embeddings missing or changed", bad))
    checks.append(("clips whose versions lie in different parts", sum(len(p) > 1 for p in place.values())))
    report(checks, f"phase6c_checks_data_{experiment}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("data", "fast", "cnn"))
    parser.add_argument("experiment", choices=tuple(EXPERIMENTS))
    parser.add_argument("--dataset", choices=("A", "B"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.stage == "data":
        check(args.experiment)
    if subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "tools" / "train_arms.py"), "data", args.experiment]).returncode:
        raise SystemExit("the data checks failed; nothing was trained")
    fast(args.experiment) if args.stage == "fast" else train_cnn(args.experiment, args.dataset, args.seed)
