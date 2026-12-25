"""Train the compact CNN on clean log-Mel spectrograms.

    benchmark                 threads, memory, gradients, one-batch overfit, small-subset check
    train --dataset A --seed 42    resumable; one model at a time

The checkpoint with the lowest common-validation BCE loss wins. MMS validation clips are
not loaded here, and test clips are never loaded.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.metadata import version
import json
import platform
import random
import time

import numpy as np
import psutil
import torch
from torch.nn import functional as F

from svm_data import REPORTS, ROOT, load_rows, pick
from data_common import read_csv, write_csv
from extract_features import feature_hash
from features import load_config as feature_config
from models import cnn
from models.metrics import auc, equal_error_rate, equal_error_threshold

MODELS = ROOT / "artifacts" / "models" / "cnn"
HISTORY = REPORTS / "cnn_training_history.csv"


def read_log_mel(row):
    """Cached log-Mel matrix; refuses a file that differs from its logged hash."""
    with np.load(ROOT / row["feature_file"]) as data:
        vector, log_mel = data["vector"], data["log_mel"]
    if feature_hash(vector, log_mel) != row["output_feature_hash"]:
        raise ValueError(f"feature file changed: {row['feature_file']}")
    return log_mel


def load_log_mels(rows):
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(read_log_mel, rows))


def training_order(rows, dataset):
    """Training rows sorted by pair, so A and B differ only where MMS was replaced."""
    return sorted((rows[i] for i in pick(rows, "train", dataset)), key=lambda r: (r["pair_id"], r["label"]))


def batches(lengths, size, groups, seed, epoch):
    """Shuffle all clips, sort by length inside groups of batches, then shuffle the batches. No label is used."""
    rng = np.random.default_rng([seed, epoch])
    order, found = rng.permutation(len(lengths)), []
    for start in range(0, len(order), size * groups):
        part = order[start:start + size * groups]
        part = part[np.argsort(lengths[part], kind="stable")]
        found += [part[i:i + size] for i in range(0, len(part), size)]
    return [found[i] for i in rng.permutation(len(found))]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def state_hash(state):
    digest = hashlib.sha256()
    for name, tensor in state.items():
        digest.update(name.encode() + tensor.numpy().tobytes())
    return digest.hexdigest()


def loss_of(labels, found):
    return float(F.binary_cross_entropy_with_logits(torch.from_numpy(found), torch.from_numpy(labels.astype(np.float64))))


def make_optimizer(model, t):
    return torch.optim.AdamW(model.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])


def step(model, optimizer, x, lengths, y, clip):
    """One update. Returns the logits, the loss and the gradient norm before clipping."""
    model.train()
    optimizer.zero_grad()
    found = model(x, lengths)
    loss = F.binary_cross_entropy_with_logits(found, y)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    if not torch.isfinite(norm):
        raise RuntimeError("non-finite gradient")
    optimizer.step()
    return found.detach().numpy(), loss.item(), float(norm)


def fit(data, config, seed, folder, stop_after=None):
    """Train or resume one model. data: train/valid matrices and labels. Returns the finished state."""
    t = config["training"]
    seed_everything(seed)
    model = cnn.make_cnn(config)
    optimizer = make_optimizer(model, t)
    folder.mkdir(parents=True, exist_ok=True)
    last = folder / "last.pt"
    state = {"epoch": 0, "best_epoch": 0, "best_loss": float("inf"), "best_state": None, "history": [], "seed": seed,
             "initial_hash": state_hash(model.state_dict()), "finished": False}
    if last.exists():
        state = torch.load(last, weights_only=True)
        if state["seed"] != seed or state["config"] != json.dumps(config, sort_keys=True):
            raise SystemExit("the stored run used another seed or configuration")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        print(f"resumed after epoch {state['epoch']}", flush=True)
    statistics = cnn.fit_statistics(data["train"])
    lengths = np.array([len(m) for m in data["train"]])
    y = data["train_labels"]
    fixed = np.random.default_rng(0).choice(len(y), min(800, len(y)), replace=False)  # Same size as common validation.
    while not state["finished"]:
        epoch, start = state["epoch"] + 1, time.perf_counter()
        running, norms, padded, valid_frames = np.empty(len(y)), [], 0, 0
        for index in batches(lengths, t["batch_size"], t["bucket_batches"], seed, epoch):
            x, n = cnn.collate([data["train"][i] for i in index], statistics)
            running[index], _, norm = step(model, optimizer, x, n, torch.from_numpy(y[index].astype(np.float32)), t["gradient_clip_norm"])
            norms.append(norm)
            padded, valid_frames = padded + x.shape[0] * x.shape[3], valid_frames + int(n.sum())
        train_seconds = time.perf_counter() - start
        train_eval = cnn.logits(model, [data["train"][i] for i in fixed], statistics)
        valid = cnn.logits(model, data["valid"], statistics)
        row = {"epoch": epoch, "train_loss_running": loss_of(y, running), "train_auc_running": auc(y, running),
               "train_loss_eval": loss_of(y[fixed], train_eval), "train_auc_eval": auc(y[fixed], train_eval),
               "common_loss": loss_of(data["valid_labels"], valid), "common_auc": auc(data["valid_labels"], valid),
               "common_eer": equal_error_rate(data["valid_labels"], valid), "gradient_norm_median": float(np.median(norms)),
               "gradient_norm_max": float(max(norms)), "clipped_steps": int(sum(n > t["gradient_clip_norm"] for n in norms)),
               "padding_share": 1 - valid_frames / padded, "train_seconds": train_seconds, "epoch_seconds": time.perf_counter() - start}
        state["history"].append(row)
        if row["common_loss"] < state["best_loss"]:  # Strict: a tie keeps the earlier epoch.
            state.update(best_loss=row["common_loss"], best_epoch=epoch, best_state={k: v.clone() for k, v in model.state_dict().items()})
        state.update(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(),
                     config=json.dumps(config, sort_keys=True), finished=epoch - state["best_epoch"] >= t["patience"] or epoch == t["max_epochs"])
        torch.save(state, folder / "last.part")
        (folder / "last.part").replace(last)
        print(f"epoch {epoch}: train {row['train_loss_running']:.4f} (eval {row['train_loss_eval']:.4f}), common {row['common_loss']:.4f}, "
              f"AUC {row['common_auc']:.5f}, {row['epoch_seconds']:.0f} s", flush=True)
        if stop_after == epoch:
            break
    return state, statistics


def train(dataset, seed):
    config, rows, features = cnn.load_config(), load_rows(), feature_config()
    torch.set_num_threads(config["threads"])
    parts = {"train": training_order(rows, dataset), "valid": [rows[i] for i in pick(rows, "validation", subset="common")]}
    data = {}
    for name, some in parts.items():
        data[name], data[f"{name}_labels"] = load_log_mels(some), np.array([r["label"] for r in some])
    model_id = f"CNN_{dataset}_seed{seed}"
    state, statistics = fit(data, config, seed, MODELS / model_id)
    model = cnn.make_cnn(config)
    model.load_state_dict(state["best_state"])
    found = cnn.logits(model, data["valid"], statistics)
    assert loss_of(data["valid_labels"], found) == state["best_loss"]
    seal = json.loads((REPORTS / "split_seal.json").read_text(encoding="utf-8"))["sha256"]
    seconds = sum(r["epoch_seconds"] for r in state["history"])
    torch.save({"state_dict": state["best_state"], "metadata": {
        "model_id": model_id, "dataset": dataset, "seed": seed, "architecture": config["architecture"], "training": config["training"],
        "threads": config["threads"], "parameters": sum(p.numel() for p in model.parameters()), "band_mean": statistics[0].tolist(), "band_std": statistics[1].tolist(),
        "checkpoint_epoch": state["best_epoch"], "epochs_run": state["epoch"], "history": state["history"], "training_seconds": seconds,
        "initial_state_sha256": state["initial_hash"], "positive_class": "synthetic",
        "decision_thresholds": {"default": 0.0, "common_validation_eer": equal_error_threshold(data["valid_labels"], found)},
        "preprocessing_version": rows[0]["preprocessing_version"], "feature_extraction_version": features["version"],
        "feature_config_hash": features["config_hash"], "training_split_sha256": seal[f"split_dataset_{dataset.lower()}.csv"],
        "library_versions": {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": version("numpy")}}}, MODELS / f"{model_id}.pt")
    np.save(MODELS / model_id / "common_logits.npy", found)
    known = [r for r in read_csv(HISTORY) if r["model_id"] != model_id] if HISTORY.exists() else []
    write_csv(HISTORY, known + [{"model_id": model_id, "dataset": dataset, "seed": seed, **{k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()},
                                 "selected": int(r["epoch"] == state["best_epoch"])} for r in state["history"]])
    print(f"{model_id}: best epoch {state['best_epoch']} of {state['epoch']}, {seconds:.0f} s, initial weights {state['initial_hash'][:16]}, "
          f"peak memory {psutil.Process().memory_info().peak_wset / 1e6:.0f} MB")


def benchmark():
    """Uses a random training subset of Dataset A and throws all weights away."""
    config, rows = cnn.load_config(), load_rows()
    t, process = config["training"], psutil.Process()
    print(f"free memory {psutil.virtual_memory().available / 1e9:.1f} GB")
    some = training_order(rows, "A")
    some = [some[i] for i in np.random.default_rng(1).choice(len(some), 640, replace=False)]
    matrices, labels = load_log_mels(some), np.array([r["label"] for r in some], dtype=np.float32)
    statistics, lengths = cnn.fit_statistics(matrices), np.array([len(m) for m in matrices])
    plan = batches(lengths, t["batch_size"], t["bucket_batches"], 1, 1)
    ready = [(*cnn.collate([matrices[i] for i in index], statistics), torch.from_numpy(labels[index])) for index in plan]

    seed_everything(1)
    model, trace = cnn.make_cnn(config), []
    x, n, y = ready[0]
    print("input", tuple(x.shape), "output", tuple(model(x, n, trace).shape), "blocks", trace)
    step(model, make_optimizer(model, t), x, n, y, t["gradient_clip_norm"])
    print("parameters", sum(p.numel() for p in model.parameters()), "| without a gradient:", [k for k, p in model.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0])

    speed = {}
    for threads in (1, 2, 4, 6, 8, 12):
        torch.set_num_threads(threads)
        model = cnn.make_cnn(config)
        optimizer = make_optimizer(model, t)
        step(model, optimizer, *ready[0], t["gradient_clip_norm"])
        start = time.perf_counter()
        for batch in ready[:8]:
            step(model, optimizer, *batch, t["gradient_clip_norm"])
        speed[threads] = (time.perf_counter() - start) / int(sum(b[1].sum() for b in ready[:8]))
        print(f"threads {threads}: {1e6 * speed[threads]:.1f} s per million frames", flush=True)
    best = min(speed, key=speed.get)
    torch.set_num_threads(best)

    seed_everything(1)
    model = cnn.make_cnn(config)
    optimizer = make_optimizer(model, t)
    losses = [step(model, optimizer, *ready[1], t["gradient_clip_norm"])[1] for _ in range(60)]
    model.eval()
    with torch.no_grad():
        accuracy = float(((model(*ready[1][:2]) >= 0).float() == ready[1][2]).float().mean())
    print(f"one batch, 60 steps: loss {losses[0]:.3f} -> {losses[-1]:.4f}, accuracy {accuracy:.3f}")
    seed_everything(1)
    model = cnn.make_cnn(config)
    optimizer = make_optimizer(model, t)
    print("640 clips, loss per pass:", [round(float(np.mean([step(model, optimizer, *b, t["gradient_clip_norm"])[1] for b in ready])), 3) for _ in range(3)])
    total = sum(int(r["frames"]) for r in training_order(rows, "A"))
    print(f"fastest: {best} threads; estimated epoch {speed[best] * total:.0f} s; peak memory {process.memory_info().peak_wset / 1e6:.0f} MB, "
          f"full training data adds {total * 80 * 4 / 1e6:.0f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("benchmark", "train"))
    parser.add_argument("--dataset", choices=("A", "B"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    benchmark() if args.stage == "benchmark" else train(args.dataset, args.seed)
