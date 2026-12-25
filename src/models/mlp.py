"""Small multilayer perceptron on standardised feature vectors. Output: one raw logit."""
import copy
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F
import yaml

DEFAULT = Path(__file__).resolve().parents[2] / "configs" / "hybrid.yaml"


def load_config(path=DEFAULT):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def make_mlp(size, settings):
    layers, sizes = [], [size, *settings["hidden"]]
    for a, b, dropout in zip(sizes, sizes[1:], settings["dropout"]):
        layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
    return nn.Sequential(*layers, nn.Linear(sizes[-1], 1))


def standardise(matrix, mean, scale):
    return torch.from_numpy(((np.asarray(matrix, dtype=np.float64) - np.asarray(mean)) / np.asarray(scale)).astype(np.float32))


@torch.no_grad()
def logits(model, matrix, mean, scale):
    """Evaluation-mode logits. They are not calibrated probabilities."""
    model.eval()
    return model(standardise(matrix, mean, scale)).squeeze(1).numpy().astype(np.float64)


def bce(labels, found):
    return float(F.binary_cross_entropy_with_logits(torch.from_numpy(found), torch.from_numpy(np.asarray(labels, dtype=np.float64))))


def fit(x, y, x_valid, y_valid, settings, seed, on_start=None):
    """Train with early stopping on the validation loss. A tie keeps the earlier epoch."""
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    model = make_mlp(x.shape[1], settings)
    if on_start:
        on_start(model)
    scaler = StandardScaler().fit(x)
    ready, target = standardise(x, scaler.mean_, scaler.scale_), torch.from_numpy(np.asarray(y, dtype=np.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    history, best = [], {"loss": float("inf"), "epoch": 0, "state": None}
    for epoch in range(1, settings["max_epochs"] + 1):
        model.train()
        order, norms = torch.from_numpy(np.random.default_rng([seed, epoch]).permutation(len(y))), []
        for index in order.split(settings["batch_size"]):
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(ready[index]).squeeze(1), target[index])
            loss.backward()
            norms.append(float(nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip_norm"], error_if_nonfinite=True)))
            optimizer.step()
        row = {"epoch": epoch, "train_loss": bce(y, logits(model, x, scaler.mean_, scaler.scale_)),
               "common_loss": bce(y_valid, logits(model, x_valid, scaler.mean_, scaler.scale_)), "gradient_norm_max": max(norms)}
        history.append(row)
        if row["common_loss"] < best["loss"]:
            best = {"loss": row["common_loss"], "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
        if epoch - best["epoch"] >= settings["patience"]:
            break
    model.load_state_dict(best["state"])
    return model.eval(), scaler, history, best["epoch"]


def load(path):
    """Return (model in evaluation mode, metadata). Only tensors and plain values are read."""
    stored = torch.load(path, weights_only=True)
    m = stored["metadata"]
    model = make_mlp(len(m["feature_names"]), m["architecture"])
    model.load_state_dict(stored["state_dict"])
    return model.eval(), m
