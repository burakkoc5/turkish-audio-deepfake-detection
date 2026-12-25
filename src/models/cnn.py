"""Compact 2-D CNN on variable-length log-Mel input. Padding never influences a clip's logit.

Padded frames are set to zero before every convolution, so a clip sees the same zeros
beyond its end as it would alone. Batch statistics and the final average use valid
frames only.
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import yaml

DEFAULT = Path(__file__).resolve().parents[2] / "configs" / "cnn.yaml"


def load_config(path=DEFAULT):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def frame_mask(lengths, frames):
    """Shape (B, 1, 1, T): 1 for valid frames, 0 for padding."""
    return (torch.arange(frames)[None] < lengths[:, None]).float()[:, None, None]


class MaskedBatchNorm2d(nn.BatchNorm2d):
    """Batch normalisation whose training statistics come from valid frames only."""

    def forward(self, x, mask):
        if not self.training:
            return super().forward(x)
        count = mask.sum() * x.shape[2]
        x = x * mask
        mean = x.sum(dim=(0, 2, 3)) / count
        variance = (x * x).sum(dim=(0, 2, 3)) / count - mean * mean
        with torch.no_grad():
            self.running_mean.lerp_(mean, self.momentum)
            self.running_var.lerp_(variance * count / (count - 1), self.momentum)
            self.num_batches_tracked += 1
        scale = self.weight / torch.sqrt(variance + self.eps)
        return x * scale[None, :, None, None] + (self.bias - mean * scale)[None, :, None, None]


class CompactCnn(nn.Module):
    def __init__(self, bands, channels, dropout):
        super().__init__()
        self.bands, self.shrink = bands, 2 ** len(channels)
        sizes = [1, *channels]
        # The bias of a convolution would be cancelled by the normalisation.
        self.convolutions = nn.ModuleList(nn.Conv2d(a, b, 3, padding=1, bias=False) for a, b in zip(sizes, sizes[1:]))
        self.norms = nn.ModuleList(MaskedBatchNorm2d(b) for b in channels)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(channels[-1], 1)

    def forward(self, x, lengths, trace=None):
        """x: (B, 1, bands, T), standardised and zero padded; lengths: valid frames. Returns (B,) logits."""
        if x.shape[3] < self.shrink:
            x = F.pad(x, (0, self.shrink - x.shape[3]))
        lengths = lengths.clamp(min=self.shrink)  # A shorter clip keeps one output frame.
        mask = frame_mask(lengths, x.shape[3])
        x = (x * mask).contiguous(memory_format=torch.channels_last)  # Memory order only; faster on this CPU.
        for convolution, norm in zip(self.convolutions, self.norms):
            x = F.max_pool2d(F.relu(norm(convolution(x), mask)), 2)
            lengths = lengths // 2  # Every pooled frame that touches padding is dropped by the next mask.
            mask = frame_mask(lengths, x.shape[3])
            x = x * mask
            if trace is not None:
                trace.append(tuple(x.shape))
        pooled = x.sum(dim=(2, 3)) / (lengths * x.shape[2])[:, None]
        return self.output(self.dropout(pooled)).squeeze(1)


def make_cnn(config):
    a = config["architecture"]
    return CompactCnn(a["bands"], a["channels"], a["dropout"])


def fit_statistics(matrices):
    """Mean and standard deviation of each band over all real frames of the given clips."""
    count, total, square = 0, 0.0, 0.0
    for m in matrices:
        m = np.asarray(m, dtype=np.float64)
        count, total, square = count + len(m), total + m.sum(axis=0), square + (m ** 2).sum(axis=0)
    mean = total / count
    return mean, np.sqrt(square / count - mean ** 2)


def collate(matrices, statistics):
    """Standardise (T, bands) matrices, then pad with zeros to the longest clip of the batch."""
    mean, std = (np.asarray(s, dtype=np.float32) for s in statistics)
    lengths = [len(m) for m in matrices]
    batch = np.zeros((len(matrices), 1, len(mean), max(lengths)), dtype=np.float32)
    for i, m in enumerate(matrices):
        batch[i, 0, :, :len(m)] = ((m - mean) / std).T
    return torch.from_numpy(batch), torch.tensor(lengths)


@torch.no_grad()
def logits(model, matrices, statistics, batch_size=64):
    """Evaluation-mode logits in input order. They are not calibrated probabilities."""
    model.eval()
    order, found = np.argsort([len(m) for m in matrices], kind="stable"), np.empty(len(matrices))
    for start in range(0, len(order), batch_size):
        index = order[start:start + batch_size]
        found[index] = model(*collate([matrices[i] for i in index], statistics)).numpy()
    return found


def load(path):
    """Return (model in evaluation mode, metadata). Only tensors and plain values are read."""
    stored = torch.load(path, weights_only=True)
    model = make_cnn({"architecture": stored["metadata"]["architecture"]})
    model.load_state_dict(stored["state_dict"])
    return model.eval(), stored["metadata"]
