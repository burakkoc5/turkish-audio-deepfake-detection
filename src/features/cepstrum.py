"""MFCC and LFCC. Both use the same code; only the filter spacing is different."""
import numpy as np

from .filterbanks import log_energies, triangular_filters


def dct_matrix(outputs, inputs):
    """Orthonormal DCT-II: D[q, m] = s(q) cos(pi q (2m + 1) / (2M)), s(0) = sqrt(1/M), else sqrt(2/M)."""
    q, m = np.arange(outputs)[:, None], np.arange(inputs)[None]
    matrix = np.sqrt(2 / inputs) * np.cos(np.pi * q * (2 * m + 1) / (2 * inputs))
    matrix[0] /= np.sqrt(2)
    return matrix


def cepstrum(transform, scale, settings):
    """Coefficients C0 ... C(n-1) for every frame, shape (frames, coefficients)."""
    weights = triangular_filters(transform.frequencies, settings["filters"], settings["low_hz"], settings["high_hz"], scale)
    energies = log_energies(transform.power, weights, settings["log_floor"])
    return energies @ dct_matrix(settings["coefficients"], settings["filters"]).T


def mfcc(transform, settings):
    return cepstrum(transform, "mel", settings)


def lfcc(transform, settings):
    return cepstrum(transform, "linear", settings)


def delta(values, half_window=2):
    """Regression slope: sum_n n (c[t+n] - c[t-n]) / (2 sum_n n^2). Edge frames are repeated."""
    steps = np.arange(1, half_window + 1)
    padded = np.concatenate([np.repeat(values[:1], half_window, axis=0), values, np.repeat(values[-1:], half_window, axis=0)])
    count = len(values)
    total = sum(n * (padded[half_window + n:half_window + n + count] - padded[half_window - n:half_window - n + count]) for n in steps)
    return total / (2 * (steps ** 2).sum())
