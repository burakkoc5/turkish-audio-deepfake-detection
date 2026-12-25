"""Linear prediction by the autocorrelation method and the Levinson-Durbin recursion."""
from dataclasses import dataclass

import numpy as np

from .stft import frame_signal, hann


@dataclass
class Lpc:
    polynomial: np.ndarray   # (frames, order + 1): A(z) = 1 + a1 z^-1 + ... ; prediction is -sum a_i x[n-i]
    reflection: np.ndarray   # (frames, order)
    error: np.ndarray        # Final prediction error energy of the recursion
    residual: np.ndarray     # (frames, length + order): windowed frame filtered with A(z)
    frame_energy: np.ndarray
    silent: np.ndarray       # Below the silence limit; not analysed
    unstable: np.ndarray     # |k| >= 1 or a non-positive error; not used

    @property
    def valid(self):
        return ~(self.silent | self.unstable)

    @property
    def residual_energy(self):
        return (self.residual ** 2).sum(axis=1)


def autocorrelation(frames, order):
    """r[t, l] = sum_n x[t, n] x[t, n + l], l = 0 ... order (biased, not normalised)."""
    length = frames.shape[1]
    return np.stack([(frames[:, :length - lag] * frames[:, lag:]).sum(axis=1) for lag in range(order + 1)], axis=1)


def levinson_durbin(r):
    """Solve the normal equations for many frames. Returns (polynomial, reflection, error, unstable).

    k_i = -(r[i] + sum_{j<i} a_j r[i-j]) / E_{i-1};  E_i = E_{i-1} (1 - k_i^2)
    A frame that breaks |k_i| < 1 or E > 0 is flagged and its later k are set to zero.
    """
    count, order = r.shape[0], r.shape[1] - 1
    a, k = np.zeros((count, order + 1)), np.zeros((count, order))
    a[:, 0] = 1
    error = r[:, 0].copy()
    unstable = ~(error > 0)
    for i in range(1, order + 1):
        top = -(a[:, :i] * r[:, i:0:-1]).sum(axis=1)
        step = np.divide(top, error, out=np.zeros(count), where=~unstable)
        unstable |= ~(np.abs(step) < 1)
        step = np.where(unstable, 0, step)
        k[:, i - 1] = step
        a[:, 1:i + 1] = a[:, 1:i + 1] + step[:, None] * a[:, i - 1::-1][:, :i]
        error = error * (1 - step ** 2)
        unstable |= ~(error > 0)
    return a, k, error, unstable


def lpc(samples, rate, length, shift, settings):
    """Frame-wise LPC with the STFT framing and window."""
    order = settings["order"]
    frames = frame_signal(samples, length, shift)
    silent = (frames ** 2).mean(axis=1) < settings["silent_mean_square"]
    windowed = np.where(silent[:, None], 0, frames * hann(length))
    r = autocorrelation(windowed, order)
    r[:, 0] *= 1 + settings["regularization"]
    r[silent, 0] = 1  # Placeholder; silent frames are never used.
    a, k, error, unstable = levinson_durbin(r)
    padded = np.concatenate([np.zeros((len(frames), order)), windowed, np.zeros((len(frames), order))], axis=1)
    residual = sum(a[:, i:i + 1] * padded[:, order - i:order - i + length + order] for i in range(order + 1))
    return Lpc(a, k, error, residual, (windowed ** 2).sum(axis=1), silent, unstable & ~silent)


def envelope(polynomial, error, fft_size, window_energy):
    """All-pole power spectrum E / (|A(f)|^2 sum(w^2)), on the scale of `Stft.power`."""
    response = np.abs(np.fft.rfft(polynomial, fft_size, axis=-1)) ** 2
    return np.asarray(error)[..., None] / response / window_energy


RESIDUAL_STATISTICS = ("log_residual_energy", "prediction_gain_db", "residual_kurtosis", "residual_crest_db", "residual_zero_crossing_rate")


def residual_statistics(result):
    """One row per valid frame, columns as in RESIDUAL_STATISTICS. Only the first depends on level."""
    e, energy = result.residual[result.valid], result.residual_energy[result.valid]
    power = energy / e.shape[1]
    centred = e - e.mean(axis=1, keepdims=True)
    variance = (centred ** 2).mean(axis=1)
    return np.stack([np.log(power), 10 * np.log10(result.frame_energy[result.valid] / energy),
                     (centred ** 4).mean(axis=1) / variance ** 2,
                     20 * np.log10(np.abs(e).max(axis=1) / np.sqrt(power)),
                     ((e[:, 1:] >= 0) != (e[:, :-1] >= 0)).mean(axis=1)], axis=1)
