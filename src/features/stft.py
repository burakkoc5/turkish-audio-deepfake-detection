"""Short-time Fourier transform. Only the FFT kernel (numpy.fft.rfft) is a library call."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Stft:
    spectrum: np.ndarray     # complex, (frames, fft_size // 2 + 1)
    frequencies: np.ndarray  # Hz
    times: np.ndarray        # s, centre of each frame
    window: np.ndarray

    @property
    def magnitude(self):
        """|X[t, k]|, without scaling."""
        return np.abs(self.spectrum)

    @property
    def power(self):
        """|X[t, k]|^2 / sum(w^2). White noise of variance v has the expected value v."""
        return (self.spectrum.real ** 2 + self.spectrum.imag ** 2) / (self.window ** 2).sum()


def hann(length):
    """Periodic Hann window: w[n] = 0.5 - 0.5 cos(2 pi n / L), n = 0 ... L - 1."""
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(length) / length)


def frame_signal(samples, length, shift):
    """Frames x[t * shift + n]. Shape (1 + floor((N - length) / shift), length).

    A last incomplete frame is dropped: filling it with zeros would create an artificial
    offset at the end of a clip. A signal shorter than one frame is zero padded to one.
    """
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 1 or not len(samples):
        raise ValueError("expected a non-empty mono signal")
    if not np.isfinite(samples).all():
        raise ValueError("non-finite samples")
    if len(samples) < length:
        samples = np.concatenate([samples, np.zeros(length - len(samples))])
    starts = shift * np.arange(1 + (len(samples) - length) // shift)
    return samples[starts[:, None] + np.arange(length)]


def stft(samples, rate, length=400, shift=160, fft_size=512):
    """X[t, k] = sum_n x[t * shift + n] w[n] exp(-2 pi i k n / fft_size)."""
    if fft_size < length:
        raise ValueError("fft_size must not be smaller than the frame")
    window = hann(length)
    frames = frame_signal(samples, length, shift)
    padded = np.zeros((len(frames), fft_size))
    padded[:, :length] = frames * window
    return Stft(np.fft.rfft(padded, axis=1), np.arange(fft_size // 2 + 1) * rate / fft_size,
                (np.arange(len(frames)) * shift + length / 2) / rate, window)
