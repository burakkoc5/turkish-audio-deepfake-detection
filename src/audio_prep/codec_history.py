"""Dataset construction only: give generated clips an MP3 history like Common Voice.

This step depends on the source of a clip, so it must never run at inference. The
encoder settings copy the real files: FFmpeg with libmp3lame, mono, constant bit rate,
and no Xing header. Without that header a decoder keeps the encoder delay and padding,
as it does for the real clips.
"""
from pathlib import Path
import shutil
import subprocess

import numpy as np
import soundfile as sf

from .preprocess import resample

PROFILES = {"32kHz_48kbps": (32000, 48), "48kHz_64kbps": (48000, 64)}


def find_ffmpeg():
    found = shutil.which("ffmpeg")
    if not found:  # A terminal opened before the installation has an old PATH.
        packages = Path.home() / "AppData/Local/Microsoft/WinGet/Packages"
        found = next((str(p) for p in sorted(packages.glob("Gyan.FFmpeg*/*/bin/ffmpeg.exe"))), None)
    if not found:
        raise RuntimeError("ffmpeg was not found")
    return found


def encode_mp3(source, target, profile, ffmpeg, settings):
    """Resample `source` with the shared resampler and write it as MP3."""
    rate, kbps = PROFILES[profile]
    samples, native = sf.read(str(source), dtype="float64", always_2d=True)
    wave = resample(samples.mean(axis=1), native, rate, settings["passband"], settings["stopband_attenuation_db"])
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".part")
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "f32le", "-ar", str(rate),
                    "-ac", "1", "-i", "pipe:0", "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact",
                    "-c:a", "libmp3lame", "-b:a", f"{kbps}k", "-write_xing", "0", "-f", "mp3", str(temporary)],
                   input=wave.astype(np.float32).tobytes(), check=True, capture_output=True)
    temporary.replace(target)
