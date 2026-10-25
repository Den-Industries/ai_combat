"""One comfortable loudness for every sound of the game: downloaded sounds come at any level (a whisper, a clipped scream), so each is decoded,
its loudness measured over the parts that are not silence and brought to the same level, and a soft limiter keeps the peaks from clipping.

    loudness.normalize(Path("in.mp3"), Path("out.wav"))
"""
from pathlib import Path

import av
import numpy as np
from scipy.io import wavfile

RATE = 44100
TARGET_DB = -20.0   # the loudness of the voice part of a sound, dBFS (RMS): comfortable, with room above it for the peaks
PEAK_DB = -1.5      # no sample goes above this
GATE_DB = -45.0     # parts quieter than this are silence and do not count when the loudness is measured


def decode(path: Path) -> np.ndarray:
    """The sound as mono float samples at RATE."""
    resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE)
    chunks = []
    with av.open(str(path)) as container:
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None) or []:
            chunks.append(out.to_ndarray().reshape(-1))
    return np.concatenate(chunks).astype(np.float64) if chunks else np.zeros(1)


def level_db(samples: np.ndarray) -> float:
    """The RMS level (dBFS) of the parts of the sound that are not silence."""
    window = RATE // 50
    n = len(samples) // window
    if n == 0:
        return -90.0
    frames = samples[: n * window].reshape(n, window)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    loud = 20 * np.log10(rms) > GATE_DB
    if not loud.any():
        return -90.0
    return float(10 * np.log10((rms[loud] ** 2).mean()))


def normalize(source: Path, target: Path, target_db: float = TARGET_DB) -> Path:
    samples = decode(source)
    samples = samples - samples.mean()
    gain = 10 ** ((target_db - level_db(samples)) / 20)
    samples = samples * min(gain, 40.0)
    ceiling = 10 ** (PEAK_DB / 20)
    loud = np.abs(samples) > ceiling * 0.7   # a soft knee: what goes above 70 % of the ceiling is bent towards it, never clipped
    over = np.abs(samples[loud])
    samples[loud] = np.sign(samples[loud]) * (ceiling * 0.7 + (ceiling * 0.3) * np.tanh((over - ceiling * 0.7) / (ceiling * 0.3)))
    fade = min(len(samples) // 20, 441)
    if fade:
        samples[:fade] *= np.linspace(0, 1, fade)
        samples[-fade:] *= np.linspace(1, 0, fade)
    target.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(target), RATE, (np.clip(samples, -1, 1) * 32767).astype(np.int16))
    return target
