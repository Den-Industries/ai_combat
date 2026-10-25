"""Post-process a TTS voice line with simple numpy DSP to fit a character
archetype (robotic, monstrous, ethereal, raspy villain, heroic human) -
addresses the "make it sound more in-character" want without touching any
real copyrighted voice performance, only our own synthesized audio.
"""
from pathlib import Path

import numpy as np
from scipy.io import wavfile


def _load(path: Path) -> tuple[int, np.ndarray]:
    rate, data = wavfile.read(path)
    return rate, data.astype(np.float64)


def _save(path: Path, rate: int, samples: np.ndarray):
    peak = np.abs(samples).max()
    if peak > 32000:
        samples = samples * (32000 / peak)
    wavfile.write(path, rate, samples.astype(np.int16))


def resample_pitch(samples: np.ndarray, factor: float) -> np.ndarray:
    """factor > 1 = higher/faster, < 1 = lower/slower (pitch and speed move
    together, like a tape-speed change - crude, but a totally standard trick
    for a cheap "monster"/"chipmunk" voice effect)."""
    n_out = max(int(len(samples) / factor), 1)
    x_old = np.linspace(0, 1, len(samples))
    x_new = np.linspace(0, 1, n_out)
    return np.interp(x_new, x_old, samples)


def ring_modulate(samples: np.ndarray, rate: int, carrier_hz: float, mix: float = 0.5) -> np.ndarray:
    t = np.arange(len(samples)) / rate
    carrier = np.sin(2 * np.pi * carrier_hz * t)
    return samples * (1 - mix) + (samples * carrier) * mix


def bitcrush(samples: np.ndarray, bits: int) -> np.ndarray:
    step = 2 ** (16 - bits)
    return np.round(samples / step) * step


def distort(samples: np.ndarray, gain: float, threshold: float = 12000) -> np.ndarray:
    boosted = samples * gain
    return np.clip(boosted, -threshold, threshold)


def add_echo(samples: np.ndarray, rate: int, delay_sec: float, decay: float, repeats: int = 3) -> np.ndarray:
    delay_n = int(rate * delay_sec)
    out = samples.copy()
    for i in range(1, repeats + 1):
        pad = np.zeros(delay_n * i)
        echo = np.concatenate([pad, samples * (decay ** i)])
        echo = echo[:len(out)] if len(echo) >= len(out) else np.pad(echo, (0, len(out) - len(echo)))
        out = out + echo
    return out


def _fade_edges(samples: np.ndarray, rate: int, ms: int = 15) -> np.ndarray:
    n = int(rate * ms / 1000)
    n = min(n, len(samples) // 4)
    if n <= 0:
        return samples
    ramp = np.linspace(0, 1, n)
    samples = samples.copy()
    samples[:n] *= ramp
    samples[-n:] *= ramp[::-1]
    return samples


def apply_archetype(in_path: Path, out_path: Path, archetype: str) -> Path:
    rate, samples = _load(in_path)

    if archetype == "robotic":
        samples = ring_modulate(samples, rate, carrier_hz=45, mix=0.55)
        samples = bitcrush(samples, bits=8)
    elif archetype == "monstrous":
        samples = resample_pitch(samples, factor=0.8)  # lower + slower = heavier
        samples = distort(samples, gain=1.6)
        samples = add_echo(samples, rate, delay_sec=0.05, decay=0.35, repeats=2)
    elif archetype == "ethereal":
        samples = resample_pitch(samples, factor=1.08)
        samples = add_echo(samples, rate, delay_sec=0.12, decay=0.45, repeats=4)
    elif archetype == "raspy_villain":
        samples = distort(samples, gain=1.3, threshold=13000)
        samples = add_echo(samples, rate, delay_sec=0.03, decay=0.2, repeats=1)
    # "heroic_human": no processing - keep the TTS output clean

    samples = _fade_edges(samples, rate)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _save(out_path, rate, samples)
    return out_path


if __name__ == "__main__":
    import sys
    in_path = Path(sys.argv[1])
    archetype = sys.argv[2]
    out_path = Path(sys.argv[3]) if len(sys.argv) > 3 else in_path.with_stem(in_path.stem + f"_{archetype}")
    apply_archetype(in_path, out_path, archetype)
    print("saved", out_path)
