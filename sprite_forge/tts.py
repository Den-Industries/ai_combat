"""Local text-to-speech for character battle lines, via Piper (CPU-only, no
GPU contention with ComfyUI/Ollama). Voices the LLM-written catchphrase
directly - an original short line, not a reproduction of any copyrighted
voice performance, which is deliberately the point (see llm_flavor.py).
"""
import os
import subprocess
import time
import wave
from pathlib import Path

PIPER_EXE = str(Path(__file__).resolve().parent.parent / "ComfyUI_windows_portable/python_embeded/Scripts/piper.exe")
VOICES_DIR = Path(__file__).resolve().parent / "tts_voices"
VOICE_MODELS = {
    ("en", "male"): VOICES_DIR / "en_US-joe-medium.onnx",
    ("en", "female"): VOICES_DIR / "en_US-amy-medium.onnx",
    ("ru", "male"): VOICES_DIR / "ru_RU-denis-medium.onnx",
    ("ru", "female"): VOICES_DIR / "ru_RU-irina-medium.onnx",
}
MAX_DURATION_SEC = 8.0


def _detect_language(text: str) -> str:
    """Piper's phonemizer is locked to whichever language its voice model was
    trained for - feeding Cyrillic text through an English voice doesn't just
    mispronounce it, it produces long, near-garbled audio (confirmed: a
    6-word Russian catchphrase came out as 27.9s through the English voice,
    vs 2.4s for an equivalent English sentence), since the English phonemizer
    has no mapping for characters outside its alphabet. llm_flavor.py
    deliberately keeps the catchphrase in the character's original language
    (see generate_catchphrase), so that original-language text has to be
    routed to a matching voice here instead of always assuming English."""
    return "ru" if any("\u0400" <= ch <= "\u04ff" for ch in text) else "en"


def synthesize(text: str, out_path: Path, gender: str = "male") -> Path:
    voice_model = VOICE_MODELS[(_detect_language(text), gender)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Piper is itself a Python program reading stdin - without PYTHONUTF8/
    # PYTHONIOENCODING forced in ITS OWN process environment (not just ours),
    # it falls back to the Windows console codepage to decode the UTF-8 bytes
    # we pipe in, mangling every non-ASCII character. The mangled result
    # isn't silence or an error, it's valid-looking garbage text, which
    # espeak-ng's Russian rules then happily phonemize as something else
    # entirely (confirmed via --debug: it read out digit/letter-name sounding
    # phonemes instead of the actual words) - duration alone looked plausible
    # enough that this slipped past an earlier fix that only checked timing.
    piper_env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    # Seen twice in long runs (exit status 3221225794 = 0xC0000142, "DLL
    # initialization failed", only after the Python client had been alive for a
    # long ComfyUI session; a fresh process runs Piper fine). A retry here
    # rarely helps for the same reason, but costs nothing - and when it doesn't,
    # the error propagates and re-running forge.py picks the
    # run back up at this stage in a new process.
    last_error = None
    for attempt in range(3):
        try:
            subprocess.run(
                [PIPER_EXE, "--model", str(voice_model), "--output_file", str(out_path)],
                input=text.encode("utf-8"), check=True, capture_output=True, env=piper_env,
            )
            last_error = None
            break
        except subprocess.CalledProcessError as e:
            last_error = e
            time.sleep(3)
    if last_error is not None:
        raise last_error
    _trim_to_max_duration(out_path)
    return out_path


def _trim_to_max_duration(path: Path):
    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        duration = w.getnframes() / rate
        if duration <= MAX_DURATION_SEC:
            return
        params = w.getparams()
        data = w.readframes(int(MAX_DURATION_SEC * rate))
    with wave.open(str(path), "wb") as w:
        w.setparams(params)
        w.writeframes(data)


if __name__ == "__main__":
    import sys
    text = sys.argv[1] if len(sys.argv) > 1 else "Shadows await, ninjutsu unleashed!"
    out = synthesize(text, Path(sys.argv[2] if len(sys.argv) > 2 else "tts_test.wav"))
    print("saved", out)
