"""The sounds of a character from the web, by sound_generator/sound_generator.dll (the user's generator: it searches for sounds that fit the
name and saves three files into a folder; the result codes: the number of files, -1 parameters, -2 network, -3 nothing found).

    python character_sounds.py <slug>      -> characters/<slug>/sounds/*.mp3 and the list in the package

The queries are reference_lookup.search_queries: the prompt as the user wrote it first, then the English one, shortened step by step.
"""
import ctypes
import json
import sys
from pathlib import Path

import loudness

HERE = Path(__file__).resolve().parent
DLL = HERE / "sound_generator" / "sound_generator.dll"
_dll = None


def _generator():
    global _dll
    if _dll is None:
        _dll = ctypes.CDLL(str(DLL))
        _dll.GenerateCharacterSounds.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        _dll.GenerateCharacterSounds.restype = ctypes.c_int
    return _dll


# The generator (sound_generator.dll, the user's) understands Cyrillic since 2026-10-13, and the site behind it knows the sounds under Latin names
# ("zdarova - papich"): a Cyrillic query is asked as written AND as its Latin spelling ("Папич" -> "Papich"); the files are compared with the
# Latin spelling, so the query whose sounds are named after the character wins.
CYRILLIC = dict(zip("абвгдежзийклмнопрстуфхцчшщъыьэюяё", ["a", "b", "v", "g", "d", "e", "zh", "z", "i", "i", "k", "l", "m", "n", "o", "p", "r", "s", "t",
                                                          "u", "f", "kh", "ts", "ch", "sh", "shch", "", "y", "", "e", "yu", "ya", "e"]))


def latin(text: str) -> str:
    out = "".join(CYRILLIC.get(ch.lower(), ch) if ch.lower() in CYRILLIC else ch for ch in text)
    return " ".join(w.capitalize() if w.islower() else w for w in out.split())


def has_cyrillic(text: str) -> bool:
    return any("а" <= ch.lower() <= "я" or ch.lower() == "ё" for ch in text)


def sound_queries(names: list[str]) -> list[str]:
    import reference_lookup
    out = []
    for q in reference_lookup.search_queries(*names):
        out.append(q)
        if has_cyrillic(q):
            out.append(latin(q))
    return list(dict.fromkeys(out))


def relevant(files: list[str], query: str) -> int:
    """How many of the found files have a word of the query in their name (the site returns something for any query: "Papich" finds
    "zdarova - papich", a query that finds nothing about the character finds anything)."""
    words = [w.lower() for w in latin(query).replace("-", " ").split() if len(w) >= 3]
    return sum(any(w in f.lower().replace("-", "_") for w in words) for f in files)


def generate(names: "str | list[str]", out_dir: Path, want: int = 3) -> dict | None:
    """The sounds for `names` in out_dir (made if needed): {"query": the query that found them, "files": [file names]}, None when nothing is
    found. Many wordings are tried (sound_queries: the whole name, shorter, each word on its own); the query whose files are named after the
    character (relevant) wins, and the search stops when `want` of them are found."""
    out_dir.mkdir(parents=True, exist_ok=True)
    best, best_key = None, (-1, -1)
    for query in sound_queries([names] if isinstance(names, str) else list(names)):
        for old in out_dir.glob("*.mp3"):
            old.unlink()
        if _generator().GenerateCharacterSounds(query.encode("utf-8"), str(out_dir).encode("utf-8")) <= 0:
            continue
        files = sorted(p.name for p in out_dir.glob("*.mp3"))
        key = (relevant(files, query), len(files))
        if files and key > best_key:
            best, best_key = {"query": query, "files": files, "_keep": [(f, (out_dir / f).read_bytes()) for f in files]}, key
        if key[0] >= want:
            break
    for old in out_dir.glob("*.mp3"):
        old.unlink()
    if best is None:
        return None
    best["files"] = []
    for name_, data in best.pop("_keep"):
        raw = out_dir / name_
        raw.write_bytes(data)
        try:   # every sound at the same comfortable loudness (loudness.py), as wav
            best["files"].append(loudness.normalize(raw, raw.with_suffix(".wav")).name)
        except Exception as e:   # a download that is not a sound (a broken file, a page of the site): left out
            print(f"  sound {name_} is not playable ({type(e).__name__}): left out", flush=True)
        raw.unlink()
    return best if best["files"] else None


if __name__ == "__main__":
    for slug in sys.argv[1:]:
        folder = HERE / "characters" / slug
        plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
        found = generate([plan["description"], plan.get("image_description", "")], folder / "sounds")
        print(slug, "->", found, flush=True)
        if found:
            plan["sounds"] = found
            (folder / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
