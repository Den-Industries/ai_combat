"""The character's look, read from its photos by a small vision-language model (Ollama, qwen2.5vl:3b: 2.8 GB, fits a 6 GB
card entirely, a couple of seconds per photo once loaded). The text LLM of plan.py cannot see; this one reads what the
character wears and in what colours BEFORE any sprite exists, so that the same words reach the reference and every later
generation (sheet_prompts.from_look).

    python vlm.py charlie_kirk        # reads plan["photos"], stores plan["look"]
"""
import base64
import os
import io
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

OLLAMA = os.environ.get("SPRITE_OLLAMA", "http://127.0.0.1:11434")
MODEL = os.environ.get("SPRITE_VLM_MODEL", "qwen2.5vl:3b")
SIDE = 448   # a smaller picture = fewer vision tokens = faster, enough to name garments and colours

PROMPT = (
    "Look at the main person (or character) in this picture and describe what is worn, as JSON with exactly these keys:\n"
    '"clothes": a list of {"item": e.g. "suit jacket", "colour": a plain colour name, "sleeves": "long", "short" or "none"} '
    "for every garment, the outer one first;\n"
    '"accessories": a list of {"item": e.g. "tie", "colour": ..., "where": e.g. "chest"} for small items (tie, belt, scarf, '
    'glasses, hat, watch, logo);\n'
    '"hair": {"colour": ..., "style": ...}; "shoes": a colour.\n'
    "Name only what you can see. Output the JSON object only.")


# A free question ("what are the small items?") makes a 3B model miss a tie; a checklist of the usual small items, each a yes
# or no, does not. The list is about people in general, not about any character.
ITEMS = ["tie", "bow tie", "belt", "scarf", "necklace", "glasses", "hat", "gloves", "watch", "backpack", "cape", "badge or pin"]
WHERE = {"tie": "chest", "bow tie": "neck", "belt": "waist", "scarf": "neck", "necklace": "neck", "glasses": "face", "hat": "head",
         "gloves": "hands", "watch": "wrist", "backpack": "back", "cape": "back", "badge or pin": "chest"}
CHECKLIST = ("Look carefully at the person. For each item say if the person wears it: " + ", ".join(ITEMS) +
             '. Answer as JSON: {"items": [{"item": "tie", "visible": true or false, "colour": "red"}, ...]} for every item in '
             "the list. Only say true when you clearly see it. Output the JSON object only.")


def _chat(image: Path, prompt: str, tokens: int = 400) -> dict | None:
    im = Image.open(image).convert("RGB")
    im.thumbnail((SIDE, SIDE))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    body = {"model": MODEL, "stream": False, "keep_alive": "2m",
            "messages": [{"role": "user", "content": prompt, "images": [base64.b64encode(buf.getvalue()).decode()]}],
            "options": {"temperature": 0.1, "num_ctx": 4096, "num_predict": tokens}}
    req = urllib.request.Request(f"{OLLAMA}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    for wait in (10, 20, 30, 0):
        try:
            text = json.loads(urllib.request.urlopen(req, timeout=600).read())["message"]["content"]
            break
        except urllib.error.HTTPError as e:
            # 500: Ollama could not load the model - the memory ComfyUI has just given back is not free yet (16 GB machine)
            if e.code != 500 or not wait:
                raise
            time.sleep(wait)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        return json.loads(match.group(0)) if match else None
    except ValueError:
        return None


def _ask(image: Path) -> dict | None:
    """The clothes and hair from a free description, the small items from the checklist."""
    raw = _chat(image, PROMPT)
    if raw is None:
        return None
    seen = []
    checked = _chat(image, CHECKLIST, 500) or {}
    for entry in checked.get("items") or []:
        if isinstance(entry, dict) and entry.get("visible") is True and entry.get("colour"):
            seen.append({"item": entry.get("item"), "colour": entry.get("colour"), "where": WHERE.get(entry.get("item"), "")})
    raw = dict(raw)
    raw["accessories"] = [a for a in (raw.get("accessories") or []) if isinstance(a, dict)] + seen
    return raw


def _clean(look: dict) -> dict:
    clothes = [{"item": str(c.get("item", "")).lower().strip(), "colour": str(c.get("colour", "")).lower().strip(),
                "sleeves": str(c.get("sleeves", "")).lower().strip()} for c in look.get("clothes") or [] if isinstance(c, dict)]
    accessories = [{"item": str(c.get("item", "")).lower().strip(), "colour": str(c.get("colour", "")).lower().strip(),
                    "where": str(c.get("where", "")).lower().strip()} for c in look.get("accessories") or [] if isinstance(c, dict)]
    hair = look.get("hair") if isinstance(look.get("hair"), dict) else {}
    return {"clothes": [c for c in clothes if c["item"] and c["colour"]],
            "accessories": [a for a in accessories if a["item"] and a["colour"]],
            "hair": f"{hair.get('colour', '')} {hair.get('style', '')}".strip(), "shoes": str(look.get("shoes", "")).lower().strip()}


def unload() -> None:
    """Evict the model: ComfyUI gets the card back (on 6 GB the two never fit together)."""
    try:
        req = urllib.request.Request(f"{OLLAMA}/api/generate", json.dumps({"model": MODEL, "keep_alive": 0}).encode(),
                                     {"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=30).read()
    except Exception:
        pass   # the keep_alive of the calls evicts it anyway


def describe(photos: list, limit: int = 3) -> dict | None:
    """The look of the character from up to `limit` photos: what the photos agree on (the most common garment and
    accessory items, with their most common colours). None when the model is not there or reads nothing. The model is
    evicted when the reading is done."""
    try:
        return _describe(photos, limit)
    finally:
        unload()


def _describe(photos: list, limit: int) -> dict | None:
    looks = []
    for photo in list(photos)[:limit]:
        try:
            raw = _ask(Path(photo))
        except Exception as e:   # Ollama down, the model not pulled
            print(f"  vlm: {type(e).__name__}: {str(e)[:80]}", flush=True)
            return None
        if raw:
            looks.append(_clean(raw))
    if not looks:
        return None
    def vote(key_fn, entries):
        groups = {}
        for e in entries:
            groups.setdefault(key_fn(e), []).append(e)
        # an item the majority of the photos show
        return [max(g, key=lambda x: g.count(x)) for k, g in groups.items() if len(g) * 2 >= len(looks)] or \
               [g[0] for g in list(groups.values())[:1]]
    clothes = vote(lambda c: c["item"].split()[-1], [c for look in looks for c in look["clothes"]])
    accessories = vote(lambda a: a["item"].split()[-1], [a for look in looks for a in look["accessories"]])
    hair = max((look["hair"] for look in looks if look["hair"]), key=[l["hair"] for l in looks].count, default="")
    shoes = max((look["shoes"] for look in looks if look["shoes"]), key=[l["shoes"] for l in looks].count, default="")
    return {"clothes": clothes, "accessories": accessories, "hair": hair, "shoes": shoes, "source": "vlm", "photos": len(looks)}


def main() -> None:
    slug = sys.argv[1]
    path = HERE / "characters" / slug / "plan.json"
    plan = json.loads(path.read_text(encoding="utf-8"))
    look = describe(plan["photos"])
    print(json.dumps(look, ensure_ascii=False, indent=1))
    if look:
        plan["look"] = look
        plan.pop("sheet_prompts", None)
        path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
