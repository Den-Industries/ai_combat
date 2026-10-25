"""The text half of handing a character to the image model, made procedurally for every character from its reference.

The reference picture goes to the model through the IP-Adapter; the words say what a picture cannot: which colour belongs
to which garment, and where a small accent colour (a tie, a belt, a logo) must NOT appear (a red tie painted onto a
forearm, a white shirt onto a sleeve). Nothing is written by hand for a character:

  1. the colours are MEASURED on the reference (shares of each named colour; the garment colour of every body band);
  2. the LLM (Ollama, as in plan.py) is given those facts and the description and writes the clothing sentence, names the
     item each accent colour belongs to, and lists where the accents must not appear;
  3. the answer is validated against the measurements (a colour that is the garment colour of a band is never forbidden
     on that band; only known accent colours and body parts are accepted); a deterministic version of the same rule is
     the fallback when the LLM is down or answers nonsense.

    python sheet_prompts.py charlie_kirk [--llm]   # prints and stores plan["sheet_prompts"]

The LLM is a text model and cannot see the picture: asked for the clothing sentence it invented a tunic, a robe and a hat
for a man in a suit. So the sentence and the forbidden list are built from the measurements and the passport; the LLM
(--llm) is only asked to name the item each accent belongs to when the description names one, and its answer must pass
the validation.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import character_spec
import colour_guide
import sprites

PARTS = {"sleeves": "arm", "arms": "arm", "hands": "arm", "gloves": "arm", "trousers": "leg", "legs": "leg", "shoes": "foot"}
BAND_OF_PART = {"arm": "top", "leg": "bottom", "foot": "footwear"}
ACCENT_MAX, ACCENT_MIN = 0.22, 0.012


def colour_shares(figures, k: int = 64) -> dict[str, float]:
    """Named colour -> share of the pixels of one figure or of several (the photos of a character). The figure is
    quantised finely (a small accent such as a tie must keep its own colour), every colour is named
    (sprites.describe_color), skin-like pixels are named "skin"."""
    figures = [figures] if isinstance(figures, (str, Path)) else list(figures)
    total: dict[str, float] = {}
    pixels = 0
    for path in figures:
        arr = np.array(Image.open(path).convert("RGBA"))
        px = arr[:, :, :3][arr[:, :, 3] >= sprites.ALPHA_KEEP]
        if len(px) < 200:
            continue
        skin = character_spec._skin_like(px)
        q = Image.fromarray(px.reshape(1, -1, 3).astype(np.uint8)).quantize(colors=k, method=Image.Quantize.MEDIANCUT)
        pal = np.array(q.getpalette()[:3 * k]).reshape(-1, 3)
        idx = np.array(q).ravel()
        for i in range(k):
            sel = idx == i
            n = int(sel.sum())
            if n:
                name = "skin" if skin[sel].mean() > 0.5 else sprites.describe_color(tuple(int(c) for c in pal[i]))
                total[name] = total.get(name, 0.0) + n
        pixels += len(px)
    return dict(sorted(((n, c / max(pixels, 1)) for n, c in total.items()), key=lambda kv: -kv[1]))


def band_colours(figures) -> dict[str, str]:
    """The garment colour name of every body band: the most common over the figures."""
    figures = [figures] if isinstance(figures, (str, Path)) else list(figures)
    votes: dict[str, dict[str, int]] = {}
    for path in figures:
        for band, name in character_spec.measure_garment_colors(path).items():
            votes.setdefault(band, {}).setdefault(name, 0)
            votes[band][name] += 1
    return {band: max(v, key=v.get) for band, v in votes.items()}


def _family(name: str) -> str:
    """The colour word of a name ('dark blue' -> 'blue'), to compare colours without their lightness."""
    words = [w for w in name.split() if w not in ("dark", "light", "bright", "pale", "deep", "very")]
    return words[-1] if words else name


def accent_colours(shares: dict[str, float], bands: dict[str, str]) -> list[str]:
    """Small colours that are not the garment colour of any band: the ones that leak onto the wrong garment."""
    garment = {_family(c) for c in bands.values()}
    out = []
    for name, s in shares.items():
        if name != "skin" and ACCENT_MIN <= s <= ACCENT_MAX and _family(name) not in garment and name not in out:
            out.append(name)
    return out


def wear_sentence(spec: dict, bands: dict[str, str]) -> str:
    """What the character wears, from the MEASURED colour of each band and the items of the character's passport
    (spec); a band without an item in the passport is called by its plain name. No guessing."""
    spec = spec or {}
    parts = []
    if bands.get("headwear"):
        parts.append(f"{spec['headwear']} in {bands['headwear']}" if spec.get("headwear") else f"{bands['headwear']} hair")
    for band, item, plain in (("top", "top_item", "top"), ("bottom", "bottom_item", "trousers"),
                              ("footwear", "footwear_item", "shoes")):
        if bands.get(band):
            noun = spec.get(item) or plain
            parts.append(f"{bands[band]} {noun}" if noun.endswith("s") else f"a {bands[band]} {noun}")
    return ("Wearing " + ", ".join(parts) + ".") if parts else ""


def deterministic(shares: dict[str, float], bands: dict[str, str], spec: dict | None = None) -> dict:
    accents = accent_colours(shares, bands)
    never = []
    for colour in accents:
        for part, kind in (("sleeves", "arm"), ("arms", "arm"), ("trousers", "leg"), ("legs", "leg")):
            band = bands.get(BAND_OF_PART[kind])
            if not band or _family(band) != _family(colour):
                never.append(f"{colour} {part}")
    detail = ""
    if accents:
        names = ", ".join(accents[:-1]) + (" and " if len(accents) > 1 else "") + accents[-1]
        detail = f"The {names} " + ("appear" if len(accents) > 1 else "appears") + " only as small details."
    return {"wear": " ".join(x for x in (wear_sentence(spec, bands), detail) if x),
            "accents": [{"colour": a, "item": "a small detail"} for a in accents], "never": never}


def _prompt(description: str, shares: dict[str, float], bands: dict[str, str]) -> str:
    colours = ", ".join(f"{n} {round(100 * s)}%" for n, s in shares.items() if s >= 0.01)
    band = ", ".join(f"{b}: {c}" for b, c in bands.items())
    return f"""You write text for an image generator that draws a game sprite of a character from a reference picture.
Facts MEASURED on the reference picture: colour shares of the figure: {colour_text(colours)}. Colour of each body band (head: the hair, or a hat or helmet only if the description mentions one): {band}.
Description of the character: {description}

Answer with one JSON object and nothing else, with these keys:
"wear": ONE sentence in English that lists every garment and item of the character with its colour and where it is. Use the
  measured colours and the items the description names (a suit jacket, a robe, a dress); when it names none, say "top",
  "trousers" or "legs", "shoes". Say a garment has long or short sleeves, or that arms are bare, only if the description
  says so. Never invent an item (no tunic, boots or cape unless the description has it).
"accents": a list of objects {{"colour": ..., "item": ...}} for the SMALL colours (under 20%) that are not the colour of a
  whole garment, with the item each one belongs to (a tie, a belt, a logo, a scarf, a strap ...).
"never": a list of strings "<colour> <part>" where <colour> is one of those small colours and <part> is one of: sleeves, arms,
  hands, gloves, trousers, legs, shoes. List the parts where that small colour does NOT belong (it belongs only to its item).

Example for a knight in silver armour with a red plume and a red cape: {{"wear": "A silver plate armour with silver gauntlets
and silver boots, a red plume on the helmet and a red cape on the back.", "accents": [{{"colour": "red", "item": "plume and
cape"}}], "never": ["red sleeves", "red arms", "red gloves", "red legs", "red shoes"]}}"""


def colour_text(text: str) -> str:
    return text if text else "unknown"


def _valid(raw: dict, accents: list[str], bands: dict[str, str]) -> dict | None:
    if not isinstance(raw, dict) or not isinstance(raw.get("wear"), str) or len(raw["wear"].split()) < 4:
        return None
    known = {_family(a) for a in accents}
    never = []
    for entry in raw.get("never") or []:
        if not isinstance(entry, str):
            continue
        words = entry.lower().split()
        if len(words) < 2 or words[-1] not in PARTS or _family(" ".join(words[:-1])) not in known:
            continue
        band = bands.get(BAND_OF_PART[PARTS[words[-1]]])
        if band and _family(band) == _family(" ".join(words[:-1])):
            continue   # that colour IS the garment colour of this band
        never.append(" ".join(words))
    items = []
    for a in raw.get("accents") or []:   # only colours that were measured as accents
        if (isinstance(a, dict) and isinstance(a.get("colour"), str) and isinstance(a.get("item"), str)
                and _family(a["colour"].lower()) in known):
            items.append({"colour": a["colour"].lower(), "item": a["item"].lower()})
    wear = raw["wear"].strip()
    # the sentence must say the measured garment colours, or it is the LLM's guess and not the picture
    for band in ("top", "bottom"):
        if bands.get(band) and _family(bands[band]) not in wear.lower():
            return None
    return {"wear": wear, "accents": items, "never": never}


LOWER = ("trousers", "pants", "jeans", "shorts", "skirt", "leggings", "slacks")
UPPER = ("jacket", "coat", "suit", "hoodie", "sweater", "shirt", "t-shirt", "top", "vest", "dress", "robe", "armor", "armour")


def merge_looks(photos_look: dict | None, reference_look: dict | None) -> dict | None:
    """The look from the photos (before the reference) and the look read from the drawn reference (what every later image
    must match): the garments of the photos, plus every accessory of either, the reference's colour winning for an item
    both show."""
    if not photos_look and not reference_look:
        return None
    base = dict(photos_look or reference_look)
    base["clothes"] = list((photos_look or reference_look).get("clothes", []))
    items = {a["item"].split()[-1]: a for a in (photos_look or {}).get("accessories", [])}
    for a in (reference_look or {}).get("accessories", []):
        items[a["item"].split()[-1]] = a
    base["accessories"] = list(items.values())
    if reference_look:
        if not base["clothes"]:
            base["clothes"] = reference_look.get("clothes", [])
        base["hair"] = base.get("hair") or reference_look.get("hair", "")
        base["shoes"] = base.get("shoes") or reference_look.get("shoes", "")
    return base


def from_look(look: dict | None) -> dict | None:
    """The colour contract from a look read by the VLM (vlm.py): the clothing sentence names every garment, accessory and
    colour and where it is; the forbidden list names, for every accent colour (an accessory, an inner garment), the body
    parts where it does not belong - never a part whose own garment has that colour."""
    if not look or not look.get("clothes"):
        return None
    clothes = look["clothes"]
    outer = next((c for c in clothes if any(w in c["item"] for w in UPPER)), clothes[0])
    lower = next((c for c in clothes if any(w in c["item"] for w in LOWER)), None)
    parts = []
    for c in clothes:
        parts.append(f"a {c['colour']} {c['item']}")   # the sleeve length a 3B model reads is a guess: not used
    for a in look.get("accessories", []):
        parts.append(f"a {a['colour']} {a['item']}" + (f" on the {a['where']}" if a.get("where") else ""))   # a tie "on the chest"
    if look.get("hair"):
        parts.append(f"{look['hair']} hair")
    if look.get("shoes"):
        parts.append(f"{look['shoes']} shoes")
    wear = "Wearing " + ", ".join(parts) + "."
    accents = []
    for c in clothes[1:]:
        if _family(c["colour"]) != _family(outer["colour"]):
            accents.append(c["colour"])
    for a in look.get("accessories", []):
        if a["item"] not in ("glasses", "sunglasses", "watch"):
            accents.append(a["colour"])
    accents = [a for a in dict.fromkeys(accents)]
    never = []
    for colour in accents:
        for part, garment in (("sleeves", outer), ("arms", outer), ("trousers", lower), ("legs", lower), ("belt", None),
                              ("shorts", None)):
            own = any(a["item"] == part and _family(a["colour"]) == _family(colour) for a in look.get("accessories", []))
            if own:
                continue   # the character really has a belt of that colour
            if garment is None or _family(garment["colour"]) != _family(colour):
                never.append(f"{colour} {part}")
    hair = next((w for w in (look.get("hair") or "").split() if w in colour_guide.NAMES), "")
    paint = {"outer": outer["colour"], "lower": (lower or outer)["colour"], "shoes": look.get("shoes") or "black", "hair": hair,
             "accents": [{"item": a["item"], "colour": a["colour"]} for a in look.get("accessories", [])]}
    return {"wear": wear, "accents": [{"colour": a, "item": "a small detail"} for a in accents], "never": never,
            "colours": {}, "bands": {}, "paint": paint, "source": "vlm"}


def paint_of_bands(bands: dict, spec: dict | None = None) -> dict:
    """What the colour guide paints, from the colour of each body band (the passport or the measurement)."""
    hair = next((w for w in ((bands.get("headwear") or "") + " " + ((spec or {}).get("hair") or "")).split() if w in colour_guide.NAMES), "")
    return {"outer": bands.get("top"), "lower": bands.get("bottom") or bands.get("top"), "shoes": bands.get("footwear") or "black",
            "hair": hair, "accents": []}


def from_spec(spec: dict) -> dict | None:
    """The colour contract of an INVENTED character, from its passport (the LLM designed the colours before any picture
    existed); None when the passport has no garment colours (a character taken from photos)."""
    spec = spec or {}
    bands = {}
    for band, key in (("top", "top_color"), ("bottom", "bottom_color"), ("footwear", "footwear_color")):
        if spec.get(key):
            bands[band] = spec[key].lower()
    if "top" not in bands or "bottom" not in bands:
        return None
    hair = llm_colour(spec.get("headwear") or spec.get("hair") or "")
    if hair:
        bands["headwear"] = hair
    shares = {name: 1.0 for name in bands.values()}
    accents = []
    for text in spec.get("accessories") or []:
        for colour in llm_colour(text, all_matches=True):
            if _family(colour) not in {_family(b) for b in bands.values()} and colour not in accents:
                accents.append(colour)
    out = deterministic({**shares, **{a: 0.05 for a in accents}}, bands, spec)
    out.update(colours={}, bands=bands, source="passport", paint=paint_of_bands(bands, spec))
    return out


def llm_colour(text: str, all_matches: bool = False):
    import llm_flavor
    found = [m.group(0).lower() for m in llm_flavor._COLOR_WORDS.finditer(text or "")]
    if all_matches:
        return found
    return found[0] if found else ""


def from_figures(plan: dict, figures: list) -> dict:
    """The colour contract of a character taken from PHOTOS: measured on the cut-out photos, before the sprite's reference
    is drawn (the reference is then drawn with these words, and every later image carries the same ones)."""
    shares = colour_shares(figures)
    bands = band_colours(figures)
    out = deterministic(shares, bands, plan.get("spec"))
    out.update(colours={k: round(v, 3) for k, v in shares.items()}, bands=bands, source="photos")
    return out


def ensure(plan: dict, folder: Path, cutout=None) -> dict:
    """plan["sheet_prompts"]: made once, before the reference, saved in plan.json. `cutout(photo, out) -> Path` removes
    a photo's background (ComfyUI, comfy.remove_background)."""
    if plan.get("sheet_prompts"):
        return plan["sheet_prompts"]
    contract = from_spec(plan.get("spec"))
    if contract is None and cutout is not None and plan.get("photos"):
        work = folder / "photo_cutouts"
        work.mkdir(parents=True, exist_ok=True)
        figures = []
        for i, photo in enumerate(plan["photos"][:3]):
            try:
                figures.append(cutout(Path(photo), work / f"{i}.png"))
            except Exception as e:   # a photo that cannot be cut: the others decide
                print(f"  contract: photo {i} skipped ({type(e).__name__})", flush=True)
        if figures:
            contract = from_figures(plan, figures)
    if contract is None:
        return {}
    plan["sheet_prompts"] = contract
    path = folder / "plan.json"
    if path.exists():
        path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    return contract


def for_character(plan: dict, reference_rgba: Path, use_llm: bool = False) -> dict:
    shares = colour_shares(reference_rgba)
    bands = band_colours(reference_rgba)
    accents = accent_colours(shares, bands)
    base = deterministic(shares, bands, plan.get('spec'))
    result = {"colours": {k: round(v, 3) for k, v in shares.items()}, "bands": bands, "source": "measured"}
    description = character_spec.describe_character(plan["spec"], plan.get("base_description", ""), plan["nonhuman"]) \
        if plan.get("spec") else plan.get("base_description", "")
    if use_llm and accents:
        try:
            import llm_flavor
            raw = llm_flavor._parse_json_response(llm_flavor._chat_safe(_prompt(description, shares, bands), temperature=0.2))
            checked = _valid(raw, accents, bands)
            if checked:
                never = list(dict.fromkeys(checked["never"] + base["never"]))   # the measured rule never loses a leak
                result.update(wear=checked["wear"], accents=checked["accents"], never=never, source="llm+measured")
                return result
            print("  sheet_prompts: the LLM answer failed validation, using the measured rule", flush=True)
        except Exception as e:   # Ollama down, bad JSON
            print(f"  sheet_prompts: LLM unavailable ({type(e).__name__}), using the measured rule", flush=True)
    result.update(wear=base["wear"], accents=[{"colour": a, "item": "a small detail"} for a in accents], never=base["never"],
                  source="measured", paint=paint_of_bands(bands, plan.get("spec")))
    return result


def positive(sp: dict) -> str:
    """The words added to the character description of the sheet prompt."""
    accent = "; ".join(f"the {a['colour']} is only {a['item']}" for a in sp.get("accents", [])
                       if a["item"] != "a small detail")
    return " ".join(x for x in (sp.get("wear", ""), (accent + ".") if accent else "") if x)   # the LLM names the items


def negative(sp: dict) -> str:
    return ", ".join(sp.get("never", []))


def main() -> None:
    slug = sys.argv[1]
    folder = HERE / "characters" / slug
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    if "--photos" in sys.argv:   # the contract as the pipeline makes it: from photos / the passport, before the reference
        import comfy
        plan.pop("sheet_prompts", None)
        comfy.ensure_server()
        sp = ensure(plan, folder, cutout=comfy.remove_background)
    else:
        sp = for_character(plan, folder / "reference_rgba.png", use_llm="--llm" in sys.argv)
    plan["sheet_prompts"] = sp
    (folder / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(sp, ensure_ascii=False, indent=1))
    print("POSITIVE:", positive(sp))
    print("NEGATIVE:", negative(sp))


if __name__ == "__main__":
    main()
