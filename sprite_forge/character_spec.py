"""Built-in prompt improvement: one concrete visual design sheet per character.

A free-text prompt ("Русский алкоголик в шапке ушанке") says almost nothing the
image model can use - no age, no face, no garment colors - so every stage
filled the gaps differently: a woman-looking portrait, a bare head, trousers
that change color from frame to frame. The spec fixes that once:

  1. the local LLM writes a concrete design (gender, age, face, hair, headwear,
     garments with colors, accessories) from the description and the
     Wikipedia background;
  2. the code checks it against what is known for certain (explicit gender in
     the text, named garments, monochrome, non-human) and repairs it;
  3. it is composed into plain-language text (Klein is prompted in sentences, not in
     weighted tags) that the reference and every pose prompt carry;
  4. once the reference image exists, its garment colors are MEASURED, and every later
     image is checked against them (color_drift).

Two modes. A character with real reference images (a real person, a franchise
character) is "grounded": its look comes from those images and from the
Wikipedia facts, and the 7B model's own idea of it is not trusted (asked for
Iron Man's costume it says "suit jacket", for Trump "bald, t-shirt"), so the
spec only fixes what is knowable - gender, age, the items the user named. An
invented character ("Russian alcoholic in a fur hat") has nothing else to draw
from, so there the LLM designs the whole sheet. A non-human never gets clothes
unless the user named them (a gorilla was given a tank top and sneakers).
"""
import colorsys
import re
from pathlib import Path

import numpy as np
from scipy import ndimage
from PIL import Image

import llm_flavor
import sprites

MAX_FIELD_WORDS = 8

# Linguistic categories (not characters): which nouns are headwear, so a named
# garment can be filed under the right slot.
HEADWEAR_NOUNS = {"hat", "cap", "helmet", "hood", "beanie", "ushanka", "crown", "headband", "bandana",
                  "turban", "beret", "fedora", "mask", "visor", "headdress", "tiara", "bonnet"}

_AGE_PATTERN = re.compile(r"\b(young|teen\w*|middle-aged|elderly|old|aged|mature|adult|ageless)\b", re.IGNORECASE)
_MALE_CUE = re.compile(r"\b(male|man|men|boy|he|his|him|guy|gentleman|king|father)\b", re.IGNORECASE)
_FEMALE_CUE = re.compile(r"\b(female|woman|women|girl|she|her|hers|lady|queen|mother)\b", re.IGNORECASE)
_NONE_WORDS = {"", "none", "n/a", "no", "nothing", "bare", "null"}

SPEC_KEYS = ("gender", "age", "build", "face", "hair", "headwear", "top_color", "top_item", "bottom_color",
             "bottom_item", "footwear_color", "footwear_item", "skin_or_fur", "accessories")


# ------------------------------------------------------------------ LLM step
def generate_spec(description: str, context: str | None, nonhuman: bool, monochrome: bool,
                  named_items: list[str], grounded: bool = False) -> dict:
    """LLM design sheet (invented characters only), then repaired by validate_spec.
    `description` is the English description (translated, enriched)."""
    if grounded:
        return validate_spec({}, description, context, nonhuman, monochrome, named_items, grounded=True)
    prompt = (
        f"{llm_flavor._context_block(context)}Character description: {description}\n"
        f"{'This character is not a human (an animal, creature or mascot).' if nonhuman else 'This character is a human.'}\n\n"
        f"Write a concrete visual design sheet for a 2D fighting-game sprite of this character. "
        f"Stay faithful to the description and to the background facts; anything the description "
        f"names (garments, accessories, species, gender) must appear. Use only plain, common English "
        f"words (describe a rare or foreign item by how it looks), at most 8 words per field. Give "
        f"every garment a specific color. Write \"none\" for a field that does not apply.\n\n"
        f"Reply as strict JSON with exactly these keys:\n"
        f'  "gender": "male", "female" or "none" (none for a creature without a clear sex)\n'
        f'  "age": the apparent age group (young, adult, middle-aged, elderly)\n'
        f'  "build": body build\n'
        f'  "face": face shape and expression, including beard or mustache if any\n'
        f'  "hair": hair style and color (or the fur/mane for a creature)\n'
        f'  "headwear": what is worn on the head, with its shape and details\n'
        f'  "top_color": color of the upper garment\n'
        f'  "top_item": the upper garment\n'
        f'  "bottom_color": color of the lower garment\n'
        f'  "bottom_item": the lower garment\n'
        f'  "footwear_color": color of the footwear\n'
        f'  "footwear_item": the footwear\n'
        f'  "skin_or_fur": skin tone for a human, fur/skin color and texture for a creature\n'
        f'  "accessories": a JSON list of at most 2 short phrases (glasses, weapon, bag...)\n'
        f"Output ONLY the JSON object, nothing else, no markdown fence."
    )
    last_error = None
    for _ in range(3):
        try:
            raw = llm_flavor._parse_json_response(llm_flavor._chat_safe(prompt, temperature=0.4))
            if isinstance(raw, dict):
                return validate_spec(raw, description, context, nonhuman, monochrome, named_items, grounded)
        except Exception as e:  # malformed JSON from the 7B model: ask again
            last_error = e
    print(f"  spec generation failed ({last_error}); using a minimal spec")
    return validate_spec({}, description, context, nonhuman, monochrome, named_items, grounded)


# ------------------------------------------------------------ deterministic repair
def detect_gender(description: str, context: str | None) -> str | None:
    """What the text itself says: an explicit word in the description wins; else
    the pronouns of the background text, when they clearly lean one way."""
    male, female = len(_MALE_CUE.findall(description)), len(_FEMALE_CUE.findall(description))
    if male != female:
        return "male" if male > female else "female"
    if context:
        male, female = len(_MALE_CUE.findall(context)), len(_FEMALE_CUE.findall(context))
        if male + female >= 2 and max(male, female) >= 2 * min(male, female) + (1 if min(male, female) else 0):
            return "male" if male > female else "female"
    return None


def _clean(value, limit: int = MAX_FIELD_WORDS) -> str:
    if isinstance(value, (list, tuple)):
        value = ", ".join(str(v) for v in value)
    text = re.sub(r"[()\[\]{}:]", " ", str(value or ""))   # prompt-weight syntax must not come from the LLM
    text = re.sub(r"\s+", " ", text).strip(" .\"'")
    # "none, balding" -> "balding": a none-word between commas is noise, not content
    text = ", ".join(piece.strip() for piece in text.split(",") if piece.strip().lower() not in _NONE_WORDS)
    if not text or not text.isascii():
        return ""
    return " ".join(text.split()[:limit])


def _strip_colors(text: str) -> str:
    return re.sub(r"\s+", " ", llm_flavor._COLOR_WORDS.sub("", text)).strip(" ,")


def validate_spec(raw: dict, description: str, context: str | None, nonhuman: bool, monochrome: bool,
                  named_items: list[str], grounded: bool = False, guess_gender=None) -> dict:
    """`guess_gender(description)` is only consulted when nothing in the text says which
    gender the character is (default: the LLM; tests pass a stub)."""
    spec = {k: _clean(raw.get(k)) for k in SPEC_KEYS if k != "accessories"}
    spec["mode"] = "grounded" if grounded else "designed"
    accessories = raw.get("accessories") or []
    if isinstance(accessories, str):
        accessories = [accessories]
    spec["accessories"] = [a for a in (_clean(x) for x in accessories) if a][:3]

    # gender: what the text says beats what the LLM guessed; creatures stay sexless unless the text says so
    cue = detect_gender(description, context)
    if cue:
        spec["gender"] = cue
    elif nonhuman:
        spec["gender"] = "none"
    elif spec["gender"] not in ("male", "female"):
        spec["gender"] = (guess_gender or llm_flavor.classify_voice_gender)(description)

    if nonhuman:   # no clothes, no invented accessories: only what the user named (added below)
        for key in ("headwear", "top_color", "top_item", "bottom_color", "bottom_item", "footwear_color",
                    "footwear_item"):
            spec[key] = ""
        spec["accessories"] = []

    age = _AGE_PATTERN.search(spec["age"])
    spec["age"] = age.group(1).lower() if age else ("" if nonhuman else "adult")

    # every garment/accessory the user named must be on the sheet. A named piece of headwear
    # REPLACES the LLM's version of it (asked to add "shape and details" it turned a fur hat
    # into a wide-brimmed one) - the user's own word is the ground truth - and keeps only the
    # color the LLM gave it.
    sheet_text = " ".join(str(v) for v in spec.values()).lower()
    headwear_named = False
    for item in named_items:
        words = re.findall(r"[a-z]+", item.lower())
        if not words:
            continue
        if any(w in HEADWEAR_NOUNS for w in words):
            if not headwear_named:
                color = llm_flavor._COLOR_WORDS.search(spec["headwear"])
                spec["headwear"] = (f"{color.group(0).lower()} {item}"
                                    if color and not llm_flavor._COLOR_WORDS.search(item) else item)
                sheet_text += " " + spec["headwear"].lower()
                headwear_named = True
            continue
        if any(w in sheet_text for w in words):
            continue
        spec["accessories"] = (spec["accessories"] + [item])[:3]
        sheet_text += " " + item.lower()

    if monochrome:   # the whole character is black-and-white: no color words anywhere
        for key in ("top_color", "bottom_color", "footwear_color"):
            spec[key] = "gray"
        for key in ("hair", "headwear", "skin_or_fur", "top_item", "bottom_item", "footwear_item", "face", "build"):
            spec[key] = _strip_colors(spec[key])
        spec["accessories"] = [_strip_colors(a) for a in spec["accessories"]]
    return spec


# --------------------------------------------------------------- composition
def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def _with_article(phrase: str) -> str:
    """"a brown coat", "an old hat", but "dark brown boots" (a plural has none)."""
    last = phrase.split()[-1] if phrase.split() else ""
    plural = last.endswith("s") and not last.endswith("ss")
    return phrase if plural else f"{_article(phrase)} {phrase}"


def describe_character(spec: dict, base_description: str, nonhuman: bool) -> str:
    """The character in plain sentences, for the reference prompt and the identity clause of every
    pose prompt. A known character (grounded spec) is mostly its name and photos; an invented one
    gets its whole design here. Labelled short sentences: the spec fields are fragments ("round,
    weathered", "short gray hair") that do not survive being strung into one long sentence."""
    parts = [b for b in [base_description.strip().rstrip(".")] if b]
    if not nonhuman:
        who = {"male": "man", "female": "woman"}.get(spec.get("gender"), "person")
        age = spec.get("age") or "adult"
        build = f" of {spec['build']} build" if spec.get("build") and " " not in spec["build"] else ""
        parts.append(f"The character is {_article(age)} {age} {who}{build}")
        if spec.get("build") and not build:
            parts.append(f"Build: {spec['build']}")
        labelled = (("Face", spec.get("face")), ("Hair", spec.get("hair")), ("Skin", spec.get("skin_or_fur")))
    else:
        labelled = (("Body", spec.get("build")), ("Face", spec.get("face")), ("Fur or hair", spec.get("hair")),
                    ("Skin or fur", spec.get("skin_or_fur")))
    parts += [f"{label}: {value}" for label, value in labelled if value]
    clothes = [f"{spec.get(c, '')} {spec[i]}".strip() for c, i in (
        ("top_color", "top_item"), ("bottom_color", "bottom_item"), ("footwear_color", "footwear_item")) if spec.get(i)]
    wearing = [_with_article(x) for x in ([spec["headwear"]] if spec.get("headwear") else []) + clothes]
    if wearing:
        parts.append("Wearing " + ", ".join(wearing))
    if spec.get("accessories"):
        parts.append("With " + ", ".join(spec["accessories"]))
    return ". ".join(parts) + "."


# --------------------------------------------------- measuring the real colors
_BANDS = {"headwear": (0.0, 0.13), "top": (0.20, 0.50), "bottom": (0.52, 0.84), "footwear": (0.89, 1.0)}
MIN_BAND_PIXELS = 120


def _hsv_arrays(rgb: np.ndarray):
    r, g, b = (rgb[:, i].astype(float) / 255 for i in range(3))
    mx, mn = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    delta = np.maximum(mx - mn, 1e-9)
    hue = np.where(mx == r, ((g - b) / delta) % 6, np.where(mx == g, (b - r) / delta + 2, (r - g) / delta + 4)) * 60
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-9), 0)
    return hue, sat, mx


def _skin_like(rgb: np.ndarray) -> np.ndarray:
    hue, sat, val = _hsv_arrays(rgb)
    return (hue <= 50) & (sat >= 0.2) & (sat <= 0.65) & (val >= 0.35)


DARK_VALUE = 0.16        # outlines and deep shadows
DARK_GARMENT_SHARE = 0.7  # a band this dark really is a black garment


def _dominant_color(px: np.ndarray) -> tuple[int, int, int] | None:
    """The garment color of a band's pixels. Outline and shadow pixels are the
    biggest single color of nearly every sprite, so they are set aside first (unless
    the band is mostly that dark: then the garment IS black); what is left is binned
    by hue family and lightness, and the fullest bin is averaged."""
    hue, sat, val = _hsv_arrays(px)
    dark = val < DARK_VALUE
    if dark.mean() > DARK_GARMENT_SHARE:
        return (20, 20, 20)
    px, hue, sat, val = px[~dark], hue[~dark], sat[~dark], val[~dark]
    if len(px) < MIN_BAND_PIXELS // 2:
        return None
    family = np.where(sat < 0.15, -1, (hue // 30).astype(int))
    lightness = np.digitize(val, [0.45, 0.75])
    key = (family + 1) * 3 + lightness
    best = np.bincount(key).argmax()
    return tuple(int(c) for c in px[key == best].mean(axis=0))


def measure_band_rgb(figure_path: Path) -> dict[str, tuple[int, int, int]]:
    """Dominant RGB per body band of a background-free figure (the largest blob only,
    skin-like pixels excluded for the torso/legs). A band without enough garment
    pixels is left out."""
    arr = np.array(Image.open(figure_path).convert("RGBA"))
    mask = arr[:, :, 3] >= sprites.ALPHA_KEEP
    if not mask.any():
        return {}
    labeled, count = ndimage.label(mask, structure=np.ones((3, 3)))
    if count > 1:
        sizes = np.asarray(ndimage.sum(mask, labeled, index=range(1, count + 1)))
        mask = labeled == (int(sizes.argmax()) + 1)   # sparks, beams and debris are not the body
    ys, xs = np.where(mask)
    top, height = ys.min(), ys.max() - ys.min() + 1
    found = {}
    for band, (lo, hi) in _BANDS.items():
        rows = np.zeros_like(mask)
        rows[int(top + lo * height):int(top + hi * height) + 1, :] = True
        px = arr[mask & rows][:, :3]
        if band in ("top", "bottom") and len(px):
            px = px[~_skin_like(px)]
        if len(px) < MIN_BAND_PIXELS:
            continue
        color = _dominant_color(px)
        if color is not None:
            found[band] = color
    return found


def measure_garment_colors(figure_path: Path) -> dict[str, str]:
    """Color NAME per body band of the reference figure; a band that could not be
    measured is left out - the LLM's guess stays."""
    return {band: sprites.describe_color(rgb) for band, rgb in measure_band_rgb(figure_path).items()}


def _colors_differ(a: tuple[int, int, int], b: tuple[int, int, int]) -> bool:
    """A clear contradiction, not a shade difference: different hue families, a much
    more (or less) saturated version of the same hue - Trump's charcoal suit came out
    as a bright navy one in the special moves - a chromatic color against a neutral
    one, or black against light."""
    ha, sa, va = colorsys.rgb_to_hsv(*(c / 255 for c in a))
    hb, sb, vb = colorsys.rgb_to_hsv(*(c / 255 for c in b))
    if sa >= 0.3 and sb >= 0.3 and va > 0.2 and vb > 0.2:
        dh = min(abs(ha - hb), 1 - abs(ha - hb)) * 360
        return dh > COLOR_DRIFT_HUE_DEGREES or abs(sa - sb) > COLOR_DRIFT_SATURATION
    if (sa >= 0.45 and sb < 0.2) or (sb >= 0.45 and sa < 0.2):
        return True
    if va > 0.2 and vb > 0.2 and abs(sa - sb) > COLOR_DRIFT_SATURATION:
        return True
    return abs(va - vb) > 0.45


COLOR_DRIFT_HUE_DEGREES = 55
COLOR_DRIFT_SATURATION = 0.3


def color_drift(expected: dict[str, tuple[int, int, int]], image_path: Path) -> list[str]:
    """Garment bands whose color contradicts the reference's (the trousers that were
    teal in the reference and came out orange in a special move, an ushanka that came
    out as a head of yellow hair)."""
    got = measure_band_rgb(image_path)
    return [f"{band} color drifted" for band in ("headwear", "top", "bottom")
            if band in expected and band in got and _colors_differ(tuple(expected[band]), got[band])]
