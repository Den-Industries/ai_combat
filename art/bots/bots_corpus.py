"""The corpus of the bots (prompts.json, negative_prompt.txt) from the designs of bots_design.py.

    python bots_corpus.py            # the portraits of every bot with a design
    python bots_corpus.py --poses    # also the six poses (idle, cast, attack, hit, victory, defeat), drawn later FROM the portrait

The character is described by its design (what the band really looks like and means), the ninja cliches of Naruto are forbidden in both the
words and the negative prompt, and ONE person is asked for in every sentence that can ask for it.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DESIGN = HERE / "design"

STYLE = ("clean anime illustration, cel shading, crisp line art, rich colours, dramatic lighting, a modern original ninja character design")
NOT_NARUTO = "an original character, not Naruto, not Kakashi and not any other known anime character"
NEGATIVE = ("Naruto, Kakashi, a known anime character, "
            "second person, two people, group, crowd, clone, twin, mirrored copy, extra head, extra arms, third arm, extra hands, extra legs, "
            "missing hand, missing fist, fused fingers, deformed hands, bad anatomy, lowres, blurry, watermark, text, logo, signature, "
            "jpeg artifacts, nsfw, realistic photo, 3d render, cropped, out of frame, ghost, zombie, demon, monster, companion, "
            "text, letters, words, writing, captions, typography, text on clothes, text on the instrument, banner with text, logo with letters")

POSES = {
    "idle": ("standing in a relaxed ready fighting stance, weight on the back leg, hands raised in a loose guard, looking at the opponent",
             "full body in side profile, the whole body and the face turned toward the RIGHT side of the picture"),
    "cast": ("performing a special technique: one arm stretched forward with an open hand, the band's motif swirling as a small effect around "
             "that hand, the other arm drawn back, legs braced wide", "full body in side profile, the whole body and the face turned toward the RIGHT side of the picture"),
    "attack": ("a lunging attack: the front arm and a clearly visible clenched FIST stretched far forward at shoulder height, the back arm pulled "
               "back, deep stance", "full body in side profile, the whole body and the face turned toward the RIGHT side of the picture"),
    "hit": ("knocked backward by a heavy blow to the chest: the whole body thrown backward and off balance, the back strongly arched, the torso "
            "leaning far back, the head thrown back with the face twisted in pain and the mouth open, both arms flung out and back, both feet almost "
            "leaving the ground. It is NOT a standing pose and NOT a guard", "full body in side profile, the whole body and the face turned toward the RIGHT side of the picture"),
    "victory": ("a triumphant victory pose: one fist raised high in the air, the other hand on the hip, chest out, a confident smile",
                "full body, three-quarter view, the body and the face turned toward the RIGHT side of the picture"),
    "defeat": ("defeated, kneeling on both knees on the ground with the torso bent forward and the head bowed, both hands pressed on the ground, "
               "exhausted, the whole body low and compact, nobody else in the picture", "full body in side profile, the whole body and the face turned toward the RIGHT side of the picture"),
}


BACKGROUNDS = ("bright green", "magenta", "cyan blue")   # the flat colour a sprite is drawn on before the cut: the one the character does NOT wear


def sprite_background(desc: str) -> str:
    """A hand or a fist the colour of the background (white bandages and gloves on light grey, a green sleeve on green) is eaten by the cut;
    the character gets the first backdrop whose colour words do not occur in its design."""
    text = desc.lower()
    for name in BACKGROUNDS:
        if not any(word in text for word in name.split() if word != "bright"):
            return name
    return BACKGROUNDS[0]


INSTRUMENTS = ("accordion", "keytar", "bagpipe", "banjo", "harp", "cymbal", "tambourine", "saxophone", "trumpet", "katana", "sword", "blade", "shuriken", "kunai", "staff", "weapon", "scabbard", "hilt", "nunchaku", "guitar", "bass", "drum", "microphone", "keyboard", "fiddle", "violin", "piano", "synth", "instrument", "stick", "lute", "horse-head", "morin")


def without_instruments(text: str) -> str:
    """A portrait has no hands and no instruments (the standard bust): the clauses of the design that name one are left out of it."""
    parts = [p for p in text.replace(" and ", ", ").split(",") if not any(w in p.lower() for w in INSTRUMENTS)]
    return ", ".join(p.strip() for p in parts)


def logo_patch(d: dict) -> str:
    logo = (d.get("logo") or "").strip()
    return "" if not logo or logo.lower().startswith("none") else f"a small patch on the shoulder shaped like {logo} (a shape only, no letters)"


def describe(d: dict, props: bool = True) -> str:
    sign = d.get("signature") or ""
    clean = (lambda x: x) if props else without_instruments
    if not props and any(w in sign.lower() for w in INSTRUMENTS):
        sign = ""   # the portrait shows no instrument: the sentence about it would put one into the picture
    parts = [f"the most recognisable trait of the band, clearly visible: {sign}" if sign else "", d["face_hair"],
             f"wearing {clean(d['outfit'])}", f"carrying {d['props']}" if props and d.get("props") else "",
             f"colour palette: {d['palette']}" if d.get("palette") else "", logo_patch(d),
             f"an abstract emblem on the clothes: {clean(d['motif'])} (an emblem or an object, never a person, a ghost or a silhouette)" if d.get("motif") else ""]
    return "; ".join(p for p in parts if p)


def load_reseed() -> dict:
    """{"b021/attack": 1, ...}: a picture of the corpus that is drawn with another seed (the user did not like the first one)."""
    path = HERE / "reseed.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    bots = json.loads((HERE / "bots.json").read_text(encoding="utf-8"))
    jobs, listed = [], []
    reseed = load_reseed()
    for entry in bots:
        path = DESIGN / f"{entry['id']}.json"
        if not path.exists():
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        desc = describe(d, props=False)   # the description the poses are drawn from: no instrument, no prop
        listed.append({"id": entry["id"], "name": f"{entry.get('en', entry['group'])} ninja", "group": entry["group"], "seed": entry["seed"], "desc": desc})
        name = entry.get("en", entry["group"])
        name = entry.get("en", entry["group"])
        portrait = (f"Ninja, shinobi. A single original character, a NINJA in anime style inspired by the band {name}, dressed in a shinobi outfit (a wrapped ninja suit with a crossed collar, a wide sash) restyled in the look of the band: {describe(d, props=False)}. {NOT_NARUTO}. "
                    f"The same standard portrait for every character, an extreme close-up of the head and shoulders only: facing the viewer, the head "
                    f"straight, the shoulders squared, a calm confident expression, centred, a tight close-up where the face and the shoulders fill the "
                    f"picture and the head takes a third of the height, no hands, no instruments, no text, no letters or writing anywhere. {STYLE}. "
                    f"A ninja character design. Plain flat light grey background. Only ONE person in the picture.")
        masked = any(w in " ".join(str(d.get(k, "")) for k in ("band_look", "signature", "face_hair")).lower() for w in ("mask", "helmet", "paint", "makeup", "cowl", "hood"))
        face_neg = "" if masked else ", face mask, mask over the mouth, covered mouth, cloth over the nose, scarf over the face"
        text = " ".join(str(d.get(k, "")) for k in ("face_hair", "outfit", "signature")).lower()
        if any(w in text for w in (" cap", " hat", "beanie", "baseball")):   # hair does not grow through a cap
            face_neg += ", hair sticking out of the cap, hair poking through the hat, hair coming out of the cap"
        jobs.append({"id": f"{entry['id']}/portrait", "neg": face_neg, "out": f"bots/{entry['id']}/portrait.png", "size": [1024, 1024], "post": "portrait",
                     "seed": entry["seed"], "prompt": portrait, "transparent": False, "bg": "light grey"})
        if "--poses" in sys.argv:
            for k, (pose, view) in enumerate(POSES.items(), 1):
                back = sprite_background(desc)
                bare = describe(d, props=False)   # no instrument and no prop: the bots are humanised bands, a guitar in the hand says nothing
                text = (f"Ninja, shinobi. {bare}. {NOT_NARUTO}. {pose}. {view}. The hands are empty and bare: no guitar, no musical instrument, no microphone, "
                        f"nothing held in the hands. {STYLE}. Plain flat {back} background, no shadow. Only ONE person in the picture, no text, no letters, no writing anywhere.")
                jobs.append({"id": f"{entry['id']}/{k and list(POSES)[k - 1]}", "out": f"bots/{entry['id']}/{list(POSES)[k - 1]}.png",
                             "size": [832, 1216], "post": "sprite", "seed": entry["seed"] + k + 7 * reseed.get(f"{entry['id']}/{list(POSES)[k - 1]}", 0), "prompt": text, "transparent": True,
                             "bg": back, **({"max_height": 0.40} if list(POSES)[k - 1] == "defeat" else {})})
    corpus = {"style": {"prefix": STYLE, "negative": NEGATIVE}, "bots": listed, "jobs": jobs}
    (HERE / "prompts.json").write_text(json.dumps(corpus, indent=2, ensure_ascii=False), encoding="utf-8")
    (HERE / "negative_prompt.txt").write_text(NEGATIVE + "\n", encoding="utf-8")
    print(f"{len(listed)} bots, {len(jobs)} pictures", flush=True)


if __name__ == "__main__":
    main()
