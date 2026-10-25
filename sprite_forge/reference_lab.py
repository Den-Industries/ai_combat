"""How the REFERENCE of a character is drawn (it is the source of every view, every bent frame and idle): the look of the picture.

    python reference_lab.py <slug> [T0,T1,...]     -> characters/<slug>/reference_lab/<variant>.png and contact.png

Variants: steps, CFG, the strength of the pixel-art LoRA, the style words. History (pikachu, gorilla, iron man): a weaker depth control
(0.5, no painted init) makes the picture free but loses the stance (a gorilla portrait, an iron man crowd): the stance and its init stay.
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import body_depth
import comfy
import forge
import poses
import sdxl
import sheet_prompts

VARIANTS = {   # OpenPose strength of the stance (0: none), steps, strength of the pixel-art LoRA, weight of the photos, the anatomy words
    "T0": dict(pose=0.0, steps=14, lora=0.4, ref=0.8, words=False),     # the reference until 2026-10-13
    "T1": dict(pose=0.6, steps=14, lora=0.4, ref=0.8, words=True),
    "T2": dict(pose=0.6, steps=28, lora=0.4, ref=0.8, words=True),
    "T3": dict(pose=0.6, steps=28, lora=0.4, ref=0.6, words=True),     # the pipeline since 2026-10-13: two legs in all four, no stray arm of the armour
    "T4": dict(pose=0.8, steps=28, lora=0.6, ref=0.6, words=True),
    # a creature (a mouse, not a man in a jacket): the colour words say a bare body of one colour with marks, the painted init is left out
    # (a flat one-colour init gave a blob without a face), the photos weigh more
    "C1": dict(pose=0.6, steps=28, lora=0.4, ref=0.6, words=True, creature=True, guide=False),
    "C2": dict(pose=0.6, steps=28, lora=0.4, ref=0.9, words=True, creature=True, guide=False),
    "C3": dict(pose=0.45, steps=28, lora=0.4, ref=0.9, words=True, creature=True, guide=False),
    # the look: C2/C3 are recognisable but ugly (a pixel mush, fists at the face). A cute friendly mascot, a relaxed stance, less pixel-art LoRA
    "D1": dict(pose=0.0, depth=0.7, steps=28, lora=0.4, ref=0.9, words=True, creature=True, guide=False, cute=True),
    "D2": dict(pose=0.0, depth=0.5, steps=28, lora=0.0, ref=1.0, words=True, creature=True, guide=False, cute=True),
    "D3": dict(pose=0.3, depth=0.8, steps=28, lora=0.2, ref=0.9, words=True, creature=True, guide=False, cute=True),
    "D4": dict(pose=0.45, depth=0.99, steps=28, lora=0.0, ref=0.9, words=True, creature=True, guide=False, cute=True),
    "D5": dict(pose=0.0, depth=0.99, steps=28, lora=0.4, ref=0.9, words=True, creature=True, guide=False, cute=True),
    "D6": dict(pose=0.0, depth=0.4, steps=36, lora=0.0, ref=1.2, words=True, creature=True, guide=False, cute=True),
}
VARIANTS.update({   # the stance itself: a boxer's guard (fists at the chin) is what turns a mouse into a man with a hand over the mouth
    "E1": dict(pose=0.9, depth=0.99, steps=28, lora=0.4, ref=0.9, words=True, creature=True, guide=False, cute=True, stance="relaxed"),
    "E2": dict(pose=0.9, depth=0.99, steps=28, lora=0.0, ref=0.9, words=True, creature=True, guide=False, cute=True, stance="relaxed"),
    "E3": dict(pose=0.9, depth=0.99, steps=28, lora=0.4, ref=0.9, words=True, creature=True, guide=False, cute=True, stance="open"),
    "E4": dict(pose=0.9, depth=0.99, steps=28, lora=0.0, ref=0.9, words=True, creature=True, guide=False, cute=True, stance="open"),
    "E5": dict(pose=1.0, depth=0.8, steps=28, lora=0.0, ref=1.1, words=True, creature=True, guide=False, cute=True, stance="relaxed"),
    "E6": dict(pose=1.0, depth=0.99, steps=28, lora=0.0, ref=0.9, words=True, creature=True, guide=False, cute=True),
})
STANCES = {"relaxed": dict(torso=178, head=140, lead_arm=(12, 30), rear_arm=(352, 8), lead_leg=(14, 4), rear_leg=(346, 356)),
           "open": dict(torso=178, head=140, lead_arm=(50, 80), rear_arm=(335, 300), lead_leg=(16, 4), rear_leg=(344, 356))}
CUTE = ("A cute friendly mascot character with big round eyes and a smiling face, soft rounded shapes, standing relaxed and upright with the arms "
        "at the sides, pleasant and charming, anime game art. ")
CUTE_NEGATIVE = "scary, creepy, ugly, horror, deformed face, distorted, realistic, fists at the face, hand covering the mouth, mush, blurry"
CREATURE = "A furry {body} creature with a bare body and {marks}: no clothes, no shoes, no belt, no tie, no scarf, no hat, no jacket."


BODY, MARKS = "yellow", "black ear tips and a black tail tip"   # read from the photos of the character under test (a lab: typed by hand)


def main() -> None:
    slug = sys.argv[1]
    keys = sys.argv[2].split(",") if len(sys.argv) > 2 else list(VARIANTS)
    plan = forge.portable(json.loads((forge.CHARACTERS_DIR / slug / "plan.json").read_text(encoding="utf-8")))
    ch = forge.Character(slug, plan)
    inputs = ch.reference_inputs()
    out = ch.dir / "reference_lab"
    out.mkdir(exist_ok=True)
    for key in keys:
        v = VARIANTS[key]
        dest = out / f"{key}.png"
        if dest.exists():
            continue
        prompt = inputs["prompt"] if v["words"] else inputs["prompt"].replace(forge.REFERENCE_WORDS + " ", "")
        if v.get("cute"):
            prompt = CUTE + prompt
        if v.get("creature"):   # the words of the clothes contract are replaced by the words of a bare body (the look of the photos: colour of the body and marks)
            wear = (inputs["passport"] or {}).get("wear") or ""
            prompt = prompt.replace(wear, CREATURE.format(body=BODY, marks=MARKS)) if wear else prompt
        raw = out / f"_{key}_raw.png"
        depth, skeleton = inputs["depth"], inputs["skeleton"]
        if v.get("stance"):   # another stance than the fighting one: its depth map and its skeleton
            pts = poses.side_pose(**STANCES[v["stance"]])
            depth = body_depth.render_body_depth(pts, out / f"_{key}_depth.png", forge.IMAGE, 1.0, 0.008)
            skeleton = poses.render_skeleton(pts, out / f"_{key}_skeleton.png", forge.IMAGE)
        controls = [(depth, sdxl.DEPTH, v.get("depth", 0.99))] + ([(skeleton, sdxl.OPENPOSE, v["pose"])] if v["pose"] else [])
        comfy.resilient(sdxl.render, prompt, ch.seed + 1, raw, forge.IMAGE, forge.IMAGE, references=inputs["photos"] or None, ref_weight=v["ref"],
                        controls=controls, loras=[(sdxl.PIXEL, v["lora"])] if v["lora"] else [], init_image=inputs["guide"] if v.get("guide", True) else None,
                        denoise=forge.GUIDE_DENOISE, steps=v["steps"],
                        extra_negative=((sheet_prompts.negative(inputs["passport"]) if inputs["passport"] else "") + (", " + CUTE_NEGATIVE if v.get("cute") else "")
                                        + (", clothes, vest, jacket, shirt, scarf, belt, shoes, boots, hat" if v.get("creature") else "")))
        comfy.resilient(comfy.remove_background, raw, dest)
        raw.unlink()
        print(key, flush=True)
    tile = 360
    sheet = Image.new("RGB", (tile * len(keys), tile + 16), (24, 24, 30))
    d = ImageDraw.Draw(sheet)
    for c, key in enumerate(keys):
        d.text((c * tile + 4, 2), f"{key} {VARIANTS[key]}", fill=(255, 176, 32))
        im = Image.open(out / f"{key}.png").convert("RGBA")
        bg = Image.new("RGBA", im.size, (120, 120, 128, 255))
        bg.alpha_composite(im)
        sheet.paste(bg.convert("RGB").resize((tile, tile), Image.LANCZOS), (c * tile, 16))
    sheet.save(out / "contact.png")
    print("saved", out / "contact.png", flush=True)


if __name__ == "__main__":
    main()
