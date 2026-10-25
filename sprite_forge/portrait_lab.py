"""How a portrait is drawn: the head must fill the picture. The same portrait with different views of the reference, words and negatives.

    python portrait_lab.py <slug> [Q0,Q1,...]     -> characters/<slug>/portrait_lab/<variant>.png and contact.png
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import comfy
import forge
import sdxl
import sheet_prompts

CLOSE = ("A close-up portrait of the face: the head fills most of the picture, the face large and clear, only the neck and the top of the "
         "shoulders below it, facing the viewer, slightly turned to the right.")
NOT_BODY = "full body, legs, standing figure, wide shot, hands, small head, far away"
VARIANTS = {   # views of the reference, weight, words, extra negative, cfg
    "Q0": dict(views=("head", "upper", "full"), ref=1.0, words=None, negative="", cfg=5.0),                     # the pipeline until now
    "Q1": dict(views=("head", "upper"), ref=1.0, words=CLOSE, negative=NOT_BODY, cfg=5.0),
    "Q2": dict(views=("head",), ref=1.0, words=CLOSE, negative=NOT_BODY, cfg=5.0),
    "Q3": dict(views=("head",), ref=0.9, words=CLOSE, negative=NOT_BODY, cfg=6.5),
}


def main() -> None:
    slug = sys.argv[1]
    keys = sys.argv[2].split(",") if len(sys.argv) > 2 else list(VARIANTS)
    plan = forge.portable(json.loads((forge.CHARACTERS_DIR / slug / "plan.json").read_text(encoding="utf-8")))
    ch = forge.Character(slug, plan)
    out = ch.dir / "portrait_lab"
    out.mkdir(exist_ok=True)
    for key in keys:
        v = VARIANTS[key]
        dest = out / f"{key}.png"
        if dest.exists():
            continue
        words = v["words"] or ("A close-up portrait: the head and shoulders only, facing the viewer, slightly turned to the right.")
        prompt = (f"{ch.context.identity} {sheet_prompts.positive(ch.colour_contract)} {words} 16-bit pixel art with clean sharp outlines. "
                  f"Plain flat light gray background.")
        raw = out / f"_{key}.png"
        comfy.resilient(sdxl.render, prompt, ch.seed + 77, raw, forge.IMAGE, forge.IMAGE, references=[str(p) for p in ch.views(v["views"])],
                        ref_weight=v["ref"], loras=forge.STYLE_LORAS, cfg=v["cfg"],
                        extra_negative=sheet_prompts.negative(ch.colour_contract) + (", " + v["negative"] if v["negative"] else ""))
        comfy.resilient(comfy.remove_background, raw, dest)
        raw.unlink()
        print(key, flush=True)
    tile = 340
    sheet = Image.new("RGB", (tile * len(keys), tile + 16), (24, 24, 30))
    d = ImageDraw.Draw(sheet)
    for c, key in enumerate(keys):
        d.text((c * tile + 4, 2), f"{key} {VARIANTS[key]['views']}", fill=(255, 176, 32))
        im = Image.open(out / f"{key}.png").convert("RGBA")
        bg = Image.new("RGBA", im.size, (120, 120, 128, 255))
        bg.alpha_composite(im)
        sheet.paste(bg.convert("RGB").resize((tile, tile), Image.LANCZOS), (c * tile, 16))
    sheet.save(out / "contact.png")
    print("saved", out / "contact.png", flush=True)


if __name__ == "__main__":
    main()
