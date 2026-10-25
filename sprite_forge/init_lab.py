"""The settings of a sheet (sheets.DEFAULTS): the same sheet of a character drawn with different denoise of the starting picture (the
reference bent to each pose), weight of the reference, CFG, strength of the depth control, side by side with the starting pictures.
History (kirk, iron man, pikachu, gorilla): the pose painted flat in the colours of the contract (the pipeline until 2026-10-12) gave
a crude flat figure for a character with details (armour); the reference bent to the pose, with its details cut to the body of the pose,
at denoise 0.75 keeps them and is as good for a plain suit; 0.85 loses the details, 0.6 keeps the tears of the bending.

    python init_lab.py <slug> <sheet> [D0,D1,...]      sheet: one of poses.SHEETS (strikes, combos, air, utility, run)
        -> characters/<slug>/init_lab/<config>_<frame>.png, contact_<sheet>.png
"""
import sys
import zlib
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import forge
import json
import poses
import sheets

CONFIGS = {   # what differs from sheets.DEFAULTS
    "D0": dict(),                  # the pipeline: the bent reference, denoise 0.75
    "D1": dict(guide=0.65),
    "D2": dict(guide=0.85),
    "D3": dict(ref=1.5),
    "D4": dict(cfg=7.0),
    "D5": dict(depth_strength=0.8),
    "D6": dict(guide=0.2),         # a creature (a picture that should stay as it is): the bent reference is hardly redrawn
    "D7": dict(guide=0.35),
    "D8": dict(guide=0.5),
    "D9": dict(guide=0.35, depth_strength=0.5),
}


def main() -> None:
    slug, sheet_name = sys.argv[1], sys.argv[2]
    keys = sys.argv[3].split(",") if len(sys.argv) > 3 else list(CONFIGS)
    plan = forge.portable(json.loads((forge.CHARACTERS_DIR / slug / "plan.json").read_text(encoding="utf-8")))
    ch = forge.Character(slug, plan)
    plist = poses.sheet_groups()[sheet_name]
    out = ch.dir / "init_lab"
    out.mkdir(exist_ok=True)
    seed = ch.seed + zlib.crc32(sheet_name.encode()) % 100000
    for key in keys:
        work = out / f"_{key}"
        work.mkdir(exist_ok=True)
        if not all((out / f"{key}_{p.name}.png").exists() for p in plist):
            for p, cut in zip(plist, sheets.draw(ch.context, plist, seed, ch.frames, **CONFIGS[key])):
                Image.open(cut).save(out / f"{key}_{p.name}.png")
            Image.open(ch.frames / "_guide.png").save(out / f"{key}_{sheet_name}_start.png")
            print(key, "drawn", flush=True)
    tile = 230
    sheet = Image.new("RGB", (tile * len(plist), (tile + 16) * len(keys)), (24, 24, 30))
    d = ImageDraw.Draw(sheet)
    for r, key in enumerate(keys):
        for c, p in enumerate(plist):
            path = out / f"{key}_{p.name}.png"
            d.text((c * tile + 4, r * (tile + 16) + 2), f"{key} {p.name}", fill=(255, 176, 32))
            if path.exists():
                im = Image.open(path).convert("RGBA")
                box = im.getchannel("A").point(lambda v: 255 if v > 20 else 0).getbbox()
                if box:
                    im = im.crop(box)
                    k = min((tile - 8) / im.width, (tile - 8) / im.height)
                    im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.LANCZOS)
                    bg = Image.new("RGBA", (tile, tile), (120, 120, 128, 255))
                    bg.alpha_composite(im, ((tile - im.width) // 2, tile - im.height - 4))
                    sheet.paste(bg.convert("RGB"), (c * tile, r * (tile + 16) + 16))
    sheet.save(out / f"contact_{sheet_name}.png")
    # the starting pictures of every config in one image
    starts = [out / f"{k}_{sheet_name}_start.png" for k in keys if (out / f"{k}_{sheet_name}_start.png").exists()]
    if starts:
        ims = [Image.open(s).convert("RGB") for s in starts]
        board = Image.new("RGB", (max(i.width for i in ims), sum(i.height for i in ims)))
        y = 0
        for i in ims:
            board.paste(i, (0, y))
            y += i.height
        board.save(out / f"starts_{sheet_name}.png")
    print("saved", out / f"contact_{sheet_name}.png", flush=True)


if __name__ == "__main__":
    main()
