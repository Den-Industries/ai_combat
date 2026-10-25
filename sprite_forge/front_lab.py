"""The front picture of model3d.py with other controls: does the character stand in the A-pose (arms out, its own head size)?

    python front_lab.py <slug>[,...] [F0,F1,...]   -> _lab_front/<slug>_<F>.png, _lab_front/board.png
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import comfy  # noqa: E402
import forge  # noqa: E402
import model3d  # noqa: E402

OUT = HERE / "_lab_front"
VARIANTS = {
    "F0": dict(),                       # now: the skeleton and a weak body depth
    "F4": dict(mannequin=0.85),         # + img2img from a gray mannequin in the A-pose
    "F5": dict(mannequin=0.75),
    "F6": dict(mannequin=0.85, ip=0.4),
}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    slugs = sys.argv[1].split(",")
    keys = sys.argv[2].split(",") if len(sys.argv) > 2 else list(VARIANTS)
    comfy.ensure_server()
    OUT.mkdir(exist_ok=True)
    for slug in slugs:
        plan = forge.portable(json.loads((forge.CHARACTERS_DIR / slug / "plan.json").read_text(encoding="utf-8")))
        ch = forge.Character(slug, plan)
        for k in keys:
            target = OUT / f"{slug}_{k}.png"
            if target.exists():
                continue
            work = OUT / f"_{slug}_{k}"
            work.mkdir(exist_ok=True)
            model3d.draw_front(ch, ch.seed + 77, work, **VARIANTS[k])
            Image.open(work / "front_rgba.png").save(target)
            print(slug, k, "drawn", flush=True)
    tile = 300
    board = Image.new("RGB", (tile * len(keys), int(tile * 1.46) * len(slugs)), (110, 110, 118))
    d = ImageDraw.Draw(board)
    for r, slug in enumerate(slugs):
        for c, k in enumerate(keys):
            im = Image.open(OUT / f"{slug}_{k}.png").convert("RGBA")
            im.thumbnail((tile, int(tile * 1.46)))
            board.paste(im, (c * tile, r * int(tile * 1.46)), im)
            d.text((c * tile + 4, r * int(tile * 1.46) + 4), f"{slug} {k}", fill=(255, 220, 0))
    board.save(OUT / "board.png")
    print("front_lab finished", flush=True)


if __name__ == "__main__":
    main()
