"""The 3D models of characters as pictures to look at: the front picture, the model turned round (front, three quarter, side, back) and
posed (stance, jab, low kick, run, air), in characters/<slug>/model3d/preview.png.

    python model_preview.py <slug>[,<slug>...]
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import comfy  # noqa: E402
import forge  # noqa: E402
import model3d  # noqa: E402
import poses  # noqa: E402


def turned(model, degrees: float, size: int) -> Image.Image:
    a = math.radians(degrees)
    rot = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    v = (model.v - model.v.mean(0)) @ rot.T
    k = size * 0.9 / (v[:, 1].max() - v[:, 1].min())
    r = model3d.render(v, model.faces, model.colours, size, (k, size / 2, size / 2))
    return r["colour"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    comfy.ensure_server()
    for slug in sys.argv[1].split(","):
        plan = forge.portable(json.loads((forge.CHARACTERS_DIR / slug / "plan.json").read_text(encoding="utf-8")))
        ch = forge.Character(slug, plan)
        folder = model3d.build(ch, ch.seed + 77)
        model = model3d.Model(folder)
        size = 384
        tiles = [Image.open(folder / "front_rgba.png")]
        tiles += [turned(model, d, size) for d in (0, 45, 90, 180)]
        g = poses.sheet_groups()
        tiles += [model.render_pose(p.points, size)["colour"] for p in
                  [poses.Pose("st", poses.side_pose(**poses.STANCE), "")] + [g["strikes"][1], g["strikes"][3], g["run"][0], g["air"][0]]]
        board = Image.new("RGB", (size * 5, size * 2), (110, 110, 118))
        for i, t in enumerate(tiles[:10]):
            t = t.convert("RGBA")
            t.thumbnail((size, size))
            board.paste(t, ((i % 5) * size + (size - t.width) // 2, (i // 5) * size + (size - t.height) // 2), t)
        ImageDraw.Draw(board).text((6, 6), slug, fill=(255, 220, 0))
        board.save(folder / "preview.png")
        print(f"{slug}: preview saved", flush=True)


if __name__ == "__main__":
    main()
