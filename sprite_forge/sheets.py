"""One generation per sheet: all the frames of several moves on one picture, so the character is the same in every frame (the
pipeline's pose stage). The depth maps of the poses side by side are the ControlNet picture, the reference bent to each pose is the
starting picture, the reference views go through the IP-Adapter (pose_methods.sheet_grid); the sheet is cut into cells and BiRefNet takes
the background out of all of them in one go.
"""
from pathlib import Path

from PIL import Image

import comfy
import pose_methods


def layout(count: int) -> tuple[int, int]:
    """(columns, cell px) of a sheet for `count` frames: SDXL wants about a megapixel and a cell holds one sprite; the fewer the
    frames, the bigger the cells (a face, a hand and a shoe are drawn on more latent pixels)."""
    if count <= 1:
        return 1, 768
    if count == 2:
        return 2, 512
    if count <= 4:
        return 2, 512   # a grid of 2x2
    return 4, 384       # five to eight frames: 4x2 cells of 384, a little above a megapixel


# the settings of a sheet (init_lab.py found them: the bent reference at denoise 0.75 keeps the details and the colours of the reference
# and lets the model repair what the pose hides; 8-24 steps look the same; lower CFG or a stronger reference smears the details)
DEFAULTS = dict(guide=0.75, ref=1.2, cfg=5.0, views=("full", "upper", "lower"), depth_strength=0.99, negative_extra="", steps=10,
                sampler="dpmpp_2m", scheduler="karras", loras=())


def draw(ctx: pose_methods.Context, plist: list, seed: int, work: Path, **options) -> list[Path]:
    """Draw the sheet of `plist` and cut it: the cut figures in the order of the poses. `options` override DEFAULTS (the labs try them)."""
    o = {**DEFAULTS, **options}
    columns, cell = layout(len(plist))
    make = pose_methods.sheet_grid(cell=cell, columns=columns, cfg=o["cfg"], steps=o["steps"], ref=o["ref"], views=tuple(o["views"]),
                                   guide=o["guide"], sampler=o["sampler"], scheduler=o["scheduler"], loras=tuple(o["loras"]),
                                   depth_strength=o["depth_strength"], negative_extra=o["negative_extra"])
    raw = work / "_sheet_raw.png"
    comfy.resilient(make, ctx, plist, seed, raw)
    cells = pose_methods.split_grid(raw, len(plist), work, columns, cell)
    cuts = [work / f"_cut_{i}.png" for i in range(len(plist))]
    comfy.resilient(comfy.remove_backgrounds, list(zip(cells, cuts)))   # all the cuts of the sheet in one prompt
    return cuts


def square(photo: Path, out: Path, side: int = 512) -> Path:
    """A photo as a square picture (padded with its corner colour): the IP-Adapter crops the centre of what it gets."""
    im = Image.open(photo).convert("RGB")
    bg = im.getpixel((2, 2))
    n = max(im.size)
    canvas = Image.new("RGB", (n, n), bg)
    canvas.paste(im, ((n - im.width) // 2, (n - im.height) // 2))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.resize((side, side), Image.LANCZOS).save(out)
    return out
