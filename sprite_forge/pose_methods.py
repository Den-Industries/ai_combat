"""How the pipeline asks the model for the frames of a character: ONE generation per sheet (`sheet_grid`), all its frames in cells
of a grid. The depth maps of the poses side by side are the ControlNet picture (`body_depth.py`, the smooth inflated body of the
keypoints), the starting picture of the img2img is the REFERENCE ITSELF bent to each pose (`warped_guide`, puppet.py: its own
colours and details), views of the reference go through the IP-Adapter, the forbidden list of the colour contract is in the
negative prompt, a real CFG. Nothing in it is written for one character.

Experiments with it (the starting picture, the denoise, the weight of the reference ...): `init_lab.py`.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

import body_depth
import character_spec
import colour_guide
import poses
import puppet
import sdxl


@dataclass
class Context:
    reference: Path        # the character on flat gray
    reference_rgba: Path   # the same, cut out
    identity: str          # the character in words (identity_text)
    work: Path             # intermediate files (depth maps, views)
    thickness: float = 1.0  # build of the character, for depth maps (poses.build_thickness)
    sheet: dict | None = None  # sheet_prompts: the words for the colours of this character


# -------------------------------------------------------------------------------------------------- the character in words
def identity_text(plan: dict, reference_rgba: Path) -> str:
    """The character in words for Z-Image (no reference image): who it is (for a known character its name and how it
    is always drawn), its design sheet, the colors measured on the reference, and nothing of its story."""
    parts = [plan["base_description"]] if plan["photos"] else []
    parts.append(character_spec.describe_character(plan["spec"], "", plan["nonhuman"]))
    if plan.get("iconic_look"):
        parts.append(plan["iconic_look"])
    names = {"headwear": "headwear", "top": "upper body", "bottom": "legs", "footwear": "footwear"}
    colors = [f"{names[band]} {color}" for band, color in character_spec.measure_garment_colors(reference_rgba).items()
              if band != "headwear" or plan["spec"].get("headwear")]
    if colors and not plan["nonhuman"] and not plan["spec"].get("top_item"):
        parts.append("Colors: " + ", ".join(colors) + ".")
    if plan.get("face_covered"):
        parts.append("The whole head is covered by a closed helmet or mask.")
    if plan["monochrome"]:
        parts.append("Black and white, shades of gray only.")
    return " ".join(p.rstrip(".") + "." if not p.endswith(".") else p for p in parts)




def split_grid(raw: Path, count: int, folder: Path, columns: int, size: int) -> list[Path]:
    """The cells of a grid image (row by row), saved as <folder>/_cell<i>.png."""
    im = Image.open(raw).convert("RGB")
    cells = []
    for i in range(count):
        x, y = (i % columns) * size, (i // columns) * size
        path = folder / f"_cell{i}.png"
        im.crop((x, y, x + size, y + size)).save(path)
        cells.append(path)
    return cells


# -------------------------------------------------------------------------------------------------- the sheet
def reference_views(ctx: Context, names: tuple = ("full",), side: int = 512, margin: float = 0.08) -> list[Path]:
    """The character's picture as several square views for the IP-Adapter, cut by the figure's own proportions (no
    per-character knowledge): the whole figure, the head, the upper body, the lower body. Every view is `side` px, so
    the IP-Adapter reads the details of each part, not one small figure on a big canvas."""
    import numpy as np
    im = Image.open(ctx.reference).convert("RGB")
    alpha = np.array(Image.open(ctx.reference_rgba).convert("RGBA").getchannel("A")) > 20
    ys, xs = np.where(alpha)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    h = y1 - y0
    boxes = {"full": (y0, y1), "head": (y0, y0 + 0.24 * h), "upper": (y0 + 0.12 * h, y0 + 0.6 * h),
             "lower": (y0 + 0.5 * h, y1)}
    bg = tuple(int(v) for v in np.array(im)[2, 2])
    out = []
    for name in names:
        ta, tb = boxes[name]
        cx = (x0 + x1) / 2
        half = max(tb - ta, x1 - x0 if name == "full" else (x1 - x0) * 0.8) / 2 * (1 + 2 * margin)
        cy = (ta + tb) / 2
        box = (int(cx - half), int(cy - half), int(cx + half), int(cy + half))
        canvas = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), bg)
        clip = (max(box[0], 0), max(box[1], 0), min(box[2], im.width), min(box[3], im.height))
        canvas.paste(im.crop(clip), (clip[0] - box[0], clip[1] - box[1]))   # outside the picture stays background
        path = ctx.work / f"view_{name}_{side}.png"
        canvas.resize((side, side), Image.LANCZOS).save(path)
        out.append(path)
    return out


NEGATIVE_GENERIC = ("(three legs:1.5), (extra legs:1.5), (three arms:1.4), (extra arms:1.4), (extra hands:1.3), (fused legs:1.3), different people, back of the head, ugly, too many feet, too many fingers, long neck, 2 heads, "
                    "disfigured, bad art, poorly drawn, extra limbs, deformed, elongated body, cropped image, out of frame, "
                    "deformed hands, malformed hands, multiple heads, extra limb, missing limb, cut-off, bad anatomy, "
                    "poorly drawn face, mutation, mutated, floating limbs, disconnected limbs, out of focus, long body, "
                    "extra fingers, missing arms, missing legs, blurry, text, watermark, background scenery, white outline, white border, sticker, halo, glow around the figure")


def warped_guide(ctx: Context, pose: poses.Pose, cell: int, depth: Image.Image) -> Image.Image:
    """The reference bent to the keypoints of `pose` (puppet.py) on the colour of the guides' background, as a square of `cell` px.
    Only what lies on the body of the pose (its depth map, a little enlarged) is kept: the bent picture is torn where the pose shows
    what the reference does not have (an arm that was behind the body), and the scraps outside the body would only be redrawn as limbs."""
    figure = Image.open(ctx.reference_rgba).convert("RGBA")
    bent = puppet.pose(figure, poses.side_pose(**poses.STANCE), pose.points).resize((cell, cell), Image.LANCZOS)
    body = depth.convert("L").resize((cell, cell)).point(lambda v: 255 if v > 20 else 0).filter(ImageFilter.MaxFilter(2 * (cell // 40) + 1))
    alpha = np.array(bent.getchannel("A")).astype(float) * (np.array(body) > 0)
    bent.putalpha(Image.fromarray(np.where(alpha > 90, 255, 0).astype("uint8")))   # whole pixels: a half-transparent one would pale the figure
    canvas = Image.new("RGBA", (cell, cell), colour_guide.BACKGROUND + (255,))
    canvas.alpha_composite(bent)
    return canvas.convert("RGB")


def sheet_grid(cell: int, columns: int, cfg: float, steps: int, ref: float, views: tuple, guide: float, sampler: str = "dpmpp_2m",
               scheduler: str = "karras", loras: tuple = (), depth_strength: float = 0.99, negative_extra: str = "", pose_strength: float = 0.0):
    """The sheet maker: make(ctx, plist, seed, out) draws the poses `plist` in a grid of `columns` cells of `cell` px as one picture.
    `guide` is the denoise of the img2img from the bent reference (how far the model may redraw it), `ref` the weight of the
    reference views in the IP-Adapter."""
    def make(ctx: Context, plist: list, seed: int, out: Path) -> Path:
        import sheet_prompts
        rows = -(-len(plist) // columns)
        size = (columns * cell, rows * cell)
        depth, start = Image.new("RGB", size, (0, 0, 0)), Image.new("RGB", size, colour_guide.BACKGROUND)
        skeletons = Image.new("RGB", size, (0, 0, 0))
        for i, pose in enumerate(plist):
            d = Image.open(body_depth.render_body_depth(pose.points, ctx.work / f"udepth{cell}_{pose.name}.png", cell, ctx.thickness,
                                                        0.008, bulges=False)).convert("RGB")
            xy = ((i % columns) * cell, (i // columns) * cell)
            depth.paste(d, xy)
            if pose_strength:   # the skeleton tells a hand from a foot (the depth map does not: a hand drawn as a foot, a third leg)
                skeletons.paste(Image.open(poses.render_skeleton(pose.points, ctx.work / f"_usk{cell}_{pose.name}.png", cell)).convert("RGB"), xy)
            start.paste(warped_guide(ctx, pose, cell, d), xy)
        skel_path = ctx.work / f"skgrid_{columns}x{rows}_{cell}_{len(plist)}.png"
        skeletons.save(skel_path)
        control = ctx.work / f"ugrid_{columns}x{rows}_{cell}_{len(plist)}.png"
        depth.save(control)
        depth.save(out.parent / "_control.png")
        start_path = ctx.work / f"guidegrid_{columns}x{rows}_{cell}_{len(plist)}.png"
        start.save(start_path)
        start.save(out.parent / "_guide.png")
        negative = sheet_prompts.negative(ctx.sheet) if ctx.sheet else ""
        prompt = (f"{ctx.identity} Same character in every frame, a sprite sheet of {poses.sheet_action(plist)}, {len(plist)} frames "
                  f"in a {columns} by {rows} grid, every frame the same size, 2d game, clean sharp outlines, 16-bit pixel art, side "
                  f"view facing right, full body, solid light gray background, uniform solid background")
        settings = sdxl.Settings(
            controls=[sdxl.Control(control, sdxl.DEPTH, depth_strength)] + ([sdxl.Control(skel_path, sdxl.OPENPOSE, pose_strength)] if pose_strength else []),
            reference=reference_views(ctx, views) if ref else None,
            reference_weight=ref, steps=steps, sampler=sampler, scheduler=scheduler, checkpoint=sdxl.BASE, loras=list(loras), cfg=cfg,
            negative=NEGATIVE_GENERIC + (", " + negative if negative else "") + (", " + negative_extra if negative_extra else ""),
            denoise=guide)
        return sdxl.generate(prompt, seed, out, settings, size[0], size[1], init_image=start_path)
    return make
