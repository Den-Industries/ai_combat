"""About a hundred ways to draw the same sheet (jab and low kick, 4 frames) of a character with SDXL, for the user to pick the best by eye:
the source of the form (the 3D model's depth, the parametric body, none), the starting picture (the model's clay or colours, the bent
reference, nothing), the denoise, extra controls (OpenPose, edges of the model through the union ControlNet), what the IP-Adapter sees and
how, the pixel LoRA, cells against single frames, and "the reference in the sheet": the approved reference is the first cell of the sheet and
is kept (inpainting), the model draws the other cells next to it.

    python variety_lab.py <slug>[,<slug>...] [V01,V02,...]   -> _variety/<slug>/<V>.png, _variety/<slug>/board.png
"""
import json
import sys
import zlib
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import body_depth  # noqa: E402
import colour_guide  # noqa: E402
import comfy  # noqa: E402
import forge  # noqa: E402
import model3d  # noqa: E402
import pose_methods  # noqa: E402
import poses  # noqa: E402
import sdxl  # noqa: E402
import sheet_prompts  # noqa: E402

OUT = HERE / "_variety"
BASE = dict(init="clay", denoise=0.85, depth="model", depth_s=0.9, pose_s=0.0, canny_s=0.0, ip="ref", ip_w=1.0, ip_type="linear", lora=0.4,
            single=False, refcell=False, cfg=5.0, steps=14, blur=0.012)
VARIANTS = {
    "V01": dict(),                                                   # the pipeline now (clay 0.85, model depth, the reference's look)
    "V02": dict(denoise=0.75),
    "V03": dict(denoise=0.95),
    "V04": dict(init="none", denoise=1.0),
    "V05": dict(init="colour", denoise=0.75),                        # the model in the colours of its front picture
    "V06": dict(init="colour", denoise=0.6),
    "V07": dict(init="warp", denoise=0.75),                          # the reference bent to the pose (the old start) + the model's depth
    "V08": dict(depth_s=0.6),
    "V09": dict(depth="body"),                                       # the parametric body depth instead of the model's
    "V10": dict(pose_s=0.6, depth_s=0.7),
    "V11": dict(canny_s=0.5, depth_s=0.7),                           # + the edges of the model (union ControlNet)
    "V12": dict(canny_s=0.8, depth="none"),
    "V13": dict(ip="front"),                                         # the IP-Adapter on the front picture of the model
    "V14": dict(ip="both"),
    "V15": dict(ip_w=0.7),
    "V16": dict(ip_w=1.3),
    "V17": dict(ip_type="style transfer"),
    "V18": dict(lora=0.0),
    "V19": dict(lora=0.8),
    "V20": dict(cfg=7.0),
    "V21": dict(steps=25),
    "V22": dict(single=True),                                        # every frame alone at 1024
    "V23": dict(single=True, denoise=0.75),
    "V24": dict(refcell=True),                                       # the reference in the sheet, kept
    "V25": dict(refcell=True, denoise=0.95),
    "V26": dict(refcell=True, ip_w=0.7),
    "V27": dict(refcell=True, canny_s=0.5, depth_s=0.7),
    "V28": dict(refcell=True, init="none", denoise=1.0),
    "V29": dict(blur=0.0),
    "V30": dict(blur=0.03),
    "V31": dict(canny_s=0.5, pose_s=0.5, depth_s=0.5),
    "V32": dict(init="colour", denoise=0.85, lora=0.8),
    "V33": dict(refcell=True, ip_type="style transfer"),
    "V34": dict(init="none", denoise=1.0, depth="body", pose_s=0.6),
}
PLIST = lambda: poses.sheet_groups()["strikes"]


def flat(rgba: Path, out: Path) -> Path:
    im = Image.open(rgba).convert("RGBA")
    bg = Image.new("RGBA", im.size, (128, 128, 128, 255))
    bg.alpha_composite(im)
    bg.convert("RGB").save(out)
    return out


def front_context(ch, folder: Path) -> pose_methods.Context:
    """The character's context with the front picture of its model as "the reference" (for the IP-Adapter views)."""
    rgba = ch.dir / "model3d" / "front_rgba.png"
    square = Image.open(rgba).convert("RGBA")
    side = max(square.size)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.alpha_composite(square, ((side - square.width) // 2, (side - square.height) // 2))
    canvas.save(folder / "_front_sq_rgba.png")
    return replace(ch.context, reference=flat(folder / "_front_sq_rgba.png", folder / "_front_sq.png"), reference_rgba=folder / "_front_sq_rgba.png",
                   work=folder)


def tile(ch, model, pose, cell: int, o: dict, work: Path) -> tuple[Image.Image, Image.Image, Image.Image, Image.Image]:
    """(start, depth, skeleton, edges) of one pose in a cell."""
    clay = model.render_pose(pose.points, cell, clay=True)
    if o["depth"] == "model":
        depth = clay["depth"]
    elif o["depth"] == "body":
        depth = Image.open(body_depth.render_body_depth(pose.points, work / "_bd.png", cell, ch.context.thickness, 0.008, bulges=False)).convert("RGB")
    else:
        depth = Image.new("RGB", (cell, cell))
    bg = lambda: Image.new("RGBA", (cell, cell), colour_guide.BACKGROUND + (255,))
    if o["init"] == "clay":
        s = bg()
        s.alpha_composite(clay["colour"].filter(ImageFilter.GaussianBlur(cell * o["blur"])) if o["blur"] else clay["colour"])
        start = s.convert("RGB")
    elif o["init"] == "colour":
        s = bg()
        s.alpha_composite(model.render_pose(pose.points, cell)["colour"])
        start = s.convert("RGB")
    elif o["init"] == "warp":
        start = pose_methods.warped_guide(ch.context, pose, cell, clay["depth"])
    else:
        start = bg().convert("RGB")
    skel = Image.open(poses.render_skeleton(pose.points, work / "_sk.png", cell)).convert("RGB")
    gray = np.array(clay["colour"].convert("L"))
    edges = Image.fromarray(cv2.Canny(gray, 40, 110)).convert("RGB")
    return start, depth, skel, edges


def draw(ch, model, o: dict, seed: int, out: Path, work: Path, front_ctx) -> None:
    plist = PLIST()
    if o["single"]:
        frames = []
        for i, p in enumerate(plist):
            part = work / f"_{out.stem}_{i}.png"
            generate(ch, model, [p], {**o, "single": False, "_cell": 1024, "_cols": 1}, seed + i, part, work, front_ctx)
            frames.append(Image.open(part).convert("RGB").resize((512, 512)))
        board = Image.new("RGB", (1024, 1024))
        for i, f in enumerate(frames):
            board.paste(f, ((i % 2) * 512, (i // 2) * 512))
        board.save(out)
        return
    generate(ch, model, plist, o, seed, out, work, front_ctx)


def generate(ch, model, plist, o: dict, seed: int, out: Path, work: Path, front_ctx) -> None:
    cell = o.get("_cell", 512)
    cols = o.get("_cols", 3 if o["refcell"] else 2)
    cells = len(plist) + (1 if o["refcell"] else 0)
    rows = -(-cells // cols)
    size = (cols * cell, rows * cell)
    start = Image.new("RGB", size, colour_guide.BACKGROUND)
    depth, skel, edges = (Image.new("RGB", size) for _ in range(3))
    mask = Image.new("RGB", size, (0, 0, 0))
    offset = 0
    if o["refcell"]:   # the approved reference as the first cell, kept as it is
        start.paste(Image.open(ch.reference).convert("RGB").resize((cell, cell), Image.LANCZOS), (0, 0))
        offset = 1
    for i, p in enumerate(plist):
        j = i + offset
        xy = ((j % cols) * cell, (j // cols) * cell)
        s, d, k, e = tile(ch, model, p, cell, o, work)
        start.paste(s, xy)
        depth.paste(d, xy)
        skel.paste(k, xy)
        edges.paste(e, xy)
        mask.paste((255, 255, 255), (xy[0], xy[1], xy[0] + cell, xy[1] + cell))
    paths = {}
    for name, im in (("start", start), ("depth", depth), ("skel", skel), ("edges", edges), ("mask", mask)):
        paths[name] = work / f"_{name}.png"
        im.save(paths[name])
    controls = []
    if o["depth"] != "none":
        controls.append(sdxl.Control(paths["depth"], sdxl.DEPTH, o["depth_s"]))
    if o["pose_s"]:
        controls.append(sdxl.Control(paths["skel"], sdxl.OPENPOSE, o["pose_s"]))
    if o["canny_s"]:
        controls.append(sdxl.Control(paths["edges"], "union:canny/lineart/anime_lineart/mlsd", o["canny_s"]))
    ctx = ch.context
    views = []
    if o["ip"] in ("ref", "both"):
        views += pose_methods.reference_views(ctx, ("full", "upper", "lower"))
    if o["ip"] in ("front", "both"):
        views += pose_methods.reference_views(front_ctx, ("full", "upper", "lower"))
    action = poses.sheet_action(plist) if len(plist) > 1 else poses.action_of(plist[0])
    lead = "The first frame is the character standing; the other frames show it " if o["refcell"] else ""
    prompt = (f"{ctx.identity} Same character in every frame, a sprite sheet: {lead}{action}, 2d game, clean sharp outlines, 16-bit pixel art, "
              f"side view facing right, full body, solid light gray background, uniform solid background")
    negative = pose_methods.NEGATIVE_GENERIC + ((", " + sheet_prompts.negative(ctx.sheet)) if ctx.sheet else "")
    init = None if o["init"] == "none" and not o["refcell"] else paths["start"]
    settings = sdxl.Settings(controls=controls, reference=views, reference_weight=o["ip_w"], ip_weight_type=o["ip_type"], steps=o["steps"],
                             sampler="dpmpp_2m", scheduler="karras", checkpoint=sdxl.BASE, loras=[(sdxl.PIXEL, o["lora"])] if o["lora"] else [],
                             cfg=o["cfg"], negative=negative, denoise=o["denoise"], mask=paths["mask"] if o["refcell"] else None)
    comfy.resilient(sdxl.generate, prompt, seed, out, settings, size[0], size[1], init)


def board(folder: Path, keys: list) -> None:
    items = [(k, folder / f"{k}.png") for k in keys if (folder / f"{k}.png").exists()]
    W, cols = 420, 6
    ims = []
    for k, p in items:
        im = Image.open(p).convert("RGB")
        im = im.resize((W, int(im.height * W / im.width)))
        ims.append((k, im))
    H = max(im.height for _, im in ims) + 22
    b = Image.new("RGB", (W * cols, H * (-(-len(ims) // cols))), (18, 18, 22))
    d = ImageDraw.Draw(b)
    for i, (k, im) in enumerate(ims):
        x, y = (i % cols) * W, (i // cols) * H
        b.paste(im, (x, y + 22))
        d.text((x + 6, y + 5), k, fill=(255, 210, 0))
    b.save(folder / "board.png")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    slugs = sys.argv[1].split(",")
    keys = sys.argv[2].split(",") if len(sys.argv) > 2 else list(VARIANTS)
    comfy.ensure_server()
    for slug in slugs:
        plan = forge.portable(json.loads((forge.CHARACTERS_DIR / slug / "plan.json").read_text(encoding="utf-8")))
        ch = forge.Character(slug, plan)
        ch.stage_proportions()
        model = ch.model
        folder = OUT / slug
        work = folder / "_work"
        work.mkdir(parents=True, exist_ok=True)
        front_ctx = front_context(ch, work)
        seed = ch.seed + zlib.crc32(b"strikes") % 100000
        for k in keys:
            out = folder / f"{k}.png"
            if out.exists():
                continue
            try:
                draw(ch, model, {**BASE, **VARIANTS[k]}, seed, out, work, front_ctx)
                print(f"{slug} {k} drawn", flush=True)
            except Exception as e:   # one variant that fails must not lose the others
                print(f"{slug} {k} FAILED: {e!r}", flush=True)
        board(folder, keys)
    print("variety_lab finished", flush=True)


if __name__ == "__main__":
    main()
