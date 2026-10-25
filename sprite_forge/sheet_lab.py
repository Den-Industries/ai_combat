"""How a sheet is drawn (the poses beyond idle): the bent reference redrawn at a low denoise (the pipeline) against frames drawn anew from
the pose (an OpenPose skeleton in the measured proportions of the character), the identity through the IP-Adapter, and a depth control that
is either the human body (the common ground of the roster), the character's OWN silhouette bent to the pose (its ears, tail, cape), or both.

    python sheet_lab.py <slug>[,<slug>...] <sheet>[,<sheet>...] [V0,V1,...] [--seeds 2]
        -> _lab2/<slug>/<sheet>_<V>_s<seed>.png (the sheet as drawn), _lab2/<slug>/contact_<sheet>.png, _lab2/<slug>/controls_<sheet>_<V>.png
"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import body_depth  # noqa: E402
import colour_guide  # noqa: E402
import comfy  # noqa: E402
import fit_proportions  # noqa: E402
import forge  # noqa: E402
import pose_methods  # noqa: E402
import poses  # noqa: E402
import puppet  # noqa: E402
import sdxl  # noqa: E402
import sheet_prompts  # noqa: E402
import sheets  # noqa: E402

OUT = HERE / "_lab2"
PIX = ((sdxl.PIXEL, 0.4),)
# init: warp (the bent reference) | blur (the same, blurred: its colours only) | none (an empty latent: drawn anew); depth: human | own | blend | none
VARIANTS = {
    "V0": dict(init="warp", denoise=0.35, depth="human", depth_s=0.99, pose_s=0.0, new_puppet=False, reach=True),   # the pipeline now
    "V1": dict(init="none", denoise=1.0, depth="none", pose_s=1.0),                                                 # skeleton only (G1/G3)
    "V2": dict(init="none", denoise=1.0, depth="human", depth_s=0.5, pose_s=1.0),
    "V3": dict(init="none", denoise=1.0, depth="blend", depth_s=0.6, pose_s=1.0),
    "V4": dict(init="blur", denoise=0.9, depth="blend", depth_s=0.6, pose_s=1.0),
    "V5": dict(init="warp", denoise=0.6, depth="blend", depth_s=0.7, pose_s=0.8, reach=True),
    "V6": dict(init="none", denoise=1.0, depth="blend", depth_s=0.6, pose_s=1.0, loras=PIX),
    "V7": dict(init="blur", denoise=0.9, depth="blend", depth_s=0.6, pose_s=1.0, loras=PIX),
    "V8": dict(init="warp", denoise=0.35, depth="human", depth_s=0.99, pose_s=0.0, reach=True),                    # V0 with the new warp
    "V9": dict(init="none", denoise=1.0, depth="own", depth_s=0.6, pose_s=1.0),
}
BASE = dict(new_puppet=True, reach=False, loras=(), ref=1.0, cfg=5.0, steps=12, depth_s=0.6, pose_end=1.0)


def own_depth(ctx, pose, cell: int) -> np.ndarray:
    """The character's own silhouette bent to the pose, as a dome (bright in the middle, darker to the edge): what has no bone (ears, a tail)
    is in it."""
    figure = Image.open(ctx.reference_rgba).convert("RGBA")
    bent = puppet.pose(figure, poses.side_pose(**poses.STANCE), pose.points).resize((cell, cell), Image.LANCZOS)
    solid = ndimage.binary_closing(np.array(bent.getchannel("A")) > 90, iterations=2)
    solid = ndimage.binary_fill_holes(solid)
    d = ndimage.distance_transform_edt(solid)
    if d.max() <= 0:
        return np.zeros((cell, cell), np.float32)
    v = np.where(solid, 70 + 150 * np.sqrt(d / d.max()), 0)
    return ndimage.gaussian_filter(v, cell * 0.006).astype(np.float32)


def controls_of(ctx, plist, cell: int, columns: int, o: dict, work: Path) -> tuple:
    rows = -(-len(plist) // columns)
    size = (columns * cell, rows * cell)
    depth = Image.new("RGB", size, (0, 0, 0))
    skel = Image.new("RGB", size, (0, 0, 0))
    start = Image.new("RGB", size, colour_guide.BACKGROUND)
    for i, pose in enumerate(plist):
        xy = ((i % columns) * cell, (i // columns) * cell)
        human = Image.open(body_depth.render_body_depth(pose.points, work / f"_hd_{pose.name}.png", cell, ctx.thickness, 0.008,
                                                        bulges=False)).convert("L")
        if o["depth"] in ("own", "blend"):
            own = own_depth(ctx, pose, cell)
            arr = own if o["depth"] == "own" else np.maximum(np.array(human, np.float32), own * 0.9)
            d = Image.fromarray(np.clip(arr, 0, 255).astype("uint8")).convert("RGB")
        else:
            d = human.convert("RGB")
        depth.paste(d, xy)
        skel.paste(Image.open(poses.render_skeleton(pose.points, work / f"_sk_{pose.name}.png", cell)).convert("RGB"), xy)
        if o["init"] != "none":
            g = pose_methods.warped_guide(ctx, pose, cell, human.convert("RGB"), reach=cell // 7 if o["reach"] else None)
            if o["init"] == "blur":
                g = g.filter(ImageFilter.GaussianBlur(cell / 24))
            start.paste(g, xy)
    return depth, skel, start, size


def draw(ch, plist, seed: int, key: str, o: dict, out: Path) -> Path:
    puppet.CROWN_HEAD = puppet.PROFILE_RADII = o["new_puppet"]
    ctx = ch.context
    columns, cell = (1, o["cell"]) if o.get("cell") else sheets.layout(len(plist))
    work = OUT / "_work"
    work.mkdir(parents=True, exist_ok=True)
    depth, skel, start, size = controls_of(ctx, plist, cell, columns, o, work)
    paths = {n: work / f"{ch.slug}_{key}_{n}.png" for n in ("depth", "skel", "start")}
    depth.save(paths["depth"]); skel.save(paths["skel"]); start.save(paths["start"])
    board = Image.new("RGB", (size[0] * 3, size[1]))
    for i, im in enumerate((depth, skel, start)):
        board.paste(im, (i * size[0], 0))
    board.resize((board.width // 2, board.height // 2)).save(out.parent / f"controls_{out.stem.rsplit('_s', 1)[0]}.png")
    controls = []
    if o["depth"] != "none":
        controls.append(sdxl.Control(paths["depth"], sdxl.DEPTH, o["depth_s"]))
    if o["pose_s"] > 0:
        controls.append(sdxl.Control(paths["skel"], sdxl.OPENPOSE, o["pose_s"], o["pose_end"]))
    rows = size[1] // cell
    prompt = (f"{ctx.identity} A single 2d game sprite of the character {poses.action_of(plist[0])}, clean sharp outlines, 16-bit pixel art, side view "
              f"facing right, full body, solid light gray background, uniform solid background") if len(plist) == 1 else (f"{ctx.identity} Same character in every frame, a sprite sheet of {poses.sheet_action(plist)}, {len(plist)} frames "
              f"in a {columns} by {rows} grid, every frame the same size, 2d game, clean sharp outlines, 16-bit pixel art, side "
              f"view facing right, full body, solid light gray background, uniform solid background")
    negative = sheet_prompts.negative(ctx.sheet) if ctx.sheet else ""
    settings = sdxl.Settings(controls=controls, reference=pose_methods.reference_views(ctx, ("full", "upper", "lower")), reference_weight=o["ref"],
                             steps=o["steps"], sampler="dpmpp_2m", scheduler="karras", checkpoint=sdxl.BASE, loras=list(o["loras"]), cfg=o["cfg"],
                             negative=pose_methods.NEGATIVE_GENERIC + (", " + negative if negative else ""), denoise=o["denoise"])
    init = paths["start"] if o["init"] != "none" else None
    comfy.resilient(sdxl.generate, prompt, seed, out, settings, size[0], size[1], init)
    return out


def character(slug: str):
    plan = forge.portable(json.loads((forge.CHARACTERS_DIR / slug / "plan.json").read_text(encoding="utf-8")))
    if "proportions_fit" not in plan:   # measured on the reference, in memory only (the lab does not touch the plan)
        profile, s = fit_proportions.fit(forge.CHARACTERS_DIR / slug / "reference_rgba.png", work=OUT / "_work" / f"_fit_{slug}.png")
        print(f"{slug}: fitted {profile} iou {s:.2f}", flush=True)
        plan["proportions_fit"] = profile
    return forge.Character(slug, plan)


def contact(folder: Path, sheet: str, keys: list, seeds: list, tag: str = "") -> None:
    files = [(k, s, folder / f"{sheet}_{k}_s{s}.png") for k in keys for s in seeds]
    files = [f for f in files if f[2].exists()]
    if not files:
        return
    ims = [Image.open(p).convert("RGB") for *_, p in files]
    w = 900
    rows = [im.resize((w, int(im.height * w / im.width))) for im in ims]
    board = Image.new("RGB", (w, sum(r.height + 22 for r in rows)), (24, 24, 30))
    d = ImageDraw.Draw(board)
    y = 0
    for (k, s, _), r in zip(files, rows):
        d.text((6, y + 4), f"{k} seed+{s}  {VARIANTS[k]}", fill=(255, 176, 32))
        board.paste(r, (0, y + 22))
        y += r.height + 22
    board.save(folder / f"contact{tag}_{sheet}.png")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    slugs, sheet_names = sys.argv[1].split(","), sys.argv[2].split(",")
    keys = sys.argv[3].split(",") if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else list(VARIANTS)
    seeds = list(range(int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 1))
    comfy.ensure_server()
    for slug in slugs:
        ch = character(slug)
        folder = OUT / slug
        folder.mkdir(parents=True, exist_ok=True)
        for sheet in sheet_names:
            plist = poses.sheet_groups()[sheet]
            for s in seeds:
                for key in keys:
                    out = folder / f"{sheet}_{key}_s{s}.png"
                    if out.exists():
                        continue
                    seed = ch.seed + zlib.crc32(sheet.encode()) % 100000 + 1000 * s
                    try:
                        draw(ch, plist, seed, key, {**BASE, **VARIANTS[key]}, out)
                        print(f"{slug} {sheet} {key} s{s} drawn", flush=True)
                    except Exception as e:   # a lab run goes on: one failed variant must not lose the night
                        print(f"{slug} {sheet} {key} s{s} FAILED: {e!r}", flush=True)
                contact(folder, sheet, keys, seeds)
    print("sheet_lab finished", flush=True)


if __name__ == "__main__":
    main()
