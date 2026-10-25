"""The sprites drawn on the renders of the character's rough 3D model (model3d.py): the render of the posed model is the starting picture
(its colours, its real form, nothing torn: what is behind the body is hidden by the z-buffer), its depth the ControlNet (the character's own
form, ears and tail included, in the common skeleton of poses.py), the reference views through the IP-Adapter.

    python lab3d.py <slug>[,...] <sheet>[,...] [M0,...]   -> _lab3d/<slug>/renders_<sheet>.png (the model's renders), <sheet>_<M>.png, board_<sheet>.png
"""
import json
import sys
import zlib
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import colour_guide  # noqa: E402
import comfy  # noqa: E402
import forge  # noqa: E402
import model3d  # noqa: E402
import pose_methods  # noqa: E402
import poses  # noqa: E402
import sdxl  # noqa: E402
import sheet_prompts  # noqa: E402
import sheets  # noqa: E402

OUT = HERE / "_lab3d"
PIX = [(sdxl.PIXEL, 0.4)]
VARIANTS = {   # init: colour (the render in the projected colours) | clay (the form in gray) | none (an empty latent)
    "N0": dict(single=False, init="clay", denoise=0.85, depth_s=0.9, pose_s=0.0, steps=14, loras=PIX),
    "N1": dict(single=False, init="colour", denoise=0.85, depth_s=0.9, pose_s=0.0, steps=14, loras=PIX),
    "N2": dict(single=False, init="none", denoise=1.0, depth_s=0.9, pose_s=0.0, steps=14, loras=PIX),
    "N3": dict(single=True, init="clay", denoise=0.9, depth_s=0.9, pose_s=0.0, steps=20, loras=PIX),
    "N4": dict(single=True, init="none", denoise=1.0, depth_s=1.0, pose_s=0.4, steps=20, loras=PIX),
    "N5": dict(single=True, init="colour", denoise=0.85, depth_s=0.9, pose_s=0.0, steps=20, loras=PIX),
}


def tiles(model, plist, cell: int, columns: int, work: Path, tag: str, clay: bool = False) -> tuple[Path, Path, Path]:
    rows = -(-len(plist) // columns)
    size = (columns * cell, rows * cell)
    start, depth, skel = Image.new("RGB", size, colour_guide.BACKGROUND), Image.new("RGB", size), Image.new("RGB", size)
    for i, p in enumerate(plist):
        xy = ((i % columns) * cell, (i // columns) * cell)
        r = model.render_pose(p.points, cell, clay)
        tile = Image.new("RGBA", (cell, cell), colour_guide.BACKGROUND + (255,))
        tile.alpha_composite(r["colour"])
        start.paste(tile.convert("RGB"), xy)
        depth.paste(r["depth"], xy)
        skel.paste(Image.open(poses.render_skeleton(p.points, work / "_sk.png", cell)).convert("RGB"), xy)
    paths = tuple(work / f"{tag}_{n}.png" for n in ("start", "depth", "skel"))
    for im, path in zip((start, depth, skel), paths):
        im.save(path)
    return paths


def generate(ch, plist, seed: int, o: dict, start: Path, depth: Path, skel: Path, w: int, h: int, out: Path) -> Path:
    ctx = ch.context
    if len(plist) == 1:
        prompt = (f"{ctx.identity} A single 2d game sprite of the character {poses.action_of(plist[0])}, clean sharp outlines, 16-bit pixel art, "
                  f"side view facing right, full body, solid light gray background, uniform solid background")
    else:
        columns = w // (w // max(1, min(len(plist), 4)))
        prompt = (f"{ctx.identity} Same character in every frame, a sprite sheet of {poses.sheet_action(plist)}, {len(plist)} frames, every frame "
                  f"the same size, 2d game, clean sharp outlines, 16-bit pixel art, side view facing right, full body, solid light gray background, "
                  f"uniform solid background")
    controls = [sdxl.Control(depth, sdxl.DEPTH, o["depth_s"])]
    if o["pose_s"]:
        controls.append(sdxl.Control(skel, sdxl.OPENPOSE, o["pose_s"]))
    negative = sheet_prompts.negative(ctx.sheet) if ctx.sheet else ""
    settings = sdxl.Settings(controls=controls, reference=pose_methods.reference_views(ctx, ("full", "upper", "lower")), reference_weight=1.0,
                             steps=o["steps"], sampler="dpmpp_2m", scheduler="karras", checkpoint=sdxl.BASE, loras=list(o["loras"]), cfg=5.0,
                             negative=pose_methods.NEGATIVE_GENERIC + (", " + negative if negative else ""), denoise=o["denoise"])
    return comfy.resilient(sdxl.generate, prompt, seed, out, settings, w, h, None if o["init"] == "none" else start)


def board(folder: Path, sheet: str, keys: list) -> None:
    items = [("3D render", folder / f"renders_{sheet}.png")] + [(k, folder / f"{sheet}_{k}.png") for k in keys]
    items = [(k, p) for k, p in items if p.exists()]
    W, cols = 640, 3
    ims = [(k, Image.open(p).convert("RGB")) for k, p in items]
    ims = [(k, im.resize((W, int(im.height * W / im.width)))) for k, im in ims]
    H = max(im.height for _, im in ims) + 20
    rows = -(-len(ims) // cols)
    b = Image.new("RGB", (W * cols, H * rows), (20, 20, 26))
    d = ImageDraw.Draw(b)
    for i, (k, im) in enumerate(ims):
        x, y = (i % cols) * W, (i // cols) * H
        b.paste(im, (x, y + 20))
        d.text((x + 5, y + 4), f"{k} {VARIANTS.get(k, '')}", fill=(255, 200, 0))
    b.save(folder / f"board_{sheet}.png")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    slugs, sheet_names = sys.argv[1].split(","), sys.argv[2].split(",")
    keys = sys.argv[3].split(",") if len(sys.argv) > 3 else list(VARIANTS)
    comfy.ensure_server()
    OUT.mkdir(exist_ok=True)
    for slug in slugs:
        try:
            plan = forge.portable(json.loads((forge.CHARACTERS_DIR / slug / "plan.json").read_text(encoding="utf-8")))
            if "proportions_fit" not in plan:
                import fit_proportions
                plan["proportions_fit"], _ = fit_proportions.fit(forge.CHARACTERS_DIR / slug / "reference_rgba.png",
                                                                 work=OUT / f"_fit_{slug}.png")
            ch = forge.Character(slug, plan)
            print(f"[{slug}] model", flush=True)
            model = model3d.Model(model3d.build(ch, ch.seed + 77))
        except Exception as e:   # one character that fails must not lose the night
            import traceback
            traceback.print_exc()
            print(f"[{slug}] MODEL FAILED: {e!r}", flush=True)
            continue
        folder = OUT / slug
        folder.mkdir(parents=True, exist_ok=True)
        work = folder / "_work"
        work.mkdir(exist_ok=True)
        for sheet in sheet_names:
            plist = poses.sheet_groups()[sheet]
            columns, cell = sheets.layout(len(plist))
            start, depth, skel = tiles(model, plist, cell, columns, work, sheet)
            pair = Image.new("RGB", (Image.open(start).width, Image.open(start).height * 2))
            pair.paste(Image.open(start), (0, 0))
            pair.paste(Image.open(depth), (0, Image.open(start).height))
            pair.save(folder / f"renders_{sheet}.png")
            seed = ch.seed + zlib.crc32(sheet.encode()) % 100000
            for key in keys:
                o = VARIANTS[key]
                out = folder / f"{sheet}_{key}.png"
                if out.exists():
                    continue
                try:
                    clay = o["init"] == "clay"
                    if not o["single"]:
                        s0, d0, k0 = tiles(model, plist, cell, columns, work, sheet + ("_clay" if clay else ""), clay)
                        im = Image.open(s0)
                        generate(ch, plist, seed, o, s0, d0, k0, im.width, im.height, out)
                    else:
                        frames = []
                        for i, p in enumerate(plist):
                            s1, d1, k1 = tiles(model, [p], 1024, 1, work, f"{sheet}_{i}" + ("_clay" if clay else ""), clay)
                            part = work / f"{sheet}_{key}_{i}.png"
                            generate(ch, [p], seed + i, o, s1, d1, k1, 1024, 1024, part)
                            frames.append(Image.open(part).convert("RGB").resize((512, 512)))
                        cols = 2 if len(frames) <= 4 else 4
                        b = Image.new("RGB", (cols * 512, -(-len(frames) // cols) * 512), (128, 128, 128))
                        for i, f in enumerate(frames):
                            b.paste(f, ((i % cols) * 512, (i // cols) * 512))
                        b.save(out)
                    print(f"{slug} {sheet} {key} drawn", flush=True)
                except Exception as e:
                    print(f"{slug} {sheet} {key} FAILED: {e!r}", flush=True)
            board(folder, sheet, keys)
    print("lab3d finished", flush=True)


if __name__ == "__main__":
    main()
