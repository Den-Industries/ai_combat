"""About a hundred ways to draw a creature (Pikachu) in the hard poses of a fighter (the jab at full extension, the low kick), all SDXL, for
the user to pick by eye. Groups:
    S  single frames at 1024 the way the pretty Pikachu (G1/G3/H7) was drawn: the skeleton in its own proportions, the IP-Adapter, the pixel LoRA
    B  the exact recipe of the approved reference H7 (skeleton 0.8 + the body depth in its proportions + LoRA 0.4 + IP 0.9) in the fighting poses
    P  "pair": the approved reference on the left half of the canvas, kept (inpainting); the frame drawn on the right half next to it
    D  the skeleton + a weak depth of the current 3D model (a hint of volume)
    M  the 3D path with four NEW models (four new front pictures, other seeds): is a good model only a matter of the front picture?
    X  two passes: a free pretty frame, then redrawn lightly next to the reference
    python pika_lab.py <slug> [keys]   -> _pika/<key>.png (two frames), _pika/board_<group>.png, _pika/fronts.png
"""
import json
import sys
from pathlib import Path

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

OUT = HERE / "_pika"
SIZE = 1024
NEG = ("scary, creepy, ugly, horror, deformed, distorted, mutated, extra arms, extra legs, extra heads, multiple characters, blurry, text, "
       "watermark, cropped, flat panels, paper cutout")
BASE = dict(mode="single", skel="fit", pose_s=0.8, pose_end=1.0, depth=None, depth_s=0.0, init=None, denoise=1.0, ip_w=0.9, ip_type="linear",
            lora=0.4, cfg=5.0, steps=24, seed=0, mesh=0, mascot=False)


def variants() -> dict:
    v, n = {}, 0
    for ps in (0.8, 1.0):
        for end in (0.6, 1.0):
            for ip in (0.7, 0.95):
                for lora in (0.4, 0.8):
                    n += 1
                    v[f"S{n:02d}"] = dict(pose_s=ps, pose_end=end, ip_w=ip, lora=lora)
    for ps in (0.8, 1.0):
        for ip in (0.7, 0.95):
            n += 1
            v[f"S{n:02d}"] = dict(skel="human", pose_s=ps, ip_w=ip)
    for w in (0.8, 1.2):
        for lora in (0.4, 0.8):
            n += 1
            v[f"S{n:02d}"] = dict(ip_type="style transfer", ip_w=w, lora=lora)
    for k in range(1, 9):
        n += 1
        v[f"S{n:02d}"] = {**v[f"S{k:02d}"], "seed": 1}
    for i, (ds, ps, lora) in enumerate([(a, b, c) for a in (0.35, 0.6) for b in (0.8, 1.0) for c in (0.4, 0.6)], 1):
        v[f"B{i:02d}"] = dict(depth="body", depth_s=ds, pose_s=ps, lora=lora)
    for i, (ps, ip, lora, ds) in enumerate([(a, b, c, d) for a in (0.8, 1.0) for b in (0.5, 0.9) for c in (0.4, 0.8) for d in (0.0, 0.4)], 1):
        v[f"P{i:02d}"] = dict(mode="pair", pose_s=ps, ip_w=ip, lora=lora, depth="body" if ds else None, depth_s=ds)
    for i, (ds, ip, init) in enumerate([(a, b, c) for a in (0.3, 0.5) for b in (0.7, 0.95) for c in (None, "clay")], 1):
        v[f"D{i:02d}"] = dict(depth="mesh", depth_s=ds, ip_w=ip, init=init, denoise=0.9 if init else 1.0)
    i = 0
    for m in (1, 2, 3, 4):
        for spec in (dict(init="clay", denoise=0.85, depth="mesh", depth_s=0.9, pose_s=0.0),
                     dict(depth="mesh", depth_s=0.4, pose_s=0.8),
                     dict(mode="pair", init="clay", denoise=0.9, depth="mesh", depth_s=0.7, pose_s=0.0),
                     dict(init="clay", denoise=0.85, depth="mesh", depth_s=0.9, pose_s=0.0, lora=0.8)):
            i += 1
            v[f"M{i:02d}"] = dict(spec, mesh=m)
    i = 0
    for dn in (0.35, 0.5):
        for ip in (0.6, 0.9):
            i += 1
            v[f"X{i:02d}"] = dict(mode="twopass", denoise=dn, ip_w=ip)
    for mascot in (True,):
        for spec in (dict(), dict(depth="body", depth_s=0.6), dict(mode="pair"), dict(ip_type="style transfer", ip_w=1.0)):
            i += 1
            v[f"X{i:02d}"] = dict(spec, mascot=mascot)
    return v


VARIANTS = variants()
FRAMES = lambda: [poses.sheet_groups()["strikes"][1], poses.sheet_groups()["strikes"][3]]


def flat(rgba: Path, out: Path, size: int = SIZE) -> Path:
    im = Image.open(rgba).convert("RGBA")
    bg = Image.new("RGBA", im.size, (128, 128, 128, 255))
    bg.alpha_composite(im)
    bg.convert("RGB").resize((size, size), Image.LANCZOS).save(out)
    return out


def skeleton_points(pose, o):
    if o["skel"] == "fit":
        return pose.points
    saved = dict(poses.PROFILE)
    poses.set_profile(None, limits=False)
    pts = None
    for name, group in poses.sheet_groups().items():
        for p in group:
            if p.name == pose.name:
                pts = p.points
    poses.PROFILE.update(saved)
    return pts


def controls_for(ch, models, pose, o, work: Path) -> tuple[list, Image.Image | None]:
    """(controls (image, net, strength, end) at SIZE, the start picture or None) of one frame."""
    pts = skeleton_points(pose, o)
    out, start = [], None
    if o["pose_s"]:
        out.append((Image.open(poses.render_skeleton(pts, work / "_sk.png", SIZE)).convert("RGB"), sdxl.OPENPOSE, o["pose_s"], o["pose_end"]))
    if o["depth"] == "body":
        out.append((Image.open(body_depth.render_body_depth(pose.points, work / "_bd.png", SIZE, 1.0, 0.008)).convert("RGB"), sdxl.DEPTH, o["depth_s"], 1.0))
    model = models.get(o["mesh"])
    if model is not None and (o["depth"] == "mesh" or o["init"] == "clay"):
        r = model.render_pose(pose.points, SIZE, clay=True)
        if o["depth"] == "mesh":
            out.append((r["depth"], sdxl.DEPTH, o["depth_s"], 1.0))
        if o["init"] == "clay":
            s = Image.new("RGBA", (SIZE, SIZE), colour_guide.BACKGROUND + (255,))
            s.alpha_composite(r["colour"].filter(ImageFilter.GaussianBlur(SIZE * 0.012)))
            start = s.convert("RGB")
    return out, start


def prompt_for(ch, pose, o, pair: bool) -> str:
    look = "a cute friendly mascot character, " if o["mascot"] else ""
    head = (f"Two pictures of the same character side by side: on the left standing, on the right {poses.action_of(pose)}. "
            if pair else f"A single 2d game sprite of the character {poses.action_of(pose)}. ")
    return (f"{ch.context.identity} {head}{look}full body, side view facing right, exactly two arms and two legs, one head, 16-bit pixel art "
            f"game sprite with clean sharp outlines, plain flat light gray background")


def one(ch, models, views, pose, o, seed: int, out: Path, work: Path, first: Path | None = None) -> Path:
    pair = o["mode"] == "pair" or (o["mode"] == "twopass" and first is not None)
    controls, start = controls_for(ch, models, pose, o, work)
    if o["mode"] == "twopass" and first is not None:
        start = Image.open(first).convert("RGB").resize((SIZE, SIZE))
    w = SIZE * 2 if pair else SIZE
    ctl = []
    for i, (im, net, s, end) in enumerate(controls):
        canvas = Image.new("RGB", (w, SIZE))
        canvas.paste(im, (SIZE if pair else 0, 0))
        path = work / f"_c{i}.png"
        canvas.save(path)
        ctl.append(sdxl.Control(path, net, s, end))
    init = mask = None
    if pair:
        canvas = Image.new("RGB", (w, SIZE), colour_guide.BACKGROUND)
        canvas.paste(Image.open(ch.reference).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS), (0, 0))
        if start is not None:
            canvas.paste(start, (SIZE, 0))
        init = work / "_init.png"
        canvas.save(init)
        m = Image.new("RGB", (w, SIZE))
        m.paste((255, 255, 255), (SIZE, 0, w, SIZE))
        mask = work / "_mask.png"
        m.save(mask)
    elif start is not None:
        init = work / "_init.png"
        start.save(init)
    denoise = o["denoise"] if (start is not None) else 1.0
    settings = sdxl.Settings(controls=ctl, reference=views, reference_weight=o["ip_w"], ip_weight_type=o["ip_type"], steps=o["steps"],
                             sampler="dpmpp_2m", scheduler="karras", checkpoint=sdxl.BASE, loras=[(sdxl.PIXEL, o["lora"])] if o["lora"] else [],
                             cfg=o["cfg"], negative=sdxl.NEGATIVE + ", " + NEG, denoise=denoise if init is not None else 1.0, mask=mask)
    raw = work / "_raw.png"
    comfy.resilient(sdxl.generate, prompt_for(ch, pose, o, pair), seed, raw, settings, w, SIZE, init)
    im = Image.open(raw).convert("RGB")
    if pair:
        im = im.crop((SIZE, 0, w, SIZE))
    im.save(out)
    return out


def build_models(ch) -> dict:
    """The current model (0) and four new ones from front pictures drawn with other seeds."""
    models = {0: ch.model}
    original = ch.dir
    for k in (1, 2, 3, 4):
        ch.dir = OUT / f"_mesh{k}"
        ch.dir.mkdir(parents=True, exist_ok=True)
        try:
            models[k] = model3d.Model(model3d.build(ch, ch.seed + 1000 * k))
        except Exception as e:
            print(f"mesh {k} FAILED: {e!r}", flush=True)
        ch.dir = original
    fronts = [ch.dir / "model3d" / "front_rgba.png"] + [OUT / f"_mesh{k}" / "model3d" / "front_rgba.png" for k in (1, 2, 3, 4)]
    fronts = [f for f in fronts if f.exists()]
    board = Image.new("RGB", (300 * len(fronts), 440), (110, 110, 118))
    for i, f in enumerate(fronts):
        im = Image.open(f).convert("RGBA")
        im.thumbnail((300, 440))
        board.paste(im, (i * 300, 0), im)
        ImageDraw.Draw(board).text((i * 300 + 6, 6), f"mesh {i}", fill=(255, 220, 0))
    board.save(OUT / "fronts.png")
    return models


def boards(keys: list) -> None:
    for group in sorted({k[0] for k in keys}):
        items = [(k, OUT / f"{k}.png") for k in keys if k[0] == group and (OUT / f"{k}.png").exists()]
        if not items:
            continue
        W, cols = 600, 4
        H = W // 2 + 22
        b = Image.new("RGB", (W * cols, H * (-(-len(items) // cols))), (18, 18, 22))
        d = ImageDraw.Draw(b)
        for i, (k, p) in enumerate(items):
            x, y = (i % cols) * W, (i // cols) * H
            b.paste(Image.open(p).convert("RGB").resize((W, W // 2)), (x, y + 22))
            d.text((x + 6, y + 5), f"{k} {VARIANTS[k]}", fill=(255, 210, 0))
        b.save(OUT / f"board_{group}.png")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    slug = sys.argv[1]
    keys = sys.argv[2].split(",") if len(sys.argv) > 2 else list(VARIANTS)
    comfy.ensure_server()
    OUT.mkdir(exist_ok=True)
    work = OUT / "_work"
    work.mkdir(exist_ok=True)
    plan = forge.portable(json.loads((forge.CHARACTERS_DIR / slug / "plan.json").read_text(encoding="utf-8")))
    ch = forge.Character(slug, plan)
    views = ch.views()
    models = build_models(ch) if any(k[0] in "MD" for k in keys) else {}
    for key in keys:
        target = OUT / f"{key}.png"
        if target.exists():
            continue
        o = {**BASE, **VARIANTS[key]}
        try:
            frames = []
            for j, pose in enumerate(FRAMES()):
                seed = ch.seed + 500 + 37 * j + 1000 * o["seed"]
                f = work / f"_{key}_{j}.png"
                if o["mode"] == "twopass":
                    first = one(ch, models, views, pose, {**o, "mode": "single", "denoise": 1.0}, seed, work / f"_{key}_{j}_p1.png", work)
                    one(ch, models, views, pose, o, seed + 1, f, work, first=first)
                else:
                    one(ch, models, views, pose, o, seed, f, work)
                frames.append(Image.open(f).convert("RGB"))
            pair = Image.new("RGB", (SIZE * 2, SIZE))
            for j, im in enumerate(frames):
                pair.paste(im, (j * SIZE, 0))
            pair.resize((SIZE, SIZE // 2)).save(target)
            print(f"{key} drawn", flush=True)
        except Exception as e:
            print(f"{key} FAILED: {e!r}", flush=True)
        boards(keys)
    boards(keys)
    print("pika_lab finished", flush=True)


if __name__ == "__main__":
    main()
