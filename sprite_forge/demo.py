"""demo/ of a character: one GIF per animation on a stage with a ground line (so a figure that floats, slides
or jitters is obvious at once), a slideshow of the special moves and a GIF of the ragdoll flying apart the way
the game does it (fighting_game.RagdollPiece). For looking at a character and for debugging the pipeline.

Usage: python demo.py characters/<slug>
"""
import json
import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw

import poses
import puppet
import ragdoll
import sprites

SCALE = 2
BG_TOP, BG_BOTTOM = (34, 32, 46), (14, 13, 20)
GROUND = (90, 86, 110)


def strip_frames(path: Path) -> list[Image.Image]:
    sheet = Image.open(path).convert("RGBA")
    cell = sheet.height
    return [sheet.crop((i * cell, 0, (i + 1) * cell, cell)) for i in range(sheet.width // cell)]


def _background(size: int) -> Image.Image:
    bg = Image.new("RGB", (size, size))
    d = ImageDraw.Draw(bg)
    for y in range(size):
        t = y / size
        d.line([(0, y), (size, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(BG_TOP, BG_BOTTOM)))
    return bg


def stage(frame: Image.Image, label: str, scroll: int = 0, lift: int = 0) -> Image.Image:
    """The frame on the stage: ground line at the baseline the sprites are aligned to, scrolling ticks."""
    size = frame.width * SCALE
    im = _background(size)
    d = ImageDraw.Draw(im)
    y = int(size * sprites.BASELINE)
    d.line([(0, y), (size, y)], fill=GROUND, width=2)
    for x in range(-(scroll % 48), size, 48):
        d.line([(x, y), (x - 10, y + 12)], fill=GROUND, width=2)
    big = frame.resize((size, size), Image.NEAREST)
    canvas = im.convert("RGBA")
    canvas.alpha_composite(big, (0, -lift))
    ImageDraw.Draw(canvas).text((8, 6), label, fill=(255, 176, 32))
    return canvas.convert("RGB")


def save_gif(frames: list[Image.Image], durations: list[int], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=False)


AIR = {"jump", "fall", "air_forward", "air_up", "air_down"}   # one frame in the air: the arc is the animation


def animation_gifs(char_dir: Path, package: dict, out: Path) -> None:
    """One GIF per animation: a cycle loops three times (the run scrolls the ground), a move is shown between two frames of idle."""
    frames_of = {name: strip_frames(char_dir / entry["spritesheet"]) for name, entry in package["animations"].items()}
    guard = frames_of["idle"][0]
    for name, entry in package["animations"].items():
        frames, ms = frames_of[name], int(1000 / entry["fps"])
        if entry["loop"]:
            scroll = 34 if name == "run" else 0
            save_gif([stage(f, f"{name} {i + 1}/{len(frames)}", scroll=i * scroll) for i, f in enumerate(frames)] * 3,
                     [ms] * len(frames) * 3, out / f"{name}.gif")
        elif name in AIR:
            arc = [int(round(math.sin(math.pi * t / 11) * 70)) for t in range(12)]
            seq = [guard] + [frames[0]] * 12 + [guard]
            save_gif([stage(f, name, lift=l) for f, l in zip(seq, [0] + arc + [0])], [200] + [60] * 12 + [200], out / f"{name}.gif")
        else:
            seq = [guard] + frames + [frames[-1], guard]
            save_gif([stage(f, name) for f in seq], [200] + [ms * 2] * len(frames) + [300, 200], out / f"{name}.gif")


def specials_gif(char_dir: Path, package: dict, out: Path) -> None:
    items = [(package["ultimate"]["name"] + " (ultimate)", package["ultimate"]["image"])]
    items += [(f"{m['name']} ({m['slot']})", m["image"]) for m in package["specials"]]
    frames = []
    for label, path in items:
        im = Image.open(char_dir / path).convert("RGBA")
        canvas = _background(512).convert("RGBA")
        im.thumbnail((500, 470), Image.LANCZOS)
        canvas.alpha_composite(im, ((512 - im.width) // 2, 500 - im.height))
        ImageDraw.Draw(canvas).text((8, 6), label, fill=(255, 176, 32))
        frames.append(canvas.convert("RGB"))
    save_gif(frames, [1100] * len(frames), out / "specials.gif")


def ragdoll_gif(char_dir: Path, package: dict, out: Path) -> None:
    """The assembled body, then the KO: every part flies off with the game's physics (gravity, bounce, spin)."""
    parts_dir = char_dir / package["ragdoll_parts_dir"]
    manifest = json.loads((parts_dir / "manifest.json").read_text(encoding="utf-8"))
    size = poses.CANVAS
    floor = size * sprites.BASELINE
    rng = random.Random(4)
    pieces = []
    for name, info in manifest.items():
        img = Image.open(parts_dir / info["file"]).convert("RGBA")
        cx, cy = info["origin"][0] + img.width / 2, info["origin"][1] + img.height / 2   # center in the assembled body
        pieces.append({"img": img, "x": cx, "y": cy, "vx": rng.uniform(-6, 6), "vy": rng.uniform(-16, -6),
                       "spin": rng.uniform(-14, 14), "angle": 0.0})
    frames = []

    def draw() -> Image.Image:
        im = _background(size).convert("RGBA")
        d = ImageDraw.Draw(im)
        d.line([(0, floor), (size, floor)], fill=GROUND, width=2)
        for p in pieces:
            r = p["img"].rotate(p["angle"], expand=True, resample=Image.BICUBIC)
            im.alpha_composite(r, (int(p["x"] - r.width / 2), int(p["y"] - r.height / 2)))
        d.text((8, 6), "ragdoll (KO)", fill=(255, 176, 32))
        return im.convert("RGB")

    still = draw()
    frames += [still] * 10
    for _ in range(70):
        for p in pieces:
            p["vy"] += 1.1
            p["x"] += p["vx"]
            p["y"] += p["vy"]
            p["angle"] += p["spin"]
            bottom = p["y"] + p["img"].height / 2
            if bottom > floor:
                p["y"] = floor - p["img"].height / 2
                p["vy"] *= -0.35
                p["vx"] *= 0.7
                p["spin"] *= 0.6
        frames.append(draw())
    save_gif(frames, [90] * 10 + [45] * 70, out / "ragdoll.gif")


def fall_gif(char_dir: Path, package: dict, out: Path) -> None:
    """The knockdown: the T-pose body of the ragdoll is a rigid-body doll (ragdoll.simulate_fall: a capsule per bone, pivot joints with limits,
    gravity, a floor) that is thrown and falls and lies there; the picture is skinned to its bones (puppet.skin: a mesh over the picture,
    one piece, no cuts). Drawn small and pixelated like the sprites."""
    small = Image.open((char_dir / package["ragdoll_parts_dir"]).parent / "assembled.png").convert("RGBA")
    rest = poses.ragdoll_pose().points
    size, grid, k = poses.CANVAS, 128, 0.5
    stage_floor = int(size * sprites.BASELINE)
    sim_floor, wide, margin = 470.0, 4 * poses.CANVAS, 1.5 * poses.CANVAS   # the doll moves on a canvas four times as wide as it was drawn on
    figure = Image.new("RGBA", (int(wide), int(wide)), (0, 0, 0, 0))   # one pixel per canvas unit is enough for a picture shown at half that
    figure.alpha_composite(small.resize((poses.CANVAS, poses.CANVAS), Image.LANCZOS), (int(margin), int(margin)))
    shifted = [None if p is None else (p[0] + margin, p[1] + margin) for p in rest]
    frames = []
    for moves in ragdoll.simulate_fall(rest, floor=sim_floor):
        torso_x = moves[1][1]
        posed = puppet.skin(figure, shifted, [(turn, x + margin, y + margin) for turn, x, y in moves], int(wide), units=wide)
        posed = posed.resize((int(wide * k), int(wide * k)), Image.BILINEAR)
        x0, y0 = int(size * 0.5 - (torso_x + margin) * k), int(stage_floor - (sim_floor + margin) * k)
        layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        layer.alpha_composite(posed, (max(x0, 0), max(y0, 0)), (max(-x0, 0), max(-y0, 0)))
        layer = layer.resize((grid, grid), Image.BOX)
        layer.putalpha(layer.getchannel("A").point(lambda v: 255 if v >= 128 else 0))
        im = _background(size).convert("RGBA")
        ImageDraw.Draw(im).line([(0, stage_floor), (size, stage_floor)], fill=GROUND, width=2)
        im.alpha_composite(layer.resize((size, size), Image.NEAREST))
        ImageDraw.Draw(im).text((8, 6), "knockdown (rag doll)", fill=(255, 176, 32))
        frames.append(im.convert("RGB"))
    save_gif(frames + [frames[-1]] * 16, [42] * len(frames) + [60] * 16, out / "fall_ragdoll.gif")


def make_demos(char_dir: Path, package: dict) -> Path:
    out = char_dir / "demo"
    out.mkdir(exist_ok=True)
    animation_gifs(char_dir, package, out)
    specials_gif(char_dir, package, out)
    ragdoll_gif(char_dir, package, out)
    fall_gif(char_dir, package, out)
    return out


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    print("saved", make_demos(folder, json.loads((folder / "character_package.json").read_text(encoding="utf-8"))))
