"""In-between frames for a move: three cheap ways side by side (a GIF per move), to choose by eye.

    python tween_lab.py <slug> <move> [<move> ...]      move: jab, hook, low_kick, high_kick, run (the frames in characters/<slug>/frames)
        -> characters/<slug>/demo/tween_<move>.gif: the four panels  ORIGINAL | SKELETON WARP | OPTICAL FLOW | SMEAR + HOLD + SQUASH

  SKELETON WARP   the nearest drawn frame is bent to the skeleton between the two poses (puppet.skin: the mesh of the picture follows the
                  bones, no tears), two frames in every gap, no model, CPU. (The pipeline uses this one: forge.INBETWEEN.)
  OPTICAL FLOW    the two drawn frames are blended along the motion between them (OpenCV DIS flow both ways), two frames in every gap.
  SMEAR           no new frames: the fastest frame gets an afterimage trail, the key frames are held longer, the contact frame is squashed.
Every panel lasts the same time. All frames are scaled, placed and pixelated like the sprites of the pipeline.
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import demo
import poses
import puppet
import sprites

STEP_MS = 150      # a drawn frame
GAPS = 2           # in-between frames in a gap


def frame_of(folder: Path, name: str) -> Image.Image:
    return Image.open(folder / "frames" / f"{name}.png").convert("RGBA").resize((poses.CANVAS, poses.CANVAS), Image.LANCZOS)


def flow_blend(a: Image.Image, b: Image.Image, t: float) -> Image.Image:
    """The picture t of the way from a to b: both are carried along the optical flow between them and blended."""
    def premult(im):
        arr = np.array(im).astype(np.float32)
        arr[..., :3] *= arr[..., 3:] / 255.0
        return arr
    pa, pb = premult(a), premult(b)
    gray = lambda arr: cv2.cvtColor(np.clip(arr[..., :3] + arr[..., 3:] * 0.5, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    ga, gb = gray(pa), gray(pb)
    flow_ab, flow_ba = dis.calc(ga, gb, None), dis.calc(gb, ga, None)
    h, w = ga.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    from_a = cv2.remap(pa, gx + t * flow_ba[..., 0], gy + t * flow_ba[..., 1], cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    from_b = cv2.remap(pb, gx + (1 - t) * flow_ab[..., 0], gy + (1 - t) * flow_ab[..., 1], cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    mix = from_a * (1 - t) + from_b * t
    alpha = mix[..., 3:]
    rgb = np.where(alpha > 1, mix[..., :3] / np.maximum(alpha / 255.0, 1e-3), 0)
    return Image.fromarray(np.clip(np.concatenate([rgb, alpha], axis=2), 0, 255).astype(np.uint8), "RGBA")


def smear(frame: Image.Image, trail: list[Image.Image]) -> Image.Image:
    """The frame with the earlier positions of the motion faintly behind it (an afterimage trail), and squashed a little along the motion."""
    out = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    for i, ghost in enumerate(trail):
        faded = ghost.copy()
        faded.putalpha(faded.getchannel("A").point(lambda v, k=0.18 + 0.12 * i: int(v * k)))
        out.alpha_composite(faded)
    out.alpha_composite(frame)
    w, h = out.size
    box = out.getchannel("A").getbbox()
    squashed = out.resize((int(w * 1.07), int(h * 0.95)), Image.LANCZOS)
    canvas = Image.new("RGBA", out.size, (0, 0, 0, 0))
    canvas.alpha_composite(squashed.crop(((squashed.width - w) // 2, squashed.height - h, (squashed.width - w) // 2 + w, squashed.height)) if box else squashed)
    return canvas


def render(frames: list[Image.Image], durations: list[int], anchor, scale: float, look, label: str) -> list[tuple[Image.Image, int]]:
    out = []
    for im, ms in zip(frames, durations):
        placed = sprites.pixelate(sprites.align_on_canvas(im, 0.0, scale=scale, anchor=anchor), look)
        out.append((demo.stage(placed, label).resize((384, 384), Image.NEAREST), ms))
    return out


def on_ticks(seq: list[tuple[Image.Image, int]], tick: int = 30) -> list[Image.Image]:
    ticks = []
    for im, ms in seq:
        ticks += [im] * max(ms // tick, 1)
    return ticks


def main() -> None:
    slug, move_names = sys.argv[1], sys.argv[2:]
    folder = HERE / "characters" / slug
    look = sprites.reference_look(folder / "reference_rgba.png")
    table = poses.all_poses()
    for move in move_names:
        names = sorted((n for n in table if n.startswith(move + "_")), key=lambda n: int(n.rsplit("_", 1)[1]))
        keys = [frame_of(folder, n) for n in names]
        pts = [table[n].points for n in names]
        scale = sprites.frame_scales([Image.open(folder / "frames" / f"{n}.png") for n in names[:1]], [poses.body_height(pts[0])], poses.STANDING_HEIGHT, 1.0)[0]
        scale /= keys[0].width / Image.open(folder / "frames" / f"{names[0]}.png").width
        anchor = sprites.anchor_of(keys[0], scale)
        lab = lambda tag: f"{tag}"
        # ORIGINAL
        original = render(keys, [STEP_MS] * len(keys), anchor, scale, look, "original")
        # SKELETON WARP and OPTICAL FLOW: two in-betweens in every gap, the last frame of the move is not followed by any
        warp_f, flow_f, durations = [], [], []
        for i in range(len(keys) - 1):
            warp_f.append(keys[i]); flow_f.append(keys[i])
            for g in range(1, GAPS + 1):
                t = g / (GAPS + 1)
                nearest = i if t < 0.5 else i + 1
                warp_f.append(puppet.inbetween(keys[nearest], pts[nearest], puppet.between_points(pts[i], pts[i + 1], t)))
                flow_f.append(flow_blend(keys[i], keys[i + 1], t))
            durations += [STEP_MS // (GAPS + 1)] * (GAPS + 1)
        warp_f.append(keys[-1]); flow_f.append(keys[-1]); durations.append(STEP_MS)
        warped = render(warp_f, durations, anchor, scale, look, "skeleton warp")
        flowed = render(flow_f, durations, anchor, scale, look, "optical flow")
        # SMEAR + HOLD + SQUASH: the same frames, the frame the fastest motion ends in gets the trail, key frames are held
        speeds = [sum(math.hypot(p[0] - q[0], p[1] - q[1]) for p, q in zip(pts[i], pts[i + 1]) if p and q) for i in range(len(keys) - 1)]
        fast = int(np.argmax(speeds)) + 1
        trail = [flow_blend(keys[fast - 1], keys[fast], t) for t in (0.25, 0.5, 0.75)]
        held = list(keys)
        held[fast] = smear(keys[fast], trail)
        times = [STEP_MS] * len(keys)
        times[fast] = STEP_MS - 50
        times[0] = STEP_MS + 50 if len(keys) == 2 else STEP_MS
        times[-1] = STEP_MS + (50 if fast != len(keys) - 1 else 0) + (50 if len(keys) > 2 else 0)
        smeared = render(held, times, anchor, scale, look, "smear + hold + squash")
        panels = [on_ticks(s) for s in (original, warped, flowed, smeared)]
        total = max(len(p) for p in panels)
        gif = []
        for k in range(total * 3):
            row = Image.new("RGB", (384 * 4, 384))
            for c, p in enumerate(panels):
                row.paste(p[k % len(p)], (c * 384, 0))
            gif.append(row)
        out = folder / "demo" / f"tween_{move}.gif"
        gif[0].save(out, save_all=True, append_images=gif[1:], duration=90, loop=0)
        print("saved", out, flush=True)


if __name__ == "__main__":
    main()
