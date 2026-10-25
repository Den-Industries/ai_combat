"""The proportions of a character MEASURED on its reference (not guessed by a language model): the five numbers of poses.PROFILE (head, torso,
legs, arms, width) that make the body the pipeline builds (the skeleton and the depth map of the stance) cover the body of the reference best.

    python fit_proportions.py <reference_rgba.png> [--write characters/<slug>/plan.json]

The silhouette of the reference is cleaned of what the body model has no bones for (the ears, the tail, a cape: a morphological opening), both
silhouettes are put on the same scale (the same height, the same feet line, the centre of mass at the same x) and the profile is searched
(a random search, then a coordinate descent) for the best overlap (intersection over union). Every control of every pose, and the rest
skeleton of the warp, is then built from the measured profile: a mouse is drawn on the body of a mouse, a bodybuilder on the body of a bodybuilder.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import body_depth  # noqa: E402
import poses       # noqa: E402

SIZE = 256
RANGES = dict(head=(0.8, 2.0), torso=(0.6, 1.3), legs=(0.5, 1.3), arms=(0.5, 1.3), width=(0.7, 2.0))
START = dict(head=1.0, torso=1.0, legs=1.0, arms=1.0, width=1.0)


def normalise(mask: np.ndarray) -> np.ndarray:
    """The silhouette in a SIZE x SIZE frame: the same height (85 % of the frame), standing on the same line, the centre of mass at the middle."""
    ys, xs = np.where(mask)
    if not len(xs):
        return np.zeros((SIZE, SIZE), bool)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    k = SIZE * 0.85 / crop.shape[0]
    crop = np.array(Image.fromarray(crop.astype(np.uint8) * 255).resize((max(round(crop.shape[1] * k), 1), round(crop.shape[0] * k)))) > 127
    out = np.zeros((SIZE, SIZE), bool)
    cy, cx = ndimage.center_of_mass(crop)
    top = SIZE - crop.shape[0] - round(SIZE * 0.05)
    left = round(SIZE / 2 - cx)
    for y in range(crop.shape[0]):
        row = crop[y]
        xs_ = np.where(row)[0] + left
        xs_ = xs_[(xs_ >= 0) & (xs_ < SIZE)]
        if 0 <= top + y < SIZE:
            out[top + y, xs_] = True
    return out


def reference_body(rgba: Path) -> np.ndarray:
    alpha = np.array(Image.open(rgba).convert("RGBA").resize((SIZE * 2, SIZE * 2)).getchannel("A")) > 128
    alpha = ndimage.binary_fill_holes(alpha)
    r = max(int(SIZE * 2 * 0.035), 3)   # what is thinner than the opening disk has no bones in the model: the ears, the tail tip, the hair spikes
    body = ndimage.binary_opening(alpha, structure=np.ones((2 * r + 1, 2 * r + 1)))
    labels, n = ndimage.label(body)
    if n > 1:
        sizes = ndimage.sum(body, labels, range(1, n + 1))
        body = labels == (int(np.argmax(sizes)) + 1)
    return normalise(body)


def model_body(profile: dict, stance: dict, path: Path) -> np.ndarray:
    poses.set_profile(profile, limits=False)
    pts = poses.side_pose(**stance)
    body_depth.render_body_depth(pts, path, SIZE, 1.0, 0.0)
    mask = np.array(Image.open(path).convert("L")) > 30
    return normalise(mask)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def fit(rgba: Path, stance: dict | None = None, seed: int = 1, work: Path | None = None) -> tuple[dict, float]:
    stance = stance or poses.STANCE
    work = work or HERE / "_fit.png"
    target = reference_body(rgba)
    rng = random.Random(seed)
    score = lambda prof: iou(model_body(prof, stance, work), target)
    best, best_score = dict(START), score(START)
    for _ in range(120):   # a random search over the whole box
        cand = {k: round(rng.uniform(*RANGES[k]), 2) for k in RANGES}
        s = score(cand)
        if s > best_score:
            best, best_score = cand, s
    step = 0.2
    while step >= 0.02:   # a coordinate descent with a shrinking step
        improved = False
        for k in RANGES:
            for sign in (1, -1):
                cand = dict(best)
                cand[k] = round(min(max(best[k] + sign * step, RANGES[k][0]), RANGES[k][1]), 3)
                s = score(cand)
                if s > best_score + 1e-4:
                    best, best_score, improved = cand, s, True
        if not improved:
            step /= 2
    return {k: round(v, 2) for k, v in best.items()}, best_score


def main() -> None:
    rgba = Path(sys.argv[1])
    profile, s = fit(rgba)
    print(json.dumps(profile), "iou", round(s, 3), "(human template:", round(iou(model_body(START, poses.STANCE, HERE / "_fit.png"), reference_body(rgba)), 3), ")")
    if "--write" in sys.argv:
        path = Path(sys.argv[sys.argv.index("--write") + 1])
        plan = json.loads(path.read_text(encoding="utf-8"))
        plan["proportions"] = profile
        path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
        print("written to", path)


if __name__ == "__main__":
    main()
