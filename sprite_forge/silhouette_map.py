"""Synthesize a rough humanoid silhouette/depth map straight from our
skeleton keypoints - the same keypoints already drive the OpenPose
ControlNet, so this comes for free with no extra pose data needed.

Why: OpenPose alone is a *sparse stick figure* - thin lines and dots, with
huge amounts of "empty" canvas around the actual body that the model is
free to fill with anything (which is exactly where those stray extra
limbs/growths keep appearing). A second ControlNet conditioned on an actual
filled body-mass silhouette closes that loophole: there's no ambiguous
space left to hallucinate an extra appendage into, because the silhouette
map says "there is no body here" everywhere except the real limbs.

This isn't a *real* depth map (no true 3D geometry), just filled capsules
per bone with soft shading - close enough for a depth ControlNet to read as
"solid volume here, nothing there", which is the constraint we actually
need.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from pose_pack_import import (
    NOSE, NECK, RSHOULDER, RELBOW, RWRIST, LSHOULDER, LELBOW, LWRIST,
    RHIP, RKNEE, RANKLE, LHIP, LKNEE, LANKLE, HIP_CENTER, Point, _hip_center,
)

# (joint_a, joint_b, width_fraction_of_canvas_h) - widths tuned by eye.
# Torso is NOT here anymore - a fixed-width capsule down the body centerline
# was reading as a fat sausage regardless of the actual pose, since it
# ignored the real shoulder/hip spread. It's now a tapered polygon built
# directly from the shoulder and hip joints instead (see _torso_polygon).
CAPSULES = [
    (NECK, NOSE, 0.09),             # neck/head stub, head circle drawn separately
    (RSHOULDER, RELBOW, 0.065),
    (RELBOW, RWRIST, 0.05),
    (LSHOULDER, LELBOW, 0.065),
    (LELBOW, LWRIST, 0.05),
    (RHIP, RKNEE, 0.085),
    (RKNEE, RANKLE, 0.065),
    (LHIP, LKNEE, 0.085),
    (LKNEE, LANKLE, 0.065),
]

HEAD_RADIUS_FRAC = 0.065
BODY_GRAY = 190      # mid-bright "there is solid mass here"
BLUR_RADIUS_FRAC = 0.012
WAIST_PINCH = 0.18   # how much the waist tucks in toward center vs a straight shoulder-to-hip line


def _joint(points: list[Point], idx):
    if idx == HIP_CENTER:
        return _hip_center(points)
    return points[idx]


def _torso_polygon(points: list[Point]) -> list[tuple[float, float]] | None:
    """A 6-point tapered outline (shoulder -> waist -> hip, both sides)
    built from the pose's actual shoulder/hip joints, instead of a fixed
    fat capsule that looked the same width no matter the character's real
    build or how the torso was leaning in a given pose."""
    rs, ls, rh, lh = points[RSHOULDER], points[LSHOULDER], points[RHIP], points[LHIP]
    if None in (rs, ls, rh, lh):
        return None
    center_x = (rs[0] + ls[0] + rh[0] + lh[0]) / 4

    def waist(shoulder, hip):
        wx = shoulder[0] + (hip[0] - shoulder[0]) * 0.55
        wy = shoulder[1] + (hip[1] - shoulder[1]) * 0.55
        wx += (center_x - wx) * WAIST_PINCH
        return (wx, wy)

    return [rs, waist(rs, rh), rh, lh, waist(ls, lh), ls]


def render_silhouette(points: list[Point], canvas_w: int, canvas_h: int) -> Image.Image:
    im = Image.new("L", (canvas_w, canvas_h), 0)
    draw = ImageDraw.Draw(im)

    torso = _torso_polygon(points)
    if torso:
        draw.polygon(torso, fill=BODY_GRAY)
        # round the sharp polygon corners a bit so it doesn't look faceted
        r = canvas_h * 0.035
        for p in torso:
            draw.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=BODY_GRAY)
    else:
        # shoulder or hip data missing (rare) - fall back to a plain capsule
        # so there's at least *some* torso mass instead of a gap in the silhouette
        neck, hip_center = points[NECK], _hip_center(points)
        if neck and hip_center:
            width = canvas_h * 0.16
            draw.line([neck, hip_center], fill=BODY_GRAY, width=int(width))

    for a_idx, b_idx, width_frac in CAPSULES:
        a, b = _joint(points, a_idx), _joint(points, b_idx)
        if a is None or b is None:
            continue
        width = max(canvas_h * width_frac, 4)
        draw.line([a, b], fill=BODY_GRAY, width=int(width))
        r = width / 2
        for p in (a, b):
            draw.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=BODY_GRAY)

    nose = points[NOSE]
    neck = points[NECK]
    if nose:
        r = canvas_h * HEAD_RADIUS_FRAC
        cx, cy = nose
        if neck:
            cx = (nose[0] * 2 + neck[0]) / 3  # nudge head center back toward the neck a bit
            cy = (nose[1] * 2 + neck[1]) / 3
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=BODY_GRAY)

    blur = max(canvas_h * BLUR_RADIUS_FRAC, 1)
    return im.filter(ImageFilter.GaussianBlur(blur)).convert("RGB")
