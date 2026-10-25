"""Cut a rendered character into per-limb sprites by nearest-bone pixel
assignment. Originally built to test rigid part rotation as an alternative
to per-frame SD generation (rotate cut-out limbs to match new poses instead
of regenerating them) - rejected early on for visible seams at joints under
large rotations (the classic paper-doll problem). What's left and actually
in use is the segmentation itself: generate_ragdoll.py renders one
limb-separated reference pose, cuts it into pieces with segment_parts(), and
ships those pieces (plus composite_parts() for an assembled preview) as
ragdoll physics parts - which never needed the rotation step, since a
ragdoll's parts get posed by physics, not by us.
"""
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from pose_pack_import import (
    NOSE, NECK, RSHOULDER, RELBOW, RWRIST, LSHOULDER, LELBOW, LWRIST,
    RHIP, RKNEE, RANKLE, LHIP, LKNEE, LANKLE, REYE, LEYE, REAR, LEAR,
    HIP_CENTER, BODY_POINTS, Point, _hip_center,
)
from silhouette_map import _torso_polygon

# Parts for segmentation: (name, joint_a, joint_b). Torso is modeled as one
# fat "bone" from chest-center to hip-center rather than a real polygon -
# simple, and nearest-bone assignment naturally gives it a wide silhouette
# since it's the only part claiming that whole central region.
PARTS = [
    ("head", NECK, NOSE),
    ("torso", "CHEST", HIP_CENTER),
    ("r_upper_arm", RSHOULDER, RELBOW),
    ("r_forearm", RELBOW, RWRIST),
    ("l_upper_arm", LSHOULDER, LELBOW),
    ("l_forearm", LELBOW, LWRIST),
    ("r_thigh", RHIP, RKNEE),
    ("r_shin", RKNEE, RANKLE),
    ("l_thigh", LHIP, LKNEE),
    ("l_shin", LKNEE, LANKLE),
]

# Compositing order, back to front. "L" side drawn first (assumed far/back
# in our canonical pose convention), "R" side last (near/front) - see
# note in build_rig_reference_pose if this reads backwards once rendered.
Z_ORDER = ["l_shin", "l_thigh", "l_forearm", "l_upper_arm", "torso", "head",
           "r_thigh", "r_shin", "r_upper_arm", "r_forearm"]


def polar(origin: tuple[float, float], length: float, angle_deg: float) -> tuple[float, float]:
    """angle=0 points straight down, increasing clockwise (0=down, 90=right,
    180=up, 270=left) - matches image y-down coordinates."""
    rad = math.radians(angle_deg)
    return (origin[0] + length * math.sin(rad), origin[1] + length * math.cos(rad))


def build_rig_reference_pose(canvas_w: int, canvas_h: int) -> list[Point]:
    """A limb-separated 'reference sheet' pose (arms out, wide stance) -
    not meant to look like a natural fighting stance, just to keep every
    limb visually isolated from the torso and from each other so the
    nearest-bone segmentation below has clean boundaries to work with."""
    hip_center = (canvas_w / 2, canvas_h * 0.53)
    neck = polar(hip_center, canvas_h * 0.24, 180)
    nose = polar(neck, canvas_h * 0.08, 165)

    r_shoulder = polar(neck, canvas_h * 0.08, 105)
    l_shoulder = polar(neck, canvas_h * 0.08, 255)
    r_elbow = polar(r_shoulder, canvas_h * 0.17, 80)
    r_wrist = polar(r_elbow, canvas_h * 0.16, 65)
    l_elbow = polar(l_shoulder, canvas_h * 0.17, 280)
    l_wrist = polar(l_elbow, canvas_h * 0.16, 295)

    r_hip = polar(hip_center, canvas_h * 0.06, 105)
    l_hip = polar(hip_center, canvas_h * 0.06, 255)
    r_knee = polar(r_hip, canvas_h * 0.21, 20)
    r_ankle = polar(r_knee, canvas_h * 0.19, 15)
    l_knee = polar(l_hip, canvas_h * 0.21, 340)
    l_ankle = polar(l_knee, canvas_h * 0.19, 345)

    r_eye = polar(nose, canvas_h * 0.02, 140)
    l_eye = polar(nose, canvas_h * 0.02, 200)
    r_ear = polar(r_eye, canvas_h * 0.025, 100)
    l_ear = polar(l_eye, canvas_h * 0.025, 260)

    points: list[Point] = [None] * BODY_POINTS
    points[NOSE], points[NECK] = nose, neck
    points[RSHOULDER], points[RELBOW], points[RWRIST] = r_shoulder, r_elbow, r_wrist
    points[LSHOULDER], points[LELBOW], points[LWRIST] = l_shoulder, l_elbow, l_wrist
    points[RHIP], points[RKNEE], points[RANKLE] = r_hip, r_knee, r_ankle
    points[LHIP], points[LKNEE], points[LANKLE] = l_hip, l_knee, l_ankle
    points[REYE], points[LEYE], points[REAR], points[LEAR] = r_eye, l_eye, r_ear, l_ear
    return points


def _joint(points: list[Point], idx) -> Point:
    if idx == HIP_CENTER:
        return _hip_center(points)
    if idx == "CHEST":
        return ((points[RSHOULDER][0] + points[LSHOULDER][0]) / 2,
                (points[RSHOULDER][1] + points[LSHOULDER][1]) / 2)
    return points[idx]


def segment_parts(image: Image.Image, points: list[Point]) -> dict[str, Image.Image]:
    """Split into per-limb sprites in two passes:

    1. Torso: claimed directly from the same tapered shoulder/hip polygon
       silhouette_map.py uses for rendering, not nearest-bone distance to a
       single chest-to-hip line - that line-based version drew torso as a
       generic diamond that ate into the shoulder/hip pixels the arm and leg
       parts should have kept.
    2. Every remaining foreground pixel goes to whichever limb (joint_a,
       joint_b) line segment it's geometrically closest to. No extra model
       needed - pure geometry against the joints we already have from
       generating this image with ControlNet in the first place.
    """
    rgba = image.convert("RGBA")
    alpha = np.array(rgba.getchannel("A"))
    h, w = alpha.shape
    fg = alpha > 10

    torso_mask = np.zeros((h, w), dtype=bool)
    torso_poly = _torso_polygon(points)
    if torso_poly:
        poly_im = Image.new("L", (w, h), 0)
        ImageDraw.Draw(poly_im).polygon(torso_poly, fill=255)
        torso_mask = np.array(poly_im) > 0

    parts = {}
    torso_sel = fg & torso_mask
    if torso_sel.any():
        part_alpha = np.zeros((h, w), dtype=np.uint8)
        part_alpha[torso_sel] = alpha[torso_sel]
        part_img = rgba.copy()
        part_img.putalpha(Image.fromarray(part_alpha, mode="L"))
        parts["torso"] = part_img

    remaining = fg & ~torso_mask
    ys, xs = np.nonzero(remaining)
    px = np.stack([xs, ys], axis=1).astype(np.float64)

    seg_starts, seg_ends, names = [], [], []
    for name, a_idx, b_idx in PARTS:
        if name == "torso":
            continue  # handled above via the polygon, not the crude centerline
        a, b = _joint(points, a_idx), _joint(points, b_idx)
        if a is None or b is None:
            continue
        seg_starts.append(a)
        seg_ends.append(b)
        names.append(name)
    seg_starts = np.array(seg_starts)
    seg_ends = np.array(seg_ends)

    ab = seg_ends - seg_starts
    ab_len2 = np.sum(ab ** 2, axis=1)
    ab_len2[ab_len2 == 0] = 1e-6

    best_dist = np.full(len(px), np.inf)
    best_part = np.full(len(px), -1, dtype=int)
    for i in range(len(names)):
        ap = px - seg_starts[i]
        t = np.clip((ap @ ab[i]) / ab_len2[i], 0, 1)
        closest = seg_starts[i] + t[:, None] * ab[i]
        d = np.sum((px - closest) ** 2, axis=1)
        mask = d < best_dist
        best_dist[mask] = d[mask]
        best_part[mask] = i

    for i, name in enumerate(names):
        part_alpha = np.zeros((h, w), dtype=np.uint8)
        sel = best_part == i
        part_alpha[ys[sel], xs[sel]] = alpha[ys[sel], xs[sel]]
        part_img = rgba.copy()
        part_img.putalpha(Image.fromarray(part_alpha, mode="L"))
        parts[name] = part_img
    return parts


def composite_parts(posed_parts: dict[str, Image.Image], canvas_w: int, canvas_h: int) -> Image.Image:
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    for name in Z_ORDER:
        if name in posed_parts:
            canvas.alpha_composite(posed_parts[name])
    return canvas
