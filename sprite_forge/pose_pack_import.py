"""Render the Action-Poses-pack JSON keypoints (raw pixel coordinates, one
independent photo per pose, all different framing/scale/model) into our
canonical OpenPose COCO-18 format as a smooth animation.

Two problems with just normalizing-and-rendering each picked photo directly
(the first version of this module):
  1. Bounding-box-based scaling has no fixed pivot - a crouched pose and a
     standing pose get scaled to fill the same box, so the character's core
     visibly jumps around frame to frame instead of pivoting from one place.
     Fixed by anchoring every pose on its hip-center at a fixed canvas
     position, scaled by torso length (neck-to-hip), which stays far more
     stable across different poses than full-body bbox height does.
  2. 4-5 hand-picked photos strung directly together reads as a slideshow,
     not a motion - each pair of keyframes can be a big jump in joint
     angles. Fixed by linearly interpolating keypoints between consecutive
     keyframes (with an ease-in-out curve) to synthesize in-between frames,
     the same way you'd tween keyframes in any animation tool.

Colors/limb sequence/line weights match comfyui_controlnet_aux's
draw_bodypose exactly (verified against its source), since that's the
convention control_v11p_sd15_openpose was trained on.
"""
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

LIMB_SEQ = [
    (2, 3), (2, 6), (3, 4), (4, 5),
    (6, 7), (7, 8), (2, 9), (9, 10),
    (10, 11), (2, 12), (12, 13), (13, 14),
    (2, 1), (1, 15), (15, 17), (1, 16),
    (16, 18),
]  # 1-indexed, matches the official OpenPose/ControlNet convention

COLORS = [
    (255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0),
    (85, 255, 0), (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255),
    (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255), (170, 0, 255),
    (255, 0, 255), (255, 0, 170), (255, 0, 85),
]

STICKWIDTH = 4
JOINT_RADIUS = 4
BODY_POINTS = 18  # keypoints[18:] in these files are undetected hand points

# 0-indexed COCO-18 joint indices
NOSE, NECK, RSHOULDER, RELBOW, RWRIST = 0, 1, 2, 3, 4
LSHOULDER, LELBOW, LWRIST = 5, 6, 7
RHIP, RKNEE, RANKLE = 8, 9, 10
LHIP, LKNEE, LANKLE = 11, 12, 13
REYE, LEYE, REAR, LEAR = 14, 15, 16, 17
HIP_CENTER = -1  # virtual joint: midpoint of RHip/LHip, the animation's fixed pivot

# (bone name, parent joint, child joint), listed parent-before-child so a
# retargeting pass can walk it in order and always have the parent's new
# position already computed.
BONES = [
    ("spine", HIP_CENTER, NECK),
    ("neck_nose", NECK, NOSE),
    ("r_shoulder", NECK, RSHOULDER),
    ("l_shoulder", NECK, LSHOULDER),
    ("r_upper_arm", RSHOULDER, RELBOW),
    ("r_forearm", RELBOW, RWRIST),
    ("l_upper_arm", LSHOULDER, LELBOW),
    ("l_forearm", LELBOW, LWRIST),
    ("r_hip", HIP_CENTER, RHIP),
    ("l_hip", HIP_CENTER, LHIP),
    ("r_thigh", RHIP, RKNEE),
    ("r_shin", RKNEE, RANKLE),
    ("l_thigh", LHIP, LKNEE),
    ("l_shin", LKNEE, LANKLE),
    ("nose_reye", NOSE, REYE),
    ("nose_leye", NOSE, LEYE),
    ("reye_rear", REYE, REAR),
    ("leye_lear", LEYE, LEAR),
]

Point = tuple[float, float] | None


def load_keypoints(json_path: Path) -> list[Point]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    w, h = data["width"], data["height"]
    points = []
    for x, y in data["keypoints"][:BODY_POINTS]:
        if x < 0 or y < 0 or x > w or y > h:
            points.append(None)
        else:
            points.append((x, y))
    return points


def _dist(a: Point, b: Point) -> float | None:
    if a is None or b is None:
        return None
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def _hip_center(points: list[Point]) -> Point:
    rhip, lhip = points[RHIP], points[LHIP]
    if rhip and lhip:
        return ((rhip[0] + lhip[0]) / 2, (rhip[1] + lhip[1]) / 2)
    if rhip or lhip:
        return rhip or lhip
    valid = [p for p in points if p is not None]
    if not valid:
        return None
    return (sum(p[0] for p in valid) / len(valid), sum(p[1] for p in valid) / len(valid))


def bone_lengths(points: list[Point]) -> dict[str, float]:
    hip_center = _hip_center(points)
    lengths = {}
    for name, p_idx, c_idx in BONES:
        parent = hip_center if p_idx == HIP_CENTER else points[p_idx]
        child = points[c_idx]
        d = _dist(parent, child)
        if d:
            lengths[name] = d
    return lengths


def median_reference_lengths(keyframes: list[list[Point]]) -> dict[str, float]:
    """The single set of bone lengths every retargeted frame gets pinned
    to - median across the whole sequence so one odd/foreshortened photo
    doesn't skew the character's proportions."""
    samples = defaultdict(list)
    for points in keyframes:
        for name, length in bone_lengths(points).items():
            samples[name].append(length)
    return {name: statistics.median(lens) for name, lens in samples.items()}


def retarget_to_reference_lengths(points: list[Point], ref_lengths: dict[str, float]) -> list[Point]:
    """Keep each bone's observed screen-space direction (that's what
    actually encodes the pose) but replace its length with the shared
    reference - two photos of a punch keep their exact windup/extension
    angles, but stop having visibly different arm lengths between frames."""
    hip_center = _hip_center(points)
    new_joints: dict[int, Point] = {HIP_CENTER: hip_center}

    for name, p_idx, c_idx in BONES:
        orig_parent = hip_center if p_idx == HIP_CENTER else points[p_idx]
        orig_child = points[c_idx]
        new_parent = new_joints.get(p_idx)
        if orig_parent is None or orig_child is None or new_parent is None:
            continue
        dx, dy = orig_child[0] - orig_parent[0], orig_child[1] - orig_parent[1]
        dist = (dx * dx + dy * dy) ** 0.5
        if dist < 1e-6:
            new_joints[c_idx] = new_parent
            continue
        length = ref_lengths.get(name, dist)
        new_joints[c_idx] = (new_parent[0] + dx / dist * length, new_parent[1] + dy / dist * length)

    return [new_joints.get(i) for i in range(BODY_POINTS)]


def normalize_points(points: list[Point], canvas_w: int, canvas_h: int,
                      hip_anchor_frac: float = 0.55, torso_target_frac: float = 0.24) -> list[Point]:
    """Pin the hip-center to a fixed canvas position and scale by torso
    length (neck-to-hip), instead of fitting the whole bounding box - keeps
    the character's core steady across frames instead of jumping around
    based on how much a given pose's limbs happen to stick out."""
    hip_center = _hip_center(points)
    if hip_center is None:
        return points

    torso_len = _dist(points[NECK], hip_center)
    if not torso_len:
        valid = [p for p in points if p is not None]
        ys = [p[1] for p in valid]
        torso_len = max(max(ys) - min(ys), 1) * 0.35  # rough fallback

    scale = (canvas_h * torso_target_frac) / torso_len
    anchor_x, anchor_y = canvas_w / 2, canvas_h * hip_anchor_frac

    out = []
    for p in points:
        if p is None:
            out.append(None)
            continue
        out.append((anchor_x + (p[0] - hip_center[0]) * scale,
                    anchor_y + (p[1] - hip_center[1]) * scale))
    return out


def _ease_in_out(t: float) -> float:
    return t * t * (3 - 2 * t)  # smoothstep


def interpolate_points(a: list[Point], b: list[Point], t: float) -> list[Point]:
    t = _ease_in_out(t)
    out = []
    for pa, pb in zip(a, b):
        if pa is None or pb is None:
            out.append(pb if t > 0.5 else pa)  # can't blend a missing joint, just snap at the midpoint
        else:
            out.append((pa[0] + (pb[0] - pa[0]) * t, pa[1] + (pb[1] - pa[1]) * t))
    return out


def build_tween_sequence(keyframe_json_paths: list[Path], canvas_w: int, canvas_h: int,
                          tweens_per_segment: int = 2) -> list[list[Point]]:
    keyframes = [normalize_points(load_keypoints(p), canvas_w, canvas_h) for p in keyframe_json_paths]

    ref_lengths = median_reference_lengths(keyframes)
    keyframes = [retarget_to_reference_lengths(p, ref_lengths) for p in keyframes]

    sequence = [keyframes[0]]
    for a, b in zip(keyframes, keyframes[1:]):
        for i in range(1, tweens_per_segment + 1):
            t = i / (tweens_per_segment + 1)
            sequence.append(interpolate_points(a, b, t))
        sequence.append(b)
    return sequence


def draw_pose(points: list[Point], canvas_w: int, canvas_h: int, stick: int = STICKWIDTH,
              joint: int = JOINT_RADIUS) -> Image.Image:
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    im = Image.fromarray(canvas)
    draw = ImageDraw.Draw(im)

    for (i1, i2), color in zip(LIMB_SEQ, COLORS):
        p1, p2 = points[i1 - 1], points[i2 - 1]
        if p1 is None or p2 is None:
            continue
        limb_color = tuple(int(c * 0.6) for c in color)
        draw.line([p1, p2], fill=limb_color, width=stick * 2)

    for p, color in zip(points, COLORS):
        if p is None:
            continue
        x, y = p
        draw.ellipse([x - joint, y - joint, x + joint, y + joint], fill=color)

    return im


def render_pose_from_json(json_path: Path, canvas_w: int, canvas_h: int) -> Image.Image:
    points = normalize_points(load_keypoints(json_path), canvas_w, canvas_h)
    return draw_pose(points, canvas_w, canvas_h)


def extract_keypoints_from_canonical_image(image: Image.Image) -> list[Point]:
    """Reverse render_pose_from_json/draw_pose: given an already-rendered
    canonical-palette OpenPose image (like the original run-cycle PNGs,
    which have no separate JSON keypoint file), recover joint pixel
    positions by finding each joint's full-brightness marker color.

    Joint circles are only radius 4, and adjacent joints in a tightly
    packed area (the head) can partially or fully paint over an
    earlier-drawn circle, so a tight color-match tolerance often finds
    nothing, or a loose one finds scattered anti-aliased pixels from a
    same-ish-colored limb line elsewhere in frame. Using the *largest
    connected blob* of matching pixels (not the centroid of every matching
    pixel anywhere in the image) is robust to both."""
    from scipy import ndimage

    arr = np.array(image.convert("RGB")).astype(int)
    points: list[Point] = []
    for color in COLORS:
        c = np.array(color)
        mask = np.abs(arr - c).sum(axis=2) < 40
        if not mask.any():
            points.append(None)
            continue
        labeled, count = ndimage.label(mask, structure=np.ones((3, 3)))
        sizes = ndimage.sum(mask, labeled, index=range(1, count + 1))
        largest = int(np.argmax(sizes)) + 1
        ys, xs = np.nonzero(labeled == largest)
        points.append((float(xs.mean()), float(ys.mean())))
    return points
