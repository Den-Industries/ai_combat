"""The poses of every animation of a fighter: the 18 OpenPose keypoints of each frame (side view, facing right: the direction the game
draws its fighters), built from joint angles (`side_pose`), and the words of each pose for the prompt of its sheet.

The keypoints drive everything: the depth map of the pose (body_depth.py, the control of a sheet), the bent reference (puppet.py, the
starting picture of a sheet and the frames of idle and land), the weak skeleton behind a special move. The run cycle is made from ten
hand-drawn skeletons (OpenPose Run/); the other poses from angles.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import cutout_rig
import pose_pack_import as ppi
import silhouette_map as sm
import sprites

CANVAS = 512


@dataclass
class Pose:
    name: str            # "run_3", "jab_1", "crouch" ...
    points: list         # 18 COCO keypoints in CANVAS pixels, facing right
    text: str            # the pose in words
    lift: float | None = 0.0   # feet above the ground in canvas heights (0: standing, None: as drawn - a jump)


def face_right(points: list) -> list:
    """Mirror the pose horizontally when the head looks to the left."""
    nose, neck = points[ppi.NOSE], points[ppi.NECK]
    if nose is None or neck is None or nose[0] >= neck[0]:
        return points
    return [None if p is None else (CANVAS - p[0], p[1]) for p in points]


OPENPOSE_STICK, OPENPOSE_JOINT = 4, 4   # half-width of a limb and radius of a joint disk, in canvas pixels
MANNEQUIN_STYLE = "openpose"   # the best of the three on the same character and seeds: README.md


def _shaded_mannequin(points: list, thick: float = 1.0, far: int = 95, trunk: int = 165, head: int = 200,
                      near: int = 225) -> Image.Image:
    """A crisp art-store mannequin: the far arm and leg dark, the body mid-gray, the near leg and arm light, a
    wedge on the head for the face. Near and far limbs are told apart by shade (the blurred one-gray silhouette
    made the model swap an arm with a leg or grow a third one), and nothing is blurred."""
    im = Image.new("RGB", (CANVAS, CANVAS), (0, 0, 0))
    d = ImageDraw.Draw(im)
    widths = {"thigh": 0.105 * thick, "shin": 0.078 * thick, "upper": 0.078 * thick, "fore": 0.062 * thick}

    def limb(a, b, w, shade):
        if points[a] is None or points[b] is None:
            return
        width = max(CANVAS * w, 4)
        d.line([points[a], points[b]], fill=(shade,) * 3, width=int(width))
        r = width / 2
        for q in (points[a], points[b]):
            d.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=(shade,) * 3)

    def arm(s_i, e_i, w_i, shade):
        limb(s_i, e_i, widths["upper"], shade)
        limb(e_i, w_i, widths["fore"], shade)
        r = CANVAS * 0.035 * thick   # the hand
        d.ellipse([points[w_i][0] - r, points[w_i][1] - r, points[w_i][0] + r, points[w_i][1] + r],
                  fill=(min(shade + 25, 255),) * 3)

    def leg(h_i, k_i, a_i, shade):
        limb(h_i, k_i, widths["thigh"], shade)
        limb(k_i, a_i, widths["shin"], shade)
        r = CANVAS * 0.03 * thick    # the foot, pointing forward
        x, y = points[a_i]
        d.ellipse([x - r, y - r * 0.6, x + r * 2.2, y + r * 0.9], fill=(min(shade + 25, 255),) * 3)

    arm(ppi.LSHOULDER, ppi.LELBOW, ppi.LWRIST, far)
    leg(ppi.LHIP, ppi.LKNEE, ppi.LANKLE, far)
    # the trunk: one thick capsule from the shoulders to the hips (the depth of a chest and a belly in profile)
    shoulders = ((points[ppi.RSHOULDER][0] + points[ppi.LSHOULDER][0]) / 2, (points[ppi.RSHOULDER][1] + points[ppi.LSHOULDER][1]) / 2)
    hips = ((points[ppi.RHIP][0] + points[ppi.LHIP][0]) / 2, (points[ppi.RHIP][1] + points[ppi.LHIP][1]) / 2)
    w = CANVAS * 0.135 * thick
    d.line([shoulders, hips], fill=(trunk,) * 3, width=int(w))
    for q in (shoulders, hips):
        d.ellipse([q[0] - w / 2, q[1] - w / 2, q[0] + w / 2, q[1] + w / 2], fill=(trunk,) * 3)
    nose, neck = points[ppi.NOSE], points[ppi.NECK]
    r = CANVAS * 0.075 * (1 + (thick - 1) * 0.5)
    cx, cy = (nose[0] * 2 + neck[0]) / 3, (nose[1] * 2 + neck[1]) / 3
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(head,) * 3)
    d.ellipse([nose[0] - r * 0.35, nose[1] - r * 0.35, nose[0] + r * 0.35, nose[1] + r * 0.35], fill=(255, 255, 255))
    leg(ppi.RHIP, ppi.RKNEE, ppi.RANKLE, near)
    arm(ppi.RSHOULDER, ppi.RELBOW, ppi.RWRIST, near)
    return im


def render_mask(points: list, path: Path) -> Path:
    """The body of the pose as a blurred gray silhouette
    (the OpenPose image Klein is shown is too thin to measure)."""
    return render_mannequin(points, path, "blur")


def render_mannequin(points: list, path: Path, style: str | None = None) -> Path:
    """The pose as an image for Klein: "shaded" (crisp mannequin), "openpose" (colored stick figure, the
    format pose ControlNets read) or "blur" (the first version: one blurred gray silhouette)."""
    style = style or MANNEQUIN_STYLE
    if style == "openpose":
        ppi.draw_pose(points, CANVAS, CANVAS, OPENPOSE_STICK, OPENPOSE_JOINT).convert("RGB").save(path)
    elif style == "blur":
        sm.render_silhouette(points, CANVAS, CANVAS).save(path)
    else:
        _shaded_mannequin(points).save(path)
    return path


# ------------------------------------------------------------------------- side-view skeleton
# Angles follow cutout_rig.polar: 0 = straight down, 90 = forward (right), 180 = straight up,
# 270 = backward. "lead" is the limb nearer the opponent.
THIGH, SHIN, UPPER_ARM, FOREARM, TORSO, HEAD = 0.21, 0.20, 0.15, 0.14, 0.24, 0.08   # of the canvas
HEAD_RISE = 0.085   # the head's center above the base of the neck, of the canvas (it was 0.06: the head sat low)
# The proportions of THIS character against a human fighter (1.0 = the template above):
# forge.Character sets them before anything is drawn. The skeleton and the depth map are built from them, so a big-headed short-legged
# character gets a big-headed short-legged skeleton to be drawn on, and the warp bends the bones that are really there.
PROFILE = dict(head=1.0, torso=1.0, legs=1.0, arms=1.0, width=1.0)


def set_profile(profile: dict | None, limits: bool = True) -> dict:
    """Make `profile` (any of head, torso, legs, arms, width; the rest stay 1.0) the proportions of everything drawn after this. A profile of a
    language model (a guess) only nudges the template (`limits`); a measured one (fit_proportions.py) is taken as it is."""
    PROFILE.update(head=1.0, torso=1.0, legs=1.0, arms=1.0, width=1.0)
    nudge = dict(head=(0.9, 1.3), torso=(0.9, 1.1), legs=(0.8, 1.15), arms=(0.8, 1.15), width=(0.9, 1.25))
    for k, v in (profile or {}).items():
        if k in PROFILE:
            PROFILE[k] = min(max(float(v), nudge[k][0]), nudge[k][1]) if limits else float(v)
    return dict(PROFILE)


# What this character has beyond a human body (llm_flavor.body_extras writes it into the plan, forge.Character sets it): body_depth draws it
# onto every depth map, so the model is shown WHERE a tail grows (the lower back, not the shoulders) and where the ears stand
EXTRAS = dict(tail="none", ears="normal", horns=False, wings=False)


def set_extras(extras: dict | None) -> dict:
    EXTRAS.update(tail="none", ears="normal", horns=False, wings=False)
    for k, v in (extras or {}).items():
        if k in EXTRAS:
            EXTRAS[k] = v
    return dict(EXTRAS)


THICKNESS = 0.0    # half the body's depth in side view: 0 = a perfect profile, both shoulders at the base of the neck and both hips at one point


def side_pose(hip=(0.45, 0.55), torso=172, head=140, lead_arm=(40, 160), rear_arm=(20, 190),
              lead_leg=(22, 8), rear_leg=(338, 352), lift: float | None = 0.0) -> list:
    """The 18 keypoints of a side-view fighter from angles: the torso's, the head's, and (upper, lower)
    angle pairs of both arms and both legs. The pose is shifted so the lower foot is `lift` canvas heights above
    the baseline (None: the pose stays where the hip puts it); every pose is centered horizontally."""
    c = CANVAS
    hip_c = (hip[0] * c, hip[1] * c)
    P = PROFILE
    neck = cutout_rig.polar(hip_c, TORSO * P['torso'] * c, torso)
    # The head: its center, the nose at the front of the face, the near eye above the nose and the near ear behind
    # it. A skeleton with a nose only reads as a figure facing the viewer: the pose LoRA turns it round.
    up = cutout_rig.polar((0, 0), 1, head)
    forward = (-up[1], up[0])          # the face looks to the right
    center = (neck[0] + up[0] * HEAD_RISE * P['head'] * c, neck[1] + up[1] * HEAD_RISE * P['head'] * c)
    nose = (center[0] + forward[0] * 0.045 * P['head'] * c, center[1] + forward[1] * 0.045 * P['head'] * c)
    front, back = torso - 90, torso + 90
    pts = [None] * ppi.BODY_POINTS
    pts[ppi.NOSE], pts[ppi.NECK] = nose, neck
    h = P['head']
    pts[ppi.REYE] = (center[0] + forward[0] * 0.025 * h * c + up[0] * 0.018 * h * c,
                     center[1] + forward[1] * 0.025 * h * c + up[1] * 0.018 * h * c)
    pts[ppi.REAR] = (center[0] - forward[0] * 0.02 * h * c, center[1] - forward[1] * 0.02 * h * c)
    for (shoulder_i, hip_i, side) in ((ppi.RSHOULDER, ppi.RHIP, front), (ppi.LSHOULDER, ppi.LHIP, back)):
        pts[shoulder_i] = cutout_rig.polar(neck, THICKNESS * c, side)
        pts[hip_i] = cutout_rig.polar(hip_c, THICKNESS * c, side)
    for (s_i, e_i, w_i), (up, low) in (((ppi.RSHOULDER, ppi.RELBOW, ppi.RWRIST), lead_arm),
                                       ((ppi.LSHOULDER, ppi.LELBOW, ppi.LWRIST), rear_arm)):
        pts[e_i] = cutout_rig.polar(pts[s_i], UPPER_ARM * P['arms'] * c, up)
        pts[w_i] = cutout_rig.polar(pts[e_i], FOREARM * P['arms'] * c, low)
    for (h_i, k_i, a_i), (up, low) in (((ppi.RHIP, ppi.RKNEE, ppi.RANKLE), lead_leg),
                                       ((ppi.LHIP, ppi.LKNEE, ppi.LANKLE), rear_leg)):
        pts[k_i] = cutout_rig.polar(pts[h_i], THIGH * P['legs'] * c, up)
        pts[a_i] = cutout_rig.polar(pts[k_i], SHIN * P['legs'] * c, low)
    xs = [p[0] for p in pts if p]
    dx = c / 2 - (min(xs) + max(xs)) / 2
    dy = c * (0.94 - lift) - max(pts[ppi.RANKLE][1], pts[ppi.LANKLE][1]) if lift is not None else 0
    pts = [None if p is None else (p[0] + dx, p[1] + dy) for p in pts]
    return fit_canvas(pts, grounded=lift is not None)


EDGE = 0.075   # the room a pose keeps from the canvas edge: a fist, a shoe and the top of the head reach that far past their keypoint


def fit_canvas(pts: list, grounded: bool) -> list:
    """The pose inside the canvas with room for what is drawn past the keypoints (a fist beyond the wrist, the skull above the eyes): raised
    arms in the air reached the top edge and the fists were cut off. A pose in the air is moved down first, then (like a standing pose,
    about its feet) made smaller when it is still too tall or too wide."""
    c = CANVAS
    m = EDGE * c
    ys = [p[1] for p in pts if p]
    xs = [p[0] for p in pts if p]
    if not grounded and min(ys) < m:   # room below it: move it down
        shift = min(m - min(ys), max(c - m - max(ys), 0))
        pts = [None if p is None else (p[0], p[1] + shift) for p in pts]
        ys = [p[1] for p in pts if p]
    k = min(1.0, (max(ys) - m) / max(max(ys) - min(ys), 1e-6) if min(ys) < m else 1.0,
            (c / 2 - m) / max(c / 2 - min(xs), max(xs) - c / 2, 1e-6))
    if k >= 1.0:
        return pts
    foot = max(ys)   # scaled about the lowest point (the feet stay on the ground) and the middle
    return [None if p is None else (c / 2 + (p[0] - c / 2) * k, foot + (p[1] - foot) * k) for p in pts]


GUARD = dict(lead_arm=(40, 160), rear_arm=(25, 185))

# ---------------------------------------------------------------------------- basic attacks
ATTACKS = {
    "jab": [
        ("fighting stance, both fists raised in front of the chin, ready to jab",
         dict(torso=174, **GUARD)),
        ("throwing a quick jab: the front arm stretched straight forward at shoulder height, the other fist "
         "guarding the chin, the front knee bent",
         dict(torso=165, head=135, lead_arm=(100, 100), rear_arm=(30, 170), lead_leg=(40, 5), rear_leg=(335, 350))),
    ],
    "hook": [
        ("winding up a hook punch: the punching fist pulled back beside the head with the elbow raised, the other "
         "fist guarding the chin",
         dict(torso=178, head=145, lead_arm=(250, 150), rear_arm=(30, 170), lead_leg=(30, 5), rear_leg=(335, 350))),
        ("swinging a hook punch: the elbow raised out in front, the bent punching arm sweeping forward at head "
         "height, the torso turning into the punch",
         dict(torso=168, head=135, lead_arm=(105, 150), rear_arm=(30, 170), lead_leg=(35, 5), rear_leg=(335, 350))),
        ("finishing a hook punch: the bent arm out in front at head height with the fist at eye level, the "
         "other fist guarding the chin, the weight on the front leg",
         dict(torso=162, head=130, lead_arm=(100, 190), rear_arm=(30, 170), lead_leg=(45, 5), rear_leg=(330, 350))),
    ],
    "low_kick": [
        ("fighting stance, weight on the back leg, the front knee slightly raised, ready to throw a low kick",
         dict(torso=182, lead_leg=(60, 350), rear_leg=(358, 358), **GUARD)),
        ("throwing a low sweeping kick: the front leg stretched straight forward just above the ground, "
         "the standing leg straight, the torso leaning back, the arms out for balance",
         dict(torso=195, head=165, lead_arm=(40, 120), rear_arm=(250, 260), lead_leg=(78, 82), rear_leg=(358, 358))),
    ],
    "high_kick": [
        ("lifting the front knee up to the chest to chamber a high kick, standing on the other leg, the fists "
         "guarding the face",
         dict(torso=182, lead_leg=(115, 20), rear_leg=(358, 358), **GUARD)),
        ("a high kick at full extension: the front leg stretched straight out at head height, the other leg "
         "straight and planted on the ground, the torso leaning back, the arms out for balance",
         dict(torso=205, head=175, lead_arm=(40, 120), rear_arm=(250, 260), lead_leg=(132, 134), rear_leg=(358, 358))),
        ("recovering from a high kick: the kicking leg coming back down with the knee still raised, the arms "
         "guarding the face",
         dict(torso=185, lead_leg=(100, 20), rear_leg=(358, 358), **GUARD)),
    ],
}


# ---------------------------------------------------------------------------- detailed fighting moves
# More frames than ATTACKS (wind-up, extension, hold, recovery) and the moves of a fighting stance: a stance bob, the
# shuffle steps (no crossing legs: the feet slide forward or back, the way a fighter steps), punches, kicks.
# Used by the pose studio as a start of the pose base and by `compare_poses.py --poses atk:<name>`.
STANCE = dict(torso=172, head=142, lead_arm=(40, 160), rear_arm=(25, 185), lead_leg=(25, 6), rear_leg=(335, 352))
DETAILED = {
    "stance": [
        ("standing in a fighting stance, knees slightly bent, both fists up", dict(STANCE)),
        ("the stance, the body sinking a little", dict(STANCE, hip=(0.45, 0.565), torso=170, lead_leg=(30, 355), rear_leg=(330, 5))),
        ("the stance, the lowest point of the bob", dict(STANCE, hip=(0.45, 0.575), torso=168, lead_leg=(34, 350), rear_leg=(326, 8))),
        ("the stance, rising again", dict(STANCE, hip=(0.45, 0.565), torso=170, lead_leg=(30, 355), rear_leg=(330, 5))),
    ],
    "step_forward": [
        ("a shuffle step forward, start: weight on the back leg, the front foot lifting", dict(STANCE, torso=172, lead_leg=(40, 350), rear_leg=(340, 352))),
        ("a shuffle step forward: the front foot reaches forward just above the ground", dict(STANCE, torso=168, lead_leg=(58, 20), rear_leg=(335, 352))),
        ("a shuffle step forward: the front foot lands, the weight moving forward", dict(STANCE, torso=166, lead_leg=(52, 10), rear_leg=(332, 352))),
        ("a shuffle step forward: the back foot slides up behind the front one", dict(STANCE, torso=170, lead_leg=(38, 8), rear_leg=(348, 350))),
        ("a shuffle step forward finished: back in the stance", dict(STANCE)),
    ],
    "step_back": [
        ("a shuffle step back, start: weight on the front leg, the back foot lifting", dict(STANCE, torso=170, lead_leg=(20, 4), rear_leg=(352, 340))),
        ("a shuffle step back: the back foot reaches back just above the ground", dict(STANCE, torso=174, lead_leg=(22, 6), rear_leg=(318, 335))),
        ("a shuffle step back: the back foot lands, the weight moving back", dict(STANCE, torso=176, lead_leg=(24, 6), rear_leg=(322, 345))),
        ("a shuffle step back: the front foot slides back", dict(STANCE, torso=174, lead_leg=(18, 355), rear_leg=(335, 350))),
        ("a shuffle step back finished: back in the stance", dict(STANCE)),
    ],
    "jab": [
        ("the stance, ready to jab", dict(STANCE)),
        ("winding up a jab: the front hand pulled back to the chin, the shoulders turning", dict(STANCE, torso=176, lead_arm=(25, 170))),
        ("the jab launches: the front arm half stretched forward, the torso leaning into it",
         dict(STANCE, torso=168, head=138, lead_arm=(78, 118), lead_leg=(30, 6))),
        ("the jab at full extension: the front arm straight forward at shoulder height, the other fist at the chin",
         dict(STANCE, torso=164, head=134, lead_arm=(100, 100), lead_leg=(40, 5))),
        ("the jab coming back: the arm bending back toward the chin", dict(STANCE, torso=168, lead_arm=(70, 130))),
        ("the jab finished: both fists at the chin again", dict(STANCE)),
    ],
    "cross": [
        ("the stance, ready for a cross", dict(STANCE)),
        ("loading a cross: the back fist cocked beside the chin, the back heel lifting, the hips turning",
         dict(STANCE, torso=178, head=146, rear_arm=(15, 190), rear_leg=(335, 20))),
        ("the cross launches: the back arm half stretched, the back leg driving, the torso turning forward",
         dict(STANCE, torso=166, head=136, rear_arm=(75, 125), rear_leg=(340, 30), lead_leg=(35, 6))),
        ("the cross at full extension: the back arm straight forward, the back foot up on its toes, the weight forward",
         dict(STANCE, torso=158, head=130, rear_arm=(100, 100), lead_arm=(30, 175), rear_leg=(345, 45), lead_leg=(45, 8))),
        ("the cross coming back: the arm bending, the hips turning back", dict(STANCE, torso=166, rear_arm=(70, 135), rear_leg=(340, 25))),
        ("the cross finished: back in the stance", dict(STANCE)),
    ],
    "hook": [
        ("the stance, ready for a hook", dict(STANCE)),
        ("winding up a hook: the punching fist pulled back beside the head with the elbow raised",
         dict(STANCE, torso=178, head=145, lead_arm=(250, 150), lead_leg=(30, 5))),
        ("swinging a hook: the elbow raised out in front, the bent arm sweeping forward at head height, the torso turning",
         dict(STANCE, torso=168, head=135, lead_arm=(105, 150), lead_leg=(35, 5))),
        ("the hook at full extension: the bent arm out in front at head height, the fist at eye level, the weight forward",
         dict(STANCE, torso=162, head=130, lead_arm=(100, 190), lead_leg=(45, 5), rear_leg=(330, 350))),
        ("the hook following through: the arm swinging past, the shoulders turned", dict(STANCE, torso=160, head=128, lead_arm=(120, 200), lead_leg=(45, 5))),
        ("the hook finished: back in the stance", dict(STANCE)),
    ],
    "uppercut": [
        ("the stance, ready for an uppercut", dict(STANCE)),
        ("dipping for an uppercut: the knees bending, the fist dropped low in front of the hip",
         dict(STANCE, hip=(0.45, 0.62), torso=164, head=138, lead_arm=(15, 35), lead_leg=(60, 355), rear_leg=(310, 15))),
        ("the uppercut rising: the legs driving up, the fist travelling up in front of the body",
         dict(STANCE, hip=(0.45, 0.585), torso=168, head=140, lead_arm=(60, 110), lead_leg=(42, 4), rear_leg=(325, 5))),
        ("the uppercut at the top: the body stretched tall, the fist punching straight up at chin height",
         dict(STANCE, hip=(0.45, 0.55), torso=176, head=150, lead_arm=(120, 175), lead_leg=(18, 2), rear_leg=(345, 355))),
        ("the uppercut coming down: the arm dropping back to the guard", dict(STANCE, torso=174, lead_arm=(60, 150))),
        ("the uppercut finished: back in the stance", dict(STANCE)),
    ],
    "low_kick": [
        ("the stance, ready to kick low", dict(STANCE)),
        ("chambering a low kick: the weight on the back leg, the front knee slightly raised",
         dict(STANCE, torso=182, lead_leg=(60, 350), rear_leg=(358, 358))),
        ("a low sweeping kick launching: the front leg swinging forward, the torso leaning back",
         dict(STANCE, torso=190, head=160, lead_arm=(40, 130), rear_arm=(250, 250), lead_leg=(72, 55), rear_leg=(358, 358))),
        ("the low kick at full extension: the front leg stretched straight forward just above the ground, the arms out for balance",
         dict(STANCE, torso=195, head=165, lead_arm=(40, 120), rear_arm=(250, 260), lead_leg=(78, 82), rear_leg=(358, 358))),
        ("the low kick coming back: the leg bending back, the knee raised", dict(STANCE, torso=184, lead_leg=(55, 345), rear_leg=(358, 358))),
        ("the low kick finished: back in the stance", dict(STANCE)),
    ],
    "mid_kick": [
        ("the stance, ready to kick", dict(STANCE)),
        ("chambering a middle kick: the front knee lifted to the waist, the shin hanging, standing on the back leg",
         dict(STANCE, torso=180, lead_leg=(95, 15), rear_leg=(358, 358))),
        ("the middle kick launching: the shin swinging out, the torso leaning back",
         dict(STANCE, torso=190, head=160, lead_arm=(40, 130), rear_arm=(250, 250), lead_leg=(95, 60), rear_leg=(358, 358))),
        ("the middle kick at full extension: the front leg straight out at waist height, the standing leg straight, the arms out for balance",
         dict(STANCE, torso=198, head=168, lead_arm=(40, 120), rear_arm=(250, 260), lead_leg=(100, 100), rear_leg=(358, 358))),
        ("the middle kick coming back: the shin folding back, the knee still high", dict(STANCE, torso=184, lead_leg=(95, 20), rear_leg=(358, 358))),
        ("the middle kick finished: back in the stance", dict(STANCE)),
    ],
    "high_kick": [
        ("the stance, ready for a high kick", dict(STANCE)),
        ("lifting the front knee up to the chest to chamber a high kick, standing on the other leg, the fists guarding the face",
         dict(STANCE, torso=182, lead_leg=(115, 20), rear_leg=(358, 358))),
        ("the high kick launching: the leg swinging up, the torso leaning back",
         dict(STANCE, torso=195, head=165, lead_arm=(40, 125), rear_arm=(250, 255), lead_leg=(125, 85), rear_leg=(358, 358))),
        ("the high kick at full extension: the front leg stretched straight out at head height, the other leg straight and planted, the torso leaning back, the arms out for balance",
         dict(STANCE, torso=205, head=175, lead_arm=(40, 120), rear_arm=(250, 260), lead_leg=(132, 134), rear_leg=(358, 358))),
        ("recovering from a high kick: the kicking leg coming back down with the knee still raised, the arms guarding the face",
         dict(STANCE, torso=185, lead_leg=(100, 20), rear_leg=(358, 358))),
        ("the high kick finished: back in the stance", dict(STANCE)),
    ],
}


def idle_poses(count: int = 12, depth: float = 1.3) -> list[Pose]:
    """The fighting stance breathing: one loop of `count` frames of the body sinking into the knees and rising again, the torso
    leaning with it and the guard bobbing a little behind. A pose is the keypoints only: the picture of the stance is bent
    to them (puppet.py), nothing is drawn. `depth` scales the motion."""
    out = []
    for i in range(count):
        phase = 2 * np.pi * i / count
        s = (1 - np.cos(phase)) / 2 * depth                   # 0 standing tall .. 1 the lowest point
        lag = (1 - np.cos(phase - 0.7)) / 2 * depth           # the arms follow the body a little later
        angles = dict(STANCE, hip=(0.45, 0.55 + 0.022 * s), torso=172 - 4 * s, head=142 - 2 * s,
                      lead_arm=(40 + 5 * lag, 160 - 6 * lag), rear_arm=(25 + 5 * lag, 185 - 6 * lag),
                      lead_leg=(25 + 9 * s, 6 - 11 * s), rear_leg=(343 + 10 * s, 338 - 16 * s))   # a knee bends forward: the thigh turns forward, the shin back
        out.append(Pose(f"idle_{i + 1}", side_pose(**angles), "standing in a fighting stance, breathing"))
    return out


def land_poses(depth: float = 1.0) -> list[Pose]:
    """Landing: the stance absorbing the fall, the knees bending deeper and the body dropping, then coming back up; the same bent
    picture of the stance as idle_poses."""
    out = []
    for i, f in enumerate((1.0, 0.65, 0.3)):
        f *= depth
        angles = dict(STANCE, hip=(0.45, 0.55 + 0.06 * f), torso=172 - 9 * f, head=142 - 4 * f,
                      lead_arm=(40 + 8 * f, 160 - 8 * f), rear_arm=(25 + 8 * f, 185 - 8 * f),
                      lead_leg=(25 + 28 * f, 6 - 16 * f), rear_leg=(343 + 20 * f, 338 - 35 * f))
        out.append(Pose(f"land_{i + 1}", side_pose(**angles), "landing from a jump with the knees bent"))
    return out


# The skeletons behind the special moves: one for the ultimate and one for each direction of the stick. They are held WEAK (a
# fraction of the steps, forge.SPECIAL_POSE_*), so the picture stays free; they keep the body right (one head, two arms, two legs),
# the figure at a size that leaves room for props and effects, and the move readable: a throw, a charge, a rise, a strike down.
SPECIAL_POSES = {
    "ultimate": dict(hip=(0.45, 0.58), torso=176, head=150, lead_arm=(150, 175), rear_arm=(210, 185), lead_leg=(45, 8), rear_leg=(315, 352)),
    "neutral": dict(hip=(0.45, 0.57), torso=168, head=140, lead_arm=(95, 100), rear_arm=(80, 95), lead_leg=(40, 5), rear_leg=(320, 350)),
    "side": dict(hip=(0.45, 0.56), torso=150, head=125, lead_arm=(110, 120), rear_arm=(250, 260), lead_leg=(60, 10), rear_leg=(300, 320)),
    "up": dict(hip=(0.45, 0.56), torso=178, head=155, lead_arm=(155, 165), rear_arm=(140, 150), lead_leg=(40, 10), rear_leg=(330, 350), lift=None),
    "down": dict(hip=(0.45, 0.65), torso=150, head=130, lead_arm=(50, 25), rear_arm=(130, 160), lead_leg=(60, 350), rear_leg=(300, 15)),
}


def special_pose(slot: str) -> list:
    """The keypoints of the skeleton behind a special move (`slot`: ultimate | neutral | side | up | down)."""
    return side_pose(**SPECIAL_POSES[slot])


def step_poses(forward: bool = True) -> list[Pose]:
    """A shuffle step in the fighting stance (the feet slide, the fighter does not hop): the front foot lifts and reaches forward, the back foot
    slides up to it (forward), or the back foot reaches back and the front foot slides to it (back). Like idle and land it is the picture of the
    stance bent to the keypoints (puppet.py), every knee bends forward; the game moves the sprite."""
    base = dict(STANCE, rear_leg=(343, 338))
    if forward:
        phases = [dict(), dict(torso=171, lead_leg=(30, 356)), dict(torso=168, lead_leg=(40, 12), rear_leg=(341, 336)),
                  dict(torso=170, lead_leg=(34, 6), rear_leg=(348, 341)), dict()]
    else:
        phases = [dict(), dict(torso=173, rear_leg=(337, 326)), dict(torso=175, rear_leg=(329, 323), lead_leg=(20, 6)),
                  dict(torso=173, rear_leg=(338, 333), lead_leg=(15, 1)), dict()]
    name = "step_forward" if forward else "step_back"
    return [Pose(f"{name}_{i + 1}", side_pose(**{**base, **ph}), "a shuffle step in the fighting stance") for i, ph in enumerate(phases)]


def detailed_poses() -> dict[str, list]:
    return {name: [Pose(f"{name}_{i + 1}", side_pose(**angles), text) for i, (text, angles) in enumerate(frames)]
            for name, frames in DETAILED.items()}


# ------------------------------------------------------------------------------ run cycle
# A run cycle is four poses for one step - contact (the front foot lands), down (the weight comes onto it),
# passing (the other leg swings through) and up (push-off) - and the same four with the legs and arms swapped.
# The arm opposite to the leg swings forward. "lead" is the near side of the body, which is also the side
# that is drawn in front, so the two steps show the two legs alternately in front.
RUN_STEP = [
    ("contact: the front leg stretched forward about to land on its heel, the back leg pushing off behind with "
     "the toes on the ground, the arm opposite to the front leg swung forward with the elbow bent, the other arm "
     "swung back, the torso leaning slightly forward",
     dict(torso=170, head=150, lead_leg=(38, 28), rear_leg=(322, 296), lead_arm=(265, 320), rear_arm=(50, 165))),
    ("down: the weight comes onto the front foot flat under the body with the knee bent, the back heel kicked up "
     "behind toward the buttocks, the arms swinging, the torso leaning slightly forward",
     dict(hip=(0.45, 0.57), torso=168, head=150, lead_leg=(22, 352), rear_leg=(332, 250), lead_arm=(275, 325),
          rear_arm=(45, 160))),
    ("passing: standing on one straight leg, the other knee bent and swinging forward past it with the foot "
     "under the knee, the arms passing close to the body, the torso upright",
     dict(torso=173, head=155, lead_leg=(4, 0), rear_leg=(62, 335), lead_arm=(350, 110), rear_arm=(10, 50))),
    ("up: pushing off from the back foot with the leg stretched behind, the other knee driving high forward with "
     "the shin hanging down, the arms swinging strongly, the torso leaning slightly forward",
     dict(torso=168, head=150, lead_leg=(332, 326), rear_leg=(105, 15), lead_arm=(50, 165), rear_arm=(265, 320),
          lift=0.02)),
]


def _swap_sides(a: dict) -> dict:
    out = dict(a)
    out["lead_leg"], out["rear_leg"] = a["rear_leg"], a["lead_leg"]
    out["lead_arm"], out["rear_arm"] = a["rear_arm"], a["lead_arm"]
    return out


def _tween(a: dict, b: dict, t: float) -> dict:
    """Joint angles part of the way from pose a to pose b (circular, the short way round)."""
    def angle(x, y):
        return (x + ((y - x + 180) % 360 - 180) * t) % 360

    out = {}
    for key in set(a) | set(b):
        va, vb = a.get(key), b.get(key)
        if key in ("lead_arm", "rear_arm", "lead_leg", "rear_leg"):
            out[key] = tuple(angle(x, y) for x, y in zip(va, vb))
        elif key == "hip":
            va, vb = va or (0.45, 0.55), vb or (0.45, 0.55)
            out[key] = tuple(x + (y - x) * t for x, y in zip(va, vb))
        else:
            va, vb = (va if va is not None else 0.0), (vb if vb is not None else 0.0)
            out[key] = angle(va, vb) if key in ("torso", "head") else va + (vb - va) * t
    return out


def run_poses(per_step: int = 4) -> list[Pose]:
    """Two steps of a run: contact, down, passing, up with the near leg forward, then the same with the sides swapped
    (`per_step` 4 = eight key poses). Frame 8 (the far leg pushing off) leads into frame 1 (the near leg landing), so
    the cycle closes with no jump; a one-step cycle cannot, because after a step the near and far limbs have traded
    places. `per_step` 2 keeps only contact and passing of each step: a four-frame cycle; `per_step` 8 puts a pose
    halfway between every two key poses (the last one leads back into the first): sixteen frames."""
    if per_step == 8:
        keys = []
        for step in (0, 1):
            for text, angles in RUN_STEP:
                a = _swap_sides(angles) if step else dict(angles)
                a.setdefault("lift", 0.0)
                keys.append((text, a))
        out = []
        for i, (text, a) in enumerate(keys):
            for label, angles in ((text, a), ("in between", _tween(a, keys[(i + 1) % len(keys)][1], 0.5))):
                angles = dict(angles)
                lift = angles.pop("lift", 0.0)
                out.append(Pose(f"run_{len(out) + 1}", side_pose(lift=lift, **angles), f"running: {label}", lift))
        return out
    keep = {4: (0, 1, 2, 3), 2: (0, 2)}[per_step]
    out = []
    for step in (0, 1):
        for j, i in enumerate(keep):
            text, angles = RUN_STEP[i]
            a = _swap_sides(angles) if step else dict(angles)
            lift = a.pop("lift", 0.0)
            out.append(Pose(f"run_{step * len(keep) + j + 1}", side_pose(lift=lift, **a), f"running: {text}", lift))
    return out


def attack_poses() -> dict[str, list[Pose]]:
    return {name: [Pose(f"{name}_{i + 1}", side_pose(**angles), text) for i, (text, angles) in enumerate(frames)]
            for name, frames in ATTACKS.items()}


# ---------------------------------------------------------------------------- poses in the air and on the ground
def air_poses() -> dict[str, list[Pose]]:
    """The aerial attacks of a platform fighter (forward, up, down), the three of them on one sheet; every one is a frame in the air."""
    return {"air": [
        Pose("air_forward", side_pose(hip=(0.45, 0.5), torso=192, head=165, lead_arm=(40, 120), rear_arm=(250, 260),
                                      lead_leg=(100, 100), rear_leg=(300, 335), lift=None),
             "a flying kick forward in mid-air: the front leg stretched straight out forward at waist height, the back leg bent "
             "behind, the torso leaning back, the arms out for balance, the whole body clearly above the ground", None),
        Pose("air_up", side_pose(hip=(0.45, 0.5), torso=176, head=155, lead_arm=(140, 160), rear_arm=(215, 195),
                                 lead_leg=(60, 15), rear_leg=(40, 10), lift=None),
             "swinging both arms up in mid-air, one arm up in front and the other up behind, clear of the face, the knees tucked, "
             "the whole body clearly above the ground",
             None),
        Pose("air_down", side_pose(hip=(0.45, 0.45), torso=172, head=150, lead_arm=(125, 150), rear_arm=(235, 205),
                                   lead_leg=(25, 15), rear_leg=(120, 40), lift=None),
             "stomping down in mid-air: one leg driven straight down, the other knee tucked up, the arms out to the sides and "
             "raised, clear of the face, the whole body clearly above the ground", None)]}


def utility_poses() -> dict[str, list[Pose]]:
    """Crouch, block, jump and fall on ONE sheet (four poses of a different kind in one generation), and the two hit frames."""
    return {
        "utility": [
            Pose("crouch", side_pose(hip=(0.45, 0.68), torso=160, head=130, lead_arm=(60, 165),
                                     rear_arm=(40, 175), lead_leg=(85, 5), rear_leg=(25, 300)),   # the back foot behind, not hanging under the hips: a hanging far leg was drawn as a block
                 "crouching low with the knees deeply bent and the fists up in front of the face"),
            Pose("block", side_pose(torso=176, head=150, lead_arm=(70, 175), rear_arm=(55, 170),
                                    lead_leg=(18, 5), rear_leg=(345, 355)),
                 "blocking: both forearms raised in front of the face, the elbows tucked in, the knees slightly bent"),
            Pose("jump", side_pose(hip=(0.45, 0.52), torso=176, head=150, lead_arm=(115, 160),
                                   rear_arm=(100, 190), lead_leg=(105, 20), rear_leg=(340, 255), lift=None),   # the back foot kicked up behind: a leg hanging down behind the hips was drawn as a rock
                 "in mid-air jump, the whole body clearly above the ground with both feet off the ground, "
                 "the knees tucked up and the arms raised", None),
            Pose("fall", side_pose(hip=(0.45, 0.5), torso=176, head=152, lead_arm=(130, 150), rear_arm=(230, 200),
                                   lead_leg=(15, 5), rear_leg=(350, 355), lift=None),
                 "falling through the air, the body upright and the legs hanging straight down, one arm flung up in front and "
                 "the other up behind, clear of the face, the whole body clearly above the ground", None)],
        "hit": [
            Pose("hit_1", side_pose(torso=198, head=200, lead_arm=(150, 200), rear_arm=(60, 120),
                                    lead_leg=(15, 5), rear_leg=(340, 350)),
                 "flinching from a hit: the head snapped back, the torso leaning back, one arm thrown up"),
            Pose("hit_2", side_pose(torso=215, head=215, lead_arm=(125, 170), rear_arm=(135, 185),
                                    lead_leg=(10, 355), rear_leg=(335, 345)),
                 "recoiling backwards from a heavy hit: the whole body bent back, both arms flung up, the "
                 "face twisted in pain"),
        ],
    }


def all_poses() -> dict[str, Pose]:
    """Every run, attack and utility pose by name."""
    table = {p.name: p for p in run_poses()}
    for group in (attack_poses(), air_poses(), utility_poses()):
        for sequence in group.values():
            table.update({p.name: p for p in sequence})
    return table


def ragdoll_pose() -> Pose:
    return Pose("ragdoll", cutout_rig.build_rig_reference_pose(CANVAS, CANVAS),
                "standing facing the viewer in a T-pose: the arms stretched out horizontally to both sides and the "
                "legs spread apart, nothing overlapping")


# What the character is doing, in a few words: the pose LoRA is told only "apply the pose of image 1" and cannot
# tell a leg stretched out for a kick from a sleeve; a long description fights the skeleton, the name of the action
# does not.
ACTIONS = {
    "run": "running", "stance": "standing with the knees slightly bent and both hands raised in front of the chest", "step_forward": "taking a small step forward with both hands raised in front of the chest",
    "step_back": "taking a small step back with both hands raised in front of the chest", "cross": "throwing a cross punch", "uppercut": "throwing an uppercut",
    "mid_kick": "doing a middle kick", "jab": "throwing a jab punch", "hook": "throwing a hook punch", "low_kick": "doing a low kick",
    "high_kick": "doing a high kick", "crouch": "crouching low", "block": "guarding with both fists in front of the face",
    "jump": "jumping with the knees tucked up", "hit": "recoiling from a hit", "fall": "falling with the arms raised",
    "air_forward": "doing a flying kick forward in mid-air", "air_up": "swinging both arms up in mid-air",
    "air_down": "stomping down in mid-air", "idle": "standing in a fighting stance",
}


def animation_name(pose: Pose) -> str:
    """The animation a frame belongs to: run_3 -> run, jab_2 -> jab, crouch -> crouch."""
    return pose.name.rsplit("_", 1)[0] if pose.name[-1].isdigit() else pose.name


def action_of(pose: Pose) -> str:
    return ACTIONS[animation_name(pose)]


def sheet_action(plist: list) -> str:
    """What a sheet shows, for the prompt: the action of the move for the frames of one move, else the list of the different poses."""
    actions = list(dict.fromkeys(action_of(p) for p in plist))
    return f"an animation of {actions[0]}" if len(actions) == 1 else "different poses of the same fighter: " + "; ".join(actions)


# Which animations share a sheet (one SDXL generation draws all the frames of a sheet): a sheet of up to eight frames is drawn in
# cells of 384 px, of two to four in cells of 512 (sheets.layout). Frames of different moves on one sheet are told apart by their
# poses (the depth maps); the text of such a sheet lists the poses (sheet_action).
SHEETS = {"run": ["run"], "strikes": ["jab", "low_kick"], "combos": ["hook", "high_kick"], "air": ["air", "hit"], "utility": ["utility"]}


def sheet_groups() -> dict[str, list[Pose]]:
    """Every sheet the pipeline draws, in order, with its frames."""
    moves = {"run": run_poses(), **attack_poses(), **air_poses(), **utility_poses()}
    return {sheet: [pose for move in names for pose in moves[move]] for sheet, names in SHEETS.items()}


def body_height(points: list) -> float | None:
    """The height of the body from the top of the head to the lowest foot, as a share of the canvas - what a
    figure's size is judged by. None when a limb reaches above the head (a raised arm, a kick): the height of
    the figure is then not the height of the body."""
    top = points[ppi.NOSE][1] - 0.08 * CANVAS
    limbs = [points[i] for i in (ppi.RELBOW, ppi.RWRIST, ppi.LELBOW, ppi.LWRIST, ppi.RKNEE, ppi.RANKLE,
                                 ppi.LKNEE, ppi.LANKLE) if points[i] is not None]
    if any(p[1] < top + 0.02 * CANVAS for p in limbs):
        return None
    return (max(points[ppi.RANKLE][1], points[ppi.LANKLE][1]) - top) / CANVAS


STANDING_HEIGHT = body_height(side_pose())


# a head-and-shoulders portrait, the face a little turned to the right: the composition of a portrait, the arms out of the picture
BUST = [(262, 250), (250, 400), (125, 425), (70, 520), None, (375, 425), (430, 520), None, None, None, None, None, None, None,
        (238, 215), (292, 218), (205, 230), (318, 232)]


def render_skeleton(points: list, path: Path, size: int = CANVAS, thickness: float = 1.0) -> Path:
    """The OpenPose skeleton of a pose at any image size (the pose ControlNet of Z-Image works at 768-1024);
    `thickness` scales the limbs and joint disks."""
    k = size / CANVAS
    scaled = [None if p is None else (p[0] * k, p[1] * k) for p in points]
    ppi.draw_pose(scaled, size, size, max(round(OPENPOSE_STICK * k * thickness), 2),
                  max(round(OPENPOSE_JOINT * k * thickness), 2)).convert("RGB").save(path)
    return path


def render_depth(points: list, path: Path, size: int = CANVAS, thick: float = 1.0, blur: float = 0.004,
                 far: int = 95, trunk: int = 165, head: int = 200, near: int = 225) -> Path:
    """The pose as a depth map, the way a depth ControlNet reads one: bright is near, dark is far, black is
    empty. The near arm and leg are bright, the far ones dark, so which leg is in front is stated, not guessed.
    `blur` (a share of the image size) softens the edges of the mannequin's limbs, `far`, `trunk`, `head` and `near` are
    the grays of the far arm and leg, the trunk, the head and the near arm and leg."""
    im = _shaded_mannequin(points, thick, far, trunk, head, near)
    if size != CANVAS:
        im = im.resize((size, size), Image.LANCZOS)
    im.filter(ImageFilter.GaussianBlur(max(size * blur, 1))).save(path)
    return path




def build_thickness(reference_rgba: Path) -> float:
    """How much thicker or thinner than the standard mannequin the character is built, from its reference: the
    compactness (area / height squared) of its silhouette against that of the standing mannequin. A pose
    ControlNet at full strength draws exactly the body it is given, so a stocky character needs a stocky mannequin."""
    fig = np.array(Image.open(reference_rgba).convert("RGBA").getchannel("A")) >= sprites.ALPHA_KEEP
    ys = np.where(fig.any(axis=1))[0]
    fig_c = fig.sum() / max(float(ys.max() - ys.min() + 1) ** 2, 1.0)
    import tempfile
    standing = Path(tempfile.gettempdir()) / "_standing_mannequin.png"
    render_depth(side_pose(), standing, CANVAS, 1.0)
    man = np.array(Image.open(standing).convert("L")) >= 60
    mys = np.where(man.any(axis=1))[0]
    man_c = man.sum() / max(float(mys.max() - mys.min() + 1) ** 2, 1.0)
    return float(np.clip(np.sqrt(fig_c / man_c), 0.8, 2.0))
