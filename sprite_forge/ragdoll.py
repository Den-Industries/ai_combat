"""Ragdoll parts: the ten parts the game flies apart when a fighter is knocked out.

SDXL (the OpenPose skeleton of the T-pose of cutout_rig as the ControlNet picture, the reference through the IP-Adapter) draws the character facing the viewer with the
arms out and the legs apart, BiRefNet cuts the background out, and cutout_rig.segment_parts cuts the body along the
skeleton (nearest bone). Written as assembled.png (the body) and parts/<name>.png + parts/manifest.json: for every
part the joint it hangs from ("pivot"), the joint its child hangs from ("child_pivot"), and "origin", the corner of
the part in assembled.png, all in pixels.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

import comfy
import pose_pack_import as ppi
import cutout_rig
import poses
import sdxl

# child part -> parent part, for a game engine to build hinge joints between adjacent pieces
# (the torso is the root, with no parent).
PARENTS = {
    "head": "torso",
    "r_upper_arm": "torso", "r_forearm": "r_upper_arm",
    "l_upper_arm": "torso", "l_forearm": "l_upper_arm",
    "r_thigh": "torso", "r_shin": "r_thigh",
    "l_thigh": "torso", "l_shin": "l_thigh",
}
PADDING = 4


def export_ragdoll_parts(image: Image.Image, points: list, out_dir: Path) -> dict:
    """`points`: the keypoints of the T-pose on the canvas of poses.CANVAS; the image may be bigger (SDXL draws 1024)."""
    k = image.width / poses.CANVAS
    points = [None if p is None else (p[0] * k, p[1] * k) for p in points]
    parts = cutout_rig.segment_parts(image, points)
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    cutout_rig.composite_parts(parts, image.width, image.height).save(out_dir / "assembled.png")
    manifest = {}
    for name, a_idx, b_idx in cutout_rig.PARTS:
        if name not in parts:
            continue
        alpha = np.array(parts[name].getchannel("A"))
        ys, xs = np.nonzero(alpha > 10)
        if len(xs) == 0:
            continue
        x0, y0 = max(int(xs.min()) - PADDING, 0), max(int(ys.min()) - PADDING, 0)
        x1, y1 = min(int(xs.max()) + 1 + PADDING, image.width), min(int(ys.max()) + 1 + PADDING, image.height)
        parts[name].crop((x0, y0, x1, y1)).save(parts_dir / f"{name}.png")
        a, b = cutout_rig._joint(points, a_idx), cutout_rig._joint(points, b_idx)
        manifest[name] = {"file": f"{name}.png", "parent": PARENTS.get(name),
                          "pivot": [a[0] - x0, a[1] - y0], "child_pivot": [b[0] - x0, b[1] - y0], "origin": [x0, y0]}
    (parts_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def generate_ragdoll(views: list, identity: str, seed: int, out_dir: Path, negative: str = "") -> dict:
    """Draw the character in the rig's T-pose (SDXL, the OpenPose skeleton as the control, the reference views through the
    IP-Adapter), cut the background out, cut the body into parts. One drawing: the pipeline checks nothing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pose = poses.ragdoll_pose()
    skeleton = poses.render_skeleton(pose.points, out_dir / "skeleton.png", 1024)
    prompt = (f"{identity} Standing facing the viewer in a T-pose with both arms stretched out horizontally and the legs "
              f"apart, nothing overlapping, exactly two arms and two legs, one head, full body from head to toe, 16-bit pixel art sprite with clean sharp outlines, "
              f"plain flat light gray background.")
    raw = sdxl.render(prompt, seed, out_dir / "raw.png", 1024, 1024, references=views, ref_weight=0.9,
                      controls=[(skeleton, sdxl.OPENPOSE, 0.9)], extra_negative=negative)
    figure = comfy.remove_background(raw, out_dir / "nobg.png")
    manifest = export_ragdoll_parts(Image.open(figure).convert("RGBA"), pose.points, out_dir)
    for scratch in (raw, figure, skeleton):
        Path(scratch).unlink(missing_ok=True)
    print(f"  saved {len(manifest)} ragdoll parts", flush=True)
    return manifest


# ---------------------------------------------------------------------------------------------- the knockdown
# The ragdoll as the game engines build it (Unity 2D, Box2D, Spine): one rigid body per bone of the skeleton, joined by pivot joints with
# limits, thrown and dropped on the floor; the picture is skinned to the bones (puppet.skin). Bones: (name, from joint, to joint, radius of the
# capsule, parent, the angle limits of the joint to the parent in degrees, turned the way the bone points at rest).
SKELETON = [
    ("head", ppi.NECK, ppi.NOSE, 34, "torso", (-35, 35)),
    ("torso", ppi.NECK, "HIPS", 50, None, None),
    ("r_arm", ppi.RSHOULDER, ppi.RELBOW, 22, "torso", (-120, 120)),
    ("r_fore", ppi.RELBOW, ppi.RWRIST, 18, "r_arm", (-5, 125)),
    ("l_arm", ppi.LSHOULDER, ppi.LELBOW, 22, "torso", (-120, 120)),
    ("l_fore", ppi.LELBOW, ppi.LWRIST, 18, "l_arm", (-125, 5)),
    ("r_thigh", ppi.RHIP, ppi.RKNEE, 30, "torso", (-70, 70)),
    ("r_shin", ppi.RKNEE, ppi.RANKLE, 24, "r_thigh", (-25, 25)),
    ("l_thigh", ppi.LHIP, ppi.LKNEE, 30, "torso", (-70, 70)),
    ("l_shin", ppi.LKNEE, ppi.LANKLE, 24, "l_thigh", (-25, 25)),
]


def _joint_point(points: list, j):
    if j == "HIPS":
        return ((points[ppi.RHIP][0] + points[ppi.LHIP][0]) / 2, (points[ppi.RHIP][1] + points[ppi.LHIP][1]) / 2)
    return points[j]


def simulate_fall(rest: list, seconds: float = 3.0, floor: float = 470.0, throw: tuple = (300.0, -420.0), spin: float = 11.0,
                  fps: int = 24) -> list[list[tuple]]:
    """Throw the ragdoll and let it fall (pymunk: rigid bodies, pivot joints with angle limits, gravity, a floor with friction).
    The bones are capsules of the radii above, so a body lies on its surface and not on its centre line. Returns, for every frame, the
    (turn in radians since the rest pose, x, y of the middle of the bone) of every bone in the order of puppet.BONES."""
    import math
    import pymunk
    space = pymunk.Space()
    space.gravity = (0, 2600.0)
    space.damping = 0.75
    ground = pymunk.Segment(space.static_body, (-5000, floor), (5000, floor), 4)
    ground.friction, ground.elasticity = 1.0, 0.15
    space.add(ground)
    bodies, rest_angle, middle = {}, {}, {}
    lift = -150.0   # it starts in the air
    for name, a, b, radius, parent, limits in SKELETON:
        pa, pb = _joint_point(rest, a), _joint_point(rest, b)
        length = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
        angle = math.atan2(pb[1] - pa[1], pb[0] - pa[0])
        mid = ((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2 + lift)
        body = pymunk.Body()
        body.position, body.angle = mid, angle
        shape = pymunk.Segment(body, (-length / 2, 0), (length / 2, 0), radius)
        shape.mass, shape.friction, shape.elasticity = max(length * radius / 100.0, 0.3), 0.6, 0.1
        shape.filter = pymunk.ShapeFilter(group=1)   # the parts of one body do not collide with each other
        space.add(body, shape)
        bodies[name], rest_angle[name], middle[name] = body, angle, mid
    for name, a, b, radius, parent, limits in SKELETON:
        if parent is None:
            continue
        pivot = _joint_point(rest, a)
        pivot = (pivot[0], pivot[1] + lift)
        space.add(pymunk.PivotJoint(bodies[parent], bodies[name], pivot))
        low, high = (math.radians(v) for v in limits)
        relative = rest_angle[name] - rest_angle[parent]
        space.add(pymunk.RotaryLimitJoint(bodies[parent], bodies[name], relative + low, relative + high))
        space.add(pymunk.DampedRotarySpring(bodies[parent], bodies[name], relative, 250.0, 60.0))   # a little stiffness: the doll is not a chain of hinges
    for body in bodies.values():
        body.velocity = throw
    bodies["torso"].angular_velocity = spin
    out = []
    steps_per_frame = 1200 // fps // 10
    for frame in range(int(seconds * fps)):
        for _ in range(steps_per_frame):
            space.step(1.0 / (fps * steps_per_frame))
        out.append([(bodies[name].angle - rest_angle[name], bodies[name].position.x, bodies[name].position.y) for name, *_ in SKELETON])
    return out
