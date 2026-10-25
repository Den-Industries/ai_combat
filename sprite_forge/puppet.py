"""Puppet warp: ONE cut-out figure bent by a skeleton, the way Photoshop's puppet warp bends a picture.

The figure (RGBA) was drawn in a rest pose whose 18 keypoints are known (the pose the ControlNet imposed); the same body in
another pose is the same picture with every pixel moved by the bone it belongs to. There are no cuts and no seams: each output
pixel takes the transform of every bone near it, weighted by the distance to the bone (linear blend skinning, inverse form, so
the map is defined for every pixel and there are no holes). What it cannot do is show what the pose hides: an arm that goes
behind the body, a turn of the torso. So it serves the motions that keep the silhouette: breathing and swaying, landing,
recoil, a flailing fall, and nothing that needs a new view of the body.

    figure = puppet.pose(rgba, rest_points, target_points)        # points: 18 COCO keypoints in canvas pixels (poses.CANVAS)
"""
import math

import cv2
import numpy as np
from PIL import Image

import pose_pack_import as ppi

CANVAS = 512
# (a, b): the joints a bone runs between. The torso runs from the neck to the middle of the hips, the head from the neck to the nose.
BONES = [("head", ppi.NECK, ppi.NOSE, 0.07), ("torso", ppi.NECK, "HIPS", 0.09),
         ("r_arm", ppi.RSHOULDER, ppi.RELBOW, 0.035), ("r_fore", ppi.RELBOW, ppi.RWRIST, 0.03),
         ("l_arm", ppi.LSHOULDER, ppi.LELBOW, 0.035), ("l_fore", ppi.LELBOW, ppi.LWRIST, 0.03),
         ("r_thigh", ppi.RHIP, ppi.RKNEE, 0.045), ("r_shin", ppi.RKNEE, ppi.RANKLE, 0.035),
         ("l_thigh", ppi.LHIP, ppi.LKNEE, 0.045), ("l_shin", ppi.LKNEE, ppi.LANKLE, 0.035)]   # (name, joint, joint, radius of the limb in canvases)
FALLOFF = 3.0      # how fast the pull of a bone dies with the distance beyond its radius: higher = stiffer limbs, sharper joints
STEP = 4           # the map is computed on a grid of every 4th pixel and stretched


def _joint(points: list, j):
    if j == "HIPS":
        a, b = points[ppi.RHIP], points[ppi.LHIP]
        return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    return points[j]


def _segments(points: list) -> np.ndarray:
    """(bones, 4): x0, y0, x1, y1 of every bone of the pose."""
    return np.array([[*_joint(points, a), *_joint(points, b)] for _, a, b, _ in BONES], dtype=np.float64)


def _distance(px: np.ndarray, py: np.ndarray, seg: np.ndarray) -> np.ndarray:
    """(bones, n): the distance of every pixel to every bone segment."""
    x0, y0, x1, y1 = (seg[:, i][:, None] for i in range(4))
    dx, dy = x1 - x0, y1 - y0
    length2 = np.maximum(dx * dx + dy * dy, 1e-6)
    t = np.clip(((px[None] - x0) * dx + (py[None] - y0) * dy) / length2, 0, 1)
    return np.hypot(px[None] - (x0 + t * dx), py[None] - (y0 + t * dy))


def _weights(px: np.ndarray, py: np.ndarray, seg: np.ndarray, falloff: float, size: int) -> np.ndarray:
    """The pull of every bone on every pixel: full inside the limb (its radius), dying with the distance beyond it."""
    radius = np.array([b[3] for b in BONES])[:, None] * size
    w = 1.0 / (np.maximum(_distance(px, py, seg) - radius, 0.0) + 0.01 * size) ** falloff
    return w / w.sum(axis=0, keepdims=True)


def source_map(rest: list, target: list, size: int, falloff: float = FALLOFF, units: float = CANVAS) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For every pixel of the output (size x size): where it comes from in the rest picture, and how much that is TRUE. The
    weights come from the TARGET pose (the pixel is where the posed bones are), the transform of a bone takes its posed segment
    back to its rest segment. A pixel whose source belongs to other bones than the pixel itself is a ghost (the place an arm
    has left shows the arm again, because the torso next to it does not move): it is made transparent. The third map is that
    agreement, 0..1, the cosine of the two weight vectors; the fourth the stretch (see below)."""
    k = size / units
    rest_seg, target_seg = _segments(rest) * k, _segments(target) * k
    centres = np.arange(0, size, STEP) + (STEP - 1) / 2   # cv2.resize puts the sample k at the pixel STEP * k + (STEP - 1) / 2
    gy, gx = np.meshgrid(centres, centres, indexing="ij")
    px, py = gx.ravel(), gy.ravel()
    weights = _weights(px, py, target_seg, falloff, size)
    sx = np.zeros_like(px)
    sy = np.zeros_like(py)
    for i in range(len(BONES)):
        tx0, ty0, tx1, ty1 = target_seg[i]
        rx0, ry0, rx1, ry1 = rest_seg[i]
        turn = math.atan2(ry1 - ry0, rx1 - rx0) - math.atan2(ty1 - ty0, tx1 - tx0)   # the posed bone turned back onto the rest bone
        c, s = math.cos(turn), math.sin(turn)
        qx, qy = px - tx0, py - ty0
        sx += weights[i] * (rx0 + c * qx - s * qy)
        sy += weights[i] * (ry0 + s * qx + c * qy)
    owners = _weights(sx, sy, rest_seg, falloff, size)   # which bones the SOURCE pixel belongs to in the rest pose
    agree = (weights * owners).sum(axis=0) / np.maximum(np.linalg.norm(weights, axis=0) * np.linalg.norm(owners, axis=0), 1e-9)
    shape = gx.shape
    sx, sy = sx.reshape(shape), sy.reshape(shape)
    # how much of the picture every output pixel stands for: the determinant of the map (1: undistorted, small: stretched into a smear,
    # negative: folded over); the smears are where a pose shows what the picture does not have
    dxy, dxx = np.gradient(sx, STEP)
    dyy, dyx = np.gradient(sy, STEP)
    stretch = dxx * dyy - dxy * dyx
    return sx.astype(np.float32), sy.astype(np.float32), agree.reshape(shape).astype(np.float32), stretch.astype(np.float32)


def pose(figure: Image.Image, rest: list, target: list, falloff: float = FALLOFF, offset: tuple = (0.0, 0.0),
         ghosts: tuple | None = (0.05, 0.2), smear: tuple | None = (0.3, 3.0), units: float = CANVAS) -> Image.Image:
    """The figure (square RGBA) bent from the rest pose to the target pose; `offset` moves the result (canvas pixels);
    `units`: the canvas the keypoints are in, as wide as the picture (a larger one lets a figure go far from where it was drawn);
    `ghosts`: the agreement below the first number is cut out, above the second kept (see source_map); `smear`: where the picture is
    stretched to less than the first number of its area or squeezed to more than the second (or folded over) it is cut out."""
    size = figure.width
    mx, my, agree, stretch = source_map(rest, target, size, falloff, units)
    mx = cv2.resize(mx, (size, size), interpolation=cv2.INTER_LINEAR) - offset[0] * size / units
    my = cv2.resize(my, (size, size), interpolation=cv2.INTER_LINEAR) - offset[1] * size / units
    agree = cv2.resize(agree, (size, size), interpolation=cv2.INTER_LINEAR)
    stretch = cv2.resize(stretch, (size, size), interpolation=cv2.INTER_LINEAR)
    keep = np.ones((size, size, 1), np.float32)   # ghosts=None / smear=None: a small bend (idle, land) keeps every pixel, nothing is cut
    if ghosts is not None:
        keep = np.clip((agree - ghosts[0]) / (ghosts[1] - ghosts[0]), 0, 1)[..., None]
    if smear is not None:
        keep = keep * ((stretch > smear[0]) & (stretch < smear[1]))[..., None]
    rgba = np.array(figure.convert("RGBA")).astype(np.float32)
    alpha = rgba[..., 3:] / 255.0
    premultiplied = np.concatenate([rgba[..., :3] * alpha, rgba[..., 3:]], axis=2)   # no halo from the colour of transparent pixels
    out = cv2.remap(premultiplied, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)) * keep
    a = out[..., 3:]
    rgb = np.where(a > 1e-3, out[..., :3] / np.maximum(a / 255.0, 1e-3), 0)
    result = np.clip(np.concatenate([rgb, a], axis=2), 0, 255).astype(np.uint8)
    if ghosts is None and smear is None:   # a small bend must not leave pinholes where the map folds: the colour of the nearest body pixel
        from scipy import ndimage
        solid = result[..., 3] > 128
        holes = ndimage.binary_fill_holes(solid) & ~solid
        if holes.any():
            near = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
            result[holes] = result[near[0][holes], near[1][holes]]
            result[holes, 3] = 255
    return Image.fromarray(result, "RGBA")


# ---------------------------------------------------------------------------------------------- posing a skeleton
LIMBS = {"r_arm": (ppi.RSHOULDER, ppi.RELBOW, ppi.RWRIST), "l_arm": (ppi.LSHOULDER, ppi.LELBOW, ppi.LWRIST),
         "r_leg": (ppi.RHIP, ppi.RKNEE, ppi.RANKLE), "l_leg": (ppi.LHIP, ppi.LKNEE, ppi.LANKLE)}


def _turn(p, pivot, degrees: float):
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    dx, dy = p[0] - pivot[0], p[1] - pivot[1]
    return (pivot[0] + c * dx - s * dy, pivot[1] + s * dx + c * dy)


def bend(points: list, limb: str, upper: float = 0.0, lower: float = 0.0) -> list:
    """The limb turned about its first joint by `upper` degrees and its second part about the middle joint by `lower` more
    (positive: clockwise on the screen). The rest of the body stays."""
    out = list(points)
    a, b, c = LIMBS[limb]
    out[b] = _turn(points[b], points[a], upper)
    out[c] = _turn(_turn(points[c], points[a], upper), out[b], lower)
    return out


def spin(points: list, degrees: float, about=None, shift: tuple = (0.0, 0.0)) -> list:
    """The whole skeleton turned about a point (default: the middle of the hips) and moved by `shift`."""
    about = about or _joint(points, "HIPS")
    return [None if p is None else (lambda q: (q[0] + shift[0], q[1] + shift[1]))(_turn(p, about, degrees)) for p in points]


def plant(target: list, rest: list) -> list:
    """The target skeleton moved so that its feet stand where the feet of the rest pose stand (a sway must not slide the figure)."""
    ankles = (ppi.RANKLE, ppi.LANKLE)
    dx = sum(rest[i][0] for i in ankles) / 2 - sum(target[i][0] for i in ankles) / 2
    dy = max(rest[i][1] for i in ankles) - max(target[i][1] for i in ankles)
    return [None if p is None else (p[0] + dx, p[1] + dy) for p in target]


# ---------------------------------------------------------------------------------------------- skinning a mesh by moved bones
Z_ORDER = ["l_shin", "l_thigh", "l_fore", "l_arm", "torso", "head", "r_thigh", "r_shin", "r_arm", "r_fore"]   # back to front
BONE_NAMES = [name for name, *_ in BONES]


def skin(figure: Image.Image, rest: list, moves: list, size: int, units: float = CANVAS, cell: int = 8, falloff: float = FALLOFF) -> Image.Image:
    """The figure drawn with its bones moved the way rigid bodies moved them (a ragdoll): a mesh over the picture, every vertex goes where
    the bones near it (weights as in `pose`) take it, and every triangle of the mesh is drawn from the picture to its new place, the far
    limbs first. Unlike `pose` (which looks up where each output pixel comes from) it never leaves a ghost behind and a part that lies on
    another one covers it, as a body does. `moves[i]` = (angle turned in radians, x, y of the bone's rest middle after the move), in the
    order of BONES; `figure` is `size` px for `units` canvas units; the result is `size` px as well."""
    scale = figure.width / units
    rgba = np.array(figure.convert("RGBA"))
    rest_seg = _segments(rest)
    middles = (rest_seg[:, :2] + rest_seg[:, 2:]) / 2
    n = figure.width // cell + 1
    gx, gy = np.meshgrid(np.arange(n) * cell, np.arange(n) * cell, indexing="xy")
    px, py = gx.ravel().astype(float) / scale, gy.ravel().astype(float) / scale   # canvas units
    weights = _weights(px, py, rest_seg, falloff, units)
    x_new = np.zeros_like(px)
    y_new = np.zeros_like(py)
    for i, (turn, mx, my) in enumerate(moves):
        c, s = math.cos(turn), math.sin(turn)
        dx, dy = px - middles[i][0], py - middles[i][1]
        x_new += weights[i] * (mx + c * dx - s * dy)
        y_new += weights[i] * (my + s * dx + c * dy)
    dominant = weights.argmax(axis=0).reshape(n, n)
    order = {BONE_NAMES.index(name): rank for rank, name in enumerate(Z_ORDER)}
    src = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float32).reshape(n, n, 2)
    dst = np.stack([x_new * scale, y_new * scale], axis=1).astype(np.float32).reshape(n, n, 2)
    alpha = rgba[..., 3]
    triangles = []
    for j in range(n - 1):
        for i in range(n - 1):
            x0, y0 = i * cell, j * cell
            if not alpha[y0:y0 + cell, x0:x0 + cell].any():
                continue
            z = order[int(dominant[j, i])]
            triangles.append((z, (j, i, j, i + 1, j + 1, i)))
            triangles.append((z, (j, i + 1, j + 1, i + 1, j + 1, i)))
    triangles.sort(key=lambda item: item[0])
    out = np.zeros((size, size, 4), np.uint8)
    for _, (j0, i0, j1, i1, j2, i2) in triangles:
        s3 = np.array([src[j0, i0], src[j1, i1], src[j2, i2]], np.float32)
        d3 = np.array([dst[j0, i0], dst[j1, i1], dst[j2, i2]], np.float32)
        lo = np.floor(d3.min(axis=0)).astype(int) - 1
        hi = np.ceil(d3.max(axis=0)).astype(int) + 2
        if hi[0] <= 0 or hi[1] <= 0 or lo[0] >= size or lo[1] >= size or (hi - lo).max() > size:
            continue
        w, h = hi - lo
        matrix = cv2.getAffineTransform(s3, d3 - lo.astype(np.float32))
        patch = cv2.warpAffine(rgba, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(mask, np.round(d3 - lo.astype(np.float32)).astype(np.int32), 255)
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        x0, y0 = max(lo[0], 0), max(lo[1], 0)
        x1, y1 = min(hi[0], size), min(hi[1], size)
        patch, mask = patch[y0 - lo[1]:y1 - lo[1], x0 - lo[0]:x1 - lo[0]], mask[y0 - lo[1]:y1 - lo[1], x0 - lo[0]:x1 - lo[0]]
        region = out[y0:y1, x0:x1]
        paint = (mask > 0) & (patch[..., 3] > 0)
        region[paint] = patch[paint]
    return Image.fromarray(out, "RGBA")


# ---------------------------------------------------------------------------------------------- in-between frames
def between_points(a: list, b: list, t: float) -> list:
    """The keypoints t of the way from pose a to pose b."""
    return [None if p is None or q is None else (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t) for p, q in zip(a, b)]


def moves_between(rest: list, target: list) -> list:
    """The bones of the `rest` pose moved onto the bones of the `target` pose, as skin() takes them: (turn, x, y of the middle) per bone."""
    out = []
    for r, g in zip(_segments(rest), _segments(target)):
        turn = math.atan2(g[3] - g[1], g[2] - g[0]) - math.atan2(r[3] - r[1], r[2] - r[0])
        out.append((turn, (g[0] + g[2]) / 2, (g[1] + g[3]) / 2))
    return out


def inbetween(image: Image.Image, rest: list, target: list) -> Image.Image:
    """A drawn frame (`rest`: its pose) bent to the `target` pose: the picture is a mesh that follows the bones (skin), no tears."""
    return skin(image, rest, moves_between(rest, target), image.width, units=CANVAS, cell=6)
