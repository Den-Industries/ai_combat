"""A depth picture of a pose that looks like a body: tapered limbs with a thigh, a calf, a deltoid, a shaped trunk
(chest, waist, hips), a neck, a head with a jaw, a hand and a shoe, every part inflated (brighter in the middle,
darker at its edge, like a depth estimator draws a person) instead of the capsules of `poses._shaded_mannequin`.

Near arm and leg are the brightest, the trunk and the head in the middle, the far arm and leg the darkest
(`levels`); the parts are painted far to near, so an edge of a near limb over the trunk reads as occlusion.
Built from the 18 keypoints of a side-view pose facing right, in canvas pixels (poses.CANVAS).
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

import pose_pack_import as ppi

CANVAS = 512
SS = 2                    # supersampling of the masks
TAIL_SCALE = (0.8, 1.0)   # (length, thickness) of the hinted tail: a bigger blurred blob leaves the model free to draw the tail's own shape
EXTRAS_BLUR = 0.0     # the blur of the tail, ears, horns, wings on a depth map, a share of its side
SPAN = 70                 # how much darker the edge of a part is than its middle
LEVELS = dict(far=100, trunk=150, head=205, near=255)
# radii as shares of the canvas
THIGH = (0.056, 0.033, 0.050)        # hip, knee, quadriceps bulge (at 30 % of the bone); the knee radius is the shin's start radius (no step, no ticks)
SHIN = (0.033, 0.024, 0.037)         # knee, ankle, calf bulge (at 28 %)
UPPER = (0.040, 0.032, 0.045)        # shoulder, elbow, deltoid (at the shoulder)
FORE = (0.030, 0.022, 0.033)         # elbow, wrist, forearm bulge (at 25 %)
# trunk half-depth (front, back) at t = 0 (neck) .. 1 (hips)
TRUNK = [(0.0, 0.050, 0.050), (0.25, 0.092, 0.074), (0.7, 0.068, 0.062), (1.0, 0.078, 0.082)]


class _Canvas:
    def __init__(self, size: int, thick: float):
        self.n = size * SS
        self.k = size * SS / CANVAS
        self.thick = thick

    def new(self) -> tuple[Image.Image, ImageDraw.ImageDraw]:
        im = Image.new("L", (self.n, self.n), 0)
        return im, ImageDraw.Draw(im)

    def p(self, q):
        return (q[0] * self.k, q[1] * self.k)

    def r(self, share: float) -> float:
        return share * CANVAS * self.k * self.thick

    def disk(self, d, q, share):
        x, y = self.p(q)
        r = self.r(share)
        d.ellipse([x - r, y - r, x + r, y + r], fill=255)

    def bone(self, d, a, b, ra, rb, bulge=None, at=0.3):
        """A tapered capsule from a to b (radii as shares of the canvas), with a muscle bulge on the way."""
        pa, pb = self.p(a), self.p(b)
        v = np.array(pb) - np.array(pa)
        length = float(np.hypot(*v)) or 1.0
        nrm = np.array([-v[1], v[0]]) / length
        ra_, rb_ = self.r(ra), self.r(rb)
        d.polygon([tuple(np.array(pa) + nrm * ra_), tuple(np.array(pb) + nrm * rb_),
                   tuple(np.array(pb) - nrm * rb_), tuple(np.array(pa) - nrm * ra_)], fill=255)
        for q, r in ((pa, ra_), (pb, rb_)):
            d.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=255)
        if bulge:
            q = np.array(pa) + v * at
            r = self.r(bulge)
            d.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=255)


def _inflate(mask: Image.Image) -> np.ndarray:
    """0 at the edge of the part, 1 in its middle, round in between, measured against the LOCAL thickness of the part: against the thickness
    of the whole limb a thin ankle, wrist or knee came out darker than the calf next to it, a dark ring across the limb that the model drew as
    a strap, a cuff or the top of a boot."""
    m = np.array(mask) > 127
    if not m.any():
        return np.zeros(m.shape, np.float32)
    dist = ndimage.distance_transform_edt(m)
    window = max(int(np.percentile(dist[m], 95) * 3), 3)   # about a limb's width: the local ridge of the distance, the half-width here
    local = ndimage.grey_dilation(dist, size=(window, window))
    local = ndimage.uniform_filter(local, window)   # no steps in the half-width where a thick part meets a thin one
    dn = np.clip(dist / np.maximum(local, 1.0), 0, 1)
    return np.sqrt(1 - (1 - dn) ** 2).astype(np.float32) * m


def render_body_depth(points: list, path: Path, size: int = CANVAS, thick: float = 1.0, blur: float = 0.008,
                      levels: dict | None = None, bulges: bool = True, arm_scale: float = 1.0, parts_out: dict | None = None,
                      only: str | None = None) -> Path:
    """`only`: "body" (the human body without the extras), "extras" (only the tail, ears, horns, wings: a second depth control of its own
    strength) or None (all)."""
    import poses   # the proportions of this character (poses.PROFILE): the bodies are as thick, and the head as big, as it says
    lv = {**LEVELS, **(levels or {})}
    wid, hd = poses.PROFILE["width"], poses.PROFILE["head"]
    c = _Canvas(size, thick * wid)
    P = points

    def arm(shoulder, elbow, wrist):
        im, d = c.new()
        a = arm_scale   # thicker arms read as sleeves of a jacket, not as a tie or a glove
        c.bone(d, P[shoulder], P[elbow], UPPER[0] * a, UPPER[1] * a)
        c.disk(d, P[shoulder], UPPER[2] * a)
        c.bone(d, P[elbow], P[wrist], FORE[0] * a, FORE[1] * a, FORE[2] * a if bulges else None, 0.25)
        e, w = np.array(P[elbow]), np.array(P[wrist])
        fist = w + (w - e) * 0.28
        c.bone(d, w, fist, 0.030 * a, 0.034 * a)
        return im

    def leg(hip, knee, ankle):
        im, d = c.new()
        c.bone(d, P[hip], P[knee], THIGH[0], THIGH[1], THIGH[2] if bulges else None, 0.3)
        c.bone(d, P[knee], P[ankle], SHIN[0], SHIN[1], SHIN[2] if bulges else None, 0.28)
        ax, ay = P[ankle]
        foot = [(-0.022, -0.012), (0.03, -0.034), (0.075, 0.004), (0.07, 0.028), (-0.024, 0.03)]   # a shoe, in canvases
        pts = [c.p((ax + dx * CANVAS, ay + dy * CANVAS)) for dx, dy in foot]
        d.polygon(pts, fill=255)
        return im

    def trunk():
        im, d = c.new()
        neck, hips = np.array(P[ppi.NECK]), (np.array(P[ppi.RHIP]) + np.array(P[ppi.LHIP])) / 2
        u = hips - neck
        length = float(np.hypot(*u)) or 1.0
        u = u / length
        front = np.array([u[1], -u[0]])    # toward the face (the pose faces right)
        left, right = [], []
        steps = 24
        for i in range(steps + 1):
            t = i / steps
            f = np.interp(t, [r[0] for r in TRUNK], [r[1] for r in TRUNK])
            b = np.interp(t, [r[0] for r in TRUNK], [r[2] for r in TRUNK])
            centre = neck + u * length * t
            right.append(tuple(c.p(centre + front * f * CANVAS * c.thick)))
            left.append(tuple(c.p(centre - front * b * CANVAS * c.thick)))
        d.polygon(right + left[::-1], fill=255)
        c.disk(d, neck + u * length * 0.02, 0.05)     # the shoulders' mass
        return im

    def head():
        im, d = c.new()
        neck, nose, ear = np.array(P[ppi.NECK]), np.array(P[ppi.NOSE]), np.array(P[ppi.REAR])
        centre = ear + (nose - ear) * 0.31
        up = centre - neck
        up = up / (float(np.hypot(*up)) or 1.0)
        fwd = np.array([-up[1], up[0]])
        if float(np.dot(fwd, nose - centre)) < 0:
            fwd = -fwd
        # the neck
        c.bone(d, neck, centre - up * 0.03 * hd * CANVAS, 0.030 / wid, 0.027 / wid)
        # the skull and the jaw
        poly = []
        for a in np.linspace(0, 2 * np.pi, 48, endpoint=False):
            rx, ry = 0.062 * hd * CANVAS, 0.078 * hd * CANVAS
            q = centre + fwd * np.cos(a) * rx + up * np.sin(a) * ry
            poly.append(tuple(c.p(q * 1.0)))
        d.polygon([tuple((x, y)) for x, y in poly], fill=255)
        jaw = [centre + fwd * 0.058 * hd * CANVAS - up * 0.02 * hd * CANVAS, centre + fwd * 0.045 * hd * CANVAS - up * 0.085 * hd * CANVAS,
               centre - fwd * 0.02 * hd * CANVAS - up * 0.088 * hd * CANVAS, centre - fwd * 0.03 * hd * CANVAS - up * 0.02 * hd * CANVAS]
        d.polygon([tuple(c.p(j)) for j in jaw], fill=255)
        return im

    ex = poses.EXTRAS
    neck_, hips_ = np.array(P[ppi.NECK]), (np.array(P[ppi.RHIP]) + np.array(P[ppi.LHIP])) / 2
    u_ = (hips_ - neck_) / (float(np.hypot(*(hips_ - neck_))) or 1.0)   # down the spine
    back_ = -np.array([u_[1], -u_[0]])                                    # away from the face

    def tail():   # from the lower back, backward and up (a tail never grows from the shoulders)
        im, d = c.new()
        length = {"short": 0.12, "long": 0.30}.get(ex["tail"], 0.0) * CANVAS * TAIL_SCALE[0]
        if length:
            base = hips_ + back_ * 0.06 * CANVAS + u_ * 0.01 * CANVAS   # the lower back, at the top of the buttocks
            way = back_ * 0.9 - u_ * 0.35   # backward, rising a little: clear of the body's outline (rising steeply it read as growing from the back)
            way = way / np.hypot(*way)
            c.bone(d, base, base + way * length, 0.022 / c.thick * wid * TAIL_SCALE[1], 0.03 / c.thick * wid * TAIL_SCALE[1])
        return im

    def wings():   # from between the shoulder blades, backward and up
        im, d = c.new()
        if ex["wings"]:
            base = neck_ + u_ * 0.06 * CANVAS + back_ * 0.04 * CANVAS
            way = back_ * 0.6 - u_ * 0.8
            c.bone(d, base, base + way / np.hypot(*way) * 0.26 * CANVAS, 0.03 / c.thick, 0.07 / c.thick)
        return im

    def head_extras():   # ears and horns on the skull, turned with the head
        im, d = c.new()
        neck, nose, ear = np.array(P[ppi.NECK]), np.array(P[ppi.NOSE]), np.array(P[ppi.REAR])
        centre = ear + (nose - ear) * 0.31
        up = centre - neck
        up = up / (float(np.hypot(*up)) or 1.0)
        fwd = np.array([-up[1], up[0]])
        if float(np.dot(fwd, nose - centre)) < 0:
            fwd = -fwd
        crown = centre + up * 0.07 * hd * CANVAS
        if ex["ears"] == "long":    # two long ears standing up, the far one a little further back
            for tilt in (0.25, 0.6):
                way = up - fwd * tilt
                way = way / np.hypot(*way)
                c.bone(d, crown - fwd * 0.01 * hd * CANVAS, crown + way * 0.17 * hd * CANVAS, 0.02 * hd / c.thick, 0.012 * hd / c.thick)
        elif ex["ears"] == "round":
            for side in (0.04, -0.04):
                c.disk(d, crown + fwd * side * hd * CANVAS + up * 0.01 * hd * CANVAS, 0.035 * hd / c.thick)
        if ex["horns"]:
            base = centre + up * 0.05 * hd * CANVAS + fwd * 0.03 * hd * CANVAS
            way = up * 0.8 + fwd * 0.6
            c.bone(d, base, base + way / np.hypot(*way) * 0.07 * hd * CANVAS, 0.014 * hd / c.thick, 0.004 * hd / c.thick)
        return im

    layers = [  # far to near: (mask, level)
        (tail(), lv["far"]),
        (wings(), lv["far"]),
        (arm(ppi.LSHOULDER, ppi.LELBOW, ppi.LWRIST), lv["far"]),
        (leg(ppi.LHIP, ppi.LKNEE, ppi.LANKLE), lv["far"]),
        (trunk(), lv["trunk"]),
        (head(), lv["head"]),
        (head_extras(), lv["head"]),
        (leg(ppi.RHIP, ppi.RKNEE, ppi.RANKLE), lv["near"]),
        (arm(ppi.RSHOULDER, ppi.RELBOW, ppi.RWRIST), lv["near"]),
    ]
    if parts_out is not None:   # the painted version of the pose (colour_guide.py) needs the parts of the body
        parts_out["c"] = c
        parts_out["layers"] = [(name, np.array(m) > 127, _inflate(m)) for name, (m, _) in zip(
            ("tail", "wings", "far_arm", "far_leg", "trunk", "head", "head_extras", "near_leg", "near_arm"), layers)]
    # the outline of every part made smooth: where a bone meets the next one (a knee, an ankle, the start of the calf) the capsules left a
    # kink the model drew as the edge of a sock or a strap
    layers = [(Image.fromarray(((ndimage.gaussian_filter((np.array(m) > 127).astype(np.float32), c.n * 0.007) > 0.5) * 255).astype(np.uint8)), lv_)
              for m, lv_ in layers]
    extra_masks = {0, 1, 6}   # tail, wings, head_extras in `layers`
    out = np.zeros((c.n, c.n), np.float32)
    for i, (mask, level) in enumerate(layers):
        if (only == "body" and i in extra_masks) or (only == "extras" and i not in extra_masks) or (i in extra_masks and EXTRAS_BLUR > 0):
            continue   # blurred extras are added below
        m = np.array(mask) > 127
        z = _inflate(mask)
        value = level - SPAN * (1 - z)
        out[m] = value[m]
    if only != "body" and EXTRAS_BLUR > 0:   # the tail, ears ... only hinted: blurred, so the model is told WHERE they are, not their exact shape
        soft = np.zeros((c.n, c.n), np.float32)
        for i in sorted(extra_masks):
            mask, level = layers[i]
            m = np.array(mask) > 127
            if m.any():
                soft = np.maximum(soft, ndimage.gaussian_filter(m.astype(np.float32) * (level - SPAN * 0.5), c.n * EXTRAS_BLUR))
        body_px = np.zeros((c.n, c.n), bool)
        for i, (mask, _) in enumerate(layers):
            if i not in extra_masks:
                body_px |= np.array(mask) > 127
        out = np.where(body_px, out, np.maximum(out, soft))
    im = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)
    im.filter(ImageFilter.GaussianBlur(max(size * blur, 0.8))).convert("RGB").save(path)
    return path
