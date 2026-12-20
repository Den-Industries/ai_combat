"""The colours of the character as PIXELS, not as words: the body of a pose painted in the colours the colour contract gives
(the outer garment on the torso and the arms, the lower garment on the legs, the shoes, the hair, the skin on the face and
hands, a tie as a thin strip on the chest). The sheet is then drawn from this picture (img2img, a high denoise): the layout
of the colours is imposed, so a red tie cannot become a red sleeve or a red leg, whatever the words and the IP-Adapter say.

Nothing here is about one character: the colours come from the contract (sheet_prompts: the passport, the VLM look or the
measured reference).
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import body_depth
import character_spec
import pose_pack_import as ppi

CANVAS = body_depth.CANVAS
SKIN = (226, 184, 152)
BACKGROUND = (170, 170, 175)   # the light gray the sprites are drawn on
NAMES = {
    "white": (236, 236, 236), "black": (24, 24, 28), "gray": (128, 128, 132), "grey": (128, 128, 132),
    "red": (200, 34, 40), "orange": (232, 128, 40), "yellow": (240, 210, 60), "green": (52, 160, 72),
    "cyan": (60, 190, 200), "blue": (50, 92, 190), "purple": (120, 60, 160), "violet": (120, 60, 160),
    "pink": (240, 140, 182), "brown": (120, 76, 42), "tan": (200, 160, 112), "beige": (216, 196, 160),
    "gold": (220, 180, 50), "golden": (220, 180, 50), "silver": (190, 196, 206), "navy": (24, 34, 82),
    "khaki": (190, 175, 120), "maroon": (110, 24, 40), "teal": (30, 130, 130), "olive": (110, 110, 50),
}


def rgb_of(name: str | None, default=(128, 128, 128)) -> tuple:
    """A colour name ("dark blue", "light gray", "navy blue") as RGB."""
    if isinstance(name, (list, tuple)):   # an RGB measured on the reference
        return tuple(int(v) for v in name)
    if not name:
        return default
    words = name.lower().replace("-", " ").split()
    base = next((NAMES[w] for w in reversed(words) if w in NAMES), None)
    if base is None:
        return default
    if "dark" in words or "deep" in words:
        base = tuple(int(v * 0.55) for v in base)
    elif "light" in words or "pale" in words:
        base = tuple(int(v + (255 - v) * 0.45) for v in base)
    return base


def render(points: list, path: Path, size: int, thick: float, paint: dict, skin: tuple = SKIN, detail: bool = True,
           tie_shape: str = "blade") -> Path:
    """The pose painted: `paint` = {"outer", "lower", "shoes", "hair": colour names, "accents": [{"item", "colour"}]}."""
    parts: dict = {}
    body_depth.render_body_depth(points, path, size, thick, 0.004, bulges=False, parts_out=parts)
    c = parts["c"]
    n = c.n
    P = points
    colours = {"outer": rgb_of(paint.get("outer"), (60, 60, 90)), "lower": rgb_of(paint.get("lower") or paint.get("outer"), (60, 60, 90)),
               "shoes": rgb_of(paint.get("shoes"), (30, 30, 30)), "hair": rgb_of(paint.get("hair"), (70, 45, 30))}
    out = np.zeros((n, n, 3), np.float32)
    out[:] = BACKGROUND
    shoes_mask = np.zeros((n, n), bool)
    accent_mask = np.zeros((n, n), bool)
    head_mask = np.zeros((n, n), bool)
    face_mask = np.zeros((n, n), bool)
    sides = {"far_arm": ("outer", 0.55), "far_leg": ("lower", 0.55), "trunk": ("outer", 0.9), "head": (None, 1.0),
             "near_leg": ("lower", 1.0), "near_arm": ("outer", 1.0)}

    def blit(mask, colour, shade=1.0, z=None):
        z = np.ones(mask.shape, np.float32) if z is None else z
        k = (0.72 + 0.28 * z) * shade
        out[mask] = (np.array(colour, np.float32) * k[mask][:, None]).clip(0, 255)

    def shape(draw_fn):
        im = Image.new("L", (n, n), 0)
        draw_fn(ImageDraw.Draw(im))
        return np.array(im) > 127

    for name, mask, z in parts["layers"]:
        if name not in sides:   # a tail, wings, ears (body_depth extras): left to the model, the guide paints the human body
            continue
        key, shade = sides[name]
        if name == "head":
            blit(mask, skin, 1.0, z)
            neck, nose, ear = np.array(P[ppi.NECK]), np.array(P[ppi.NOSE]), np.array(P[ppi.REAR])
            centre = ear + (nose - ear) * 0.31
            ys = np.where(mask.any(axis=1))[0]
            top = ys.min()
            hair_line = top + int(0.40 * (ys.max() - top) * 0.62)
            rows = np.arange(n)[:, None] < hair_line
            back = np.arange(n)[None, :] < c.p(centre)[0] + 0.012 * CANVAS * c.k   # the back of the head up to the ear
            hair = mask & (rows | (back & (np.arange(n)[:, None] < c.p(centre)[1] + 0.02 * CANVAS * c.k)))
            blit(hair, colours["hair"], 1.0, z)
            face_mask = mask & ~hair   # where the skin is painted: the face (the lab checks that a drawn figure has skin THERE)
            if detail:   # which way the character looks: an eye and an ear on the side of the face (a back view has none)
                up = centre - neck
                up = up / (float(np.hypot(*up)) or 1.0)
                fwd = np.array([-up[1], up[0]])
                if float(np.dot(fwd, nose - centre)) < 0:
                    fwd = -fwd
                eye = centre + fwd * 0.034 * CANVAS + up * 0.010 * CANVAS
                ear_c = centre - fwd * 0.006 * CANVAS - up * 0.002 * CANVAS
                r_eye, r_ear = 0.0085 * CANVAS * c.k, 0.012 * CANVAS * c.k
                eye_px = shape(lambda d: d.ellipse([c.p(eye)[0] - r_eye, c.p(eye)[1] - r_eye, c.p(eye)[0] + r_eye, c.p(eye)[1] + r_eye], fill=255))
                ear_px = shape(lambda d: d.ellipse([c.p(ear_c)[0] - r_ear, c.p(ear_c)[1] - r_ear, c.p(ear_c)[0] + r_ear, c.p(ear_c)[1] + r_ear], fill=255))
                blit(ear_px & mask & ~hair, tuple(int(v * 0.82) for v in skin), 1.0, z)
                blit(eye_px & mask, (38, 30, 34), 1.0)
            head_mask = mask
            continue
        blit(mask, colours[key], shade, z)
        if name == "trunk":
            for a in paint.get("accents") or []:
                if a.get("item") in ("tie", "necktie"):   # a tie: a thin strip down the front of the chest
                    neck, hips = np.array(P[ppi.NECK]), (np.array(P[ppi.RHIP]) + np.array(P[ppi.LHIP])) / 2
                    u = (hips - neck) / (float(np.hypot(*(hips - neck))) or 1.0)
                    front = np.array([u[1], -u[0]])
                    length = float(np.hypot(*(hips - neck)))
                    if tie_shape == "blade":   # a necktie: a small knot at the collar, a blade that widens and ends in a point
                        def front_offset(s: float) -> float:
                            """How far the tie lies from the axis of the torso: 60 % of the way to the front edge of THIS torso
                            in THIS pose (a profile torso is thin, a bent one is not where an upright one is)."""
                            a = neck + u * length * s
                            reach = 0.0
                            for step in np.arange(0.004, 0.12, 0.004):
                                x, y = c.p(a + front * step * CANVAS)
                                if 0 <= int(y) < n and 0 <= int(x) < n and mask[int(y), int(x)]:
                                    reach = step
                                else:
                                    break
                            return float(np.clip(0.6 * reach, 0.012, 0.05)) * CANVAS
                        at = lambda s, w: [c.p(neck + u * length * s + front * front_offset(s) + front * w * CANVAS),
                                           c.p(neck + u * length * s + front * front_offset(s) - front * w * CANVAS)]
                        knot, blade, tip = at(0.10, 0.009), at(0.30, 0.0135), at(0.52, 0.017)
                        point = c.p(neck + u * length * 0.62 + front * front_offset(0.52))
                        outline = [knot[0], blade[0], tip[0], point, tip[1], blade[1], knot[1]]
                        strip = shape(lambda d: d.polygon(outline, fill=255))
                    else:   # a thin strip down the front of the chest
                        a0, a1 = neck + u * length * 0.10 + front * 0.020 * CANVAS, neck + u * length * 0.58 + front * 0.020 * CANVAS
                        strip = shape(lambda d: d.line([c.p(a0), c.p(a1)], fill=255, width=max(int(0.026 * CANVAS * c.k), 2)))
                    blit(strip & mask, rgb_of(a.get("colour")), 1.0)
                    accent_mask |= strip & mask
        if key == "outer" and name in ("far_arm", "near_arm"):   # the hands are bare
            w = np.array(P[ppi.LWRIST if name == "far_arm" else ppi.RWRIST])
            hand = shape(lambda d: d.ellipse([c.p(w)[0] - 0.040 * CANVAS * c.k, c.p(w)[1] - 0.040 * CANVAS * c.k,
                                              c.p(w)[0] + 0.040 * CANVAS * c.k, c.p(w)[1] + 0.040 * CANVAS * c.k], fill=255))
            e = np.array(P[ppi.LELBOW if name == "far_arm" else ppi.RELBOW])
            fist = w + (w - e) * 0.28
            hand |= shape(lambda d: d.ellipse([c.p(fist)[0] - 0.034 * CANVAS * c.k, c.p(fist)[1] - 0.034 * CANVAS * c.k,
                                               c.p(fist)[0] + 0.034 * CANVAS * c.k, c.p(fist)[1] + 0.034 * CANVAS * c.k], fill=255))
            blit(hand & mask, skin, max(shade, 0.85), z)
        if key == "lower":   # the shoe (its mask is kept: the lab measures whether the shoes are drawn)
            ax, ay = P[ppi.LANKLE if name == "far_leg" else ppi.RANKLE]
            foot = [(-0.022, -0.012), (0.03, -0.034), (0.075, 0.004), (0.07, 0.028), (-0.024, 0.03)]
            pts = [c.p((ax + dx * CANVAS, ay + dy * CANVAS)) for dx, dy in foot]
            shoe = shape(lambda d: d.polygon(pts, fill=255)) & mask
            ankle_up = shape(lambda d: d.ellipse([c.p((ax, ay))[0] - 0.034 * CANVAS * c.k, c.p((ax, ay))[1] - 0.034 * CANVAS * c.k,
                                                  c.p((ax, ay))[0] + 0.034 * CANVAS * c.k, c.p((ax, ay))[1] + 0.034 * CANVAS * c.k], fill=255)) & mask
            blit(shoe | ankle_up, colours["shoes"], shade, z)
            shoes_mask |= shoe | ankle_up
    img = Image.fromarray(out.clip(0, 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)
    img.save(path)
    limbs = np.zeros((n, n), bool)   # the arms and the legs: where an accent colour must never appear
    for name, mask, _ in parts["layers"]:
        if name in ("far_arm", "near_arm", "far_leg", "near_leg"):
            limbs |= mask
    stem = Path(path).stem
    for suffix, m in (("limbs", limbs), ("shoes", shoes_mask), ("accent", accent_mask), ("head", head_mask), ("face", face_mask)):
        Image.fromarray((m * 255).astype(np.uint8)).resize((size, size), Image.NEAREST).save(Path(path).with_name(f"{stem}_{suffix}.png"))
    return path
