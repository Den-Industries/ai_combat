"""Everything that happens to a drawn image after it is cut out: alignment of a frame on the sprite canvas (the whole figure stays inside its
cell), the pixel-art look (one palette per character, taken from its reference), strips of frames and previews, particles.

The look is applied to EVERY animation with the same SpriteLook, so a character's trousers cannot be teal in the run cycle and navy in
the kick: the model keeps identity well, but not to the exact RGB value, and the palette snap makes up the difference.
"""
import colorsys
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ALPHA_KEEP = 128           # alpha at or above this counts as figure
PIXEL_RES = 128            # the pixel grid a frame is reduced to (Klein draws ~4 px blocks at 512 px)
UPSCALE_TO = 256           # cell size in the strips (nearest-neighbor upscale of the pixel grid)
PALETTE_COLORS = 32
BASELINE = 0.99            # feet of a grounded pose sit this far down the cell: the game puts the BOTTOM of the cell on the
                           # ground (game.py: the middle of the bottom edge stands on the feet), so anything above is floating
FIGURE_HEIGHT = 0.85       # the height of a standing figure in its cell, a share of the cell
SCALE_RANGE = (0.8, 1.7)


def _largest_component(mask: np.ndarray) -> np.ndarray:
    labeled, count = ndimage.label(mask, structure=np.ones((3, 3)))
    if count <= 1:
        return mask
    sizes = np.asarray(ndimage.sum(mask, labeled, index=range(1, count + 1)))
    return labeled == (int(sizes.argmax()) + 1)


def keep_largest_component(frame: Image.Image) -> Image.Image:
    """Matting leaves stray islands (a ground shadow, a scrap of background): keep the figure."""
    frame = frame.convert("RGBA")
    alpha = np.array(frame.getchannel("A"))
    mask = alpha >= ALPHA_KEEP
    if not mask.any():
        return frame
    body = _largest_component(mask)
    out = frame.copy()
    out.putalpha(Image.fromarray(np.where(body, alpha, 0).astype(np.uint8), mode="L"))
    return out


# --------------------------------------------------------------------------------- alignment
def figure_height(frame: Image.Image) -> float:
    """The height of the figure as a share of the image height."""
    alpha = np.array(keep_largest_component(frame).getchannel("A")) >= ALPHA_KEEP
    ys = np.where(alpha.any(axis=1))[0]
    return float((ys.max() - ys.min() + 1) / alpha.shape[0]) if len(ys) else 0.0


def defringe(image: Image.Image, width: int = 2) -> Image.Image:
    """A cut-out figure without the edge of the old background: the matte leaves a rim of pixels that are half the figure and half the light gray
    (or white) behind it; the figure is made `width` px thinner and the pixels of the rim take the colour of the nearest pixel inside."""
    import cv2
    rgba = np.array(image.convert("RGBA"))
    solid = rgba[..., 3] >= ALPHA_KEEP
    if not solid.any():
        return image
    core = cv2.erode(solid.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=width).astype(bool)
    if not core.any():
        return image
    near = ndimage.distance_transform_edt(~core, return_distances=False, return_indices=True)
    rim = solid & ~core
    rgba[rim, :3] = rgba[near[0][rim], near[1][rim], :3]
    alpha = np.where(core, rgba[..., 3], 0)
    alpha = np.where(rim, np.minimum(rgba[..., 3], 255), alpha)
    rgba[..., 3] = np.where(solid, alpha, 0)
    return Image.fromarray(rgba, "RGBA")


def restore_expected(cut: Image.Image, raw: Image.Image, expected: Image.Image, tolerance: float = 28.0, grow: int = 12) -> Image.Image:
    """Give back what the background remover dropped INSIDE the silhouette the picture was drawn on (`expected`: the depth map of the pose,
    black = empty): a pale thin tail or ear on a light background is taken for background, but where the pose put a body part and the pixel
    is not the background colour, it is the figure."""
    import numpy as np
    from scipy import ndimage
    rgba = np.array(cut.convert("RGBA"))
    rgb = np.array(raw.convert("RGB").resize(cut.size)).astype(np.float32)
    exp = np.array(expected.convert("L").resize(cut.size)) > 20
    exp = ndimage.binary_dilation(exp, iterations=grow)
    gone = rgba[..., 3] < 20
    if gone.sum() < 100:
        return cut
    bg = np.median(rgb[gone & ~exp], axis=0) if (gone & ~exp).sum() > 100 else np.median(rgb[gone], axis=0)
    back = exp & gone & (np.linalg.norm(rgb - bg, axis=-1) > tolerance)
    back = ndimage.binary_opening(back, iterations=1)
    labels, n = ndimage.label(back | (rgba[..., 3] > 128))
    body = labels[rgba[..., 3] > 128]
    keep = np.isin(labels, np.unique(body[body > 0])) & back   # only what touches the figure: not a stray speck of the background
    rgba[keep, :3] = rgb[keep].astype(np.uint8)
    rgba[keep, 3] = 255
    return Image.fromarray(rgba, "RGBA")


def clip_to_expected(cut: Image.Image, expected: Image.Image, grow: float = 0.045) -> Image.Image:
    """Drop what the matte kept FAR outside the silhouette the frame was drawn on (`expected`: the depth map of the pose, black = empty,
    widened by `grow` of the side for hair, clothes, a fist): a smooth gray backdrop drawn behind a gray figure is kept by the background
    remover as part of it (Gigachad's high kick)."""
    import numpy as np
    from scipy import ndimage
    rgba = np.array(cut.convert("RGBA"))
    exp = np.array(expected.convert("L").resize(cut.size)) > 20
    if not exp.any():
        return cut
    r = max(int(grow * cut.width), 1)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    exp = ndimage.binary_dilation(exp, structure=xx ** 2 + yy ** 2 <= r * r)
    rgba[~exp, 3] = 0
    return keep_largest_component(Image.fromarray(rgba, "RGBA"))


def strip_rim(image: Image.Image, band: int = 5, tolerance: float = 38.0) -> Image.Image:
    """A rim of the picture's OWN background colour left along the figure by the matte (a light-blue outline on a gray-blue sheet): within
    `band` px of the figure's edge, the pixels close to the colour of the cut-away background are taken off. The background remover keeps the
    colours under its alpha, so the background colour is the median of the transparent pixels."""
    import cv2
    rgba = np.array(image.convert("RGBA"))
    solid = rgba[..., 3] >= ALPHA_KEEP
    gone = rgba[..., 3] < 20
    if not solid.any() or gone.sum() < 100:
        return image
    bg = np.median(rgba[gone][:, :3].astype(np.float32), axis=0)
    inner = cv2.erode(solid.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=band).astype(bool)
    ring = solid & ~inner
    close = np.linalg.norm(rgba[..., :3].astype(np.float32) - bg, axis=-1) < tolerance
    out = rgba.copy()
    out[ring & close, 3] = 0
    return keep_largest_component(Image.fromarray(out, "RGBA"))


def strip_halo(image: Image.Image, band: int = 14, white: int = 215) -> Image.Image:
    """A white outline or glow that the model drew around the whole figure ("sticker" look) is part of the picture and the matte keeps it: when
    most of the pixels along the border of the figure are near-white and colourless, the near-white pixels of the band `band` px wide along the
    border are taken off (then the border is cleaned again). A figure that is white only here and there (a collar, a cuff) is not touched."""
    import cv2
    rgba = np.array(image.convert("RGBA"))
    solid = rgba[..., 3] >= ALPHA_KEEP
    if not solid.any():
        return image
    inner = cv2.erode(solid.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=band).astype(bool)
    ring = solid & ~inner
    rgb = rgba[..., :3].astype(int)
    pale = (rgb.min(axis=2) >= white) | ((rgb.min(axis=2) >= 180) & (rgb.max(axis=2) - rgb.min(axis=2) <= 22))
    outer = solid & ~cv2.erode(solid.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3).astype(bool)   # the outermost 3 px
    if outer.sum() == 0 or (pale & outer).sum() / outer.sum() < 0.5:
        return image
    out = rgba.copy()
    out[ring & pale, 3] = 0
    cleaned = Image.fromarray(out, "RGBA")
    return keep_largest_component(cleaned)


def crop_to_figure(frame: Image.Image, margin: float = 0.06, side: int = 1024) -> Image.Image:
    """The figure of a cut-out picture as a square of `side` px with a margin of `margin` around it (a portrait fills its frame)."""
    box = frame.getchannel("A").point(lambda v: 255 if v >= ALPHA_KEEP else 0).getbbox()
    if box is None:
        return frame
    n = int(max(box[2] - box[0], box[3] - box[1]) * (1 + 2 * margin))
    cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
    canvas = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    canvas.alpha_composite(frame, (n // 2 - cx, n // 2 - cy))
    return canvas.resize((side, side), Image.LANCZOS)


def anchor_of(frame: Image.Image, scale: float = 1.0) -> tuple[float, float]:
    """Where the figure of a frame stands once it is scaled: the x of its centre of mass and the y of its lowest point."""
    frame = keep_largest_component(frame)
    if scale != 1.0:
        frame = frame.resize((max(int(frame.width * scale), 1), max(int(frame.height * scale), 1)), Image.LANCZOS)
    ys, xs = np.where(np.array(frame.getchannel("A")) >= ALPHA_KEEP)
    return float(xs.mean()), float(ys.max())


def align_on_canvas(frame: Image.Image, lift: float | None = 0.0, size: int | None = None,
                    scale: float = 1.0, anchor: tuple[float, float] | None = None) -> Image.Image:
    """Put the figure of a frame where the game expects it: horizontally centered on its center of
    mass, and vertically with its lowest point `lift` canvas heights above the baseline (0: a foot on the
    ground; the push-off of a run is a little above it; None: a jump stays where it was drawn).
    Klein places the figure a little differently in every image; this keeps the strip steady. `anchor` (anchor_of): the frames of
    a bent picture (a puppet warp) stand where the figure they were bent from stands, all by the same offset, so that the feet stay
    planted."""
    frame = keep_largest_component(frame)
    w, h = frame.size
    size = size or w
    if scale != 1.0:
        frame = frame.resize((max(int(w * scale), 1), max(int(h * scale), 1)), Image.LANCZOS)
    alpha = np.array(frame.getchannel("A")) >= ALPHA_KEEP
    if not alpha.any():
        return frame.resize((size, size))
    ys, xs = np.where(alpha)
    # the figure must stay whole in its cell: a figure that is bigger than the cell (a scaled-up pose with the arms up) is made smaller,
    # one that the centring or the standing place pushes over an edge (a long kick) is moved back inside
    room_h = size * (BASELINE - lift) if lift is not None else size
    fit = min(1.0, (size - 2) / (xs.max() - xs.min() + 1), (room_h - 1) / (ys.max() - ys.min() + 1))
    if fit < 1.0 and anchor is None:
        frame = frame.resize((max(int(frame.width * fit), 1), max(int(frame.height * fit), 1)), Image.LANCZOS)
        alpha = np.array(frame.getchannel("A")) >= ALPHA_KEEP
        ys, xs = np.where(alpha)
    dx = int(round(size / 2 - (anchor[0] if anchor else xs.mean())))
    dy = int(round(size * (BASELINE - lift) - (anchor[1] if anchor else ys.max()))) if lift is not None else 0
    dx = int(np.clip(dx, 1 - xs.min(), size - 1 - xs.max()))
    dy = int(np.clip(dy, 1 - ys.min(), size - 1 - ys.max()))
    # a work canvas twice the size: a scaled-up figure may reach past the cell before it is placed
    work = Image.new("RGBA", (size * 2, size * 2), (0, 0, 0, 0))
    x, y = size // 2 + dx, size // 2 + dy
    # alpha_composite takes no negative destination: crop the source instead
    work.alpha_composite(frame, dest=(max(x, 0), max(y, 0)), source=(max(-x, 0), max(-y, 0)))
    return work.crop((size // 2, size // 2, size // 2 + size, size // 2 + size))


# ------------------------------------------------------------------------------------- color
_HUE_NAMES = [(15, "red"), (40, "orange"), (70, "yellow"), (95, "yellow-green"), (165, "green"),
              (190, "teal"), (210, "cyan"), (255, "blue"), (285, "purple"), (325, "magenta"),
              (345, "pink"), (361, "red")]
_MONOCHROME = re.compile(r"\b(?:monochrome|grayscale|greyscale|black and white)\b", re.IGNORECASE)


def is_monochrome_description(description: str) -> bool:
    return bool(_MONOCHROME.search(description))


def desaturate_png(path: Path) -> None:
    """Gray out a sprite in place, alpha untouched: "black and white" in a prompt is only a request."""
    im = Image.open(path).convert("RGBA")
    gray = im.convert("L").convert("RGB")
    gray.putalpha(im.getchannel("A"))
    gray.save(path)


def describe_color(rgb: tuple[int, int, int]) -> str:
    """"dark brown", "light gray", "orange"...: hue first (a pale yellow is not "white"), a
    lightness qualifier second, and "black" only for really black."""
    h, s, v = colorsys.rgb_to_hsv(*(c / 255 for c in rgb))
    hue = h * 360
    if v < 0.13 or (v < 0.2 and s < 0.25):
        return "black"
    # a dark color with little chroma reads as gray, not as a hue (a charcoal suit is not navy)
    cool_dark_slate = v < 0.5 and 170 <= hue <= 270 and s < 0.45
    if s < (0.14 if v >= 0.5 else 0.36) or cool_dark_slate:
        return "white" if v > 0.85 else "light gray" if v > 0.65 else "dark gray" if v < 0.4 else "gray"
    if (hue < 45 or hue >= 345) and v < 0.62 and s < 0.7:     # dark, muted red/orange/yellow = brown
        base = "brown"
    else:
        base = next(name for bound, name in _HUE_NAMES if hue < bound)
    if v < 0.4:
        return f"dark {base}"
    if v > 0.85 and s < 0.5:
        return f"light {base}"
    return base


def signature_color(figure_path: Path) -> str:
    """The costume's dominant color as #rrggbb: the most common hue among saturated pixels, averaged
    over the pixels near that hue (a plain mean blends a multi-colored costume into mud)."""
    arr = np.array(Image.open(figure_path).convert("RGBA"))
    rgb, alpha = arr[:, :, :3].astype(int), arr[:, :, 3]
    opaque = alpha > ALPHA_KEEP
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    mask = opaque & (sat > 40)
    if mask.sum() < 0.005 * max(int(opaque.sum()), 1):          # a gray figure: its mean gray
        px = rgb[opaque]
        mean = px.mean(axis=0) if len(px) else np.array([128, 128, 128])
        return "#{:02x}{:02x}{:02x}".format(*mean.astype(int))
    px = rgb[mask]
    r, g, b = px[:, 0].astype(float), px[:, 1].astype(float), px[:, 2].astype(float)
    mx, mn = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    delta = np.maximum(mx - mn, 1e-9)
    hue = np.where(mx == r, ((g - b) / delta) % 6, np.where(mx == g, (b - r) / delta + 2, (r - g) / delta + 4)) * 60
    bins = (hue // 30).astype(int) % 12
    counts = np.bincount(bins, minlength=12)
    center = int(np.argmax(counts + np.roll(counts, 1) + np.roll(counts, -1)))   # red wraps around 0/360
    near = np.isin(bins, [(center - 1) % 12, center, (center + 1) % 12])
    return "#{:02x}{:02x}{:02x}".format(*px[near].mean(axis=0).astype(int))


# --------------------------------------------------------------------------------- the look
def _balanced_palette(px: np.ndarray, k: int) -> np.ndarray:
    """k colors that cover the figure's DISTINCT colors instead of its pixel count: pixels are binned
    to 5 bits per channel, each distinct color weighs sqrt(its pixel count) (a big flat area still
    counts but cannot swamp a small one - median cut merged a blond quiff into the skin tone), the
    centers start from the heaviest color and then from the one farthest from all chosen, and a few
    weighted k-means rounds refine them."""
    binned = (px >> 3).astype(np.int64)
    keys, counts = np.unique((binned[:, 0] << 10) | (binned[:, 1] << 5) | binned[:, 2], return_counts=True)
    colors = np.stack([(keys >> 10) & 31, (keys >> 5) & 31, keys & 31], axis=1).astype(float) * 8 + 4
    weights = np.sqrt(counts.astype(float))
    k = min(k, len(colors))
    centers = [colors[int(weights.argmax())]]
    nearest = np.linalg.norm(colors - centers[0], axis=1)
    while len(centers) < k:
        pick = int((nearest * np.sqrt(weights)).argmax())
        centers.append(colors[pick])
        nearest = np.minimum(nearest, np.linalg.norm(colors - colors[pick], axis=1))
    centers = np.array(centers)
    for _ in range(12):
        assign = np.linalg.norm(colors[:, None, :] - centers[None, :, :], axis=2).argmin(axis=1)
        for j in range(k):
            members = assign == j
            if members.any():
                centers[j] = np.average(colors[members], axis=0, weights=weights[members])
    return np.clip(centers.round(), 0, 255).astype(np.uint8)


def _luma(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(float)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


LUMA_QUANTILES = np.linspace(0, 100, 201)
TONE_TARGET_P99 = 200.0    # sprite highlights should reach about this brightness
TONE_MAX_GAIN = 1.8


@dataclass
class SpriteLook:
    """What every sheet of a character is made to agree with: the palette of its reference, the
    brightness distribution of its reference and a gain for a reference that is itself dark."""
    palette: Image.Image
    luma_quantiles: np.ndarray
    gain: float


def reference_look(figure_path: Path) -> SpriteLook:
    arr = np.array(Image.open(figure_path).convert("RGBA"))
    px = arr[arr[:, :, 3] >= ALPHA_KEEP][:, :3]
    if len(px) == 0:
        return SpriteLook(Image.new("RGB", (1, 1)).quantize(colors=PALETTE_COLORS),
                          np.linspace(0, 255, len(LUMA_QUANTILES)), 1.0)
    colors = _balanced_palette(px, PALETTE_COLORS)
    palette = Image.new("P", (1, 1))
    palette.putpalette([int(c) for rgb in colors for c in rgb] + [0] * (768 - 3 * len(colors)))
    luma = _luma(px)
    gain = float(np.clip(TONE_TARGET_P99 / max(np.percentile(luma, 99), 1.0), 1.0, TONE_MAX_GAIN))
    return SpriteLook(palette, np.percentile(luma, LUMA_QUANTILES), gain)


def _match_luminance(frames: list[Image.Image], target: np.ndarray) -> list[Image.Image]:
    """Histogram-match the brightness of a set of frames (pooled) to the reference's, scaling RGB
    multiplicatively so hues stay."""
    arrays = [np.array(f.convert("RGBA")) for f in frames]
    fg = np.concatenate([a[a[:, :, 3] >= ALPHA_KEEP][:, :3] for a in arrays]) if arrays else np.empty((0, 3))
    if len(fg) < 50:
        return frames
    source = np.percentile(_luma(fg), LUMA_QUANTILES)
    out = []
    for a in arrays:
        luma = _luma(a[:, :, :3])
        scale = np.clip((np.interp(luma, source, target) + 8.0) / (luma + 8.0), 0.5, 3.0)
        rgb = np.clip(a[:, :, :3].astype(float) * scale[..., None], 0, 255).astype(np.uint8)
        out.append(Image.fromarray(np.dstack([rgb, a[:, :, 3]]), "RGBA"))
    return out


TONE_FRAME_RANGE = (0.7, 1.4)   # how far one frame's brightness may be moved toward the reference's


def _equalize_tone(frames: list[Image.Image], target: np.ndarray) -> list[Image.Image]:
    """Klein paints the same fur or coat a shade lighter or darker from frame to frame, and the pooled
    histogram match above cannot tell a lighter frame from a frame that shows more belly. Each frame's
    mean brightness is moved toward the reference's (within TONE_FRAME_RANGE), so the strip does not flicker."""
    goal = float(np.mean(target))
    out = []
    for f in frames:
        a = np.array(f.convert("RGBA"))
        fg = a[:, :, 3] >= ALPHA_KEEP
        mean = float(_luma(a[fg][:, :3]).mean()) if fg.any() else 0.0
        if mean < 1.0:
            out.append(f)
            continue
        scale = float(np.clip(goal / mean, *TONE_FRAME_RANGE))
        rgb = np.clip(a[:, :, :3].astype(float) * scale, 0, 255).astype(np.uint8)
        out.append(Image.fromarray(np.dstack([rgb, a[:, :, 3]]), "RGBA"))
    return out


def pixelate(frame: Image.Image, look: SpriteLook) -> Image.Image:
    rgba = frame.convert("RGBA").resize((PIXEL_RES, PIXEL_RES), Image.BOX)
    quantized = rgba.convert("RGB").quantize(palette=look.palette, dither=Image.Dither.NONE).convert("RGB")
    if look.gain != 1.0:
        quantized = Image.fromarray(np.clip(np.array(quantized).astype(float) * look.gain, 0, 255).astype(np.uint8))
    small = quantized.convert("RGBA")
    small.putalpha(rgba.getchannel("A").point(lambda v: 255 if v >= ALPHA_KEEP else 0))
    return small.resize((UPSCALE_TO, UPSCALE_TO), Image.NEAREST)


def build_strip(frames: list[Image.Image], sheet_path: Path, gif_path: Path | None = None) -> Path:
    """Frames side by side in one strip (the game slices it by cell = strip height), plus an optional
    looping GIF preview. alpha_composite, never paste with a mask: paste darkens translucent edges."""
    w, h = frames[0].size
    sheet = Image.new("RGBA", (w * len(frames), h), (0, 0, 0, 0))
    for i, f in enumerate(frames):
        sheet.alpha_composite(f.convert("RGBA"), (i * w, 0))
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(sheet_path)
    if gif_path is not None:
        previews = []
        for f in frames:
            canvas = Image.new("RGBA", f.size, (30, 30, 30, 255))
            canvas.alpha_composite(f.convert("RGBA"))
            previews.append(canvas.convert("RGB"))
        previews[0].save(gif_path, save_all=True, append_images=previews[1:], duration=70, loop=0)
    return sheet_path


def frame_boxes(strip_path: Path) -> list[list[int]]:
    """The box [x0, y0, x1, y1] of the figure in every cell of a strip, in cell pixels: what a game starts its hurtboxes from (the
    right edge of a punch or a kick is where its hit lands: the figures face right)."""
    strip = Image.open(strip_path).convert("RGBA")
    cell = strip.height
    boxes = []
    for i in range(strip.width // cell):
        box = strip.crop((i * cell, 0, (i + 1) * cell, cell)).getchannel("A").point(lambda v: 255 if v >= ALPHA_KEEP else 0).getbbox()
        boxes.append(list(box) if box else [0, 0, 0, 0])
    return boxes


def frame_scales(images: list[Image.Image], body_heights: list[float | None], standing_height: float | None,
                 fallback: float = 1.0) -> list[float]:
    """How much to scale each frame so that every sprite of a character has the same size. The figure is made
    FIGURE_HEIGHT tall (a share of the cell) - for the run cycle, where the body is always upright, in every
    frame; for the other poses in proportion to the height of the pose's body (a crouch is lower than a stand):
    `standing_height` is the body height of a standing pose, None for a constant height. A frame whose pose has
    no usable body height (a limb above the head, so the figure's height is not the body's) gets the median
    scale of the others of its strip, or `fallback`."""
    scales: list[float | None] = []
    for im, bh in zip(images, body_heights):
        fh = figure_height(im)
        if standing_height is None:
            expected = FIGURE_HEIGHT
        else:
            expected = FIGURE_HEIGHT * float(np.clip(bh / standing_height, 0.5, 1.1)) if bh else None
        scales.append(float(np.clip(expected / fh, *SCALE_RANGE)) if expected and fh > 0 else None)
    known = [s for s in scales if s is not None]
    default = float(np.median(known)) if known else fallback
    return [s if s is not None else default for s in scales]


def make_sheet(frame_paths: list[Path], look: SpriteLook, sheet_path: Path, gif_path: Path | None = None,
               lifts: list[float | None] | None = None, scales: list[float] | None = None,
               anchor: tuple[float, float] | None = None) -> Path:
    """Background-free frames -> scaled, aligned, tone-matched, pixelated strip. `lifts`: per frame, see
    align_on_canvas; `scales`: from frame_scales - every frame is scaled by frame_scales, which makes the sizes of all frames of all
    animations agree whatever size Klein happened to draw them."""
    lifts = lifts or [0.0] * len(frame_paths)
    images = [Image.open(p) for p in frame_paths]
    scales = scales or [1.0] * len(images)
    frames = [align_on_canvas(im, lift, scale=sc, anchor=anchor) for im, lift, sc in zip(images, lifts, scales)]
    frames = _equalize_tone(_match_luminance(frames, look.luma_quantiles), look.luma_quantiles)
    return build_strip([pixelate(f, look) for f in frames], sheet_path, gif_path)


# -------------------------------------------------------------------------------- particles
def normalize_particle(image_path: Path, size: int = 256, grid: int = 64, colors: int = 24,
                       padding: float = 0.08) -> None:
    """Crop a background-free particle to its object, pad it to a square and put it on a coarse pixel
    grid like the sprites, in place."""
    im = Image.open(image_path).convert("RGBA")
    box = im.getchannel("A").point(lambda v: 255 if v >= ALPHA_KEEP else 0).getbbox()
    if box is None:
        return
    im = im.crop(box)
    side = int(max(im.size) * (1 + 2 * padding))
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.alpha_composite(im, ((side - im.width) // 2, (side - im.height) // 2))
    small = canvas.resize((grid, grid), Image.BOX)
    alpha = small.getchannel("A").point(lambda v: 255 if v >= 128 else 0)
    rgb = small.convert("RGB").quantize(colors=colors, method=Image.MEDIANCUT, dither=Image.Dither.NONE).convert("RGB")
    rgb.putalpha(alpha)
    rgb.resize((size, size), Image.NEAREST).save(image_path)






def mean_luma(image_path: Path) -> float:
    arr = np.array(Image.open(image_path).convert("RGBA"))
    px = arr[arr[:, :, 3] >= ALPHA_KEEP][:, :3]
    return float(_luma(px).mean()) if len(px) else 0.0
