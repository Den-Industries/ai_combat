"""The likeness of a real person: on a full-body picture the face is a few dozen pixels and SDXL draws "some man". The head is cut out,
enlarged to the full SDXL size, redrawn with InstantID (an insightface embedding of the faces on the photos: the features, not the
look of the photo) holding the face landmarks of the drawing (where the face is, how the head is turned), shrunk and pasted back
inside a soft oval round the face only (papich_lab.py face / iid: the general and the face IP-Adapter gave "some man"; InstantID on
the whole reference spoiled the body).

It works only where there is a human face to copy and to replace: the photos must show one (insightface finds it), the drawn head
must have one (a helmet, a muzzle, a creature: nothing is done).
"""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

import comfy
import pose_detect
import sdxl

FACE_WEIGHT = 0.9      # InstantID on the features of the face (iid lab: 0.6 too weak, 0.9 recognisable)
LANDMARKS = 0.5        # its ControlNet on the landmarks of the drawn face: the turn of the head kept, the features free
DENOISE = 0.75         # the head redrawn this much (0.5 hardly changed the face; 0.8 began to draw objects into the hands)
HEAD_CROP = 2.6        # the square cut round the head, in spans of the face points
CLOSEUP = 2.0          # the close-ups of the photos, tighter: the face fills them
WORDS = "A close-up of the head and the top of the shoulders, a detailed recognisable face."

_analysis = None


def _faces(image: Image.Image) -> list:
    """The faces insightface finds (antelopev2, the model InstantID uses), or [] when it is not installed here."""
    global _analysis
    if _analysis is None:
        try:
            from insightface.app import FaceAnalysis
        except ImportError:
            _analysis = False
        else:
            _analysis = FaceAnalysis(name="antelopev2", root=str(comfy.COMFY_DIR / "ComfyUI/models/insightface"),
                                     providers=["CPUExecutionProvider"])
            _analysis.prepare(ctx_id=0, det_size=(640, 640))
    if not _analysis:
        return []
    return _analysis.get(np.array(image.convert("RGB"))[:, :, ::-1])


def available() -> bool:
    _faces(Image.new("RGB", (64, 64)))
    return bool(_analysis)


def head_box(im: Image.Image, scale: float = HEAD_CROP, least: float = 0.06, pts: list | None = None) -> tuple | None:
    """The square round the head (the nose, the eyes, the ears: `pts` when the pose is known, else DWPose finds them), kept inside the
    picture, and the body points; or None."""
    pts = pts or pose_detect.detect(im)
    face = [q for q in pts[:1] + pts[14:18] if q] if pts else []
    if not face:
        return None
    xs, ys = [q[0] for q in face], [q[1] for q in face]
    cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
    span = int(min(max(max(xs) - min(xs), max(ys) - min(ys), im.width * least) * scale, im.width, im.height))
    x0 = int(min(max(cx - span / 2, 0), im.width - span))
    y0 = int(min(max(cy - span * 0.45, 0), im.height - span))
    return (x0, y0, x0 + span, y0 + span), pts   # a square of whole pixels (rounded ends made it 184x185)


def closeups(photos: list, work: Path) -> list[Path]:
    """Square close-ups of the face on each photo that has exactly one clear face (insightface); the others are left out."""
    out = []
    for i, p in enumerate(photos):
        im = Image.open(p).convert("RGB")
        if len(_faces(im)) != 1:
            continue
        found = head_box(im, CLOSEUP)
        if not found:
            continue
        path = work / f"_closeup_{i}.png"
        crop = im.crop(found[0]).resize((512, 512), Image.LANCZOS)
        if len(_faces(crop)) != 1:   # InstantID reads the close-up: the face must be found on it too
            continue
        crop.save(path)
        out.append(path)
    return out


def has_face(picture: Path, pts: list | None = None) -> bool:
    """A drawn figure with a human face to make like the photos (not a helmet, a muzzle, a mask)."""
    im = Image.open(picture).convert("RGB")
    found = head_box(im, pts=pts)
    return bool(found) and len(_faces(im.crop(found[0]).resize((1024, 1024), Image.LANCZOS))) == 1


def redraw(picture: Path, faces: list[Path], prompt: str, seed: int, size: int, negative: str = "", loras: list | None = None,
           pts: list | None = None) -> bool:
    """The head of `picture` (a drawn figure on a plain background) redrawn with the faces, in place; `pts` the pose it was drawn on
    (in its pixels; DWPose missed the head of a drawn Papich). False: nothing done."""
    if not faces:
        return False
    raw = Image.open(picture).convert("RGB")
    found = head_box(raw, pts=pts)
    if not found:
        return False
    box, pts = found
    side = box[2] - box[0]
    work = picture.parent
    head = work / f"_{picture.stem}_head.png"
    raw.crop(box).resize((size, size), Image.LANCZOS).save(head)
    if len(_faces(Image.open(head))) != 1:   # a helmet, a muzzle, a mask: no human face to replace
        return False
    redrawn = work / f"_{picture.stem}_head_redrawn.png"
    sdxl.render(f"{prompt} {WORDS}", seed, redrawn, size, size, loras=loras, init_image=head, denoise=DENOISE, cfg=4.5, steps=28,
                identity=faces, identity_kps=head, identity_weight=FACE_WEIGHT, identity_landmarks=LANDMARKS,
                extra_negative=", ".join(x for x in (negative, "blurry face, deformed face") if x))
    # the oval round the face only, not the hands near it (a fist by the face was redrawn into a remote control)
    face = [q for q in pts[:1] + pts[14:18] if q]
    cx = (np.mean([q[0] for q in face]) - box[0]) / side
    cy = (np.mean([q[1] for q in face]) - box[1]) / side
    yy, xx = (np.mgrid[:side, :side] + 0.5) / side
    mask = (((xx - cx) / 0.27) ** 2 + ((yy - cy + 0.02) / 0.32) ** 2 < 1).astype(float)
    for wrist in (pts[4], pts[7]):
        if wrist:
            wx, wy = (wrist[0] - box[0]) / side, (wrist[1] - box[1]) / side
            if ((wx - cx) / 0.27) ** 2 + ((wy - cy + 0.02) / 0.32) ** 2 < 1:   # a hand hidden behind the head (the rear one)
                continue
            mask[((xx - wx) ** 2 + (yy - wy) ** 2) < 0.16 ** 2] = 0
    mask = gaussian_filter(mask, side * 0.03)[..., None]
    small = np.array(Image.open(redrawn).convert("RGB").resize((side, side), Image.LANCZOS)).astype(float)
    full = np.array(raw).astype(float)
    part = full[box[1]:box[3], box[0]:box[2]]
    full[box[1]:box[3], box[0]:box[2]] = part * (1 - mask) + small * mask
    Image.fromarray(full.round().astype(np.uint8)).save(picture)
    return True
