"""The pose base: animations of OpenPose skeletons made in the pose studio (pose_studio.py), as JSON files.

    pose_base/animations/<name>.json   {"name", "fps", "view", "frames": [{"points": [[x, y] | null] * 18,
                                         "note": "...", "bg": "uploads/<file>.png" | null}]}
    pose_base/uploads/                 pictures and video frames used as backgrounds / for detection
    pose_base/exports/<name>/          skeleton and depth PNGs and GIFs

Points are in the 512-px canvas of poses.py (the 18 COCO keypoints in OpenPose order, y down). The pipeline reads a
base animation as `poses.Pose` objects with `to_poses` (compare_poses.py: `--poses base:<name>`).
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / "pose_base"
ANIMATIONS = ROOT / "animations"
UPLOADS = ROOT / "uploads"
EXPORTS = ROOT / "exports"
CANVAS = 512


def ensure_dirs() -> None:
    for d in (ANIMATIONS, UPLOADS, EXPORTS):
        d.mkdir(parents=True, exist_ok=True)


def safe_name(name: str) -> str:
    name = re.sub(r"[^\w\-. ]+", "_", name.strip(), flags=re.UNICODE).strip(" .")
    return name or "untitled"


def list_animations() -> list[dict]:
    ensure_dirs()
    out = []
    for p in sorted(ANIMATIONS.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            out.append({"name": p.stem, "frames": len(data.get("frames", [])), "fps": data.get("fps", 8)})
        except (OSError, ValueError):
            continue
    return out


def load(name: str) -> dict:
    return json.loads((ANIMATIONS / f"{safe_name(name)}.json").read_text(encoding="utf-8"))


def save(name: str, data: dict) -> Path:
    ensure_dirs()
    name = safe_name(name)
    data = {**data, "name": name}
    path = ANIMATIONS / f"{name}.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def delete(name: str) -> None:
    (ANIMATIONS / f"{safe_name(name)}.json").unlink(missing_ok=True)


def to_poses(name: str):
    """The animation as poses.Pose objects (frames named <name>_1, <name>_2 ...), for the generation pipeline."""
    import poses
    data = load(name)
    out = []
    for i, f in enumerate(data["frames"]):
        pts = [None if p is None else (float(p[0]), float(p[1])) for p in f["points"]]
        out.append(poses.Pose(f"{safe_name(name)}_{i + 1}", pts, f.get("note") or data.get("note") or "in a pose", 0.0))
    return out


def fit_to_canvas(points: list, face_right: bool = True, height: float = 0.74 * CANVAS, ground: float = 0.94 * CANVAS) -> list:
    """Place a skeleton found in a picture (any size, any place) on the canvas: facing right, as tall as the standing
    pose of poses.py, centred, the lower ankle on the ground line."""
    pts = [None if p is None else [float(p[0]), float(p[1])] for p in points]
    seen = [p for p in pts if p]
    if not seen:
        return pts
    nose, neck = pts[0], pts[1]
    if face_right and nose and neck and nose[0] < neck[0]:
        for p in seen:
            p[0] = -p[0]
    ys = [p[1] for p in seen]
    xs = [p[0] for p in seen]
    scale = height / max(max(ys) - min(ys), 1e-6)
    cx = (min(xs) + max(xs)) / 2
    low = max((pts[i][1] for i in (10, 13) if pts[i]), default=max(ys))
    return [None if p is None else [(p[0] - cx) * scale + CANVAS / 2, (p[1] - low) * scale + ground] for p in pts]


def complete(points: list) -> list:
    """All 18 points present (the renderers need them): a missing joint is put on its parent."""
    parent = {0: 1, 14: 0, 15: 0, 16: 14, 17: 15, 2: 1, 5: 1, 3: 2, 4: 3, 6: 5, 7: 6, 8: 1, 11: 8, 9: 8, 10: 9, 12: 11, 13: 12}
    pts = [None if p is None else list(p) for p in points]
    for _ in range(4):
        for i, par in parent.items():
            if pts[i] is None and pts[par] is not None:
                pts[i] = list(pts[par])
    if pts[8] is None and pts[11] is not None:
        pts[8] = list(pts[11])
    if pts[11] is None and pts[8] is not None:
        pts[11] = list(pts[8])
    return [p if p is not None else [CANVAS / 2, CANVAS / 2] for p in pts]
