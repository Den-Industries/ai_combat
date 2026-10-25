"""Turns every sprite of art_out_bots/bots/<id>/<pose>.png to face RIGHT (the game wants one direction for all fighters).

    python orient_right.py <folder> [--dry]

The facing is read with DWPose (sprite_forge/pose_detect): the nose against the neck says where the face looks; when the face is frontal (the nose
over the neck) the stretched arm of the attack and cast poses decides; a figure that cannot be decided is left as it is and listed. A sprite that
looks left is mirrored. (A tool of the ART task: the character pipeline of sprite_forge never post-fixes its pictures.)
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sprite_forge"))
import pose_detect  # noqa: E402

NOSE, NECK, RWRIST, LWRIST = 0, 1, 4, 7


def facing(path: Path, pose: str) -> tuple[str, float]:
    im = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (200, 200, 200, 255))
    flat = Image.alpha_composite(bg, im).convert("RGB")
    alpha = np.array(im.getchannel("A")) > 128
    ys = np.where(alpha.any(axis=1))[0]
    height = float(ys.max() - ys.min() + 1) if len(ys) else float(im.height)
    pts = pose_detect.detect(flat)
    if not pts or not pts[NECK]:
        return "unknown", 0.0
    if pts[NOSE]:
        dx = (pts[NOSE][0] - pts[NECK][0]) / height
        if abs(dx) > 0.02:
            return ("right" if dx > 0 else "left"), dx
    if pose in ("attack", "cast"):   # a frontal face: the arm that is stretched far from the neck points where the fighter looks
        reach = [w[0] - pts[NECK][0] for w in (pts[RWRIST], pts[LWRIST]) if w]
        if reach:
            far = max(reach, key=abs) / height
            if abs(far) > 0.15:
                return ("right" if far > 0 else "left"), far
    return "unknown", 0.0


def main() -> None:
    root = Path(sys.argv[1])
    dry = "--dry" in sys.argv
    report = {"right": 0, "flipped": 0, "unknown": []}
    for path in sorted(root.glob("b*/*.png")):
        pose = path.stem
        if pose == "portrait":
            continue
        side, score = facing(path, pose)
        if side == "left":
            if not dry:
                ImageOps.mirror(Image.open(path).convert("RGBA")).save(path)
            report["flipped"] += 1
            print(f"flip {path.parent.name}/{pose} ({score:+.2f})", flush=True)
        elif side == "right":
            report["right"] += 1
        else:
            report["unknown"].append(f"{path.parent.name}/{pose}")
    (root / "orient_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"right {report['right']}, flipped {report['flipped']}, unknown {len(report['unknown'])}", flush=True)


if __name__ == "__main__":
    main()
