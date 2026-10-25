"""sheet_lab.py around its best variant V5 (the bent reference redrawn at 0.6, the skeleton 0.8, the human body + the own silhouette as depth):
the denoise, the strength of the skeleton, the pixel LoRA, the depth with and without the own silhouette, more steps.

    python sheet_lab_v5.py <slug>[,...] <sheet>[,...] [X0,...]   -> _lab2/<slug>/<sheet>_<X>_s0.png, contact_v5_<sheet>.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sheet_lab as L  # noqa: E402

V5 = dict(L.VARIANTS["V5"])
L.VARIANTS.update({
    "X0": dict(V5, denoise=0.5, depth_s=0.7),
    "X1": dict(V5, denoise=0.7, depth_s=0.7),
    "X2": dict(V5, pose_s=1.0, loras=L.PIX),
    "X3": dict(V5, depth="human", depth_s=0.6),                 # the common human ground without the own silhouette
    "X4": dict(V5, steps=20, ref=1.2),
    "X5": dict(V5, new_puppet=False),                           # the old warp: what the crown head and the radii bring
})
KEYS = ["V5", "X0", "X1", "X2", "X3", "X4", "X5"]

if __name__ == "__main__":
    if len(sys.argv) == 3:
        sys.argv.append(",".join(KEYS))
    _contact = L.contact
    L.contact = lambda folder, sheet, keys, seeds, tag="": _contact(folder, sheet, keys, seeds, "_v5")
    L.main()
