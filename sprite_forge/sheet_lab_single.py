"""sheet_lab.py with every frame drawn ALONE at 1024 px (the recipe of the pretty Pikachu G1/G3: a skeleton, the IP-Adapter, the pixel LoRA 0.4,
more steps) instead of all the frames of a sheet in one picture: is the look worth the time? The frames are put side by side in the order of the
sheet, so the result reads like a sheet of sheet_lab.

    python sheet_lab_single.py <slug>[,...] <sheet>[,...] [W0,...] [--seeds 2]   -> _lab2/<slug>/<sheet>_<W>_s<seed>.png
"""
import sys
import zlib
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import comfy  # noqa: E402
import poses  # noqa: E402
import sheet_lab as L  # noqa: E402

PIX = L.PIX
L.VARIANTS.update({
    "W0": dict(init="none", denoise=1.0, depth="none", pose_s=1.0, loras=PIX, steps=20),                       # G1/G3: skeleton only
    "W1": dict(init="none", denoise=1.0, depth="blend", depth_s=0.4, pose_s=1.0, loras=PIX, steps=20),         # + a weak depth with ears and tail
    "W2": dict(init="warp", denoise=0.6, depth="blend", depth_s=0.6, pose_s=0.8, loras=PIX, steps=20, reach=True),
    "W3": dict(init="blur", denoise=0.85, depth="blend", depth_s=0.5, pose_s=1.0, loras=PIX, steps=20),
    "W4": dict(init="none", denoise=1.0, depth="human", depth_s=0.4, pose_s=1.0, loras=PIX, steps=20),        # the common human ground, weak
})


def draw_single(ch, plist, seed: int, key: str, o: dict, out: Path) -> Path:
    frames = []
    for i, pose in enumerate(plist):
        part = out.parent / f"_{out.stem}_{i}.png"
        if not part.exists():
            L.draw(ch, [pose], seed + i, key, o, part)
        frames.append(Image.open(part).convert("RGB"))
    columns = 2 if len(frames) <= 4 else 4
    rows = -(-len(frames) // columns)
    side = 512
    board = Image.new("RGB", (columns * side, rows * side), (128, 128, 128))
    for i, im in enumerate(frames):
        board.paste(im.resize((side, side)), ((i % columns) * side, (i // columns) * side))
    board.save(out)
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    slugs, sheet_names = sys.argv[1].split(","), sys.argv[2].split(",")
    keys = sys.argv[3].split(",") if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else ["W0", "W1", "W2", "W3", "W4"]
    seeds = list(range(int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 1))
    comfy.ensure_server()
    for slug in slugs:
        ch = L.character(slug)
        folder = L.OUT / slug
        folder.mkdir(parents=True, exist_ok=True)
        for sheet in sheet_names:
            plist = poses.sheet_groups()[sheet]
            for s in seeds:
                for key in keys:
                    out = folder / f"{sheet}_{key}_s{s}.png"
                    if out.exists():
                        continue
                    seed = ch.seed + zlib.crc32(sheet.encode()) % 100000 + 1000 * s
                    try:
                        draw_single(ch, plist, seed, key, {**L.BASE, **L.VARIANTS[key], "cell": 1024}, out)
                        print(f"{slug} {sheet} {key} s{s} drawn", flush=True)
                    except Exception as e:
                        print(f"{slug} {sheet} {key} s{s} FAILED: {e!r}", flush=True)
                L.contact(folder, sheet, keys, seeds, "_single")
    print("sheet_lab_single finished", flush=True)


if __name__ == "__main__":
    main()
