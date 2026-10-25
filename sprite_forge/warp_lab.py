"""The puppet warp (puppet.py) on a finished character: the reference bent to the poses of the pipeline, next to what SDXL drew for
the same pose, to see which motions the warp can do.

    python warp_lab.py kirk_sdxl11            -> characters/<slug>/warp_lab/contact.png
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import poses
import puppet

CHARACTERS = HERE / "characters"
TILE = 360


def tile(path_or_image, label: str, size: int = TILE) -> Image.Image:
    im = path_or_image if isinstance(path_or_image, Image.Image) else Image.open(path_or_image)
    im = im.convert("RGBA")
    bbox = im.getchannel("A").point(lambda v: 255 if v > 20 else 0).getbbox()
    out = Image.new("RGB", (size, size + 16), (24, 24, 30))
    ImageDraw.Draw(out).text((4, 2), label, fill=(255, 176, 32))
    if bbox:
        im = im.crop(bbox)
        k = min((size - 10) / im.width, (size - 10) / im.height, 1.0)
        im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.LANCZOS)
        bg = Image.new("RGBA", (size, size), (120, 120, 128, 255))
        bg.alpha_composite(im, ((size - im.width) // 2, size - im.height - 4))
        out.paste(bg.convert("RGB"), (0, 16))
    return out


def main() -> None:
    slug = sys.argv[1]
    folder = CHARACTERS / slug
    out = folder / "warp_lab"
    out.mkdir(exist_ok=True)
    reference = Image.open(folder / "reference_rgba.png").convert("RGBA")
    rest = poses.side_pose(**poses.STANCE)
    stance = poses.DETAILED["stance"]
    cases = []   # (label, target pose angles, the SDXL frame for the same pose)
    for i in (1, 2):
        cases.append((f"idle bob {i + 1}", poses.side_pose(**stance[i][1]), None))
    for name, p in [("hit_1", poses.utility_poses()["hit_reaction"][0]), ("hit_2", poses.utility_poses()["hit_reaction"][1]),
                    ("crouch", poses.utility_poses()["crouch"][0]), ("block", poses.utility_poses()["block"][0]),
                    ("jump", poses.utility_poses()["jump"][0])]:
        cases.append((name, p.points, folder / "frames" / f"{name}.png"))
    for name in ("jab_2", "hook_2", "low_kick_2", "high_kick_2"):
        p = poses.all_poses()[name]
        cases.append((name, p.points, folder / "frames" / f"{name}.png"))
    tiles = [tile(reference, "reference (rest)")]
    for label, target, sdxl_frame in cases:
        warped = puppet.pose(reference, rest, target)
        tiles.append(tile(warped, "warp: " + label))
        if sdxl_frame is not None and sdxl_frame.exists():
            tiles.append(tile(sdxl_frame, "SDXL: " + label))
    per_row = 6
    rows = -(-len(tiles) // per_row)
    sheet = Image.new("RGB", (per_row * TILE, rows * (TILE + 16)), (24, 24, 30))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % per_row) * TILE, (i // per_row) * (TILE + 16)))
    sheet.save(out / "contact.png")
    print("saved", out / "contact.png")


if __name__ == "__main__":
    main()
