"""Compose everything forge.py produced (every animation, the ultimate and the special moves, portrait, particle, ragdoll) into
one labeled master sheet - the "everything in one file" deliverable, one sheet per character.

Each animation's own spritesheet.png (a horizontal strip of its frames) becomes one row here, scaled to a shared row height -
simpler and more robust than re-slicing frame boundaries out of each strip.
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROW_H = 128
LABEL_W = 130
PAD = 6
BG = (18, 17, 22)
LABEL_BG = (30, 28, 36)
LABEL_COLOR = (255, 176, 32)
TEXT_COLOR = (242, 237, 226)


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arialbd.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _row(label: str, sheet_path: Path, width: int) -> Image.Image:
    row = Image.new("RGBA", (width, ROW_H), (*BG, 255))
    draw = ImageDraw.Draw(row)
    draw.rectangle([0, 0, LABEL_W, ROW_H], fill=(*LABEL_BG, 255))
    draw.text((10, ROW_H // 2), label, fill=LABEL_COLOR, font=_font(16), anchor="lm")

    if sheet_path.exists():
        strip = Image.open(sheet_path).convert("RGBA")
        scale = (ROW_H - 2 * PAD) / strip.height
        strip = strip.resize((max(int(strip.width * scale), 1), ROW_H - 2 * PAD), Image.LANCZOS)
        row.alpha_composite(strip, (LABEL_W + PAD, PAD))  # paste(strip, box, strip) darkens semi-transparent pixels
    return row


def compose(package: dict, char_dir: Path, out_path: Path) -> Path:
    """The master sheet of a character folder (`package` is its character_package.json, the paths in it are relative to `char_dir`)."""
    rows = []
    row_width = 0
    for name, entry in package["animations"].items():
        sheet_path = char_dir / entry["spritesheet"]
        if not sheet_path.exists():
            continue
        strip = Image.open(sheet_path)
        row_width = max(row_width, LABEL_W + 2 * PAD + int(strip.width * (ROW_H - 2 * PAD) / strip.height))
        rows.append((name.replace("_", " ").upper(), sheet_path))

    # the ultimate and the special moves: their own grid section, not rows (single epic-pose splashes, not frame sequences)
    specials = [{**package["ultimate"], "name": package["ultimate"]["name"] + " (ultimate)"}] + package["specials"]
    cell = 150
    cols = min(len(specials), 6) or 1
    special_rows = -(-len(specials) // cols)
    special_h = special_rows * (cell + 28) + 30

    # the single images of the package: portrait, particle, ragdoll (assembled)
    extras = [("PORTRAIT", package.get("portrait")), ("PARTICLE", package.get("particle")),
              ("RAGDOLL", str(Path(package["ragdoll_parts_dir"]).parent / "assembled.png") if package.get("ragdoll_parts_dir") else None)]
    extras = [(label, char_dir / path) for label, path in extras if path and (char_dir / path).exists()]
    extras_h = (cell + 28) + 30 if extras else 0

    sheet_w = max(row_width, LABEL_W + cell * cols, cell * len(extras))
    sheet = Image.new("RGBA", (sheet_w, len(rows) * ROW_H + special_h + extras_h), (*BG, 255))
    y = 0
    for label, sheet_path in rows:
        sheet.alpha_composite(_row(label, sheet_path, sheet_w), (0, y))
        y += ROW_H

    draw = ImageDraw.Draw(sheet)
    draw.text((10, y + 6), "ULTIMATE / SPECIAL MOVES", fill=LABEL_COLOR, font=_font(18))
    y += 30
    for i, move in enumerate(specials):
        col, row = i % cols, i // cols
        x0, y0 = col * cell, y + row * (cell + 28)
        img_path = char_dir / move["image"]
        if img_path.exists():
            im = Image.open(img_path).convert("RGBA")
            im.thumbnail((cell - 8, cell - 8), Image.LANCZOS)
            sheet.alpha_composite(im, (x0 + (cell - im.width) // 2, y0))
        tag = f"[{move['slot'].upper()}] " if move.get("slot") else ""
        draw.text((x0 + 4, y0 + cell - 22), f"{tag}{move['name']}", fill=TEXT_COLOR, font=_font(11))
    y += special_rows * (cell + 28)

    if extras:
        draw.text((10, y + 6), "PORTRAIT / PARTICLE / RAGDOLL", fill=LABEL_COLOR, font=_font(18))
        y += 30
        for i, (label, path) in enumerate(extras):
            im = Image.open(path).convert("RGBA")
            im.thumbnail((cell - 8, cell - 8), Image.LANCZOS)
            x0 = i * cell
            sheet.alpha_composite(im, (x0 + (cell - im.width) // 2, y))
            draw.text((x0 + 4, y + cell - 22), label, fill=TEXT_COLOR, font=_font(11))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


if __name__ == "__main__":
    pkg_path = Path(sys.argv[1])
    package = json.loads(pkg_path.read_text(encoding="utf-8"))
    out = compose(package, pkg_path.parent, Path(sys.argv[2]) if len(sys.argv) > 2 else pkg_path.parent / "master_sheet.png")
    print("saved", out)
