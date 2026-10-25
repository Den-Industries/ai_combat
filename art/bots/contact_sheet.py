"""A contact sheet of the portraits of a folder: python contact_sheet.py <folder> <out.png> [columns] [cell]"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent


def main() -> None:
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    cols = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    cell = int(sys.argv[4]) if len(sys.argv) > 4 else 256
    names = {b["id"]: b["group"] for b in json.loads((HERE / "bots.json").read_text(encoding="utf-8"))}
    files = sorted(folder.glob("b*_portrait*.png"))
    rows = (len(files) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * (cell + 22)), (24, 24, 30))
    draw = ImageDraw.Draw(sheet)
    for i, f in enumerate(files):
        x, y = (i % cols) * cell, (i // cols) * (cell + 22)
        sheet.paste(Image.open(f).convert("RGB").resize((cell, cell)), (x, y + 22))
        draw.text((x + 4, y + 5), f"{f.stem.split('_')[0]} {names.get(f.stem.split('_')[0], '')}"[:34], fill=(255, 200, 60))
    sheet.save(out)
    print(out, len(files))


if __name__ == "__main__":
    main()
