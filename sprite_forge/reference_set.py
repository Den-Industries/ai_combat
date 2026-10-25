"""Gives a character a reference drawn elsewhere (a beautiful picture chosen by the user): python reference_set.py <slug> <image>

The picture becomes characters/<slug>/reference.png and its cut-out reference_rgba.png; the stage `reference` of forge.py is then skipped.
"""
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import comfy  # noqa: E402
import forge  # noqa: E402
import sprites  # noqa: E402

slug, image = sys.argv[1], Path(sys.argv[2])
folder = forge.CHARACTERS_DIR / slug
folder.mkdir(parents=True, exist_ok=True)
Image.open(image).convert("RGB").resize((forge.IMAGE, forge.IMAGE), Image.LANCZOS).save(folder / "reference.png")
comfy.ensure_server()
comfy.resilient(comfy.remove_background, folder / "reference.png", folder / "reference_rgba.png")
figure = sprites.keep_largest_component(Image.open(folder / "reference_rgba.png").convert("RGBA"))   # what stage_reference of forge.py does with a drawn one
figure.save(folder / "reference_rgba.png")
flat = Image.new("RGBA", figure.size, (128, 128, 128, 255))
flat.alpha_composite(figure)
flat.convert("RGB").save(folder / "reference.png")
print("reference set", flush=True)
