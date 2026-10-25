"""A beautiful Pikachu standing in an idle pose, seen from the side (Qwen-Image-2512 at full quality: the model of the art tool).

    python pikachu_nice.py --out D:/ai_combat/pika_out
"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "sprite_forge"))

import art_gen  # noqa: E402
import comfy    # noqa: E402

BASE = ("Pikachu, the yellow electric mouse Pokemon, drawn as a beautiful full body game character in a calm relaxed idle standing pose, "
        "seen exactly from the side in profile, facing right, standing on both feet, the arms hanging relaxed by the sides, the long pointed ears with "
        "black tips up, the zigzag lightning bolt tail behind, red round cheeks, a friendly smile, big shiny eyes, soft yellow fur, correct anatomy, "
        "exactly two arms and two legs, one head, ")
STYLES = {
    "anime": "clean anime illustration, cel shading, crisp line art, vibrant colours, polished professional game art. Plain flat light grey background.",
    "pixel": "detailed 16-bit pixel art fighting game sprite, SNES arcade style, clean dark outlines, flat colours, crisp pixels. Plain flat light grey background.",
    "official": "official Pokemon artwork style, soft shading, clean outline, cute and charming. Plain flat light grey background.",
}
NEGATIVE = ("scary, creepy, ugly, deformed, extra limbs, extra arms, extra legs, extra heads, clothes, human, realistic, photo, 3d render, blurry, text, "
            "watermark, multiple characters, front view, back view, cropped")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--seeds", default="1,2,3")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    comfy.ensure_server()
    for style, words in STYLES.items():
        for seed in map(int, args.seeds.split(",")):
            target = out / f"pika_{style}_{seed}.png"
            if target.exists():
                continue
            started = time.time()
            wf = art_gen.t2i_workflow(BASE + words, NEGATIVE, 5000 + seed, 1024, 1024, 30, 3.5)
            entry = comfy.wait_for_result(comfy.queue_prompt(wf), timeout=3600)
            node = next(k for k, v in wf.items() if v["class_type"] in ("SaveImage", "PreviewImage"))
            image = entry["outputs"][node]["images"][0]
            comfy.fetch_image(image["filename"], image["subfolder"], image["type"], target)
            print(f"{target.name} {time.time() - started:.0f} s", flush=True)
    (out / "DONE").write_text("ok")


if __name__ == "__main__":
    main()
