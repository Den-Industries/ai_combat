"""Pikachu on SDXL with the body given by ControlNets (the OpenPose skeleton, the depth map or both) and the look by the IP-Adapter from a
beautiful picture of the character. A lab: which combination keeps him pretty in the pose.

    python pikachu_sdxl.py <folder with pika_*.png> <out folder> [G1,G2,...]
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import body_depth  # noqa: E402
import comfy       # noqa: E402
import poses       # noqa: E402
import sdxl        # noqa: E402

PROFILE = dict(head=1.25, torso=1.0, legs=0.82, arms=0.82, width=1.2)
STANCES = {
    "neutral": dict(torso=178, head=140, lead_arm=(12, 30), rear_arm=(352, 8), lead_leg=(14, 4), rear_leg=(346, 356)),
    "fight": dict(poses.STANCE, lead_arm=(50, 150), rear_arm=(30, 170)),
}
VARIANTS = {   # stance, the skeleton strength, the depth strength, the picture of the look, its weight, the pixel LoRA, the init picture (denoise)
    "G1": dict(stance="neutral", pose=0.8, depth=0.0, look="pika_anime_3.png", ref=0.9, lora=0.0),
    "G2": dict(stance="neutral", pose=0.8, depth=0.6, look="pika_anime_3.png", ref=0.9, lora=0.0),
    "G3": dict(stance="fight", pose=0.8, depth=0.0, look="pika_anime_3.png", ref=0.9, lora=0.0),
    "G4": dict(stance="fight", pose=0.8, depth=0.6, look="pika_anime_3.png", ref=0.9, lora=0.0),
    "G5": dict(stance="fight", pose=0.9, depth=0.0, look="pika_anime_3.png", ref=0.9, lora=0.0, init="pika_anime_3.png", denoise=0.7),
    "G6": dict(stance="fight", pose=0.8, depth=0.6, look="pika_pixel_3.png", ref=0.9, lora=0.4),
}
VARIANTS.update({   # around G6 (the pixel one with the skeleton and a weak depth: the pretty one that is close to the pose)
    "H1": dict(stance="fight", pose=0.8, depth=0.35, look="pika_pixel_3.png", ref=0.9, lora=0.4),
    "H2": dict(stance="fight", pose=0.8, depth=0.0, look="pika_pixel_3.png", ref=0.9, lora=0.4),
    "H3": dict(stance="fight", pose=0.8, depth=0.4, look="pika_pixel_3.png", ref=0.9, lora=0.6),
    "H4": dict(stance="fight", pose=0.8, depth=0.5, look="pika_pixel_3.png", ref=0.9, lora=0.4, profile=dict(head=1.4, torso=0.95, legs=0.8, arms=0.8, width=1.6)),
    "H5": dict(stance="fight", pose=1.0, depth=0.5, look="pika_pixel_3.png", ref=0.9, lora=0.4),
    "H6": dict(stance="fight", pose=0.8, depth=0.6, look="pika_pixel_3.png", ref=0.9, lora=0.4, seed=78),
    "H7": dict(stance="fight", pose=0.8, depth=0.6, look="pika_pixel_3.png", ref=0.9, lora=0.4, seed=79),
    "H8": dict(stance="fight", pose=0.8, depth=0.6, look="pika_pixel_1.png", ref=0.9, lora=0.4),
})
PROMPT = ("Pikachu, the yellow electric mouse Pokemon, a cute friendly mascot character, round head with big shiny eyes, red round cheeks, long pointed ears "
          "with black tips, a lightning bolt shaped tail, soft yellow fur, standing on two feet, full body, side view facing right, "
          "clean anime game art, plain flat light grey background, correct anatomy, exactly two arms and two legs, one head. ")
NEGATIVE = ("scary, creepy, ugly, horror, deformed, distorted, human, man, clothes, shirt, vest, jacket, belt, shoes, hat, extra arms, extra legs, "
            "extra heads, multiple characters, realistic, photo, blurry, text, watermark, cropped")


def square(path: Path, out: Path) -> Path:
    im = Image.open(path).convert("RGB").resize((1024, 1024), Image.LANCZOS)
    im.save(out)
    return out


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    keys = sys.argv[3].split(",") if len(sys.argv) > 3 else list(VARIANTS)
    out.mkdir(parents=True, exist_ok=True)
    comfy.ensure_server()
    for key in keys:
        v = VARIANTS[key]
        poses.set_profile(v.get("profile", PROFILE))   # the body of this variant: its skeleton and depth map are built from it
        pts = poses.side_pose(**STANCES[v["stance"]])
        depth = body_depth.render_body_depth(pts, out / f"_{key}_depth.png", 1024, 1.0, 0.008)
        skeleton = poses.render_skeleton(pts, out / f"_{key}_skeleton.png", 1024, 1.6)
        ctl = ([(skeleton, sdxl.OPENPOSE, v["pose"])] if v["pose"] else []) + ([(depth, sdxl.DEPTH, v["depth"])] if v["depth"] else [])
        look = square(src / v["look"], out / f"_look_{key}.png")
        init = square(src / v["init"], out / f"_init_{key}.png") if v.get("init") else None
        raw = out / f"{key}.png"
        comfy.resilient(sdxl.render, PROMPT, v.get('seed', 77), raw, 1024, 1024, references=[look], ref_weight=v["ref"], controls=ctl,
                        loras=[(sdxl.PIXEL, v["lora"])] if v["lora"] else [], init_image=init, denoise=v.get("denoise", 0.8), steps=30,
                        extra_negative=NEGATIVE)
        print(key, flush=True)
    tile = 420
    sheet = Image.new("RGB", (tile * len(keys), tile + 16), (24, 24, 30))
    d = ImageDraw.Draw(sheet)
    for c, key in enumerate(keys):
        d.text((c * tile + 4, 2), f"{key} {VARIANTS[key]['stance']} pose={VARIANTS[key]['pose']} depth={VARIANTS[key]['depth']}", fill=(255, 176, 32))
        sheet.paste(Image.open(out / f"{key}.png").convert("RGB").resize((tile, tile)), (c * tile, 16))
    sheet.save(out / "contact.png")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
