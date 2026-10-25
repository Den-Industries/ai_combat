"""How a special move is kept anatomically right (two arms, two legs) and still free: the same five specials drawn with a weak
skeleton behind them (the same stance for all, or one skeleton for each direction of the stick, poses.SPECIAL_POSES), different
strengths of it, and the words of the effects, side by side. Seeds are the pipeline's (a different one for each move).

    python special_lab.py kirk_sdxl11 [B0,B1,...]     -> characters/<slug>/special_lab/<variant>_<move>.png and contact.png

A variant: slots (the skeleton of the slot instead of the stance), pose (strength of the skeleton), pose_end (the share of the steps
it acts for), effects (words), cfg, ref (weight of the reference).
"""
import json
import sys
import zlib
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import comfy
import forge
import poses
import sdxl
import sheet_prompts

TONED = forge.SPECIAL_EFFECTS
STRONG = ("(three arms:1.8), (extra arms:1.8), (extra hands:1.6), (extra legs:1.8), (three legs:1.8), (deformed hands:1.4), (fused limbs:1.5), "
          "extra limbs, bad anatomy, multiple characters, two heads")
BIG = ("with huge bright effects around the character (energy, flames, lightning, shockwaves, light beams, flying debris, "
       "speed lines) and every object named here drawn big and clear")
VARIANTS = {   # kirk, gigachad (2026-10-13): the anatomy of the specials: strength of the skeleton, how long it acts, the weights of the negatives
    "E0": dict(slots=True, pose=0.35, pose_end=0.5, effects=TONED),                       # the pipeline until 2026-10-13
    "E1": dict(slots=True, pose=0.45, pose_end=0.5, effects=TONED),
    "E2": dict(slots=True, pose=0.45, pose_end=0.65, effects=TONED),
    "E3": dict(slots=True, pose=0.55, pose_end=0.6, effects=TONED),
    "E4": dict(slots=True, pose=0.45, pose_end=0.6, effects=TONED, negative=STRONG),
}


def main() -> None:
    slug = sys.argv[1]
    keys = sys.argv[2].split(",") if len(sys.argv) > 2 else list(VARIANTS)
    plan = forge.portable(json.loads((forge.CHARACTERS_DIR / slug / "plan.json").read_text(encoding="utf-8")))
    ch = forge.Character(slug, plan)
    ctx = ch.context
    out = ch.dir / "special_lab"
    out.mkdir(exist_ok=True)
    moves = [("ultimate", "ultimate", plan["special_attack"]["pose_description"], True)] + [
        (f"special_{slot}", slot, m["pose_description"], False) for slot, m in zip(forge.SPECIAL_SLOTS, plan["special_moves"])]
    colours = sheet_prompts.positive(ctx.sheet)
    for key in keys:
        v = VARIANTS[key]
        for frame, slot, text, ultimate in moves:
            dest = out / f"{key}_{frame}.png"
            if dest.exists():
                continue
            prompt = forge.special_prompt(ctx.identity, colours, text, ultimate, v.get("effects"))
            points = poses.special_pose(slot) if v.get("slots") else poses.side_pose(**poses.STANCE)
            skeleton = poses.render_skeleton(points, out / f"_skeleton_{slot}.png", forge.IMAGE)
            raw = out / f"_{key}_{frame}_raw.png"
            comfy.resilient(sdxl.render, prompt, ch.seed + zlib.crc32(frame.encode()) % 100000, raw, forge.IMAGE, forge.IMAGE,
                            references=[str(p) for p in ch.views()], ref_weight=v.get("ref", forge.SPECIAL_REFERENCE),
                            cfg=v.get("cfg", forge.SPECIAL_CFG), controls=[(skeleton, sdxl.OPENPOSE, v["pose"], v["pose_end"])],
                            extra_negative=sheet_prompts.negative(ctx.sheet) + ", " + v.get("negative", forge.SPECIAL_NEGATIVE))
            comfy.resilient(comfy.remove_background, raw, dest)
            raw.unlink()
            print(f"{key} {frame}", flush=True)
    tile = 300
    sheet = Image.new("RGB", (tile * len(moves), (tile + 16) * len(keys)), (24, 24, 30))
    d = ImageDraw.Draw(sheet)
    for r, key in enumerate(keys):
        for c, (frame, _, _, _) in enumerate(moves):
            path = out / f"{key}_{frame}.png"
            d.text((c * tile + 4, r * (tile + 16) + 2), f"{key} {frame}", fill=(255, 176, 32))
            if path.exists():
                im = Image.open(path).convert("RGBA")
                bg = Image.new("RGBA", im.size, (120, 120, 128, 255))
                bg.alpha_composite(im)
                sheet.paste(bg.convert("RGB").resize((tile, tile), Image.LANCZOS), (c * tile, r * (tile + 16) + 16))
    sheet.save(out / "contact.png")
    print("saved", out / "contact.png", flush=True)


if __name__ == "__main__":
    main()
