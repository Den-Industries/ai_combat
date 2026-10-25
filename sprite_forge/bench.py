"""How long the three kinds of generation of the pipeline take on THIS machine with the ComfyUI flags it was started with
(SPRITE_COMFY_FLAGS): a sheet of six frames (combos, cells of 384), the sheet of four poses (utility), a special move (1024 px, with the weak
OpenPose skeleton). Every one is drawn twice: the first time includes loading the models, the second is the steady state.
For the 6 GB study (fp8 UNet, lowvram, ...); nothing in the pipeline uses it.

    python bench.py kirk_sdxl11 [out.json]
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import comfy
import forge
import poses
import sdxl
import sheet_prompts
import sheets


def timed(fn) -> float:
    started = time.time()
    fn()
    return round(time.time() - started, 1)


def main() -> None:
    slug = sys.argv[1]
    plan = forge.portable(json.loads((forge.CHARACTERS_DIR / slug / "plan.json").read_text(encoding="utf-8")))
    ch = forge.Character(slug, plan)
    ctx = ch.context
    work = ch.dir / "bench"
    work.mkdir(exist_ok=True)
    groups = poses.sheet_groups()
    skeleton = poses.render_skeleton(poses.special_pose("side"), work / "skeleton.png", forge.IMAGE)
    prompt = forge.special_prompt(ctx.identity, sheet_prompts.positive(ctx.sheet), plan["special_moves"][1]["pose_description"])
    comfy.ensure_server()
    comfy.free_models()
    result = {"flags": comfy.COMFY_FLAGS}
    for run in (1, 2):
        result[f"combos_{run}"] = timed(lambda: sheets.draw(ctx, groups["combos"], 11 + run, work))
        result[f"utility_{run}"] = timed(lambda: sheets.draw(ctx, groups["utility"], 21 + run, work))
        result[f"special_{run}"] = timed(lambda: comfy.resilient(
            sdxl.render, prompt, 31 + run, work / "special.png", forge.IMAGE, forge.IMAGE, references=[str(p) for p in ch.views()],
            ref_weight=forge.SPECIAL_REFERENCE, cfg=forge.SPECIAL_CFG, controls=[(skeleton, sdxl.OPENPOSE, *forge.SPECIAL_POSE)],
            extra_negative=sheet_prompts.negative(ctx.sheet) + ", " + forge.SPECIAL_NEGATIVE))
        print(json.dumps(result), flush=True)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
