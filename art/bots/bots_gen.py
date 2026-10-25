"""Draws the pictures of bots/prompts.json on the server with the model of choice, one prompt per picture (resumable).

    python bots_gen.py --model 2.1  --out D:/ai_combat/bots_out/q21   [--only b001,b002] [--steps 25] [--cfg 1] [--portraits]
    python bots_gen.py --model 2512 --out D:/ai_combat/bots_out/q2512 [--steps 30] [--cfg 3.5]

--model 2.1   Qwen-Image-2.1 (7B DiT, bf16: the whole model sits on the card), one node encodes the prompt and the reference pictures
--model 2512  Qwen-Image-2512 fp8 (art_gen.t2i_workflow), the model of the heroes
Both draw the same prompts with the same seeds so that the pictures can be compared side by side.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "sprite_forge"))

import comfy  # noqa: E402

Q21 = dict(unet="qwen_image_2.1_bf16.safetensors", clip="qwen3vl_8b_bf16.safetensors", vae="qwen_image_2.1_vae_bf16.safetensors",
           turbo_lora="qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors")


PORTRAIT_NEGATIVE = ", metal forehead protector plate, leaf village symbol, whisker marks, katana, sword, sword on the back, weapon, hilt behind the shoulder, full body, whole body, legs, feet, shoes, chibi, small figure, tiny figure, floating torso, cut-off torso, torso cut flat at the bottom, sticker"


def q21_workflow(prompt: str, negative: str, seed: int, w: int, h: int, steps: int, cfg: float, refs: list | None = None,
                 turbo: bool = False) -> dict:
    """Text to picture (and picture + references to picture: `refs`, names of uploaded images) with Qwen-Image-2.1."""
    wf = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": Q21["unet"], "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": Q21["clip"], "type": "qwen_image", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": Q21["vae"]}},
    }
    model = ["unet", 0]
    if turbo:
        wf["lora"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model, "lora_name": Q21["turbo_lora"], "strength_model": 1.0}}
        model = ["lora", 0]
    wf["cache"] = {"class_type": "QwenImage21Cache", "inputs": {"model": model, "device": "auto", "dtype": "default"}}
    enc = {"clip": ["clip", 0], "prompt": prompt, "negative_prompt": negative, "resolution": 1024}
    if refs:
        enc["vae"] = ["vae", 0]
        for i, name in enumerate(refs, 1):
            wf[f"ref{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
            enc[f"images.image_{i}"] = [f"ref{i}", 0]
    wf["enc"] = {"class_type": "TextEncodeQwenImage21", "inputs": enc}
    wf["lat"] = {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}
    wf["ks"] = {"class_type": "KSampler", "inputs": {"model": ["cache", 0], "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "euler",
                                                      "scheduler": "simple", "positive": ["enc", 0], "negative": ["enc", 1],
                                                      "latent_image": ["enc", 2] if refs else ["lat", 0], "denoise": 1.0}}
    wf["dec"] = {"class_type": "VAEDecode", "inputs": {"samples": ["ks", 0], "vae": ["vae", 0]}}
    wf["save0"] = {"class_type": "SaveImage", "inputs": {"images": ["dec", 0], "filename_prefix": "bots_q21"}}
    return wf


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["2.1", "2512"], required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--only", default="")
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--cfg", type=float, default=1.0)
    parser.add_argument("--turbo", action="store_true")
    parser.add_argument("--portraits", action="store_true", help="only the portraits")
    parser.add_argument("--tag", default="", help="a suffix of the file names (to keep several settings side by side)")
    args = parser.parse_args()
    corpus = json.loads((HERE / "prompts.json").read_text(encoding="utf-8"))
    negative = (HERE / "negative_prompt.txt").read_text(encoding="utf-8").strip()
    only = set(filter(None, args.only.split(",")))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    comfy.ensure_server()
    jobs = [j for j in corpus["jobs"] if (not only or j["id"].split("/")[0] in only)
            and (not args.portraits or j["id"].endswith("/portrait"))]
    for n, job in enumerate(jobs, 1):
        target = out / (job["id"].replace("/", "_") + args.tag + ".png")
        if target.exists():
            continue
        w, h = job["size"]
        neg = negative + PORTRAIT_NEGATIVE + job.get("neg", "") if job["id"].endswith("/portrait") else negative
        started = time.time()
        if args.model == "2.1":
            wf = q21_workflow(job["prompt"], neg, job["seed"], w, h, args.steps, args.cfg, turbo=args.turbo)
        else:
            import art_gen
            wf = art_gen.t2i_workflow(job["prompt"], neg, job["seed"], w, h, args.steps, args.cfg)
            wf = {k: v for k, v in wf.items()}
        comfy.resilient(lambda: _run(wf, target))
        print(f"[{n}/{len(jobs)}] {job['id']} {time.time() - started:.0f} s -> {target.name}", flush=True)


def _run(wf: dict, target: Path) -> None:
    entry = comfy.wait_for_result(comfy.queue_prompt(wf), timeout=3600)
    node = "save0" if "save0" in wf else next(k for k, v in wf.items() if v["class_type"] in ("SaveImage", "PreviewImage"))
    image = entry["outputs"][node]["images"][0]
    comfy.fetch_image(image["filename"], image["subfolder"], image["type"], target)


if __name__ == "__main__":
    main()
