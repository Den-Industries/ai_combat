#!/usr/bin/env python3
"""The art of the game, drawn overnight on the 24 GB server (ComfyUI) from a corpus of prompts (prompts.json + negative_prompt.txt in the
folder given by --corpus: the heroes in art/, the ninja bots in art/bots/) with Qwen-Image.

Two open models (Apache-2.0), 20B parameters each, stored as fp8 so that they fit the 3090:
  Qwen-Image-2512       draws from the text: the portraits, the arenas, the effects, the seals, the badges, the ranks, the UI,
                        the splash screens, the reactions
  Qwen-Image-Edit-2511  draws the poses of every fighter FROM the fighter's own picture (the portrait for the first pose, that
                        first pose for the others): the same face, hair, outfit and colours in every pose
The order of the work swaps the 20 GB models only twice: all the portraits, then the poses of every fighter, then the rest.

After the picture:
  - the background is cut out where the corpus says so (BiRefNet) and the figure is fitted to its final size (sprites: feet on
    the bottom edge); an effect on black is kept as it is and gets an alpha copy; a frame or a button on black gets a keyed alpha;
  - a sprite that came out cut off or with two figures is drawn again with another seed (at most twice more);
  - the poses where hands break (cast, attack) are drawn twice: `name.png` and `name_alt.png`, to choose from.

Everything lands in <out>/<file of the corpus>; the raw pictures (before the cut) in <out>/_raw/. The run resumes where it stopped
(a finished file is skipped). `progress.json` in <out> is what the dashboard shows.

    python art_gen.py --out D:/ai_combat/art_out                       # everything
    python art_gen.py --corpus bots --out D:/ai_combat/art_out_bots    # the 64 ninja bots x 7 poses
    python art_gen.py --out D:/ai_combat/art_test --test               # a dozen typical pictures + a contact sheet with the times
    python art_gen.py --out D:/ai_combat/art_test --test --presets max,high,fast    # the same under every preset, side by side
"""
import argparse
import os
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sprite_forge"))

import comfy

TE_DEVICE = os.environ.get("ART_TE_DEVICE", "cpu")   # the text encoder on the CPU: the 20 GB model then stays on the card (swapping them through a hard disk costs minutes)
TEXT_ENCODER = "qwen_2.5_vl_7b_fp8_scaled.safetensors"
VAE = "qwen_image_vae.safetensors"
T2I_UNET = "qwen_image_2512_fp8_e4m3fn.safetensors"
EDIT_UNET = "qwen_image_edit_2511_fp8mixed.safetensors"
LIGHTNING = {"t2i": "Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors",
             "edit": "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors"}
PRESETS = {   # steps and the strength of the text guidance (true CFG: two passes per step) for the two models
    "max": {"t2i": dict(steps=50, cfg=4.0), "edit": dict(steps=40, cfg=4.0)},
    "high": {"t2i": dict(steps=30, cfg=3.5), "edit": dict(steps=28, cfg=3.5)},
    "mid": {"t2i": dict(steps=20, cfg=3.0), "edit": dict(steps=20, cfg=3.0)},
    "fast": {"t2i": dict(steps=8, cfg=1.0, lora=LIGHTNING["t2i"]), "edit": dict(steps=8, cfg=1.0, lora=LIGHTNING["edit"])},
}
MODEL_BYTES = {   # a file of ComfyUI/models that is still being downloaded is waited for, not loaded
    "diffusion_models/" + T2I_UNET: 20430679144, "diffusion_models/" + EDIT_UNET: 20533762817,
    "loras/" + LIGHTNING["t2i"]: 849608296, "loras/" + LIGHTNING["edit"]: 849608296}
FIGHTERS = ("characters", "bots")   # the folders of the corpus that hold fighters: a portrait and the poses drawn from it
GROUPS = ("portrait", "pose", "other")   # what a quality can be chosen for: the portraits, the poses of the fighters, everything else


def parse_quality(text: str) -> dict:
    """'high' -> every group at high; 'portrait=high,pose=fast,other=fast' -> a preset per group (a missing group: fast)."""
    mapping = dict(item.split("=", 1) for item in text.split(",") if "=" in item) if "=" in text else {g: text for g in GROUPS}
    out = {g: mapping.get(g, "fast") for g in GROUPS}
    for name in out.values():
        if name not in PRESETS:
            raise SystemExit(f"unknown quality {name!r}: {', '.join(PRESETS)}")
    return out


def group_of(job: dict) -> str:
    p = Path(job["file"])
    if p.parts[0] not in FIGHTERS:
        return "other"
    return "portrait" if p.stem == "portrait" else "pose"
class OutOfMemory(Exception):
    """The card ran out of memory (comfy.resilient does not retry this: the same picture a little smaller is the answer)."""


TWICE = ("cast", "attack")   # the poses where hands break: two pictures to choose from
FINAL = {"sprite": (512, 640), "portrait": (512, 512), "icon": (512, 512)}
ANATOMY = ("Correct anatomy: exactly one head, exactly two arms with two hands, exactly two legs with two feet, each hand with five fingers; "
           "no third arm, no extra hand, no extra leg, nothing duplicated, every limb attached to the body once. "
           "Only ONE single character in the picture: no second person, no clone, no copy, no mirrored twin, no other figures, no crowd, no shadow figure.")   # the fast preset has no negative prompt (cfg 1): the anatomy is asked for in the words
STYLE = "Anime style illustration, cel shading, clean line art, vibrant colors. " + ANATOMY
PHRASES = [("masterpiece, best quality, ", ""), ("1 character, ", ""), ("NO TEXT", "without any text or lettering")]


# ------------------------------------------------------------------------------------------------ the workflows
def _models(kind: str, lora: str | None, cfg: float) -> tuple[dict, list]:
    """The loaders and the patches of the model (flow shift, the guidance norm of the edit model)."""
    wf = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": T2I_UNET if kind == "t2i" else EDIT_UNET, "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": TEXT_ENCODER, "type": "qwen_image", "device": TE_DEVICE}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
    }
    model = ["unet", 0]
    if lora:
        wf["lora"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model, "lora_name": lora, "strength_model": 1.0}}
        model = ["lora", 0]
    wf["shift"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": model, "shift": 3.1 if kind == "t2i" else 3.0}}
    model = ["shift", 0]
    if kind == "edit" and cfg > 1.0:
        wf["norm"] = {"class_type": "CFGNorm", "inputs": {"model": model, "strength": 1.0}}
        model = ["norm", 0]
    return wf, model


def _sample(wf: dict, model: list, seed: int, steps: int, cfg: float, w: int, h: int) -> dict:
    wf["latent"] = {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}
    wf["sample"] = {"class_type": "KSampler", "inputs": {
        "model": model, "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "euler", "scheduler": "simple",
        "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["latent", 0], "denoise": 1.0}}
    wf["decode"] = {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}}
    wf["save"] = {"class_type": "PreviewImage", "inputs": {"images": ["decode", 0]}}
    return wf


def t2i_workflow(prompt: str, negative: str, seed: int, w: int, h: int, steps: int, cfg: float, lora: str | None = None) -> dict:
    wf, model = _models("t2i", lora, cfg)
    wf["pos"] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["clip", 0]}}
    wf["neg"] = {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["clip", 0]}}
    return _sample(wf, model, seed, steps, cfg, w, h)


def edit_workflow(prompt: str, negative: str, seed: int, w: int, h: int, references: list, steps: int, cfg: float,
                  lora: str | None = None) -> dict:
    """The edit model sees the reference pictures (names in ComfyUI's input folder) both as images and as latents."""
    wf, model = _models("edit", lora, cfg)
    images = {}
    for i, name in enumerate(references, 1):
        wf[f"ref{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
        images[f"image{i}"] = [f"ref{i}", 0]
    for key, text in (("pos", prompt), ("neg", negative)):
        wf[key] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["clip", 0], "prompt": text, "vae": ["vae", 0], **images}}
    return _sample(wf, model, seed, steps, cfg, w, h)


def batch_workflow(items: list) -> dict:
    """K pictures of one kind and one preset in ONE ComfyUI prompt: the 20 GB model is read from the hard disk once for all of them
    (a prompt per picture reread it every time: 8 minutes of waiting for 25 seconds of drawing). `items`: dicts with kind, prompt,
    negative, seed, w, h, refs (uploaded names), steps, cfg, lora. The picture i is saved by the node `save{i}`."""
    first = items[0]
    wf, model = _models(first["kind"], first.get("lora"), first["cfg"])
    for i, it in enumerate(items):
        if it["kind"] == "edit":
            images = {}
            for n, name in enumerate(it["refs"], 1):
                wf[f"ref{i}_{n}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
                images[f"image{n}"] = [f"ref{i}_{n}", 0]
            for key, text in (("pos", it["prompt"]), ("neg", it["negative"])):
                wf[f"{key}{i}"] = {"class_type": "TextEncodeQwenImageEditPlus",
                                   "inputs": {"clip": ["clip", 0], "prompt": text, "vae": ["vae", 0], **images}}
        else:
            for key, text in (("pos", it["prompt"]), ("neg", it["negative"])):
                wf[f"{key}{i}"] = {"class_type": "CLIPTextEncode", "inputs": {"text": text, "clip": ["clip", 0]}}
        wf[f"latent{i}"] = {"class_type": "EmptySD3LatentImage", "inputs": {"width": it["w"], "height": it["h"], "batch_size": 1}}
        wf[f"sample{i}"] = {"class_type": "KSampler", "inputs": {
            "model": model, "seed": it["seed"], "steps": it["steps"], "cfg": it["cfg"], "sampler_name": "euler", "scheduler": "simple",
            "positive": [f"pos{i}", 0], "negative": [f"neg{i}", 0], "latent_image": [f"latent{i}", 0], "denoise": 1.0}}
        wf[f"decode{i}"] = {"class_type": "VAEDecode", "inputs": {"samples": [f"sample{i}", 0], "vae": ["vae", 0]}}
        wf[f"save{i}"] = {"class_type": "PreviewImage", "inputs": {"images": [f"decode{i}", 0]}}
    return wf


def run_batch(wf: dict, outs: list, timeout: int = 7200) -> None:
    """Run the prompt and write picture i to outs[i]."""
    try:
        entry = comfy.wait_for_result(comfy.queue_prompt(wf), timeout=timeout)
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            raise OutOfMemory(str(e)[:200]) from e
        raise
    for i, out in enumerate(outs):
        image = entry["outputs"][f"save{i}"]["images"][0]
        comfy.fetch_image(image["filename"], image["subfolder"], image["type"], out)


def gen_size(width: int, height: int, mp: float) -> tuple[int, int]:
    """The size to draw at for a row of the corpus: its aspect ratio, about `mp` megapixels, multiples of 16."""
    k = (mp * 1e6 / (width * height)) ** 0.5
    return max(round(width * k / 16) * 16, 256), max(round(height * k / 16) * 16, 256)


# ------------------------------------------------------------------------------------------------ the prompts
def qwen_prompt(job: dict) -> str:
    """The corpus was written with the tag style of the anime checkpoints; Qwen reads the same words, minus the tags that mean
    nothing to it, and writes text when it is told 'NO TEXT' in capitals."""
    text = job["prompt"]
    for old, new in PHRASES:
        text = text.replace(old, new)
    return text if ANATOMY in text else f"{text} {ANATOMY}"


def is_pose(job: dict) -> bool:
    p = Path(job["file"])
    return p.parts[0] in FIGHTERS and p.stem != "portrait"


def pose_part(job: dict, chars: dict) -> tuple[str, str]:
    """(the description of the fighter, what the row says about the pose and the background)."""
    desc = chars[Path(job["file"]).parts[1]]["desc"]
    text = qwen_prompt(job)
    return desc, text.split(desc + ", ", 1)[1] if desc + ", " in text else text


def edit_prompt(job: dict, chars: dict) -> str:
    desc, pose = pose_part(job, chars)
    if Path(job["file"]).stem == "idle":
        return (f"Picture 1 is a close-up portrait of a character. Draw the same character full body: {desc}. {pose}. "
                f"Keep the face, the hairstyle, the outfit and the colours exactly as in picture 1. {STYLE}")
    return (f"Picture 1 shows a character. Draw the same character (identical face, hairstyle, outfit and colours) in a new pose: "
            f"{pose}. {STYLE}")


# ------------------------------------------------------------------------------------------------ after the picture
def figure_problems(path: Path, min_height: float = 0.55, margin: float = 0.004) -> list:
    """What is wrong with the cut sprite: it touches the border (cut off), there are two figures, it is too small. (A check of the ART tool:
    this one is allowed to draw a picture again, the character pipeline never does.)"""
    from scipy import ndimage
    alpha = np.array(Image.open(path).convert("RGBA").getchannel("A")) >= 128
    h, w = alpha.shape
    if not alpha.any():
        return ["empty"]
    labels, count = ndimage.label(alpha, structure=np.ones((3, 3)))
    sizes = np.asarray(ndimage.sum(alpha, labels, index=range(1, count + 1)))
    problems = []
    if int((sizes >= 0.25 * sizes.max()).sum()) > 1:
        problems.append("two figures")
    body = labels == (int(sizes.argmax()) + 1)
    ys, xs = np.where(body)
    mx, my = max(int(w * margin), 2), max(int(h * margin), 2)
    if xs.min() < mx or xs.max() >= w - mx or ys.min() < my or ys.max() >= h - my:
        problems.append("cut off by the border")
    if (ys.max() - ys.min() + 1) < min_height * h:
        problems.append("too small")
    return problems



def fit(rgba: Image.Image, size: tuple, margin: float = 0.035, center: bool = False) -> Image.Image:
    """The figure cut to its box, scaled to fit the size with a small margin; standing on the bottom edge (or in the centre)."""
    alpha = np.array(rgba.getchannel("A"))
    ys, xs = np.where(alpha > 20)
    if not len(xs):
        return rgba.resize(size, Image.LANCZOS)
    box = rgba.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    W, H = size
    k = min(W * (1 - 2 * margin) / box.width, H * (1 - 2 * margin if center else 1 - margin) / box.height)
    box = box.resize((max(round(box.width * k), 1), max(round(box.height * k), 1)), Image.LANCZOS)
    out = Image.new("RGBA", size, (0, 0, 0, 0))
    top = (H - box.height) // 2 if center else H - box.height - round(H * margin * 0.5)
    out.paste(box, ((W - box.width) // 2, top), box)
    return out


def alpha_from_black(path: Path, out: Path) -> None:
    """An effect on black: a copy whose alpha is its brightness (for a game that cannot blend additively)."""
    rgb = np.array(Image.open(path).convert("RGB")).astype(np.float32)
    a = rgb.max(axis=2)
    rgba = np.dstack([np.where(a[..., None] > 0, (rgb / np.maximum(a[..., None], 1) * 255).clip(0, 255), 0), a]).astype(np.uint8)
    Image.fromarray(rgba, "RGBA").save(out)


def key_black(path: Path, out: Path, low: float = 10.0, high: float = 60.0) -> None:
    """A frame or a button on black: opaque where there is anything but black, the black (the empty centre too) transparent."""
    rgb = np.array(Image.open(path).convert("RGB"))
    a = ((rgb.max(axis=2).astype(np.float32) - low) / (high - low)).clip(0, 1)
    Image.fromarray(np.dstack([rgb, (a * 255).astype(np.uint8)]), "RGBA").save(out)


def background(raw: Path, final: Path, size: list) -> None:
    """An arena or a splash screen: 1920x1080, the picture covers it and is cropped at the centre."""
    im = Image.open(raw).convert("RGB")
    tw, th = (1920, 1080) if tuple(size) == (1344, 768) else tuple(size)
    k = max(tw / im.width, th / im.height)
    im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    left, top = (im.width - tw) // 2, (im.height - th) // 2
    final.parent.mkdir(parents=True, exist_ok=True)
    im.crop((left, top, left + tw, top + th)).save(final, quality=95)


# ------------------------------------------------------------------------------------------------ one picture
class Run:
    """What the pictures of a run have in common."""

    def __init__(self, out: Path, quality: dict, mp: float, jobs: list, chars: dict, negative: str):
        self.out, self.quality, self.mp, self.chars, self.negative = out, quality, mp, chars, negative
        self.by_file = {j["file"]: j for j in jobs}
        self.times: dict = {}

    def raw(self, job: dict, alt: bool = False) -> Path:
        rel = Path(job["file"])
        return self.out / "_raw" / rel.with_name(rel.stem + ("_alt" if alt else "") + ".png")


def references(run: Run, job: dict) -> list:
    """The pictures of the same fighter the pose is drawn from: the portrait for the first pose, that pose for the others.
    A reference that is not drawn yet is drawn first."""
    kind, cid = Path(job["file"]).parts[:2]
    first = "idle" if Path(job["file"]).stem != "idle" else "portrait"
    need = run.by_file[f"{kind}/{cid}/{first}.png"]
    if not run.raw(need).exists():
        draw_tasks(run, [(need, False, 0)])   # a pose asked for before its portrait / first pose: that one is drawn first, alone
    return [run.raw(need)]


def wait_for_models(*names: str) -> None:
    """Block until each model file is there in full (the download may still be running when the first picture is wanted)."""
    for rel in names:
        path = comfy.COMFY_DIR / "ComfyUI/models" / rel
        want = MODEL_BYTES[rel]
        announced = False
        while not path.exists() or path.stat().st_size != want:
            if not announced:
                print(f"    waiting for {rel}: {path.stat().st_size if path.exists() else 0} of {want} bytes", flush=True)
                announced = True
            time.sleep(30)


def finish(run: Run, job: dict, alt: bool, seed: int, attempt: int, raw: Path) -> list | None:
    """The drawn picture `raw` made final (cut, fitted, keyed). Returns the problems of the figure, or None when the sprite must be
    drawn again (cut off, two figures) and an attempt is left."""
    rel = Path(job["file"])
    name = rel.stem + ("_alt" if alt else "")
    final = run.out / rel.with_name(name + rel.suffix)
    post = job.get("post") or "none"
    problems: list = []
    final.parent.mkdir(parents=True, exist_ok=True)
    if post == "icon" and job.get("bg") == "black":   # a glow on black: the brightness is the alpha, then fitted like an icon
        keyed = raw.with_name(raw.stem + "_keyed.png")
        alpha_from_black(raw, keyed)
        fit(Image.open(keyed).convert("RGBA"), FINAL["icon"], center=True).save(final)
    elif post in ("sprite", "portrait", "icon"):
        cut = raw.with_name(raw.stem + "_cut.png")
        comfy.resilient(comfy.remove_background, raw, cut)
        problems = figure_problems(cut) if post == "sprite" else []
        if post == "sprite" and problems and attempt < 2:
            print(f"    {rel} seed {seed}: {problems}; drawing again", flush=True)
            return None
        shrink = float(job.get("max_height") or 1.0)   # a kneeling or fallen figure is as tall as its pose, not as a standing one: the same scale for all
        if post == "sprite" and shrink < 1.0:
            W, H = FINAL[post]
            small = fit(Image.open(cut).convert("RGBA"), (W, round(H * shrink)))
            canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            canvas.paste(small, (0, H - small.height), small)
            canvas.save(final)
        else:
            fit(Image.open(cut).convert("RGBA"), FINAL[post], center=post != "sprite").save(final)
    elif post == "blackkey":
        Image.open(raw).convert("RGB").save(final)
        alpha_from_black(final, final.with_name(final.stem + "_alpha.png"))
    elif post == "background":
        background(raw, final, job["size"])
    elif job.get("transparent") and job.get("bg") == "black":
        key_black(raw, final)
    else:
        Image.open(raw).convert("RGB").save(final)
    return problems


def item_of(run: Run, job: dict, alt: bool, attempt: int, mp: float) -> dict:
    """What the batch workflow needs to draw this task."""
    kind = "edit" if is_pose(job) else "t2i"
    preset = PRESETS[run.quality[group_of(job)]][kind]
    w, h = gen_size(*job["size"], mp)
    seed = int(job["seed"]) + (1 if alt else 0) + 101 * attempt
    item = dict(preset, kind=kind, seed=seed, w=w, h=h, negative=run.negative if kind == "t2i" else "")
    if kind == "edit":
        item["prompt"] = edit_prompt(job, run.chars)
        item["refs"] = [comfy.upload_image(r) for r in references(run, job)]
    else:
        item["prompt"] = qwen_prompt(job)
    item["models"] = ["diffusion_models/" + (EDIT_UNET if kind == "edit" else T2I_UNET)] + (["loras/" + preset["lora"]] if preset.get("lora") else [])
    return item


# ------------------------------------------------------------------------------------------------ the plan
CORPUS = HERE
FILTER = {"ids": set(), "poses": set()}


def load_jobs() -> tuple:
    corpus = json.loads((CORPUS / "prompts.json").read_text(encoding="utf-8"))
    negative = (CORPUS / "negative_prompt.txt").read_text(encoding="utf-8").strip()
    jobs = [{"file": j["out"], "size": j["size"], "seed": j["seed"], "prompt": j["prompt"], "post": j.get("post"),
             "group": j.get("group"), "transparent": j.get("transparent"), "bg": j.get("bg"),
             "max_height": j.get("max_height")} for j in corpus["jobs"]]
    return jobs, negative, {c["id"]: c for c in corpus.get("characters", []) + corpus.get("bots", [])}


def plan(jobs: list, only: str, alt: bool) -> list:
    """[(job, alt)] in the order that swaps the models least: the portraits, the poses of every fighter, the rest."""
    chosen = [j for j in jobs if j["file"].startswith(only)]
    if FILTER["ids"] or FILTER["poses"]:   # a re-draw of some fighters and/or some poses: the portraits and the first poses stay as they are
        chosen = [j for j in chosen if (not FILTER["ids"] or Path(j["file"]).parts[1] in FILTER["ids"])
                  and (not FILTER["poses"] or Path(j["file"]).stem in FILTER["poses"] or Path(j["file"]).stem in ("portrait", "idle"))]
    portraits = [(j, False) for j in chosen if Path(j["file"]).parts[0] in FIGHTERS and Path(j["file"]).stem == "portrait"]
    poses = []
    for j in chosen:
        if is_pose(j):
            poses.append((j, False))
            if alt and Path(j["file"]).stem in TWICE:
                poses.append((j, True))
    order = ["idle", "cast", "attack", "hit", "victory", "defeat"]   # one pose of every fighter after another: a batch has no dependency inside
    poses.sort(key=lambda x: (order.index(Path(x[0]["file"]).stem), x[1], Path(x[0]["file"]).parts[1]))
    rest = [(j, False) for j in chosen if Path(j["file"]).parts[0] not in FIGHTERS]
    return portraits + poses + rest


TEST_ROWS = ["characters/c001/portrait.png", "characters/c001/idle.png", "characters/c001/cast.png", "characters/c001/attack.png",
             "characters/c033/portrait.png", "characters/c033/hit.png", "arenas/a001.jpg", "effects/fire_projectile.png",
             "effects/fire_aura.png", "seals/rat_icon.png", "badges/first_win.png", "splash/title_day.jpg", "ui/panel_frame_gold.png"]


def contact_sheet(out: Path, presets: list, files: list, times: dict) -> None:
    cell = 400
    sheet = Image.new("RGB", (cell * len(presets), (cell + 20) * len(files)), (22, 22, 28))
    d = ImageDraw.Draw(sheet)
    checker = Image.new("RGB", (cell, cell), (70, 70, 78))
    cd = ImageDraw.Draw(checker)
    for y in range(0, cell, 20):
        for x in range(0, cell, 20):
            if (x // 20 + y // 20) % 2:
                cd.rectangle([x, y, x + 19, y + 19], fill=(96, 96, 104))
    for r, f in enumerate(files):
        for c, name in enumerate(presets):
            path = out / name / f
            d.text((c * cell + 4, r * (cell + 20) + 4), f"{name}  {f}  {times.get(name, {}).get(f, 0):.0f} s", fill=(255, 176, 32))
            if not path.exists():
                continue
            im = Image.open(path).convert("RGBA")
            im.thumbnail((cell, cell))
            tile = checker.copy()
            tile.paste(im, ((cell - im.width) // 2, (cell - im.height) // 2), im)
            sheet.paste(tile, (c * cell, r * (cell + 20) + 20))
    sheet.save(out / "contact.png")
    print("saved", out / "contact.png", flush=True)


# ------------------------------------------------------------------------------------------------ main
BATCH = int(os.environ.get("ART_BATCH", "12"))   # pictures per ComfyUI prompt (the model is loaded once for all of them)


def draw_tasks(run: Run, tasks: list, mp: float | None = None) -> list:
    """Draw and finish `tasks` ((job, alt, attempt) triples of one kind and quality) in one prompt. Returns the triples that must be
    drawn again (a sprite that came out cut off). When the card runs out of memory the batch is split and smaller."""
    mp = mp or run.mp
    items = [item_of(run, job, alt, attempt, mp) for job, alt, attempt in tasks]
    wait_for_models(*items[0]["models"])
    raws = [run.raw(job, alt) for job, alt, _ in tasks]
    started = time.time()
    try:
        comfy.resilient(lambda: run_batch(batch_workflow(items), raws))
    except OutOfMemory:
        comfy.free_models()
        if len(tasks) > 1:
            half = len(tasks) // 2
            print(f"    out of memory; the batch of {len(tasks)} is split", flush=True)
            return draw_tasks(run, tasks[:half], mp) + draw_tasks(run, tasks[half:], mp)
        print(f"    out of memory; again at {mp * 0.75:.2f} MP", flush=True)
        return draw_tasks(run, tasks, mp * 0.75)
    again = []
    for (job, alt, attempt), raw, item in zip(tasks, raws, items):
        problems = finish(run, job, alt, item["seed"], attempt, raw)
        if problems is None:
            again.append((job, alt, attempt + 1))
        else:
            run.weak += [job["file"]] if problems else []
            run.done += 1
            run.last = job["file"] + (" (alt)" if alt else "")
    for job, alt, _ in tasks:
        rel = Path(job["file"])
        run.times[(rel.with_name(rel.stem + ("_alt" if alt else "") + rel.suffix)).as_posix()] = (time.time() - started) / len(tasks)
    return again


def run_all(out: Path, quality: str, args, tasks_of) -> dict:
    jobs, negative, chars = load_jobs()
    run = Run(out, parse_quality(quality), args.mp, jobs, chars, negative)
    run.weak, run.done, run.last = [], 0, ""
    todo = tasks_of(jobs)
    total = len(todo)
    queue = []
    for job, alt in todo:
        rel = Path(job["file"])
        final = out / rel.with_name(rel.stem + ("_alt" if alt else "") + rel.suffix)
        if final.exists():
            run.done += 1
            continue
        raw = run.raw(job, alt)
        if raw.exists() and finish(run, job, alt, int(job["seed"]), 0, raw) is not None:   # drawn already (a run that was stopped): finish it
            run.done += 1
        else:
            queue.append((job, alt, 0))
    started, base = time.time(), run.done
    progress = out / "progress.json"
    kind_of = lambda task: ("edit" if is_pose(task[0]) else "t2i", run.quality[group_of(task[0])])
    while queue:
        batch = [queue.pop(0)]
        while queue and len(batch) < BATCH and kind_of(queue[0]) == kind_of(batch[0]):
            if is_pose(queue[0][0]) and Path(queue[0][0]["file"]).stem != "idle" and any(
                    Path(b[0]["file"]).parts[1] == Path(queue[0][0]["file"]).parts[1] for b in batch):
                break   # a pose is drawn from the first pose of its fighter: never in the same prompt
            batch.append(queue.pop(0))
        t = time.time()
        queue += draw_tasks(run, batch)
        rate = (time.time() - started) / max(run.done - base, 1)
        progress.write_text(json.dumps({"total": total, "done": run.done, "current": run.last, "started": started,
                                        "updated": time.time(), "seconds_per_picture": rate,
                                        "eta_seconds": rate * (total - run.done), "weak": run.weak, "model": f"qwen-image/{quality}"}))
        print(f"[{run.done}/{total}] batch of {len(batch)} in {time.time() - t:.0f} s, last {run.last}; {rate:.0f} s per picture, "
              f"eta {rate * (total - run.done) / 3600:.1f} h", flush=True)
    print(f"done: {run.done} pictures in {(time.time() - started) / 3600:.2f} h; still weak: {run.weak or 'none'}", flush=True)
    return run.times


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(HERE / "out"))
    parser.add_argument("--corpus", default="", help="the folder of prompts.json and negative_prompt.txt (relative to this file); default: this folder")
    parser.add_argument("--quality", default="fast", help="max | high | mid | fast, or per group: portrait=high,pose=fast,other=fast")
    parser.add_argument("--mp", type=float, default=1.6, help="megapixels of the drawn picture (the corpus sizes are about 1)")
    parser.add_argument("--ids", default="", help="only these fighters (b001,b002): the others of the corpus are not drawn")
    parser.add_argument("--poses", default="", help="only these poses (hit,defeat)")
    parser.add_argument("--only", default="", help="a prefix of the file column, e.g. characters/c001 or arenas")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-alt", action="store_true", help="draw the cast and attack poses once, not twice")
    parser.add_argument("--test", action="store_true", help="a dozen typical pictures and a contact sheet with the times")
    parser.add_argument("--presets", default="", help="with --test: several presets side by side, e.g. max,high,fast")
    parser.add_argument("--rows", default="", help="with --test: these files of the corpus instead of the typical dozen (comma-separated)")
    args = parser.parse_args()
    global CORPUS
    CORPUS = (HERE / args.corpus).resolve() if args.corpus else HERE
    FILTER["ids"], FILTER["poses"] = set(filter(None, args.ids.split(","))), set(filter(None, args.poses.split(",")))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    comfy.ensure_server()
    if args.test:
        names = [p for p in (args.presets or args.quality).split(",") if p]
        rows = [r for r in args.rows.split(",") if r] or TEST_ROWS
        times = {}
        for name in names:
            times[name] = run_all(out / name, name, args, lambda jobs: [(j, False) for f in rows for j in jobs if j["file"] == f])
        extra = [Path(f).with_name(Path(f).stem + "_alpha.png").as_posix() for f in rows if f.startswith("effects/") and "overlay" not in f]
        contact_sheet(out, names, rows + extra, times)
        return
    def tasks_of(jobs):
        tasks = plan(jobs, args.only, not args.no_alt)
        return tasks[:args.limit] if args.limit else tasks
    run_all(out, args.quality, args, tasks_of)


if __name__ == "__main__":
    main()
