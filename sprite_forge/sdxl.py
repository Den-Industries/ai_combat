"""The one image model of the project: SDXL base in ComfyUI with SDXL ControlNets for the pose (xinsir OpenPose / depth), an
IP-Adapter for the character's reference image, a real CFG with a negative prompt and optional LoRAs (the style LoRA
Pixel Art XL), InstantID for the face of a real person.
"""
from dataclasses import dataclass, field, replace
from pathlib import Path

import comfy

# the weights are smaller copies of the originals (the UNet and the ControlNets in fp8, CLIP-Vision in fp16: lite_weights.py): half
# the RAM, the pictures the same; with the originals a reference took 16-18 GB of RAM and a 16 GB machine swapped
BASE = "sd_xl_base_1.0_fp8.safetensors"
PIXEL = "pixel-art-xl.safetensors"   # the pixel-art style LoRA (nerijs/pixel-art-xl, 170 MB)
OPENPOSE = "xinsir-openpose-sdxl_fp8.safetensors"
DEPTH = "xinsir-depth-sdxl_fp8.safetensors"
IP_ADAPTER = "ip-adapter-plus_sdxl_vit-h.safetensors"
INSTANTID = "ip-adapter.bin"   # models/instantid (InstantX/InstantID); needs the ComfyUI_InstantID node and insightface antelopev2
INSTANTID_NET = "instantid-controlnet_fp8.safetensors"
CLIP_VISION = "CLIP-ViT-H-14-fp16.safetensors"


@dataclass
class Control:
    image: Path
    net: str = DEPTH
    strength: float = 0.8
    end: float = 1.0                # the share of the steps the control acts for


@dataclass
class Settings:
    controls: list = field(default_factory=list)
    reference: Path | list | None = None   # the character's picture(s) for the IP-Adapter (several: one batch, all the same size)
    reference_weight: float = 0.6
    ip_weight_type: str = "linear"   # IPAdapterAdvanced weight_type: linear | style transfer | strong style transfer | ...
    ip_scaling: str = "V only"
    ip_model: str = IP_ADAPTER
    ip_start: float = 0.0           # the share of the steps before the IP-Adapter acts: the composition is set without it
    identity: list | None = None    # photos of a real person's face for InstantID
    identity_kps: str | None = None   # the picture whose face landmarks (place, turn) the drawn face follows; None: the photos'
    identity_weight: float = 0.8
    identity_landmarks: float = 0.8
    steps: int = 4
    sampler: str = "euler_ancestral"
    scheduler: str = "sgm_uniform"
    checkpoint: str = BASE
    cfg: float = 1.0                # > 1: two passes per step, and the negative prompt works
    negative: str = ""
    denoise: float = 0.8            # with an init image: how much of it is redrawn
    loras: list = field(default_factory=list)   # (file, strength) pairs, applied to the model and the text encoders
    style: list | None = None       # pictures of the wanted art style (not of the character): a second IP-Adapter, 'style transfer'
    style_weight: float = 0.6


def workflow(prompt: str, seed: int, width: int, height: int, controls: list, reference: str | None,
             s: Settings, init_image: str | None = None, style: list | None = None) -> dict:
    """`controls` are (uploaded image name, control net file, strength); `reference` an uploaded image name."""
    wf = {"ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": s.checkpoint}}}
    base_model, clip = ["ckpt", 0], ["ckpt", 1]
    for i, (lora, strength) in enumerate(s.loras):
        wf[f"lora{i}"] = {"class_type": "LoraLoader", "inputs": {
            "model": base_model, "clip": clip, "lora_name": lora, "strength_model": strength, "strength_clip": strength}}
        base_model, clip = [f"lora{i}", 0], [f"lora{i}", 1]
    wf.update({
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": clip}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": s.negative, "clip": clip}},
        "latent": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
    })
    if init_image is not None:
        wf["init"] = {"class_type": "LoadImage", "inputs": {"image": init_image}}
        wf["init_scaled"] = {"class_type": "ImageScale", "inputs": {
            "image": ["init", 0], "upscale_method": "bilinear", "width": width, "height": height, "crop": "disabled"}}
        wf["init_latent"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["init_scaled", 0], "vae": ["ckpt", 2]}}
    positive, negative = ["pos", 0], ["neg", 0]
    for i, (image, net, strength, end) in enumerate(controls):
        wf[f"net{i}"] = {"class_type": "ControlNetLoader", "inputs": {"control_net_name": net}}
        cn = [f"net{i}", 0]
        wf[f"control{i}"] = {"class_type": "LoadImage", "inputs": {"image": image}}
        wf[f"apply{i}"] = {"class_type": "ControlNetApplyAdvanced", "inputs": {
            "positive": positive, "negative": negative, "control_net": cn, "image": [f"control{i}", 0],
            "strength": strength, "start_percent": 0.0, "end_percent": end, "vae": ["ckpt", 2]}}
        positive, negative = [f"apply{i}", 0], [f"apply{i}", 1]
    model = base_model
    if s.identity:   # InstantID: the face of a real person from photos (an insightface embedding, not the look of the picture)
        wf["iid_model"] = {"class_type": "InstantIDModelLoader", "inputs": {"instantid_file": INSTANTID}}
        wf["iid_face"] = {"class_type": "InstantIDFaceAnalysis", "inputs": {"provider": "CPU"}}
        wf["iid_net"] = {"class_type": "ControlNetLoader", "inputs": {"control_net_name": INSTANTID_NET}}
        wf["iid0"] = {"class_type": "LoadImage", "inputs": {"image": s.identity[0]}}
        last = "iid0"
        for i, name in enumerate(s.identity[1:], 1):
            wf[f"iid{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
            wf[f"iidbatch{i}"] = {"class_type": "ImageBatch", "inputs": {"image1": [last, 0], "image2": [f"iid{i}", 0]}}
            last = f"iidbatch{i}"
        inputs = {"instantid": ["iid_model", 0], "insightface": ["iid_face", 0], "control_net": ["iid_net", 0], "image": [last, 0],
                  "model": model, "positive": positive, "negative": negative, "ip_weight": s.identity_weight,
                  "cn_strength": s.identity_landmarks, "start_at": 0.0, "end_at": 1.0, "noise": 0.0, "combine_embeds": "average"}
        if s.identity_kps:   # where the face is and how it is turned: the landmarks of this picture, not of the photos
            wf["iid_kps"] = {"class_type": "LoadImage", "inputs": {"image": s.identity_kps}}
            inputs["image_kps"] = ["iid_kps", 0]
        wf["iid"] = {"class_type": "ApplyInstantIDAdvanced", "inputs": inputs}
        model, positive, negative = ["iid", 0], ["iid", 1], ["iid", 2]
    if reference is not None:
        names = reference if isinstance(reference, list) else [reference]
        wf["ref"] = {"class_type": "LoadImage", "inputs": {"image": names[0]}}
        last = "ref"
        for i, name in enumerate(names[1:], 1):
            wf[f"ref{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
            wf[f"refbatch{i}"] = {"class_type": "ImageBatch", "inputs": {"image1": [last, 0], "image2": [f"ref{i}", 0]}}
            last = f"refbatch{i}"
        wf["ip_model"] = {"class_type": "IPAdapterModelLoader", "inputs": {"ipadapter_file": s.ip_model}}
        wf["clipvision"] = {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": CLIP_VISION}}
        wf["ip"] = {"class_type": "IPAdapterAdvanced", "inputs": {
            "model": model, "ipadapter": ["ip_model", 0], "image": [last, 0], "weight": s.reference_weight,
            "weight_type": s.ip_weight_type, "combine_embeds": "concat", "start_at": s.ip_start, "end_at": 1.0,
            "embeds_scaling": s.ip_scaling, "clip_vision": ["clipvision", 0]}}
        model = ["ip", 0]
    if style:   # the art style: a second IP-Adapter on pictures of the style, applied as "style transfer" (not their content)
        wf["style0"] = {"class_type": "LoadImage", "inputs": {"image": style[0]}}
        last_style = "style0"
        for i, name in enumerate(style[1:], 1):
            wf[f"style{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
            wf[f"stylebatch{i}"] = {"class_type": "ImageBatch", "inputs": {"image1": [last_style, 0], "image2": [f"style{i}", 0]}}
            last_style = f"stylebatch{i}"
        if "ip_model" not in wf:
            wf["ip_model"] = {"class_type": "IPAdapterModelLoader", "inputs": {"ipadapter_file": IP_ADAPTER}}
            wf["clipvision"] = {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": CLIP_VISION}}
        wf["ip_style"] = {"class_type": "IPAdapterAdvanced", "inputs": {
            "model": model, "ipadapter": ["ip_model", 0], "image": [last_style, 0], "weight": s.style_weight,
            "weight_type": "style transfer", "combine_embeds": "concat", "start_at": 0.0, "end_at": 1.0,
            "embeds_scaling": "V only", "clip_vision": ["clipvision", 0]}}
        model = ["ip_style", 0]
    wf["sampler"] = {"class_type": "KSampler", "inputs": {
        "model": model, "seed": seed, "steps": s.steps, "cfg": s.cfg, "sampler_name": s.sampler,
        "scheduler": s.scheduler, "positive": positive, "negative": negative,
        "latent_image": ["init_latent", 0] if init_image is not None else ["latent", 0],
        "denoise": s.denoise if init_image is not None else 1.0}}
    wf["decode"] = {"class_type": "VAEDecode", "inputs": {"samples": ["sampler", 0], "vae": ["ckpt", 2]}}
    wf["save"] = {"class_type": "PreviewImage", "inputs": {"images": ["decode", 0]}}
    return wf


def generate(prompt: str, seed: int, out_path: Path, settings: Settings | None = None, width: int = 1024,
             height: int = 1024, init_image: Path | None = None, timeout: int = comfy.DEFAULT_TIMEOUT) -> Path:
    settings = settings or Settings()
    controls = [(comfy.upload_image(c.image), c.net, c.strength, c.end) for c in settings.controls]
    ref = settings.reference
    reference = ([comfy.upload_image(p) for p in ref] if isinstance(ref, list) else comfy.upload_image(ref)) if ref is not None else None
    init = comfy.upload_image(init_image) if init_image is not None else None
    style = [comfy.upload_image(Path(p)) for p in settings.style] if settings.style else None
    if settings.identity:
        settings = replace(settings, identity=[comfy.upload_image(Path(p)) for p in settings.identity],
                           identity_kps=comfy.upload_image(Path(settings.identity_kps)) if settings.identity_kps else None)
    return comfy.run_workflow(workflow(prompt, seed, width, height, controls, reference, settings, init, style), out_path,
                              timeout=timeout)


# ---------------------------------------------------------------------------------------------- the high-level call
NEGATIVE = ("(three legs:1.5), (extra legs:1.5), (three arms:1.4), (extra arms:1.4), (extra hands:1.3), (fused legs:1.3), different people, back of the head, ugly, too many feet, too many fingers, long neck, 2 heads, disfigured, "
            "bad art, poorly drawn, extra limbs, deformed, elongated body, cropped image, out of frame, deformed hands, "
            "malformed hands, multiple heads, extra limb, missing limb, cut-off, bad anatomy, poorly drawn face, mutation, "
            "mutated, floating limbs, disconnected limbs, out of focus, long body, extra fingers, missing arms, missing "
            "legs, blurry, text, watermark, background scenery, white outline, white border, sticker, halo, glow around the figure")


def render(prompt: str, seed: int, out_path: Path, width: int = 1024, height: int = 1024, references: list | None = None,
           ref_weight: float = 0.9, controls: list | None = None, negative: str = NEGATIVE, cfg: float = 5.0,
           steps: int = 14, ip_type: str = "linear", extra_negative: str = "", loras: list | None = None,
           style: list | None = None, style_weight: float = 0.6, init_image: Path | None = None, denoise: float = 0.8, ip_model: str = IP_ADAPTER, ip_start: float = 0.0,
           identity: list | None = None, identity_kps: Path | None = None, identity_weight: float = 0.8, identity_landmarks: float = 0.8) -> Path:
    """The one way the project draws a picture: SDXL base with a real CFG and a negative prompt; the character through
    the IP-Adapter (`references`: square pictures of the same size, one batch), the body through ControlNets
    (`controls`: (image, net file, strength[, the share of the steps it acts for]): DEPTH or OPENPOSE)."""
    settings = Settings(
        controls=[Control(Path(c[0]), c[1], c[2], *(c[3:4])) for c in (controls or [])],
        reference=[Path(r) for r in references] if references else None, reference_weight=ref_weight, ip_weight_type=ip_type, ip_model=ip_model, ip_start=ip_start,
        steps=steps, sampler="dpmpp_2m", scheduler="karras", checkpoint=BASE, cfg=cfg, loras=list(loras or []),
        style=[Path(x) for x in style] if style else None, style_weight=style_weight, denoise=denoise,
        negative=negative + (", " + extra_negative if extra_negative else ""),
        identity=list(identity) if identity else None, identity_kps=identity_kps, identity_weight=identity_weight,
        identity_landmarks=identity_landmarks)
    return generate(prompt, seed, out_path, settings, width, height, init_image=init_image)
