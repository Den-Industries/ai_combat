"""Low-level client for the local ComfyUI HTTP API: submit a workflow in API format, wait for
it, fetch the image back, upload input images, unload models, cut backgrounds out.

Results are fetched from ComfyUI's temp folder (PreviewImage nodes, which is where every
workflow in this project sends its image): nothing accumulates in ComfyUI/output.
"""
import hashlib
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent   # the project folder: ComfyUI and the environments lie next to sprite_forge
COMFY_HOST = "127.0.0.1:8188"
COMFY_INPUT_DIR = Path(os.environ.get("SPRITE_COMFY_DIR", ROOT / "ComfyUI_windows_portable")) / "ComfyUI/input"
CLIENT_ID = "sprite_forge"   # every prompt is queued under this id: the dashboard listens under it and sees the progress
DEFAULT_TIMEOUT = 900   # seconds to wait for one workflow; a cold start loads ~10 GB of models

_uploaded: dict[tuple[str, int, int], str] = {}


def server_up() -> bool:
    try:
        urllib.request.urlopen(f"http://{COMFY_HOST}/system_stats", timeout=5).read()
        return True
    except Exception:
        return False


def upload_image(path: Path) -> str:
    """Copy an image into ComfyUI's input folder under a name unique to its path and content
    version (two characters both have a "reference.png"); returns the name LoadImage takes."""
    path = Path(path).resolve()
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if key not in _uploaded:
        digest = hashlib.sha1(f"{key}".encode()).hexdigest()[:12]
        name = f"forge_{digest}_{path.name}"
        COMFY_INPUT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, COMFY_INPUT_DIR / name)
        _uploaded[key] = name
    return _uploaded[key]


def queue_prompt(workflow: dict) -> str:
    data = json.dumps({"prompt": workflow, "client_id": CLIENT_ID}).encode("utf-8")
    req = urllib.request.Request(f"http://{COMFY_HOST}/prompt", data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as resp:
            body = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"ComfyUI rejected the workflow: {e.read().decode()}")
    if "error" in body:
        raise RuntimeError(f"ComfyUI rejected the workflow: {json.dumps(body, indent=2)}")
    return body["prompt_id"]


def wait_for_result(prompt_id: str, timeout: int = DEFAULT_TIMEOUT) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        with urllib.request.urlopen(f"http://{COMFY_HOST}/history/{prompt_id}") as resp:
            history = json.loads(resp.read())
        if prompt_id in history:
            entry = history[prompt_id]
            status = entry.get("status", {})
            if status.get("completed") or status.get("status_str") == "success":
                return entry
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI generation failed: {json.dumps(status, indent=2)}")
        time.sleep(0.25)   # a short job (a cut: 0.5 s) must not wait for a slow poll
    raise TimeoutError(f"Timed out waiting for prompt {prompt_id}")


def fetch_image(filename: str, subfolder: str, image_type: str, out_path: Path) -> Path:
    params = urllib.parse.urlencode({"filename": filename, "subfolder": subfolder, "type": image_type})
    with urllib.request.urlopen(f"http://{COMFY_HOST}/view?{params}") as resp:
        data = resp.read()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(data)
    return out_path


def run_workflow(workflow: dict, out_path: Path, timeout: int = DEFAULT_TIMEOUT) -> Path:
    """Run a workflow whose image goes to a node named "save" and write that image to out_path."""
    started = time.time()
    prompt_id = queue_prompt(workflow)
    entry = wait_for_result(prompt_id, timeout=timeout)
    image = entry["outputs"]["save"]["images"][0]
    out = fetch_image(image["filename"], image["subfolder"], image["type"], out_path)
    kinds = {n["class_type"] for n in workflow.values()}
    print(f"      . {time.time() - started:5.1f} s  {'BiRefNet' if 'RemoveBackground' in kinds else 'SDXL'}  {out_path.name}", flush=True)
    return out


def free_models() -> None:
    """Unload every model and free the memory: before and after the heavy image phases, so the LLM
    (Ollama) and ComfyUI never hold the 6 GB card at the same time."""
    req = urllib.request.Request(
        f"http://{COMFY_HOST}/free", data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
        headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=30).read()


def _background_removal_workflow(image_filename: str) -> dict:
    """BiRefNet (ComfyUI core nodes), one subject per image."""
    return {
        "img": {"class_type": "LoadImage", "inputs": {"image": image_filename}},
        "bg_model": {"class_type": "LoadBackgroundRemovalModel",
                     "inputs": {"bg_removal_name": "birefnet.safetensors"}},
        "remove_bg": {"class_type": "RemoveBackground",
                      "inputs": {"bg_removal_model": ["bg_model", 0], "image": ["img", 0]}},
        # RemoveBackground's mask is 1 = foreground; JoinImageWithAlpha wants 1 = cut out
        "invert_mask": {"class_type": "InvertMask", "inputs": {"mask": ["remove_bg", 0]}},
        "join_alpha": {"class_type": "JoinImageWithAlpha",
                       "inputs": {"image": ["img", 0], "alpha": ["invert_mask", 0]}},
        "save": {"class_type": "PreviewImage", "inputs": {"images": ["join_alpha", 0]}},
    }


def _defringe_file(path: Path) -> None:
    import sprites
    from PIL import Image
    sprites.defringe(sprites.strip_rim(sprites.strip_halo(Image.open(path)))).save(path)


def remove_background(image_path: Path, out_path: Path) -> Path:
    """RGBA copy of image_path with the background cut out (BiRefNet) and the rim of the old background taken off (sprites.defringe)."""
    run_workflow(_background_removal_workflow(upload_image(image_path)), out_path)
    _defringe_file(out_path)
    return out_path


def remove_backgrounds(pairs: list) -> list[Path]:
    """Many cuts in ONE prompt (the model is loaded once, there is one round trip): pairs of (image, out)."""
    wf = {"bg_model": {"class_type": "LoadBackgroundRemovalModel", "inputs": {"bg_removal_name": "birefnet.safetensors"}}}
    for i, (image, _) in enumerate(pairs):
        wf.update({
            f"img{i}": {"class_type": "LoadImage", "inputs": {"image": upload_image(image)}},
            f"cut{i}": {"class_type": "RemoveBackground", "inputs": {"bg_removal_model": ["bg_model", 0], "image": [f"img{i}", 0]}},
            f"inv{i}": {"class_type": "InvertMask", "inputs": {"mask": [f"cut{i}", 0]}},
            f"join{i}": {"class_type": "JoinImageWithAlpha", "inputs": {"image": [f"img{i}", 0], "alpha": [f"inv{i}", 0]}},
            f"save{i}": {"class_type": "PreviewImage", "inputs": {"images": [f"join{i}", 0]}}})
    started = time.time()
    entry = wait_for_result(queue_prompt(wf), timeout=DEFAULT_TIMEOUT * 4)
    for i, (_, out) in enumerate(pairs):
        image = entry["outputs"][f"save{i}"]["images"][0]
        fetch_image(image["filename"], image["subfolder"], image["type"], out)
        _defringe_file(out)
    print(f"      . {time.time() - started:5.1f} s  BiRefNet x{len(pairs)}", flush=True)
    return [out for _, out in pairs]


# --------------------------------------------------------------------------------- resilience
# The machine this runs on: the paths and flags come from the environment (SPRITE_COMFY_DIR, SPRITE_PYTHON,
# SPRITE_COMFY_FLAGS) so that the same code runs on the 6 GB laptop and on the 24 GB server.
COMFY_DIR = Path(os.environ.get("SPRITE_COMFY_DIR", ROOT / "ComfyUI_windows_portable"))
COMFY_LOG = COMFY_DIR / "comfyui_boot.log"
# the pipeline's Python: the dev machine's `zenv` when there is one, else the portable one of ComfyUI (install.bat puts all in there)
ZENV_PYTHON = Path(os.environ.get("SPRITE_PYTHON") or next(
    (p for p in (ROOT / "zenv/Scripts/python.exe", COMFY_DIR / "python_embeded/python.exe") if p.exists()), ROOT / "zenv/Scripts/python.exe"))
# the default is the player's machine (6 GB card, 16 GB RAM) that must stay usable while a fighter is drawn: the weights are the fp8/fp16
# copies (sdxl.py: half the RAM of the originals, the pictures look the same), --cache-ram 4 drops cached models before free RAM falls
# under 4 GB (without it SDXL + two ControlNets + CLIP-Vision took 16-18 GB and Windows swapped), no pinned memory (it crashed this
# machine). A big card may override it (SPRITE_COMFY_FLAGS=--highvram).
COMFY_FLAGS = os.environ.get("SPRITE_COMFY_FLAGS", "--disable-pinned-memory --fp8_e4m3fn-unet --fp8_e4m3fn-text-enc --cache-ram 4").split()
# the generation runs below normal priority: the desktop and the game stay responsive, SDXL takes what is left
BACKGROUND = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)


def ensure_server(wait: int = 300) -> None:
    """Start ComfyUI when it is not running (it has been killed by the OS and by the desktop app in the middle
    of long batches) and wait until it answers. It runs on ZENV_PYTHON (zenv, else the portable Python);
    --disable-pinned-memory: pinned host memory crashed it on this 16 GB machine."""
    if server_up():
        return
    print("ComfyUI is down - starting it", flush=True)
    log = open(COMFY_LOG, "ab")
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | BACKGROUND
    subprocess.Popen([str(ZENV_PYTHON), "-s", str(COMFY_DIR / "ComfyUI/main.py"), *COMFY_FLAGS],
                     cwd=str(COMFY_DIR), stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
    deadline = time.time() + wait
    while time.time() < deadline:
        if server_up():
            return
        time.sleep(3)
    raise RuntimeError("ComfyUI did not come up")


def stop_server() -> None:
    """Stop ComfyUI (the game does it when a fighter is done: the models it keeps would hold ~10 GB of a 16 GB machine)."""
    if os.name != "nt" or not server_up():
        return
    port = COMFY_HOST.rsplit(":", 1)[1]
    out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, errors="ignore").stdout
    pids = {line.split()[-1] for line in out.splitlines() if f":{port} " in line and "LISTEN" in line.upper()}
    for pid in pids:
        subprocess.run(["taskkill", "/T", "/F", "/PID", pid], capture_output=True)


def resilient(fn, *args, retries: int = 3, **kwargs):
    """Call fn; when ComfyUI died or failed the job, bring it back and try again."""
    for attempt in range(retries + 1):
        try:
            ensure_server()
            return fn(*args, **kwargs)
        except (urllib.error.URLError, ConnectionError, TimeoutError, RuntimeError, OSError) as e:
            if attempt == retries:
                raise
            print(f"  ComfyUI call failed ({type(e).__name__}: {str(e)[:160]}); retrying", flush=True)
            time.sleep(5)
