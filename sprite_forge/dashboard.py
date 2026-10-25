"""A dark web page that shows what the generation is doing now: the picture being drawn (node, step, percent, time left),
the queue, the GPU, the characters being built (which stage, how many images of how many, time left) and the tail of the
logs. Run it on the machine that runs ComfyUI:

    python dashboard.py [--port 8780] [--comfy 127.0.0.1:8188] [--log FILE ...]

then open http://<that machine>:8780 . ComfyUI reports the progress of a prompt only to the client that queued it, so the
pipeline queues its prompts under one client id (comfy.CLIENT_ID) and the dashboard listens under the same id.
Needs aiohttp (ComfyUI's Python has it).
"""
import argparse
import asyncio
import json
import statistics
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import aiohttp
from aiohttp import web

HERE = Path(__file__).resolve().parent
CLIENT_ID = "sprite_forge"
CHARACTERS = HERE / "characters"

# what a full character is made of: (stage, how many images), in the order the pipeline draws them
STAGES = [("reference", 1), ("portrait", 1), ("special attack", 1), ("special moves", 6), ("particle", 1),
          ("run cycle", 8), ("attacks", 10), ("poses", 5), ("ragdoll", 1)]


class State:
    def __init__(self, comfy: str, logs: list[Path], log_dir: Path | None = None, art: Path | None = None):
        self.comfy = comfy
        self.art = art
        self.logs = logs
        self.log_dir = log_dir
        self.current: dict = {}            # the prompt being executed
        self.queue_remaining = 0
        self.finished: deque = deque(maxlen=40)   # (finished at, seconds, label)
        self.errors: deque = deque(maxlen=5)
        self.connected = False
        self.started = time.time()

    # ---------------------------------------------------------------------------- ComfyUI events
    def label_of(self, workflow: dict) -> dict:
        """What a workflow draws: size, steps, whether it has a ControlNet / IP-Adapter, the first words of the prompt."""
        info = {"size": "", "steps": None, "kind": "", "prompt": ""}
        kinds = []
        for node in workflow.values():
            ct = node.get("class_type", "")
            inp = node.get("inputs", {})
            if ct in ("EmptyLatentImage", "EmptySD3LatentImage"):
                info["size"] = f"{inp.get('width')}x{inp.get('height')}"
            elif ct in ("KSampler", "KSamplerAdvanced"):
                info["steps"] = inp.get("steps")
                info["cfg"] = inp.get("cfg")
            elif ct == "CLIPTextEncode" and not info["prompt"] and isinstance(inp.get("text"), str) and inp["text"]:
                info["prompt"] = inp["text"][:140]
            elif ct == "ControlNetLoader":
                kinds.append("ControlNet")
            elif ct.startswith("IPAdapter") and "IPAdapter" not in kinds:
                kinds.append("IPAdapter")
            elif ct == "RemoveBackground":
                kinds.append("background removal")
        info["kind"] = " + ".join(dict.fromkeys(kinds)) or "txt2img"
        return info

    def on_event(self, kind: str, data: dict, workflows: dict) -> None:
        now = time.time()
        if kind == "status":
            self.queue_remaining = data.get("status", {}).get("exec_info", {}).get("queue_remaining", 0)
        elif kind == "execution_start":
            pid = data.get("prompt_id")
            self.current = {"id": pid, "start": now, "node": None, "step": 0, "max": 0, "nodes_done": 0,
                            "info": self.label_of(workflows.get(pid, {})), "workflow": workflows.get(pid, {})}
        elif kind == "executing" and self.current:
            node = data.get("node")
            if node is None:   # the prompt is finished
                seconds = now - self.current["start"]
                info = self.current["info"]
                self.finished.appendleft((now, seconds, f"{info['kind']} {info['size']} {info['steps'] or ''}".strip(),
                                          info["prompt"][:60]))
                self.current = {}
            else:
                self.current["node"] = self.current["workflow"].get(node, {}).get("class_type", node)
                self.current["step"], self.current["max"] = 0, 0
                self.current["nodes_done"] += 1
        elif kind == "progress" and self.current:
            self.current["step"], self.current["max"] = data.get("value", 0), data.get("max", 0)
        elif kind == "execution_error":
            self.errors.appendleft((now, str(data.get("exception_message", ""))[:200]))
            self.current = {}

    def eta(self) -> dict:
        """Seconds left of the running prompt: the typical time of this kind of prompt (the median of the last ones),
        corrected by the step the sampler is at."""
        if not self.current:
            return {}
        info = self.current["info"]
        key = f"{info['kind']} {info['size']} {info['steps'] or ''}".strip()
        same = [s for _, s, k, _ in self.finished if k == key]
        elapsed = time.time() - self.current["start"]
        out = {"elapsed": elapsed, "key": key}
        cur = self.current
        if cur["max"]:
            out["step_fraction"] = cur["step"] / cur["max"]
        if same:
            typical = statistics.median(same[:8])
            out["typical"] = typical
            out["remaining"] = max(typical - elapsed, 0.0)
            out["percent"] = min(100.0 * elapsed / typical, 99.0) if typical else 0.0
        elif cur["max"] and cur["step"]:
            out["percent"] = 100.0 * cur["step"] / cur["max"]
        return out

    # ---------------------------------------------------------------------------- the files
    def characters(self) -> list[dict]:
        out = []
        if not CHARACTERS.exists():
            return out
        for folder in sorted(CHARACTERS.iterdir()):
            state_path = folder / "frames" / "state.json"
            if not state_path.exists():
                continue
            try:
                frames = json.loads(state_path.read_text(encoding="utf-8")).get("frames", {})
            except (OSError, ValueError):
                continue
            def count(prefix_test):
                return sum(1 for k in frames if prefix_test(k))
            done = {
                "reference": int((folder / "reference_rgba.png").exists()),
                "portrait": int((folder / "portrait" / "portrait.png").exists()),
                "special attack": int((folder / "special_attack" / "special_attack.png").exists()),
                "special moves": count(lambda k: k.startswith("move_")),
                "particle": int((folder / "particles" / "particle.png").exists()),
                "run cycle": count(lambda k: k.startswith("run_")),
                "attacks": count(lambda k: k.split("_")[0] in ("jab", "hook", "low", "high")),
                "poses": count(lambda k: k.split("_")[0] in ("crouch", "block", "jump", "hit")),
                "ragdoll": int((folder / "ragdoll" / "parts" / "manifest.json").exists()),
            }
            total = sum(n for _, n in STAGES)
            have = sum(min(done[s], n) for s, n in STAGES)
            mtime = state_path.stat().st_mtime
            first = min((p.stat().st_mtime for p in (folder / "frames").glob("*.png")), default=mtime)
            active = time.time() - mtime < 20 * 60
            elapsed = max(mtime - first, 1)
            eta = elapsed * (total - have) / have if have and active else None
            out.append({"slug": folder.name, "stages": [{"name": s, "done": min(done[s], n), "total": n} for s, n in STAGES],
                        "done": have, "total": total, "active": active and have < total, "eta": eta,
                        "updated": mtime, "packaged": (folder / "character_package.json").exists()})
        out.sort(key=lambda c: -c["updated"])
        return out[:6]

    def art_progress(self) -> dict | None:
        """art/art_gen.py writes progress.json into its output folder: how many pictures of how many, which one, the time left."""
        if not self.art or not self.art.exists():
            return None
        try:
            p = json.loads(self.art.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        p["age"] = time.time() - p.get("updated", 0)
        return p

    def log_tail(self, lines: int = 14, newest: int = 4) -> list[dict]:
        """The tail of the given log files and of the newest *.log files of the log directory."""
        paths = list(self.logs)
        if self.log_dir and self.log_dir.exists():
            found = sorted(self.log_dir.glob("*.log"), key=lambda q: q.stat().st_mtime, reverse=True)[:newest]
            paths += [q for q in found if q not in paths]
        out = []
        for path in paths:
            try:
                data = path.read_bytes()[-12000:].decode("utf-8", "replace")
                data = data.replace(chr(0), "").replace(chr(13), chr(10))
                tail = [l for l in data.splitlines() if l.strip()][-lines:]
                updated = path.stat().st_mtime
                out.append({"name": path.name, "lines": tail, "updated": updated, "age": time.time() - updated})
            except OSError:
                continue
        return out


def gpu() -> dict:
    try:
        raw = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=4).stdout.strip()
        name, util, used, total, temp, power = [x.strip() for x in raw.splitlines()[0].split(",")]
        return {"name": name, "util": float(util), "used": float(used), "total": float(total), "temp": float(temp),
                "power": float(power) if power.replace(".", "").isdigit() else None}
    except Exception:
        return {}


# ------------------------------------------------------------------------------------------------ ComfyUI listener
async def listen(state: State) -> None:
    workflows: dict = {}
    while True:
        try:
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(f"http://{state.comfy}/ws?clientId={CLIENT_ID}") as ws:
                    state.connected = True
                    async for msg in ws:
                        if msg.type != aiohttp.WSMsgType.TEXT:
                            continue
                        event = json.loads(msg.data)
                        kind, data = event.get("type"), event.get("data", {})
                        if kind in ("execution_start", "status"):
                            try:   # the workflow of the running prompt, to name the nodes
                                async with session.get(f"http://{state.comfy}/queue") as r:
                                    q = await r.json()
                                for item in q.get("queue_running", []):
                                    workflows[item[1]] = item[2]
                            except Exception:
                                pass
                        state.on_event(kind, data, workflows)
        except Exception:
            state.connected = False
            await asyncio.sleep(3)


# ------------------------------------------------------------------------------------------------ web
async def status(request: web.Request) -> web.Response:
    state: State = request.app["state"]
    cur = state.current
    now = time.time()
    body = {
        "now": now, "connected": state.connected, "queue_remaining": state.queue_remaining,
        "current": ({"node": cur.get("node"), "step": cur.get("step"), "max": cur.get("max"), "info": cur.get("info"),
                     **state.eta()} if cur else None),
        "finished": [{"ago": now - t, "seconds": s, "kind": k, "prompt": p} for t, s, k, p in list(state.finished)[:12]],
        "errors": [{"ago": now - t, "text": e} for t, e in state.errors],
        "gpu": await asyncio.get_event_loop().run_in_executor(None, gpu),
        "characters": state.characters(), "logs": state.log_tail(), "art": state.art_progress(),
        "uptime": now - state.started,
    }
    return web.json_response(body)


async def index(request: web.Request) -> web.Response:
    return web.Response(text=(HERE / "dashboard.html").read_text(encoding="utf-8"), content_type="text/html")


async def on_start(app: web.Application) -> None:
    app["listener"] = asyncio.create_task(listen(app["state"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--comfy", default="127.0.0.1:8188")
    parser.add_argument("--log", action="append", default=[], help="a log file to show the tail of (repeatable)")
    parser.add_argument("--log-dir", default=None, help="a directory: the newest *.log files in it are shown")
    parser.add_argument("--art-progress", default=None, help="progress.json of art/art_gen.py")
    args = parser.parse_args()
    app = web.Application()
    app["state"] = State(args.comfy, [Path(p) for p in args.log], Path(args.log_dir) if args.log_dir else None,
                          Path(args.art_progress) if args.art_progress else None)
    app.router.add_get("/", index)
    app.router.add_get("/api/status", status)
    app.on_startup.append(on_start)
    print(f"dashboard: http://{args.host}:{args.port}  (ComfyUI at {args.comfy})", flush=True)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
