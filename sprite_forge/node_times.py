"""Where the time of one ComfyUI prompt goes: the node that is executing at every moment (the websocket of ComfyUI says which),
for one pose sheet of a character. For the speed study; nothing in the pipeline uses it.

    python node_times.py kirk_sdxl10 [move]       -> a table: node, class, seconds
"""
import asyncio
import json
import sys
import threading
import time
from pathlib import Path

import aiohttp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import comfy
import forge
import poses
import sheets

CLIENT = "node_times"
events: list = []   # (time, node or None)
stop = threading.Event()
names: dict = {}


async def listen() -> None:
    async with aiohttp.ClientSession() as session:
        async with session.ws_connect(f"http://{comfy.COMFY_HOST}/ws?clientId={CLIENT}") as ws:
            while not stop.is_set():
                try:
                    msg = await ws.receive(timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                data = json.loads(msg.data)
                if data.get("type") == "executing":
                    events.append((time.time(), data["data"].get("node")))
                elif data.get("type") == "execution_cached":
                    events.append((time.time(), "cached:" + ",".join(data["data"].get("nodes", []))))


def main() -> None:
    slug = sys.argv[1]
    move = sys.argv[2] if len(sys.argv) > 2 else "hook"
    comfy.CLIENT_ID = CLIENT
    plan = forge.portable(json.loads((forge.CHARACTERS_DIR / slug / "plan.json").read_text(encoding="utf-8")))
    ch = forge.Character(slug, plan)
    plist = poses.attack_poses()[move]
    thread = threading.Thread(target=lambda: asyncio.run(listen()), daemon=True)
    thread.start()
    time.sleep(1)
    for run in (1, 2):   # the second prompt shows what is cached between prompts
        events.clear()
        started = time.time()
        sheets.draw(ch.context, plist, 12345 + run, ch.frames)
        total = time.time() - started
        spent: dict = {}
        for (t0, node), (t1, _) in zip(events, events[1:] + [(time.time(), None)]):
            if node and not node.startswith("cached"):
                spent[node] = spent.get(node, 0) + (t1 - t0)
        print(f"--- run {run}: {total:.1f} s for a sheet of {len(plist)} + the cuts", flush=True)
        for node, s in sorted(spent.items(), key=lambda kv: -kv[1])[:12]:
            print(f"    {s:6.1f} s  node {node}", flush=True)
    stop.set()


if __name__ == "__main__":
    main()
