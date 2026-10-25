"""The pose studio: a local web editor for the OpenPose base (pose_base.py).

    python pose_studio.py            # then open http://127.0.0.1:8765

Draw and edit skeletons on a canvas, string them into animations, play them, trace over a picture, import skeletons from
pictures, GIFs and videos (every N-th frame, DWPose when cv_models/dwpose has its two models), and export skeleton /
depth PNGs and GIFs. Pure standard library on the server side; the page is pose_studio.html.
"""
import argparse
import io
import json
import mimetypes
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageSequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import body_depth
import pose_base
import pose_detect
import poses

VIDEO = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
MAX_SIDE = 1024


# ---------------------------------------------------------------------------------------------- built-in poses
def builtin() -> dict[str, list]:
    sets = {"бег, 16 кадров": poses.run_poses(8), "бег, 8 кадров": poses.run_poses(4), "бег, 4 кадра": poses.run_poses(2)}
    for name, frames in poses.attack_poses().items():
        sets[name] = frames
    for name, frames in poses.detailed_poses().items():
        sets[f"{name} (подробно)"] = frames
    for name, frames in poses.utility_poses().items():
        sets[name] = frames
    return {k: [{"points": pose_base.complete(f.points), "note": f.text, "bg": None} for f in v] for k, v in sets.items()}


# ---------------------------------------------------------------------------------------------- frames of a file
def _fit(im: Image.Image) -> Image.Image:
    im = im.convert("RGB")
    if max(im.size) > MAX_SIDE:
        k = MAX_SIDE / max(im.size)
        im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    return im


def read_frames(path: Path, step: int, start: int, limit: int):
    """Every `step`-th frame from `start`, at most `limit` of them: (index, PIL image)."""
    suffix = path.suffix.lower()
    out = []
    if suffix in VIDEO:
        import cv2
        cap = cv2.VideoCapture(str(path))
        i = 0
        while len(out) < limit:
            ok, frame = cap.read()
            if not ok:
                break
            if i >= start and (i - start) % step == 0:
                out.append((i, Image.fromarray(frame[:, :, ::-1])))
            i += 1
        cap.release()
    else:
        im = Image.open(path)
        for i, frame in enumerate(ImageSequence.Iterator(im)):
            if i >= start and (i - start) % step == 0:
                out.append((i, frame.copy()))
                if len(out) >= limit:
                    break
    return out


def file_info(path: Path) -> dict:
    suffix = path.suffix.lower()
    if suffix in VIDEO:
        import cv2
        cap = cv2.VideoCapture(str(path))
        info = {"kind": "video", "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), "fps": cap.get(cv2.CAP_PROP_FPS)}
        cap.release()
        return info
    im = Image.open(path)
    n = getattr(im, "n_frames", 1)
    return {"kind": "gif" if n > 1 else "image", "frames": n, "fps": 1000 / max(im.info.get("duration", 100), 1)}


def import_frames(req: dict) -> dict:
    src = pose_base.UPLOADS / Path(req["file"]).name
    step, start, limit = max(int(req.get("step", 1)), 1), max(int(req.get("start", 0)), 0), max(int(req.get("max", 64)), 1)
    detect = bool(req.get("detect")) and pose_detect.available()
    frames, missed = [], 0
    for index, im in read_frames(src, step, start, limit):
        im = _fit(im)
        rel = f"uploads/{src.stem}_f{index:05d}.png"
        im.save(pose_base.ROOT / rel)
        points, found = None, None
        if detect:
            found = pose_detect.detect(im)
            if found:
                points = found
                if req.get("fit", True):
                    points = pose_base.fit_to_canvas(found, bool(req.get("face_right", True)))
                points = pose_base.complete(points)
        if points is None:
            missed += 1
            points = pose_base.complete(poses.side_pose())
        frames.append({"points": points, "note": "", "bg": rel, "detected": bool(found)})
    return {"frames": frames, "missed": missed if detect else None, "detector": pose_detect.available()}


# ---------------------------------------------------------------------------------------------- rendering
def _tuples(points: list) -> list:
    return [None if p is None else (float(p[0]), float(p[1])) for p in points]


def render_png(points: list, kind: str, size: int) -> bytes:
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        path = Path(d, "r.png")
        pts = _tuples(pose_base.complete(points))
        if kind == "depth":
            body_depth.render_body_depth(pts, path, size, 1.0, 0.008)
        else:
            poses.render_skeleton(pts, path, size, 1.0)
        return path.read_bytes()


def export(req: dict) -> dict:
    name = pose_base.safe_name(req["name"])
    folder = pose_base.EXPORTS / name
    folder.mkdir(parents=True, exist_ok=True)
    size = int(req.get("size", 512))
    kinds = req.get("kinds") or ["skeleton", "depth"]
    data = pose_base.load(name)
    duration = max(round(1000 / float(data.get("fps", 8))), 20)
    written = []
    for kind in kinds:
        images = []
        for i, f in enumerate(data["frames"]):
            png = render_png(f["points"], kind, size)
            path = folder / f"{kind}_{i + 1:03d}.png"
            path.write_bytes(png)
            images.append(Image.open(io.BytesIO(png)).convert("RGB"))
            written.append(path)
        if images:
            gif = folder / f"{kind}.gif"
            images[0].save(gif, save_all=True, append_images=images[1:], duration=duration, loop=0)
            written.append(gif)
            cols = min(len(images), 8)
            rows = -(-len(images) // cols)
            cell = min(size, 256)
            sheet = Image.new("RGB", (cols * cell, rows * cell))
            for i, im in enumerate(images):
                sheet.paste(im.resize((cell, cell), Image.LANCZOS), ((i % cols) * cell, (i // cols) * cell))
            sheet_path = folder / f"{kind}_sheet.png"
            sheet.save(sheet_path)
            written.append(sheet_path)
    return {"folder": str(folder), "files": [str(p.relative_to(pose_base.ROOT)).replace("\\", "/") for p in written]}


# ---------------------------------------------------------------------------------------------- server
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, body: bytes, ctype: str = "application/json", code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", code)

    def _body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("Content-Length", 0)))

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
        try:
            if url.path in ("/", "/index.html"):
                self._send((HERE / "pose_studio.html").read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/library":
                self._json({"animations": pose_base.list_animations(), "builtin": list(builtin()),
                            "detector": pose_detect.available()})
            elif url.path == "/api/anim":
                self._json(pose_base.load(q["name"]))
            elif url.path == "/api/builtin":
                self._json({"name": q["name"], "fps": 8, "frames": builtin()[q["name"]]})
            elif url.path.startswith("/files/"):
                rel = urllib.parse.unquote(url.path[len("/files/"):])
                path = (pose_base.ROOT / rel).resolve()
                if pose_base.ROOT.resolve() not in path.parents or not path.is_file():
                    return self._send(b"not found", "text/plain", 404)
                self._send(path.read_bytes(), mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            else:
                self._send(b"not found", "text/plain", 404)
        except Exception as e:   # the page shows the message
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def do_POST(self):
        url = urllib.parse.urlparse(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
        try:
            if url.path == "/api/anim":
                path = pose_base.save(q["name"], json.loads(self._body()))
                self._json({"saved": path.stem})
            elif url.path == "/api/delete":
                pose_base.delete(q["name"])
                self._json({"ok": True})
            elif url.path == "/api/upload":
                pose_base.ensure_dirs()
                path = pose_base.UPLOADS / pose_base.safe_name(Path(urllib.parse.unquote(q["name"])).stem)
                path = path.with_suffix(Path(urllib.parse.unquote(q["name"])).suffix.lower())
                path.write_bytes(self._body())
                self._json({"file": path.name, **file_info(path)})
            elif url.path == "/api/import":
                self._json(import_frames(json.loads(self._body())))
            elif url.path == "/api/render":
                req = json.loads(self._body())
                self._send(render_png(req["points"], req.get("kind", "skeleton"), int(req.get("size", 256))), "image/png")
            elif url.path == "/api/export":
                self._json(export(json.loads(self._body())))
            else:
                self._send(b"not found", "text/plain", 404)
        except Exception as e:
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    pose_base.ensure_dirs()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"pose studio: http://{args.host}:{args.port}  (base: {pose_base.ROOT}; "
          f"detector: {'ready' if pose_detect.available() else 'models missing'})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
