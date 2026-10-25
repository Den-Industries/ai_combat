"""A rough 3D model of the character as the scaffold of its sprites: what the 2D warp cannot do (an arm behind the body, a turn, ears and a
tail that have no bones) a posed mesh does by itself, a z-buffer decides what is in front.

    front   SDXL draws the character facing the viewer in an A-pose in ITS proportions (poses.PROFILE), the OpenPose skeleton of that pose
            is the control and the reference views go through the IP-Adapter: the skeleton of the picture is known, nothing is detected
    mesh    Hunyuan3D-2 (ComfyUI's own nodes) makes the shape from the front picture; the colours are projected from the same picture
    rig     the keypoints of the front pose, lifted into the mesh (the depth of the body at each joint), are the bones; every vertex is
            weighted to the bones by its distance (the same linear blend skinning as puppet.py, in 3D)
    pose    the model is turned to the side (facing right, the lead limbs toward the camera, as poses.side_pose draws them) and every bone is
            turned onto the direction of the bone of the target pose (poses.py angles), the lengths of the model are kept
    render  orthographic, a z-buffer of points sampled on the surface: the colour (with a soft light), the depth (near = bright, the
            form of the depth ControlNet) and the mask, in a canvas where the hips stand where side_pose puts them

    python model3d.py <slug> [--seed N]     -> characters/<slug>/model3d/{front.png, front_rgba.png, mesh.glb, rig.json, poses/<name>_*.png}
"""
import json
import math
import struct
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import comfy  # noqa: E402
import cutout_rig  # noqa: E402
import pose_pack_import as ppi  # noqa: E402
import poses  # noqa: E402
import sdxl  # noqa: E402

FRONT = (832, 1216)   # a standing figure: SDXL's portrait size (on a square it draws the figure too big and cuts the feet)
MESH_CKPT = "hunyuan3d-dit-v2_fp16.safetensors"
BONES = [("torso", "HIPS", ppi.NECK), ("head", ppi.NECK, "CROWN"),
         ("r_arm", ppi.RSHOULDER, ppi.RELBOW), ("r_fore", ppi.RELBOW, ppi.RWRIST),
         ("l_arm", ppi.LSHOULDER, ppi.LELBOW), ("l_fore", ppi.LELBOW, ppi.LWRIST),
         ("r_thigh", ppi.RHIP, ppi.RKNEE), ("r_shin", ppi.RKNEE, ppi.RANKLE),
         ("l_thigh", ppi.LHIP, ppi.LKNEE), ("l_shin", ppi.LKNEE, ppi.LANKLE)]
PARENT = {"torso": None, "head": "torso", "r_arm": "torso", "l_arm": "torso", "r_thigh": "torso", "l_thigh": "torso",
          "r_fore": "r_arm", "l_fore": "l_arm", "r_shin": "r_thigh", "l_shin": "l_thigh"}


# ------------------------------------------------------------------------------------------------ the front pose
def front_pose() -> list:
    """The 18 keypoints (poses.CANVAS) of the character facing the viewer in an A-pose, in the proportions of poses.PROFILE: the arms 30 degrees
    away from the body and the legs a little apart (every limb clear of the body: the skinning by distance is then unambiguous)."""
    c, P = poses.CANVAS, poses.PROFILE
    hip = np.array([c / 2, c * 0.55])
    up = np.array([0.0, -1.0])
    neck = hip + up * poses.TORSO * P["torso"] * c
    head = neck + up * poses.HEAD_RISE * P["head"] * c
    h = P["head"] * c
    pts = [None] * ppi.BODY_POINTS
    pts[ppi.NECK], pts[ppi.NOSE] = neck, head + np.array([0, 0.01 * h])
    pts[ppi.REYE], pts[ppi.LEYE] = head + np.array([-0.025 * h, -0.005 * h]), head + np.array([0.025 * h, -0.005 * h])
    pts[ppi.REAR], pts[ppi.LEAR] = head + np.array([-0.05 * h, 0]), head + np.array([0.05 * h, 0])
    for side, (s, e, w, hp, k, a) in ((-1, (ppi.RSHOULDER, ppi.RELBOW, ppi.RWRIST, ppi.RHIP, ppi.RKNEE, ppi.RANKLE)),
                                      (1, (ppi.LSHOULDER, ppi.LELBOW, ppi.LWRIST, ppi.LHIP, ppi.LKNEE, ppi.LANKLE))):
        pts[s] = neck + np.array([side * 0.075 * P["width"] * c, 0.01 * c])
        arm = np.array([side * math.sin(math.radians(45)), math.cos(math.radians(45))])   # the hands well clear of the hips: a mesh fuses what touches
        pts[e] = pts[s] + arm * poses.UPPER_ARM * P["arms"] * c
        pts[w] = pts[e] + arm * poses.FOREARM * P["arms"] * c
        pts[hp] = hip + np.array([side * 0.05 * P["width"] * c, 0])
        leg = np.array([side * math.sin(math.radians(9)), math.cos(math.radians(9))])
        pts[k] = pts[hp] + leg * poses.THIGH * P["legs"] * c
        pts[a] = pts[k] + leg * poses.SHIN * P["legs"] * c
    # the whole figure in the picture: from the feet to the top of the head with room above it for ears, hair or a hat (as much again as
    # the head is high), scaled down about the feet when the build is taller than the picture
    feet = max(pts[ppi.RANKLE][1], pts[ppi.LANKLE][1])
    top = head[1] - poses.HEAD_RISE * h * 3.0
    k = min(1.0, c * 0.82 / (feet - top))
    base = np.array([c / 2, feet])
    pts = [None if p is None else base + (np.array(p) - base) * k for p in pts]
    xs = [p[0] for p in pts if p is not None]
    dy = c * 0.90 - max(pts[ppi.RANKLE][1], pts[ppi.LANKLE][1])   # room below the feet: a figure drawn a little low keeps its shoes
    dx = c / 2 - (min(xs) + max(xs)) / 2
    return [None if p is None else (float(p[0] + dx), float(p[1] + dy)) for p in pts]


FRONT_CONTROL = dict(pose=1.0, depth=0.5, depth_end=0.6, ip=None, ip_type="linear", mannequin=0.0)   # mannequin: the denoise of the
# img2img from a gray mannequin in the A-pose (0: none); front_lab.py tries others   # front_lab.py tries others


def draw_front(ch, seed: int, out: Path, **override) -> Path:
    """The character facing the viewer in the front pose (SDXL: OpenPose of the pose, the reference views through the IP-Adapter), cut out."""
    points = front_pose()
    w, h = FRONT
    big = poses.render_skeleton(points, out / "_front_skeleton.png", h)   # the square canvas of the pose at the height of the picture, cropped
    left = (h - w) // 2
    Image.open(big).crop((left, 0, left + w, h)).save(big)
    skeleton = big
    import body_depth   # the body of the A-pose in the character's proportions: the arms must be out and the head its own size (the skeleton
    depth = body_depth.render_body_depth(points, out / "_front_depth.png", h, 1.0, 0.01)   # alone lost to the photos: hands on the chest, a bobblehead)
    Image.open(depth).crop((left, 0, left + w, h)).save(depth)
    points = [None if q is None else (q[0] * h / poses.CANVAS - left, q[1] * h / poses.CANVAS) for q in points]   # pixels of the picture
    # a creature reads as a solid toy (as a "game character model" it came out a flat white drawing); a person as a game model (as a toy it
    # came out a bobblehead)
    creature = bool(ch.plan.get("nonhuman"))
    import sheet_prompts
    colours = sheet_prompts.positive(ch.colour_contract)   # the colours of the character in words (a Pikachu came out white without them)
    if creature:   # a creature: a solid toy (the wording that gave the best Pikachu; "Pixar" and "game model" gave flat drawings)
        prompt = (f"{ch.context.identity} {colours} A 3D rendered toy figure of the character standing facing the viewer, a front view, the arms "
                  f"held a little away from the body, the legs apart, full body from head to toe, the whole body visible and centred, smooth rounded "
                  f"volumetric forms, soft studio lighting with gentle shadows, a clean 3d character model render, plain flat light gray background.")
    else:          # a person: a realistic adult (a "3D character" alone is drawn as a big-headed doll)
        prompt = (f"{ch.context.identity} {colours} A realistic 3D render of the character as a full-size adult with realistic body proportions, "
                  f"the head about one eighth of the height, standing facing the viewer, a front view, the arms held a little away from the body, "
                  f"the legs apart, full body from head to toe, the whole body visible and centred, soft studio lighting, a clean 3d character "
                  f"model render, plain flat light gray background.")
    import sheets
    photos = [sheets.square(Path(x), out / f"_photo_{i}.png") for i, x in enumerate(ch.plan.get("photos", [])[:3]) if Path(x).exists()]
    o = {**FRONT_CONTROL, **override}
    init = None
    if o["mannequin"] and not creature:   # the composition fixed by a picture, not only a skeleton: the photos pulled their own pose in
        body = np.array(Image.open(depth).convert("L")).astype(np.float32)   # (hands on the chest, no hands at all)
        gray = np.where(body > 20, 70 + body * 0.55, 205.0)
        Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8)).convert("RGB").save(out / "_front_mannequin.png")
        init = out / "_front_mannequin.png"
        prompt += " Both arms held out away from the body and both hands open and clearly visible, nothing held in the hands."
    raw = sdxl.render(prompt, seed, out / "front_raw.png", w, h, references=photos or ch.views(), init_image=init,
                      denoise=o["mannequin"] or 1.0,
                      ref_weight=o["ip"] if o["ip"] is not None else (0.6 if creature else 0.55), ip_type=o["ip_type"],
                      controls=[(skeleton, sdxl.OPENPOSE, o["pose"])] + ([] if creature else [(depth, sdxl.DEPTH, o["depth"], o["depth_end"])]),
                      steps=28,   # the human body depth draws a ghost outline around a creature's own shape
                      extra_negative="flat, 2d, pixel art, cel shading, thick outlines, line art, drawing, sketch, side view, profile, turned away, "
                                     "back view, " + ("" if creature else "bobblehead, chibi, oversized head, child, cartoon proportions, ") + "(three arms:1.4), (extra arms:1.4), (extra legs:1.4), multiple characters")
    comfy.remove_background(raw, out / "front_rgba.png")
    (out / "front_pose.json").write_text(json.dumps(points), encoding="utf-8")
    return out / "front_rgba.png"


# ------------------------------------------------------------------------------------------------ the mesh
def mesh_workflow(image_name: str, seed: int, steps: int = 30, cfg: float = 6.0, octree: int = 384) -> dict:
    return {
        "ckpt": {"class_type": "ImageOnlyCheckpointLoader", "inputs": {"ckpt_name": MESH_CKPT}},
        "ms": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["ckpt", 0], "shift": 1.0}},
        "img": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "cv": {"class_type": "CLIPVisionEncode", "inputs": {"clip_vision": ["ckpt", 1], "image": ["img", 0], "crop": "center"}},
        "cond": {"class_type": "Hunyuan3Dv2Conditioning", "inputs": {"clip_vision_output": ["cv", 0]}},
        "lat": {"class_type": "EmptyLatentHunyuan3Dv2", "inputs": {"resolution": 3072, "batch_size": 1}},
        "ks": {"class_type": "KSampler", "inputs": {"model": ["ms", 0], "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "euler",
                                                     "scheduler": "normal", "positive": ["cond", 0], "negative": ["cond", 1],
                                                     "latent_image": ["lat", 0], "denoise": 1.0}},
        "dec": {"class_type": "VAEDecodeHunyuan3D", "inputs": {"samples": ["ks", 0], "vae": ["ckpt", 2], "num_chunks": 8000,
                                                               "octree_resolution": octree}},
        "mesh": {"class_type": "VoxelToMesh", "inputs": {"voxel": ["dec", 0], "algorithm": "surface net", "threshold": 0.6}},
        "save": {"class_type": "SaveGLB", "inputs": {"mesh": ["mesh", 0], "filename_prefix": "3d/sprite_forge"}},
    }


def square_on_white(rgba: Path, out: Path, side: int = 1024, border: float = 0.12) -> Path:
    """The figure centred on a white square with a margin (what the image-to-3D model is trained on)."""
    im = Image.open(rgba).convert("RGBA")
    im = im.crop(im.getchannel("A").point(lambda v: 255 if v > 20 else 0).getbbox())
    k = side * (1 - 2 * border) / max(im.size)
    im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
    canvas = Image.new("RGBA", (side, side), (255, 255, 255, 255))
    canvas.alpha_composite(im, ((side - im.width) // 2, (side - im.height) // 2))
    canvas.convert("RGB").save(out)
    return out


def make_mesh(front_rgba: Path, out: Path, seed: int) -> Path:
    square = square_on_white(front_rgba, out.parent / "front_square.png")
    entry = comfy.wait_for_result(comfy.queue_prompt(mesh_workflow(comfy.upload_image(square), seed)), timeout=1800)
    files = [f for v in entry["outputs"].get("save", {}).values() if isinstance(v, list) for f in v
             if isinstance(f, dict) and str(f.get("filename", "")).endswith(".glb")]
    if not files:
        raise RuntimeError(f"no glb in the outputs: {entry['outputs']}")
    f = files[0]
    params = urllib.parse.urlencode({"filename": f["filename"], "subfolder": f.get("subfolder", ""), "type": f.get("type", "output")})
    with urllib.request.urlopen(f"http://{comfy.COMFY_HOST}/view?{params}") as resp:
        out.write_bytes(resp.read())
    return out


def read_glb(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(vertices (n, 3), faces (m, 3)) of the first primitive of a binary glTF."""
    data = path.read_bytes()
    pos = 12
    doc, binary = None, b""
    while pos < len(data):
        length, kind = struct.unpack_from("<II", data, pos)
        chunk = data[pos + 8:pos + 8 + length]
        if kind == 0x4E4F534A:
            doc = json.loads(chunk)
        elif kind == 0x004E4942:
            binary = chunk
        pos += 8 + length
    prim = doc["meshes"][0]["primitives"][0]

    def accessor(i):
        a = doc["accessors"][i]
        view = doc["bufferViews"][a["bufferView"]]
        dtype = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[a["componentType"]]
        width = {"SCALAR": 1, "VEC3": 3, "VEC2": 2, "VEC4": 4}[a["type"]]
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(binary, dtype, a["count"] * width, start).reshape(a["count"], width) if width > 1 else \
            np.frombuffer(binary, dtype, a["count"], start)
    vertices = accessor(prim["attributes"]["POSITION"]).astype(np.float64)
    faces = accessor(prim["indices"]).astype(np.int64).reshape(-1, 3) if "indices" in prim else np.arange(len(vertices)).reshape(-1, 3)
    return vertices, faces


def simplify(vertices: np.ndarray, faces: np.ndarray, cells: int = 160) -> tuple[np.ndarray, np.ndarray]:
    """Vertex clustering on a grid of `cells` along the longest side: a mesh light enough to pose and render in numpy."""
    lo, hi = vertices.min(0), vertices.max(0)
    q = np.floor((vertices - lo) / (hi - lo).max() * (cells - 1e-6)).astype(np.int64)
    key = (q[:, 0] * cells + q[:, 1]) * cells + q[:, 2]
    uniq, inverse = np.unique(key, return_inverse=True)
    counts = np.bincount(inverse)
    merged = np.stack([np.bincount(inverse, vertices[:, i]) / counts for i in range(3)], axis=1)
    f = inverse[faces]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    return merged, f


def smooth(vertices: np.ndarray, faces: np.ndarray, iterations: int = 12, lam: float = 0.5, mu: float = -0.53) -> np.ndarray:
    """Taubin smoothing: the stair steps of the voxel surface and of the clustering go, the volume stays (a plain Laplacian shrinks it)."""
    from scipy.sparse import coo_matrix, diags
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 0]], faces[:, [1, 2]], faces[:, [2, 1]], faces[:, [2, 0]], faces[:, [0, 2]]])
    a = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(vertices), len(vertices))).tocsr()
    a.data[:] = 1.0
    deg = np.asarray(a.sum(1)).ravel()
    avg = diags(1.0 / np.maximum(deg, 1)) @ a
    v = vertices.copy()
    for _ in range(iterations):
        v = v + lam * (avg @ v - v)
        v = v + mu * (avg @ v - v)
    return v


# ------------------------------------------------------------------------------------------------ placing the mesh on the picture
def _silhouette(vertices, faces, axes, flip, size) -> np.ndarray:
    xy = vertices[:, axes] * np.array([1, -1]) * np.array(flip)
    lo, hi = xy.min(0), xy.max(0)
    k = (size - 1) / (hi - lo).max()
    p = (xy - lo) * k
    img = np.zeros((size, size), bool)
    sample = _surface_points(p, faces, 2.0)
    ij = np.clip(np.round(sample).astype(int), 0, size - 1)
    img[ij[:, 1], ij[:, 0]] = True
    return ndimage.binary_fill_holes(ndimage.binary_closing(img, iterations=2))


def _bbox_norm(mask: np.ndarray, size: int = 128) -> np.ndarray:
    ys, xs = np.where(mask)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    n = max(crop.shape)
    canvas = np.zeros((n, n), bool)
    canvas[(n - crop.shape[0]) // 2:(n - crop.shape[0]) // 2 + crop.shape[0], (n - crop.shape[1]) // 2:(n - crop.shape[1]) // 2 + crop.shape[1]] = crop
    return np.array(Image.fromarray(canvas.astype(np.uint8) * 255).resize((size, size))) > 127


def align_to_front(vertices: np.ndarray, faces: np.ndarray, front_alpha: np.ndarray) -> np.ndarray:
    """The mesh in the pixel frame of the front picture: x right, y DOWN, z TOWARD the viewer, in pixels, scaled and moved onto the figure's
    bounding box."""
    target = _bbox_norm(front_alpha)
    # Hunyuan3D writes the glTF convention: +Y up, the input view (the face) toward +Z. A silhouette cannot tell the front from the back (they
    # are mirror images), so the axes are taken as written and the silhouette only reports how well the mesh covers the picture.
    v = vertices * np.array([1.0, -1.0, 1.0])
    sil = _silhouette(v, faces, [0, 1], (1, -1), 128)
    t = _bbox_norm(sil)
    best = (float((t & target).sum() / max((t | target).sum(), 1)), v)
    v = best[1]
    ys, xs = np.where(front_alpha)
    k = (ys.max() - ys.min()) / (v[:, 1].max() - v[:, 1].min())
    v = v * k
    v[:, 0] += (xs.min() + xs.max()) / 2 - (v[:, 0].min() + v[:, 0].max()) / 2
    v[:, 1] += ys.min() - v[:, 1].min()
    v[:, 2] -= (v[:, 2].min() + v[:, 2].max()) / 2
    print(f"  mesh aligned to the front picture (silhouette overlap {best[0]:.2f})", flush=True)
    return v


def _sampler(im: Image.Image):
    """(colour of the figure at x, y; mask): the nearest pixel inside the figure, the outline along its edge left out."""
    rgba = np.array(im.convert("RGBA"))
    solid = rgba[..., 3] > 128
    inner = ndimage.binary_erosion(solid, iterations=max(2, rgba.shape[0] // 100))
    solid_in = inner if inner.sum() > solid.sum() * 0.5 else solid
    _, (iy, ix) = ndimage.distance_transform_edt(~solid_in, return_indices=True)

    def sample(x, y):
        x = np.clip(np.round(x).astype(int), 0, rgba.shape[1] - 1)
        y = np.clip(np.round(y).astype(int), 0, rgba.shape[0] - 1)
        return rgba[iy[y, x], ix[y, x], :3].astype(np.float32) / 255
    return sample, solid


def vertex_colours(v: np.ndarray, faces: np.ndarray, front: Image.Image, parts: np.ndarray | None = None,
                   joints: dict | None = None) -> np.ndarray:
    """The colours of the model from its front picture. Only the vertices the picture really SHOWS take its colour: the front-most at their
    pixel and facing the viewer (a side seen edge-on would smear the mouth or an outline around the head); every other vertex (the sides,
    the back) takes the colour of the nearest shown vertex along the surface (the back of a yellow mouse is yellow, not the colour of its mouth)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    rgba = np.array(front.convert("RGBA"))
    sample_front, solid = _sampler(front)
    x = np.clip(np.round(v[:, 0]).astype(int), 0, rgba.shape[1] - 1)
    y = np.clip(np.round(v[:, 1]).astype(int), 0, rgba.shape[0] - 1)
    seen_colour = sample_front(v[:, 0], v[:, 1])
    cell = 6   # the front z-buffer, on a grid coarse enough for every cell to hold vertices
    gx, gy = x // cell, y // cell
    top = np.full((rgba.shape[0] // cell + 1, rgba.shape[1] // cell + 1), -np.inf)
    np.maximum.at(top, (gy, gx), v[:, 2])
    height = v[:, 1].max() - v[:, 1].min()
    shown = (v[:, 2] >= top[gy, gx] - 0.02 * height) & (vertex_normals(v, faces)[:, 2] > 0.7)
    if shown.sum() < 10:
        return seen_colour
    if parts is not None:   # the sides and the back of a part of the body take its main colour (the median of what the picture shows of it):
        out = seen_colour.copy()   # a yellow head stays yellow behind the cheek, a blue sleeve blue behind the cuff
        head = [name for name, *_ in BONES].index("head")
        for part in np.unique(parts):
            on = parts == part
            known = on & shown
            if part == head and joints is not None:   # the back of a head is what its top is (hair, a hat, a helmet, fur; a bald head is
                eyes = (joints[ppi.REYE][1] + joints[ppi.LEYE][1]) / 2   # skin): never the face, the nearest shown point above the eyes
                crown = np.where(known & (v[:, 1] < eyes))[0]
                if len(crown) >= 5:
                    _, nearest = cKDTree(v[crown]).query(v[on & ~shown])
                    out[on & ~shown] = seen_colour[crown[nearest]]
                    continue
            pool = np.where(known)[0] if known.sum() >= 5 else np.where(shown)[0]   # the nearest colour the picture shows of the same part:
            _, nearest = cKDTree(v[pool]).query(v[on & ~shown])                     # the back of a sleeve is the sleeve, not a mix of it and the hand
            out[on & ~shown] = seen_colour[pool[nearest]]
        return out
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    w = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) + 1e-6
    graph = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(v), len(v))).tocsr()
    _, _, sources = dijkstra(graph, directed=False, indices=np.where(shown)[0], min_only=True, return_predecessors=True)
    src = np.where(sources >= 0, sources, np.arange(len(v)))
    return seen_colour[src]


# ------------------------------------------------------------------------------------------------ the rig
def _joint(points: dict, j):
    if j == "HIPS":
        return (points[ppi.RHIP] + points[ppi.LHIP]) / 2
    if j == "CROWN":   # the top of the skull: the neck to the middle of the eyes, and as far again past it
        mid = (points[ppi.REYE] + points[ppi.LEYE]) / 2
        return points[ppi.NECK] + 2.2 * (mid - points[ppi.NECK])
    return points[j]


def detect_front_joints(front_rgba: Path, assumed: list, scale: float, min_score: float = 0.2) -> list:
    """The joints of the figure on the front picture (pixels), found by DWPose on the box of the figure (its person detector does not see a
    creature, the pose model does: a mouse, a robot or a gorilla has its shoulders, hips and knees found); a joint it is not sure of is the
    joint of the pose the picture was drawn on (`assumed`, canvas units)."""
    import pose_detect
    im = Image.open(front_rgba).convert("RGBA")
    out = [None if p is None else (p[0] * scale, p[1] * scale) for p in assumed]
    if not pose_detect.available():
        print("  DWPose is not installed: the joints of the drawn pose are assumed", flush=True)
        return out
    box = np.array(im.getchannel("A").point(lambda a: 255 if a > 128 else 0).getbbox(), np.float32)
    white = Image.new("RGBA", im.size, (255, 255, 255, 255))
    white.alpha_composite(im)
    pts, scores = pose_detect.pose_on_box(np.array(white.convert("RGB"))[:, :, ::-1].copy(), box)
    found = 0
    for coco, op in pose_detect.COCO_TO_OPENPOSE.items():
        if scores[coco] >= min_score:
            out[op] = (float(pts[coco][0]), float(pts[coco][1]))
            found += 1
    pairs = [(ppi.RSHOULDER, ppi.LSHOULDER), (ppi.RELBOW, ppi.LELBOW), (ppi.RWRIST, ppi.LWRIST), (ppi.RHIP, ppi.LHIP), (ppi.RKNEE, ppi.LKNEE),
             (ppi.RANKLE, ppi.LANKLE), (ppi.REYE, ppi.LEYE), (ppi.REAR, ppi.LEAR)]
    if sum(out[r][0] - out[l][0] for r, l in pairs) > 0:   # the picture faces the viewer: the right side of the figure is on the LEFT of the picture
        for r, l in pairs:
            out[r], out[l] = out[l], out[r]
    out[ppi.NECK] = ((out[ppi.RSHOULDER][0] + out[ppi.LSHOULDER][0]) / 2, (out[ppi.RSHOULDER][1] + out[ppi.LSHOULDER][1]) / 2)
    print(f"  joints found on the front picture: {found} of 17", flush=True)
    return out


def lift_joints(points2d: list, v: np.ndarray, scale: float) -> dict:
    """The joints of the front pose (canvas units, `scale` px per unit) in 3D: z is the middle of the body's depth around the joint."""
    joints = {}
    for i, p in enumerate(points2d):
        if p is None:
            continue
        x, y = p[0] * scale, p[1] * scale
        r = max(v[:, 1].max() - v[:, 1].min(), 1) * 0.03
        near = np.hypot(v[:, 0] - x, v[:, 1] - y) < r
        z = (v[near, 2].min() + v[near, 2].max()) / 2 if near.sum() >= 3 else 0.0
        joints[i] = np.array([x, y, z])
    return joints


def _bone_distance(v: np.ndarray, joints: dict) -> np.ndarray:
    """(bones, vertices): the straight distance of every vertex to every bone segment; a limb is farther from what lies before its first
    joint (a tail behind the hips, a cape behind the shoulders belong to the body, not to the limb)."""
    seg = np.array([[*_joint(joints, a), *_joint(joints, b)] for _, a, b in BONES])
    a, b = seg[:, None, :3], seg[:, None, 3:]
    ab = b - a
    raw = ((v[None] - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-9)
    t = np.clip(raw, 0, 1)
    d = np.linalg.norm(v[None] - (a + t[..., None] * ab), axis=-1)
    length = np.linalg.norm(ab[:, 0], axis=-1)
    limb = np.array([name not in ("torso", "head") for name, *_ in BONES])[:, None]
    d = d + limb * np.maximum(-raw, 0) * length[:, None] * 2.0
    # the front A-pose is ours: an arm hangs OUTSIDE its shoulder and a leg grows BELOW its hip. What lies between the shoulders (the chest,
    # the back) is never an arm, what lies above the hips never a leg, however near the axis of the arm or the leg it is (the chest of a
    # broad body is nearer the axis of the upper arm than the axis of the torso, and the arm dragged it along)
    span = abs(joints[ppi.LSHOULDER][0] - joints[ppi.RSHOULDER][0])
    far = 10.0 * length.max()
    for i, (name, *_) in enumerate(BONES):
        if name in ("r_arm", "r_fore"):
            d[i] = np.where(v[:, 0] > joints[ppi.RSHOULDER][0] + 0.1 * span, d[i] + far, d[i])
        elif name in ("l_arm", "l_fore"):
            d[i] = np.where(v[:, 0] < joints[ppi.LSHOULDER][0] - 0.1 * span, d[i] + far, d[i])
        elif name in ("r_thigh", "r_shin", "l_thigh", "l_shin"):
            hip = joints[ppi.RHIP] if name.startswith("r") else joints[ppi.LHIP]
            d[i] = np.where(v[:, 1] < hip[1] - 0.05 * length.mean(), d[i] + far, d[i])
    return d, length


def skin_weights(v: np.ndarray, joints: dict, faces: np.ndarray | None = None, falloff: float = 8.0) -> np.ndarray:
    """(bones, vertices): the pull of every bone on every vertex. With the faces the distance is measured ALONG THE SURFACE from the part of
    the body around each bone (a geodesic binding, as the automatic riggers do): a tail that hangs beside a hand belongs to the back it grows
    from, an ear to the head, whatever is nearer through the air."""
    d, length = _bone_distance(v, joints)
    straight = d.copy()
    if faces is not None:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
        e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        w = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) + 1e-6
        graph = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(v), len(v))).tocsr()
        nearest = d.argmin(0)
        geo = np.empty_like(d)
        for i in range(len(BONES)):
            own = np.where(nearest == i)[0]
            if len(own) == 0:
                geo[i] = d[i]
                continue
            seeds = own[d[i, own] <= np.percentile(d[i, own], 30)]   # the body right around the bone
            dist = dijkstra(graph, indices=seeds, min_only=True)
            geo[i] = np.where(np.isfinite(dist), dist + np.percentile(d[i, own], 30), d[i] * 3)
        d = geo + np.where(straight > 5.0 * length.max(), 10.0 * length.max(), 0.0)   # what the A-pose rules out stays ruled out
    # a limb is as thick as the part of the body around it: what lies far beyond that thickness (a tail, wings, a cape fused to a hand) is
    # the body's, not the limb's
    nearest = straight.argmin(0)
    for i, (name, *_) in enumerate(BONES):
        if name in ("torso", "head") or not (nearest == i).any():
            continue
        thick = np.percentile(straight[i, nearest == i], 20)   # the flesh right on the bone, not what hangs from it
        d[i] = d[i] * (1 + np.maximum(straight[i] / max(thick, 1e-6) - 3.0, 0) ** 2)
    w = 1.0 / (d / length.mean() + 0.02) ** falloff
    return w / w.sum(0, keepdims=True)


# ------------------------------------------------------------------------------------------------ posing
def _rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest rotation taking the direction a onto the direction b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if c < -0.9999:   # opposite: half a turn about any axis square to a
        axis = np.cross(a, [1, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


SIDE = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)   # the model turned to face RIGHT: its front (+z) becomes +x, its right side (-x) faces the camera (+z)


def pose_model(v: np.ndarray, joints: dict, weights: np.ndarray, target: list) -> tuple[np.ndarray, dict]:
    """The model (front frame) turned to the side and bent into the side-view pose `target` (18 keypoints, canvas units, y down). Every bone
    keeps its length and takes the direction of its bone in the target; the bones hang from their parents (forward kinematics from the hips).
    Returns the posed vertices (side frame, y down, z toward the camera) and the posed joints."""
    rest = {i: SIDE @ p for i, p in joints.items()}
    vs = v @ SIDE.T
    tgt = {i: np.array([p[0], p[1], 0.0]) for i, p in enumerate(target) if p is not None}
    rot, start, end_of = {}, {}, {}
    # the torso first: its turn carries the shoulders and the hips (their sideways offsets stay)
    hips_r = _joint(rest, "HIPS")
    R_t = _rotation(rest[ppi.NECK] - hips_r, tgt[ppi.NECK] - _joint(tgt, "HIPS"))
    hips_t = hips_r.copy()
    posed = {"HIPS": hips_t}
    for name, a, b in BONES:
        if name == "torso":
            rot[name], start[name] = R_t, hips_t
            posed[ppi.NECK] = hips_t + R_t @ (rest[ppi.NECK] - hips_r)
            for j in (ppi.RSHOULDER, ppi.LSHOULDER, ppi.RHIP, ppi.LHIP):
                anchor = ppi.NECK if j in (ppi.RSHOULDER, ppi.LSHOULDER) else "HIPS"
                base_r = rest[anchor] if anchor != "HIPS" else hips_r
                posed[j] = posed[anchor] + R_t @ (rest[j] - base_r)
            continue
        if name == "head":
            # the head of the model is upright in the stance; side_pose leans it (the head of a person sits in front of the neck), so the
            # head turns by how much the target's head differs from the stance's
            head_r = _joint(rest, "CROWN") - rest[ppi.NECK]
            stance = poses.side_pose(**poses.STANCE)
            up = lambda q: np.array([(q[ppi.REYE][0] + q[ppi.REAR][0]) / 2 - q[ppi.NECK][0], (q[ppi.REYE][1] + q[ppi.REAR][1]) / 2 - q[ppi.NECK][1]])
            turn = math.atan2(*up(target)[::-1]) - math.atan2(*up(stance)[::-1])
            c_, s_ = math.cos(turn), math.sin(turn)
            R_h = np.array([[c_, -s_, 0], [s_, c_, 0], [0, 0, 1]])
            upright = np.array([0.0, -np.linalg.norm(head_r), 0.0])
            R_h = R_h @ _rotation(head_r, upright)
            rot[name], start[name] = R_h, posed[ppi.NECK]
            posed["CROWN"] = posed[ppi.NECK] + R_h @ head_r
            continue
        d_rest = rest[b] - rest[a]
        d_tgt = tgt[b] - tgt[a]
        R = _rotation(d_rest, d_tgt)
        rot[name], start[name] = R, posed[a]
        posed[b] = posed[a] + R @ d_rest
    out = np.zeros_like(vs)
    for i, (name, a, b) in enumerate(BONES):
        origin_r = hips_r if name == "torso" else (rest[ppi.NECK] if name == "head" else rest[a])
        out += weights[i][:, None] * ((vs - origin_r) @ rot[name].T + start[name])
    return out, posed


# ------------------------------------------------------------------------------------------------ rendering
def _surface_points(p: np.ndarray, faces: np.ndarray, density: float, extra: np.ndarray | None = None):
    """Points on every triangle (barycentric grid dense enough for `density` points per pixel of its longest edge); with `extra`
    (per-vertex values) also the interpolated values."""
    tri = p[faces]
    edge = np.max(np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=-1), axis=1)
    n = np.clip(np.ceil(edge * density), 1, 40).astype(int)
    out, vals = [], []
    for k in np.unique(n):
        sel = np.where(n == k)[0]
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        keep = (i + j) <= k
        b1, b2 = i[keep] / k, j[keep] / k
        b0 = 1 - b1 - b2
        bary = np.stack([b0, b1, b2], 1)   # (s, 3)
        out.append(np.einsum("sk,fkd->fsd", bary, tri[sel]).reshape(-1, p.shape[1]))
        if extra is not None:
            vals.append(np.einsum("sk,fkd->fsd", bary, extra[faces[sel]]).reshape(-1, extra.shape[1]))
    pts = np.concatenate(out)
    return (pts, np.concatenate(vals)) if extra is not None else pts


def vertex_normals(v: np.ndarray, faces: np.ndarray) -> np.ndarray:
    fn = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, faces[:, k], fn)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    if ((v - v.mean(0)) * n).sum() < 0:   # a mirrored mesh (y flipped to point down) winds its faces the other way: the normals point out
        n = -n
    return n


def render(v: np.ndarray, faces: np.ndarray, colours: np.ndarray, size: int, frame: tuple, supersample: int = 2) -> dict:
    """Orthographic render looking down -z (z toward the camera), `frame` = (scale, dx, dy) from the posed space to the image. Returns the
    colour picture (RGBA), the depth picture (near bright, the body between 255 and 60, black empty) and the mask. Drawn `supersample`
    times larger and scaled down: smooth edges, no staircase."""
    if supersample > 1:
        big = render(v, faces, colours, size * supersample, (frame[0] * supersample, frame[1] * supersample, frame[2] * supersample), 1)
        colour = big["colour"].resize((size, size), Image.LANCZOS)
        depth = big["depth"].resize((size, size), Image.LANCZOS)
        return {"colour": colour, "depth": depth, "mask": np.array(colour.getchannel("A")) > 127}
    s, dx, dy = frame
    p = np.stack([v[:, 0] * s + dx, v[:, 1] * s + dy, v[:, 2] * s], 1)
    normals = vertex_normals(v, faces)
    # a studio light: a key from the front, above and to the right, a soft fill from the left, a rim along the contour (the form reads, the
    # colours stay close to the picture's)
    key, fill = np.array([0.45, -0.6, 0.66]), np.array([-0.7, -0.1, 0.7])
    key, fill = key / np.linalg.norm(key), fill / np.linalg.norm(fill)
    rim = (1 - np.abs(normals[:, 2])) ** 3
    shade = 0.5 + 0.42 * np.abs(normals @ key) + 0.15 * np.abs(normals @ fill) + 0.18 * rim   # both sides of a face lit alike: an inner face seen through a gap is not a dark hole
    values = np.concatenate([colours * shade[:, None], np.ones((len(v), 1))], 1)
    pts, vals = _surface_points(p, faces, 1.6, values)
    ix, iy = np.round(pts[:, 0]).astype(int), np.round(pts[:, 1]).astype(int)
    ok = (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size)
    ix, iy, z, vals = ix[ok], iy[ok], pts[ok, 2], vals[ok]
    order = np.argsort(z)                       # far first: the near point written last wins
    flat = iy[order] * size + ix[order]
    colour = np.zeros((size * size, 3), np.float32)
    depth = np.full(size * size, -np.inf, np.float32)
    colour[flat] = vals[order, :3]
    depth[flat] = z[order]
    colour, depth = colour.reshape(size, size, 3), depth.reshape(size, size)
    mask = np.isfinite(depth)
    mask = ndimage.binary_fill_holes(ndimage.binary_closing(mask, iterations=1))
    filled = np.isfinite(depth)
    if filled.any():   # pinholes between the points, and everything outside the figure: the nearest written pixel (no dark fringe when scaled down)
        _, (yy, xx) = ndimage.distance_transform_edt(~filled, return_indices=True)
        colour, depth = colour[yy, xx], depth[yy, xx]
    zmin, zmax = depth[mask].min(), depth[mask].max()
    d8 = np.where(mask, 60 + 195 * (depth - zmin) / max(zmax - zmin, 1e-6), 0)
    rgba = np.concatenate([np.clip(colour * 255, 0, 255), mask[..., None] * 255.0], 2).astype(np.uint8)
    return {"colour": Image.fromarray(rgba, "RGBA"), "depth": Image.fromarray(ndimage.gaussian_filter(d8, 1.0).astype(np.uint8)).convert("RGB"),
            "mask": mask}


STRETCH = 4.0   # only a real membrane (a hand fused to a hip) stretches this much once the bones own their own flesh


class Model:
    """A character's rigged model: made once (front, mesh, rig), posed and rendered for any keypoints of poses.py."""

    def __init__(self, folder: Path):
        rig = json.loads((folder / "rig.json").read_text(encoding="utf-8"))
        self.v, self.faces = np.array(rig["vertices"]), np.array(rig["faces"])
        self.colours = np.array(rig["colours"], np.float32)
        self.joints = {int(k): np.array(p) for k, p in rig["joints"].items()}
        self.weights = skin_weights(self.v, self.joints, self.faces)
        rest, _ = pose_model(self.v, self.joints, self.weights, poses.side_pose(**poses.STANCE))
        self.rest_height = rest[:, 1].max() - rest[:, 1].min()

    def frame_for(self, target: list, size: int) -> tuple:
        """Scale: the model as tall in the stance as side_pose's stance (canvas -> size); the posed hips go where the target's hips are."""
        s = poses.STANDING_HEIGHT * size / self.rest_height
        return s

    def render_pose(self, target: list, size: int, clay: bool = False) -> dict:
        """`clay`: the model in one light gray (its form only, the colours left to the IP-Adapter)."""
        posed, joints = pose_model(self.v, self.joints, self.weights, target)
        s = self.frame_for(target, size)
        k = size / poses.CANVAS
        hips_t = _joint({i: np.array(p) for i, p in enumerate(target) if p is not None}, "HIPS")
        # the model stands where the pose stands: its lowest point on the lowest foot of the pose (its legs are its own length, the hips of
        # the skeleton would put the feet below the cell), x by the hips; a figure larger than the cell is scaled down about the feet
        ground = max(target[ppi.RANKLE][1], target[ppi.LANKLE][1]) * k + 0.015 * size
        dx = hips_t[0] * k - joints["HIPS"][0] * s
        dy = ground - posed[:, 1].max() * s
        x0, x1 = posed[:, 0].min() * s + dx, posed[:, 0].max() * s + dx
        y0 = posed[:, 1].min() * s + dy
        fit = min(1.0, (ground - 0.02 * size) / max(ground - y0, 1e-6), (0.47 * size) / max(abs(x0 - size / 2), abs(x1 - size / 2), 1e-6))
        if fit < 1.0:
            cx = size / 2
            s, dx, dy = s * fit, cx + (dx - cx) * fit, ground + (dy - ground) * fit
        colours = np.full_like(self.colours, 0.78) if clay else self.colours
        # a triangle the pose stretched to more than STRETCH times its length joined two bones that went apart (the skin between a hand and a
        # hip, an arm and the side): a membrane no body has, it is not drawn
        edge = lambda q: np.max(np.linalg.norm(q[self.faces] - np.roll(q[self.faces], 1, axis=1), axis=-1), axis=1)
        keep = edge(posed) <= STRETCH * np.maximum(edge(self.v), 1e-6)
        return render(posed, self.faces[keep], colours, size, (s, dx, dy))


BAKE = False   # the look painted onto the model from several views: consistent, but every frame became a doll-like render (sheets.ON_MODEL)
VIEWS = {"right side": 90.0, "left side": -90.0, "back": 180.0}   # yaw of the model: 90 turns its right side to the camera, facing right


def _turn(v: np.ndarray, yaw: float) -> np.ndarray:
    a = math.radians(yaw)
    c = (v.min(0) + v.max(0)) / 2
    rot = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    return (v - c) @ rot.T


def _visible(p: np.ndarray, normals: np.ndarray, size: int, cos: float) -> np.ndarray:
    """The vertices (projected `p`: pixels x, y and z toward the camera) a picture really shows: the front-most at their pixel, facing it."""
    cell = max(size // 170, 3)
    gx = np.clip(p[:, 0] // cell, 0, size // cell).astype(int)
    gy = np.clip(p[:, 1] // cell, 0, size // cell).astype(int)
    top = np.full((size // cell + 1, size // cell + 1), -np.inf)
    np.maximum.at(top, (gy, gx), p[:, 2])
    height = p[:, 1].max() - p[:, 1].min()
    return (p[:, 2] >= top[gy, gx] - 0.02 * height) & (normals[:, 2] > cos)


def bake_views(ch, out: Path, v: np.ndarray, f: np.ndarray, colours: np.ndarray, parts: np.ndarray, front: Path, seed: int) -> np.ndarray:
    """The look of the character painted onto ALL of the model, the way a 3D texture is painted from several cameras (TEXTure, Paint3D): for
    every view (both sides, the back) SDXL draws the character on the depth of the model seen from there (the IP-Adapter on the front picture:
    the same character), starting from the model's colours so far; every vertex takes the colour of the views that see it best (the front
    picture for what faces the viewer). The back view never paints the head: a face drawn on the back of a head must not reach the model."""
    import sheets
    size = 1024
    square = sheets.square(front, out / "_front_square.png", 512)
    normals = vertex_normals(v, f)
    head = [name for name, *_ in BONES].index("head")
    acc = np.zeros_like(colours)
    weight = np.zeros(len(v))
    shown_front = _visible(v, normals, max(int(v[:, 0].max()), int(v[:, 1].max())) + 1, 0.3)
    wf = np.where(shown_front, np.clip(normals[:, 2], 0, 1) ** 2, 0)
    acc += wf[:, None] * colours
    weight += wf
    for i, (name, yaw) in enumerate(VIEWS.items()):
        vr = _turn(v, yaw)
        nr = _turn(normals + v.mean(0), yaw) - _turn(v.mean(0)[None], yaw)   # the normals turned with the model (no translation)
        nr = nr / np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-9)
        k = 0.86 * size / (vr[:, 1].max() - vr[:, 1].min())
        dx = size / 2 - (vr[:, 0].min() + vr[:, 0].max()) / 2 * k
        dy = 0.07 * size - vr[:, 1].min() * k
        frame = (k, dx, dy)
        clay = render(vr, f, np.full_like(colours, 0.78), size, frame)
        hint = render(vr, f, colours, size, frame)
        start = Image.new("RGBA", (size, size), (200, 200, 200, 255))
        start.alpha_composite((clay if yaw == 180 else hint)["colour"])   # the back from the bare form: its colours so far are guesses
        tag = name.replace(" ", "_")
        start.convert("RGB").save(out / f"_view_{tag}_start.png")
        clay["depth"].save(out / f"_view_{tag}_depth.png")
        facing = "the face turned to the right" if yaw == 90 else ("the face turned to the left" if yaw == -90 else
                                                                   "the back of the head and the back of the body toward the viewer, NO face")
        import sheet_prompts
        prompt = (f"{ch.context.identity} {sheet_prompts.positive(ch.colour_contract)} The same character as in the reference picture, seen from the {name}: {facing}, standing with the arms "
                  f"held a little away from the body, full body, a clean 3d character model render, soft studio light, plain light gray background.")
        drawn = sdxl.render(prompt, seed + 10 + i, out / f"view_{tag}.png", size, size, references=[square], ref_weight=0.75,
                            controls=[(out / f"_view_{tag}_depth.png", sdxl.DEPTH, 0.95)], init_image=out / f"_view_{tag}_start.png",
                            denoise=0.75, steps=24, extra_negative=("(face:1.6), eyes, nose, mouth, " if yaw == 180 else "") +
                            "(three arms:1.4), (extra arms:1.4), multiple characters, flat, 2d, pixel art")
        picture = Image.open(drawn).convert("RGBA")
        picture.putalpha(Image.fromarray((clay["mask"] * 255).astype(np.uint8)))
        sample, _ = _sampler(picture)
        p = np.stack([vr[:, 0] * k + dx, vr[:, 1] * k + dy, vr[:, 2] * k], 1)
        seen = _visible(p, nr, size, 0.3)
        if yaw == 180:
            seen &= parts != head
        w = np.where(seen, np.clip(nr[:, 2], 0, 1) ** 2, 0)
        acc += w[:, None] * sample(p[:, 0], p[:, 1])
        weight += w
        print(f"  view {name}: {int(seen.sum())} vertices painted", flush=True)
    return np.where(weight[:, None] > 1e-6, acc / np.maximum(weight[:, None], 1e-6), colours)


def build(ch, seed: int) -> Path:
    """front -> mesh -> colours and rig of a forge.Character, in characters/<slug>/model3d/."""
    out = ch.dir / "model3d"
    out.mkdir(exist_ok=True)
    front = out / "front_rgba.png"
    if not front.exists():
        draw_front(ch, seed, out)
    glb = out / "mesh.glb"
    if not glb.exists():
        comfy.free_models()
        make_mesh(front, glb, seed)
        comfy.free_models()
    if not (out / "rig.json").exists():
        v, f = read_glb(glb)
        ext = v.max(0) - v.min(0)
        print(f"  mesh: {len(v)} vertices, {len(f)} faces, extent {ext.round(2).tolist()} (thinnest / tallest {ext.min() / ext.max():.2f})", flush=True)
        v, f = simplify(v, f, cells=200)
        v = smooth(v, f)
        print(f"  simplified: {len(v)} vertices, {len(f)} faces", flush=True)
        im = Image.open(front).convert("RGBA")
        v = align_to_front(v, f, np.array(im.getchannel("A")) > 128)
        assumed = json.loads((out / "front_pose.json").read_text(encoding="utf-8"))
        points = detect_front_joints(front, assumed, 1.0)
        joints = lift_joints(points, v, 1.0)
        parts = skin_weights(v, joints, f).argmax(0)
        colours = vertex_colours(v, f, im, parts, joints)
        if BAKE:
            colours = bake_views(ch, out, v, f, colours, parts, front, seed)
        colours = smooth(colours, f, iterations=2, lam=0.5, mu=0.0)   # the noise of the pictures' texture, not their features
        rig = {"vertices": v.round(2).tolist(), "faces": f.tolist(), "colours": colours.round(3).tolist(),
               "joints": {str(k): p.round(2).tolist() for k, p in joints.items()}}
        (out / "rig.json").write_text(json.dumps(rig), encoding="utf-8")
    return out


if __name__ == "__main__":
    import forge
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    slug = sys.argv[1]
    plan = forge.portable(json.loads((forge.CHARACTERS_DIR / slug / "plan.json").read_text(encoding="utf-8")))
    ch = forge.Character(slug, plan)
    comfy.ensure_server()
    folder = build(ch, ch.seed + 77)
    model = Model(folder)
    shots = out = folder / "poses"
    out.mkdir(exist_ok=True)
    for group in poses.sheet_groups().values():
        for p in group:
            r = model.render_pose(p.points, 512)
            r["colour"].save(out / f"{p.name}_colour.png")
            r["depth"].save(out / f"{p.name}_depth.png")
    print("model3d done", flush=True)
