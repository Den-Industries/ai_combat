"""OpenPose-style keypoints from a picture: DWPose (a YOLOX person detector + RTMPose on COCO-WholeBody, ONNX, CPU),
the body part only, in the 18-point OpenPose order the rest of the project uses.

Models (cv_models/dwpose/): yolox_l.onnx and dw-ll_ucoco_384.onnx (huggingface.co/yzd-v/DWPose).
"""
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
MODELS = HERE / "cv_models" / "dwpose"
DETECTOR, POSE = MODELS / "yolox_l.onnx", MODELS / "dw-ll_ucoco_384.onnx"
POSE_W, POSE_H = 288, 384
# COCO order -> OpenPose-18 order (the neck is the middle of the shoulders)
COCO_TO_OPENPOSE = {0: 0, 5: 5, 7: 6, 9: 7, 6: 2, 8: 3, 10: 4, 11: 11, 13: 12, 15: 13, 12: 8, 14: 9, 16: 10,
                    2: 14, 1: 15, 4: 16, 3: 17}
_sessions: dict = {}


def available() -> bool:
    return DETECTOR.exists() and POSE.exists()


def _session(path: Path):
    if path not in _sessions:
        import onnxruntime as ort
        _sessions[path] = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return _sessions[path]


def _nms(boxes: np.ndarray, scores: np.ndarray, thr: float = 0.45) -> list:
    x1, y1, x2, y2 = boxes.T
    order, keep = scores.argsort()[::-1], []
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    while order.size:
        i = order[0]
        keep.append(i)
        xx1, yy1 = np.maximum(x1[i], x1[order[1:]]), np.maximum(y1[i], y1[order[1:]])
        xx2, yy2 = np.minimum(x2[i], x2[order[1:]]), np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1 + 1) * np.maximum(0, yy2 - yy1 + 1)
        order = order[1:][inter / (areas[i] + areas[order[1:]] - inter) <= thr]
    return keep


def detect_person(img: np.ndarray) -> np.ndarray | None:
    """The box (x1, y1, x2, y2) of the most confident person, or None. `img` is BGR uint8."""
    sess = _session(DETECTOR)
    h, w = img.shape[:2]
    ratio = min(640 / h, 640 / w)
    resized = np.array(Image.fromarray(img[:, :, ::-1]).resize((int(w * ratio), int(h * ratio)), Image.BILINEAR))[:, :, ::-1]
    padded = np.full((640, 640, 3), 114, np.uint8)
    padded[:resized.shape[0], :resized.shape[1]] = resized
    out = sess.run(None, {sess.get_inputs()[0].name: padded.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
    grids, strides = [], []
    for s in (8, 16, 32):
        n = 640 // s
        xv, yv = np.meshgrid(np.arange(n), np.arange(n))
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        strides.append(np.full((n * n, 1), s))
    grids, strides = np.concatenate(grids), np.concatenate(strides)
    out[:, :2] = (out[:, :2] + grids) * strides
    out[:, 2:4] = np.exp(out[:, 2:4]) * strides
    scores = out[:, 4] * out[:, 5]            # objectness x class 0 (person)
    ok = scores > 0.3
    if not ok.any():
        return None
    boxes, scores = out[ok, :4], scores[ok]
    xyxy = np.stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2,
                     boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2], 1) / ratio
    keep = _nms(xyxy, scores)
    best = max(keep, key=lambda i: scores[i] * (xyxy[i, 2] - xyxy[i, 0]) * (xyxy[i, 3] - xyxy[i, 1]))
    return xyxy[best]


def _affine(center, scale, size, inverse: bool = False) -> np.ndarray:
    import cv2
    # three points: the centre, the point above it and the point to the right (the standard top-down crop)
    src = np.array([center, [center[0], center[1] - scale[1] / 2], [center[0] + scale[0] / 2, center[1]]], np.float32)
    dst = np.array([[size[0] / 2, size[1] / 2], [size[0] / 2, 0], [size[0], size[1] / 2]], np.float32)
    return cv2.getAffineTransform(dst, src) if inverse else cv2.getAffineTransform(src, dst)


def pose_on_box(img: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """COCO-WholeBody keypoints (133, 2) in image pixels and their scores, for the person in `box`."""
    import cv2
    sess = _session(POSE)
    center = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], np.float32)
    scale = np.array([box[2] - box[0], box[3] - box[1]], np.float32) * 1.25
    aspect = POSE_W / POSE_H
    if scale[0] > scale[1] * aspect:
        scale[1] = scale[0] / aspect
    else:
        scale[0] = scale[1] * aspect
    m = _affine(center, scale, (POSE_W, POSE_H))
    crop = cv2.warpAffine(img, m, (POSE_W, POSE_H), flags=cv2.INTER_LINEAR)[:, :, ::-1].astype(np.float32)
    crop = (crop - np.array([123.675, 116.28, 103.53])) / np.array([58.395, 57.12, 57.375])
    simcc_x, simcc_y = sess.run(None, {sess.get_inputs()[0].name: crop.transpose(2, 0, 1)[None].astype(np.float32)})
    x_loc, y_loc = simcc_x[0].argmax(-1) / 2.0, simcc_y[0].argmax(-1) / 2.0
    scores = np.minimum(simcc_x[0].max(-1), simcc_y[0].max(-1))
    pts = np.stack([x_loc, y_loc], 1).astype(np.float32)
    back = _affine(center, scale, (POSE_W, POSE_H), inverse=True)
    pts = pts @ back[:, :2].T + back[:, 2]
    return pts, scores


def detect(image: Image.Image, min_score: float = 0.3) -> list | None:
    """The 18 OpenPose body points [[x, y] | None] of the main person in the picture (pixels), or None."""
    img = np.array(image.convert("RGB"))[:, :, ::-1].copy()
    box = detect_person(img)
    if box is None:
        return None
    pts, scores = pose_on_box(img, box)
    out = [None] * 18
    for coco, op in COCO_TO_OPENPOSE.items():
        if scores[coco] >= min_score:
            out[op] = [float(pts[coco][0]), float(pts[coco][1])]
    if out[2] and out[5]:
        out[1] = [(out[2][0] + out[5][0]) / 2, (out[2][1] + out[5][1]) / 2]
    return out
