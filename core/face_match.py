"""Find faces in a picture and say how alike two faces are (no Qt, no torch).

Runs InsightFace's own ONNX files (the "buffalo_l" pack that Forge's face tools
download) through onnxruntime on the CPU, so the GPU stays free and no extra package
is needed. `det_10g.onnx` finds faces and their five landmarks; `w600k_r50.onnx`
turns an aligned 112x112 face into a 512-number signature. Two signatures' dot
product is their likeness: about 0.5 and up for one person, near 0 for strangers.
"""
from dataclasses import dataclass
from pathlib import Path

PACK = "buffalo_l"
DETECTOR = "det_10g.onnx"
RECOGNISER = "w600k_r50.onnx"
MIN_SCORE = 0.5        # the detector's own confidence
MIN_FACE_PX = 24       # smaller faces carry too little to tell people apart
_INPUT = 640
_STRIDES = (8, 16, 32)
_ANCHORS = 2
_NMS = 0.4
# Where the eyes, nose and mouth corners sit in the 112x112 picture the recogniser expects.
_TEMPLATE = ((38.2946, 51.6963), (73.5318, 51.5014), (56.0252, 71.7366),
             (41.5493, 92.3655), (70.7299, 92.2041))


class FaceModelError(Exception):
    """The face files are missing or can't be loaded; the message says what to do."""


@dataclass
class Face:
    box: list          # [x1, y1, x2, y2] in the picture's own pixels
    score: float
    signature: object  # numpy float32 [512], length 1


def has_pack(folder) -> bool:
    f = Path(folder) if folder else None
    return bool(f and (f / DETECTOR).is_file() and (f / RECOGNISER).is_file())


def find_pack(chosen: str = "", near=()) -> str:
    """The folder holding both files: the one the user chose, else the InsightFace pack
    under a `models` folder that any path in `near` (e.g. the MOSS files) lives in."""
    if has_pack(chosen):
        return str(Path(chosen))
    for path in near:
        for parent in (Path(path).parents if path else ()):
            pack = parent / "insightface" / "models" / PACK
            if has_pack(pack):
                return str(pack)
    return ""


def decode(outputs, scale: float):
    """The detector's nine arrays (scores, boxes, landmarks for each stride) as
    (boxes [N,4], scores [N], landmarks [N,5,2]) in the picture's own pixels."""
    import numpy as np
    boxes, scores, points = [], [], []
    n = len(_STRIDES)
    for i, stride in enumerate(_STRIDES):
        s = outputs[i].reshape(-1)
        d = outputs[i + n].reshape(-1, 4) * stride
        k = outputs[i + 2 * n].reshape(-1, 10) * stride
        side = _INPUT // stride
        ys, xs = np.mgrid[:side, :side]
        centres = np.stack([xs, ys], -1).reshape(-1, 2).astype(np.float32) * stride
        centres = np.repeat(centres, _ANCHORS, axis=0)
        keep = s >= MIN_SCORE
        c, d, k = centres[keep], d[keep], k[keep]
        boxes.append(np.concatenate([c - d[:, :2], c + d[:, 2:]], 1))
        points.append(k.reshape(-1, 5, 2) + c[:, None, :])
        scores.append(s[keep])
    return (np.concatenate(boxes) / scale, np.concatenate(scores),
            np.concatenate(points) / scale)


def suppress(boxes, scores, overlap: float = _NMS) -> list:
    """Indexes to keep, best first, dropping boxes that mostly repeat a better one."""
    import numpy as np
    order, keep = np.argsort(-scores), []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(int(i))
        lo = np.maximum(boxes[i, :2], boxes[rest, :2])
        hi = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        both = np.prod(np.clip(hi - lo, 0, None), axis=1)
        order = rest[both / (area[i] + area[rest] - both) <= overlap]
    return keep


def align_matrix(points):
    """The 2x3 turn-scale-shift that best lays five landmarks on the template."""
    import numpy as np
    src = np.asarray(points, dtype=np.float64)
    dst = np.asarray(_TEMPLATE, dtype=np.float64)
    sm, dm = src.mean(0), dst.mean(0)
    s, d = src - sm, dst - dm
    u, sig, vt = np.linalg.svd(d.T @ s / len(src))
    flip = np.array([1.0, np.sign(np.linalg.det(u) * np.linalg.det(vt))])
    turn = u @ np.diag(flip) @ vt
    scale = (sig * flip).sum() / s.var(0).sum()
    return np.hstack([scale * turn, (dm - scale * turn @ sm)[:, None]]).astype(np.float32)


class FaceFinder:
    def __init__(self, pack: str):
        if not has_pack(pack):
            raise FaceModelError(f"The face files {DETECTOR} and {RECOGNISER} are not in "
                                 f"{pack or 'any known folder'}.")
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.log_severity_level = 3
        try:
            self._det, self._rec = (
                ort.InferenceSession(str(Path(pack) / name), options,
                                     providers=["CPUExecutionProvider"])
                for name in (DETECTOR, RECOGNISER))
        except Exception as e:
            raise FaceModelError(f"The face files in {pack} could not be loaded: {e}")

    def faces(self, image) -> list:
        """Every usable face in a PIL image, left to right."""
        import cv2
        import numpy as np
        rgb = np.asarray(image.convert("RGB"))
        h, w = rgb.shape[:2]
        scale = _INPUT / max(h, w)
        small = cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))),
                           interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        padded = np.zeros((_INPUT, _INPUT, 3), np.uint8)
        padded[:small.shape[0], :small.shape[1]] = small
        blob = ((padded.astype(np.float32) - 127.5) / 128).transpose(2, 0, 1)[None]
        boxes, scores, points = decode(
            self._det.run(None, {self._det.get_inputs()[0].name: blob}), scale)
        out = []
        for i in suppress(boxes, scores) if len(boxes) else []:
            x1, y1, x2, y2 = boxes[i]
            if min(x2 - x1, y2 - y1) < MIN_FACE_PX:
                continue
            face = cv2.warpAffine(rgb, align_matrix(points[i]), (112, 112))
            blob = ((face.astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
            sig = self._rec.run(None, {self._rec.get_inputs()[0].name: blob})[0][0]
            box = [float(np.clip(v, 0, m)) for v, m in zip((x1, y1, x2, y2), (w, h, w, h))]
            out.append(Face(box, float(scores[i]), sig / np.linalg.norm(sig)))
        return sorted(out, key=lambda f: f.box[0] + f.box[2])
