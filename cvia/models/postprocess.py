"""Pre/post-processing for the bundled ``grid_v1`` single-shot detector format.

Raw output layout ``(N, 5 + C, G, G)``: channel 0 objectness logit; 1-2 centre offsets (sigmoid, cell units);
3-4 log size relative to ``anchor`` pixels; 5.. class logits. Configuration (thresholds, NMS) is part of the
signed inference configuration so that a verifier can reproduce the decoded output exactly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

DEFAULT_DECODER = {
    "type": "grid_v1",
    "stride": 16,
    "anchor": 24.0,
    "classes": ["vehicle", "aircraft", "building", "storage_tank"],
}
DEFAULT_INPUT = {"size": [160, 160], "scale": "1/255", "layout": "NCHW", "channels": "RGB", "resize": "bilinear"}


@dataclass(frozen=True)
class InferenceConfig:
    """Preprocessing + decoding configuration. Its canonical digest is bound into every signed record."""

    input_size: tuple[int, int] = (160, 160)
    resize: str = "bilinear"
    scale: str = "1/255"
    layout: str = "NCHW"
    channels: str = "RGB"
    decoder: str = "grid_v1"
    conf_threshold: float = 0.35
    nms_iou: float = 0.45
    max_detections: int = 20
    class_agnostic_nms: bool = False
    classes: tuple[str, ...] = field(default_factory=lambda: tuple(DEFAULT_DECODER["classes"]))
    stride: int = 16
    anchor: float = 24.0

    def to_canonical(self) -> dict:
        """Float-free canonical form (for signing): reals as fixed-point strings."""
        from cvia.core.canonical import fixed

        return {
            "input_size": [int(self.input_size[0]), int(self.input_size[1])],
            "resize": self.resize,
            "scale": self.scale,
            "layout": self.layout,
            "channels": self.channels,
            "decoder": self.decoder,
            "conf_threshold": fixed(self.conf_threshold, 4),
            "nms_iou": fixed(self.nms_iou, 4),
            "max_detections": int(self.max_detections),
            "class_agnostic_nms": bool(self.class_agnostic_nms),
            "classes": list(self.classes),
            "stride": int(self.stride),
            "anchor": fixed(self.anchor, 4),
        }

    @classmethod
    def from_model_metadata(cls, meta: dict[str, str] | None, **overrides) -> InferenceConfig:
        dec = dict(DEFAULT_DECODER)
        inp = dict(DEFAULT_INPUT)
        if meta:
            try:
                dec.update(json.loads(meta.get("cvia.decoder", "{}")))
                inp.update(json.loads(meta.get("cvia.input", "{}")))
            except (ValueError, TypeError):
                pass
        base = cls(input_size=(int(inp["size"][0]), int(inp["size"][1])), resize=str(inp.get("resize", "bilinear")),
                   decoder=str(dec["type"]), classes=tuple(dec["classes"]), stride=int(dec["stride"]),
                   anchor=float(dec["anchor"]))
        return base if not overrides else cls(**{**base.__dict__, **overrides})


def preprocess(img: np.ndarray, cfg: InferenceConfig) -> np.ndarray:
    """HxWx3 uint8 RGB -> (1, 3, H, W) float32 in [0, 1]."""
    from cvia.core.imageio import resize_rgb

    w, h = cfg.input_size
    x = resize_rgb(img, w, h) if (img.shape[1], img.shape[0]) != (w, h) else img
    return np.ascontiguousarray(x.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (4,), b: (N, 4) as x, y, w, h."""
    x0 = np.maximum(a[0], b[:, 0])
    y0 = np.maximum(a[1], b[:, 1])
    x1 = np.minimum(a[0] + a[2], b[:, 0] + b[:, 2])
    y1 = np.minimum(a[1] + a[3], b[:, 1] + b[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    return inter / (a[2] * a[3] + b[:, 2] * b[:, 3] - inter + 1e-9)


def decode(raw: np.ndarray, cfg: InferenceConfig, image_size: tuple[int, int] | None = None) -> list[dict]:
    """Decode one image's raw output ``(5 + C, G, G)`` (or ``(1, 5 + C, G, G)``) to detections.

    Returns ``[{"label", "score", "bbox": [x, y, w, h], "class_probs": [...]}, ...]`` sorted by score, boxes in
    the coordinate frame of the original image (``image_size`` = (W, H)) if given.
    """
    if raw.ndim == 4:
        raw = raw[0]
    C = len(cfg.classes)
    if raw.shape[0] != 5 + C:
        raise ValueError(f"decoder expects {5 + C} channels, got {raw.shape[0]}")
    G_h, G_w = raw.shape[1], raw.shape[2]
    obj = _sigmoid(raw[0])
    logits = raw[5:]
    logits = logits - logits.max(axis=0, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=0, keepdims=True)
    cls = probs.argmax(axis=0)
    score = obj * probs.max(axis=0)
    gy, gx = np.mgrid[0:G_h, 0:G_w]
    cx = (gx + _sigmoid(raw[1])) * cfg.stride
    cy = (gy + _sigmoid(raw[2])) * cfg.stride
    w = cfg.anchor * np.exp(np.clip(raw[3], -4, 4))
    h = cfg.anchor * np.exp(np.clip(raw[4], -4, 4))
    keep = score >= cfg.conf_threshold
    if not keep.any():
        return []
    boxes = np.stack([cx - w / 2, cy - h / 2, w, h], axis=-1)[keep].astype(np.float64)
    scores = score[keep].astype(np.float64)
    labels = cls[keep]
    cprobs = probs[:, keep].T
    order = np.argsort(-scores, kind="stable")
    boxes, scores, labels, cprobs = boxes[order], scores[order], labels[order], cprobs[order]
    selected: list[int] = []
    suppressed = np.zeros(len(scores), bool)
    for i in range(len(scores)):
        if suppressed[i]:
            continue
        selected.append(i)
        if len(selected) >= cfg.max_detections:
            break
        ious = _iou(boxes[i], boxes)
        same = np.ones(len(scores), bool) if cfg.class_agnostic_nms else (labels == labels[i])
        suppressed |= (ious > cfg.nms_iou) & same
    iw, ih = cfg.input_size
    sx = (image_size[0] / iw) if image_size else 1.0
    sy = (image_size[1] / ih) if image_size else 1.0
    out = []
    for i in selected:
        x, y, bw, bh = boxes[i]
        out.append({
            "label": cfg.classes[int(labels[i])],
            "score": float(scores[i]),
            "bbox": [float(x * sx), float(y * sy), float(bw * sx), float(bh * sy)],
            "class_probs": [float(v) for v in cprobs[i]],
        })
    return out
