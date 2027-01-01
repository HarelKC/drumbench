"""ONNX Runtime CPU inference for the trained drum-OMR YOLO11 detector.

The exported network expects a single ``1 x 3 x H x W`` RGB float tensor in
``[0, 1]`` with Ultralytics letterbox padding (grey value 114).  Its output is
``(1, 4 + num_classes, num_anchors)``: ``cx, cy, w, h`` in letterboxed input
pixels followed by class confidence scores (already sigmoid-activated), with no
separate objectness channel.

This module keeps the pre/post-processing pure and testable: letterboxing,
raw-output decoding, NMS and mapping boxes back to the original image.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image

try:  # package import
    from .drum_omr_synth import CLASSES
except ImportError:  # pragma: no cover - direct script execution
    from drum_omr_synth import CLASSES  # type: ignore


@dataclass(frozen=True)
class LetterboxInfo:
    """Geometry of an Ultralytics-style letterbox resize."""

    input_width: int
    input_height: int
    scale_x: float
    scale_y: float
    pad_x: int
    pad_y: int
    resized_width: int
    resized_height: int


@dataclass
class Detection:
    """One detected symbol.  Box coordinates are ``x1, y1, x2, y2``."""

    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    source: str = "model"

    @property
    def box(self) -> list[float]:
        return [float(self.x1), float(self.y1), float(self.x2), float(self.y2)]

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "class_id": int(self.class_id),
            "class_name": str(self.class_name),
            "confidence": round(float(self.confidence), 6),
            "box": [round(float(v), 3) for v in self.box],
            "cx": round(float(self.cx), 3),
            "cy": round(float(self.cy), 3),
            "width": round(float(self.width), 3),
            "height": round(float(self.height), 3),
        }
        if self.source and self.source != "model":
            payload["source"] = str(self.source)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Detection":
        box = data.get("box")
        if box is None and all(k in data for k in ("x1", "y1", "x2", "y2")):
            box = [data["x1"], data["y1"], data["x2"], data["y2"]]
        if box is None or len(box) != 4:
            raise ValueError("detection data requires a 4-value 'box'")
        return cls(
            class_id=int(data.get("class_id", 0)),
            class_name=str(data.get("class_name", "")),
            confidence=float(data.get("confidence", data.get("conf", 0.0))),
            x1=float(box[0]),
            y1=float(box[1]),
            x2=float(box[2]),
            y2=float(box[3]),
            source=str(data.get("source", "model")),
        )


def _to_rgb_array(image: np.ndarray | Image.Image) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif arr.shape[2] == 4:
            arr = arr[..., :3]
    else:
        raise ValueError(f"unsupported image shape {arr.shape!r}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def letterbox_image(
    image: np.ndarray | Image.Image,
    input_size: int | tuple[int, int] = 960,
    *,
    color: tuple[int, int, int] | int = 114,
) -> tuple[np.ndarray, LetterboxInfo]:
    """Resize *image* preserving aspect ratio and pad to the model input.

    Matches Ultralytics ``LetterBox`` preprocessing: RGB, aspect-preserving
    bilinear resize, centered grey (114) padding using ``round(x - 0.1)``.
    Returns the padded RGB uint8 image and the geometry needed to map boxes
    back to original pixel coordinates.
    """

    if isinstance(input_size, int):
        target_w = target_h = int(input_size)
    else:
        target_w, target_h = int(input_size[0]), int(input_size[1])
    if target_w <= 0 or target_h <= 0:
        raise ValueError("input_size must be positive")

    rgb = _to_rgb_array(image)
    orig_h, orig_w = rgb.shape[:2]
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError("image has zero width or height")

    ratio = min(target_w / float(orig_w), target_h / float(orig_h))
    new_w = max(1, int(round(orig_w * ratio)))
    new_h = max(1, int(round(orig_h * ratio)))
    # Ensure rounding never exceeds the target box.
    new_w = min(new_w, target_w)
    new_h = min(new_h, target_h)
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    dw = target_w - new_w
    dh = target_h - new_h
    left = int(round(dw / 2.0 - 0.1))
    top = int(round(dh / 2.0 - 0.1))
    left = max(0, min(dw, left))
    top = max(0, min(dh, top))
    right = dw - left
    bottom = dh - top
    if isinstance(color, int):
        border = (int(color), int(color), int(color))
    else:
        border = tuple(int(c) for c in color)
    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=border,
    )
    if padded.shape[0] != target_h or padded.shape[1] != target_w:
        raise RuntimeError(
            f"letterbox produced {padded.shape[:2]}, expected {(target_h, target_w)}"
        )
    info = LetterboxInfo(
        input_width=target_w,
        input_height=target_h,
        scale_x=new_w / float(orig_w),
        scale_y=new_h / float(orig_h),
        pad_x=left,
        pad_y=top,
        resized_width=new_w,
        resized_height=new_h,
    )
    return np.ascontiguousarray(padded), info


def preprocess(
    image: np.ndarray | Image.Image,
    input_size: int | tuple[int, int] = 960,
) -> tuple[np.ndarray, LetterboxInfo]:
    """Return a ``(1, 3, H, W)`` float32 RGB tensor plus letterbox info."""

    padded, info = letterbox_image(image, input_size)
    tensor = padded.astype(np.float32) / 255.0
    tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None, ...])
    return tensor, info


def format_predictions(raw: np.ndarray, num_classes: int) -> np.ndarray:
    """Normalize raw detector output to ``(num_anchors, 4 + num_classes)``."""

    arr = np.asarray(raw)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(f"expected batch size 1, got output shape {arr.shape}")
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"unexpected detector output shape {np.asarray(raw).shape}")
    channels = 4 + int(num_classes)
    if arr.shape[0] == channels:
        arr = arr.T
    elif arr.shape[-1] == channels:
        pass
    else:
        raise ValueError(
            f"detector output has shape {np.asarray(raw).shape}; cannot match "
            f"4 + {num_classes} = {channels} channels"
        )
    return np.ascontiguousarray(arr, dtype=np.float32)


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-9), 0.0).astype(
        np.float32
    )


def nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.45,
    class_ids: np.ndarray | Sequence[int] | None = None,
    *,
    agnostic: bool = False,
) -> list[int]:
    """Greedy NMS on ``xyxy`` boxes.

    By default suppression is class-aware (overlapping boxes of different
    classes survive), matching Ultralytics' standard ``iou`` NMS.  Set
    ``agnostic=True`` to suppress across classes.
    """

    boxes_arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores_arr = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(boxes_arr) != len(scores_arr):
        raise ValueError("boxes and scores must have the same length")
    if len(boxes_arr) == 0:
        return []
    labels = None
    if class_ids is not None and not agnostic:
        labels = np.asarray(class_ids).reshape(-1)
        if len(labels) != len(boxes_arr):
            raise ValueError("class_ids must match boxes length")
    order = np.argsort(-scores_arr, kind="stable")
    keep: list[int] = []
    while order.size > 0 and len(order) > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ious = _box_iou_matrix(boxes_arr[i : i + 1], boxes_arr[rest])[0]
        suppress = ious > float(iou_threshold)
        if labels is not None:
            suppress &= labels[rest] == labels[i]
        order = rest[~suppress]
    return keep


def scale_boxes(
    boxes: np.ndarray,
    info: LetterboxInfo,
    orig_width: int,
    orig_height: int,
) -> np.ndarray:
    """Map ``xyxy`` boxes from letterboxed input pixels to original pixels."""

    arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    if arr.size == 0:
        return arr
    arr[:, [0, 2]] = (arr[:, [0, 2]] - float(info.pad_x)) / max(info.scale_x, 1e-9)
    arr[:, [1, 3]] = (arr[:, [1, 3]] - float(info.pad_y)) / max(info.scale_y, 1e-9)
    arr[:, [0, 2]] = np.clip(arr[:, [0, 2]], 0.0, float(orig_width))
    arr[:, [1, 3]] = np.clip(arr[:, [1, 3]], 0.0, float(orig_height))
    return arr


def decode_predictions(
    raw: np.ndarray,
    class_names: Sequence[str],
    *,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    max_det: int = 1500,
    letterbox: LetterboxInfo | None = None,
    orig_size: tuple[int, int] | None = None,
) -> list[Detection]:
    """Decode raw YOLO output into class-filtered, NMS'd detections.

    ``raw`` is the ONNX tensor of shape ``(1, 4 + num_classes, anchors)`` or
    its transposed equivalent.  Boxes are ``cx, cy, w, h`` in network input
    pixels.  When *letterbox* and *orig_size* ``(width, height)`` are given,
    returned boxes are mapped back to original image coordinates and clipped.
    """

    names = list(class_names)
    num_classes = len(names)
    preds = format_predictions(raw, num_classes)
    if preds.shape[0] == 0:
        return []
    boxes_cxcywh = preds[:, :4]
    scores_all = preds[:, 4 : 4 + num_classes]
    class_ids = np.argmax(scores_all, axis=1)
    scores = scores_all[np.arange(len(scores_all)), class_ids]
    mask = scores >= float(conf_threshold)
    if not np.any(mask):
        return []
    boxes_cxcywh = boxes_cxcywh[mask]
    scores = scores[mask].astype(np.float32)
    class_ids = class_ids[mask].astype(np.int64)

    cx, cy, w, h = (
        boxes_cxcywh[:, 0],
        boxes_cxcywh[:, 1],
        boxes_cxcywh[:, 2],
        boxes_cxcywh[:, 3],
    )
    boxes = np.stack((cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0), axis=1)
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes, scores, class_ids = boxes[valid], scores[valid], class_ids[valid]
    if len(boxes) == 0:
        return []

    keep = nms(boxes, scores, iou_threshold, class_ids)
    keep = keep[: max(0, int(max_det))]
    if not keep:
        return []
    boxes = boxes[keep]
    scores = scores[keep]
    class_ids = class_ids[keep]

    if letterbox is not None and orig_size is not None:
        boxes = scale_boxes(boxes, letterbox, int(orig_size[0]), int(orig_size[1]))

    out: list[Detection] = []
    for cls_id, score, box in zip(class_ids.tolist(), scores.tolist(), boxes.tolist()):
        if cls_id < 0 or cls_id >= len(names):
            continue
        out.append(
            Detection(
                class_id=int(cls_id),
                class_name=names[int(cls_id)],
                confidence=float(score),
                x1=float(box[0]),
                y1=float(box[1]),
                x2=float(box[2]),
                y2=float(box[3]),
            )
        )
    return out


def parse_class_names_metadata(metadata: dict[str, str] | None) -> list[str] | None:
    """Extract ordered class names from Ultralytics ONNX metadata, if any."""

    if not metadata:
        return None
    raw = metadata.get("names")
    if raw is None:
        return None
    parsed: Any
    try:
        parsed = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        try:
            import yaml

            parsed = yaml.safe_load(raw)
        except Exception:
            return None
    if isinstance(parsed, dict):
        try:
            return [str(parsed[k]) for k in sorted(parsed, key=lambda v: int(v))]
        except (TypeError, ValueError):
            return [str(v) for _, v in sorted(parsed.items(), key=lambda kv: str(kv[0]))]
    if isinstance(parsed, (list, tuple)):
        return [str(v) for v in parsed]
    return None


class Detector:
    """Thin ONNX Runtime CPU detector around the exported YOLO11 model."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        class_names: Sequence[str] | None = None,
        providers: Sequence[str] | None = None,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "onnxruntime is required for inference; install onnxruntime"
            ) from exc

        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")
        self.expected_classes = list(class_names if class_names is not None else CLASSES)
        available = ort.get_available_providers()
        if providers is None:
            providers = (
                ["CPUExecutionProvider"]
                if "CPUExecutionProvider" in available
                else available
            )
        self.session = ort.InferenceSession(
            str(self.model_path), providers=list(providers)
        )
        self.input_name = self.session.get_inputs()[0].name
        input_shape = self.session.get_inputs()[0].shape
        self.input_shape = list(input_shape)
        height = input_shape[2] if len(input_shape) > 2 else None
        width = input_shape[3] if len(input_shape) > 3 else None
        if not isinstance(height, int) or not isinstance(width, int):
            height = width = 960
        self.imgsz = (int(width), int(height))
        self.input_size = int(height)

        output_shape = self.session.get_outputs()[0].shape
        self.output_shape = list(output_shape)
        channels = 4 + len(self.expected_classes)
        if len(output_shape) < 2:
            raise ValueError(f"unexpected ONNX output shape {output_shape}")
        dims = [int(d) for d in output_shape if isinstance(d, int)]
        if channels not in dims:
            raise ValueError(
                f"model output shape {output_shape} does not have {channels} channels "
                f"(4 box coords + {len(self.expected_classes)} classes)"
            )

        meta = self.session.get_modelmeta().custom_metadata_map
        self.metadata = dict(meta or {})
        declared = parse_class_names_metadata(self.metadata)
        if declared is not None:
            if declared != self.expected_classes:
                raise ValueError(
                    "ONNX class order does not match omr.drum_omr_synth.CLASSES:\n"
                    f"  model:    {declared}\n"
                    f"  expected: {self.expected_classes}"
                )
        self.class_names = list(declared if declared is not None else self.expected_classes)

    def detect_array(
        self,
        image: np.ndarray | Image.Image,
        *,
        conf: float = 0.25,
        iou: float = 0.45,
        max_det: int = 1500,
    ) -> list[Detection]:
        rgb = _to_rgb_array(image)
        orig_h, orig_w = rgb.shape[:2]
        padded, info = letterbox_image(rgb, self.imgsz)
        tensor = padded.astype(np.float32) / 255.0
        tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None, ...])
        outputs = self.session.run(None, {self.input_name: tensor})
        raw = outputs[0]
        return decode_predictions(
            raw,
            self.class_names,
            conf_threshold=conf,
            iou_threshold=iou,
            max_det=max_det,
            letterbox=info,
            orig_size=(orig_w, orig_h),
        )

    def detect(
        self,
        image: np.ndarray | Image.Image | str | Path,
        *,
        conf: float = 0.25,
        iou: float = 0.45,
        max_det: int = 1500,
    ) -> list[Detection]:
        """Run detection on a numpy array, PIL image or image file path."""

        if isinstance(image, (str, Path)):
            with Image.open(image) as im:
                arr = np.asarray(im.convert("RGB"))
            return self.detect_array(arr, conf=conf, iou=iou, max_det=max_det)
        return self.detect_array(image, conf=conf, iou=iou, max_det=max_det)


def load_detector(model_path: str | Path, **kwargs: Any) -> Detector:
    return Detector(model_path, **kwargs)


__all__ = [
    "CLASSES",
    "Detection",
    "Detector",
    "LetterboxInfo",
    "decode_predictions",
    "format_predictions",
    "letterbox_image",
    "load_detector",
    "nms",
    "parse_class_names_metadata",
    "preprocess",
    "scale_boxes",
]
