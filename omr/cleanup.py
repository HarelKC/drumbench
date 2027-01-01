"""Conservative cleanup for noisy non-note detections (beams and stems).

The detector intentionally over-detects beams/stems on real scans.  They are
not used for chart assembly yet, but they clutter ``detections.json``, debug
overlays and review reports.  This pass removes only clear noise:

* duplicate same-class beam/stem boxes overlapping heavily (relaxed overlap),
* implausible tiny/low-confidence fragments,
* beams/stems not plausibly attached to any detected notehead.

Noteheads (and therefore chart events) are never modified.  If no noteheads
are present the proximity rule is skipped so unrelated pages keep their
detections.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

try:  # package import
    from .infer import Detection
except ImportError:  # pragma: no cover
    from infer import Detection  # type: ignore


@dataclass(frozen=True)
class NonNoteCleanupReport:
    before: dict[str, int]
    after: dict[str, int]
    removed: dict[str, int]
    removed_by_reason: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "before": dict(self.before),
            "after": dict(self.after),
            "removed": dict(self.removed),
            "removed_by_reason": dict(self.removed_by_reason),
        }


def _working_box(layout: Any, det: Detection) -> tuple[float, float, float, float]:
    angle = float(getattr(layout, "deskew_angle_deg", 0.0) or 0.0)
    matrix = getattr(layout, "deskew_matrix", None)
    transform = getattr(layout, "to_working_box", None)
    if abs(angle) < 1e-9 or matrix is None or not callable(transform):
        return float(det.x1), float(det.y1), float(det.x2), float(det.y2)
    box = transform(det.box)
    return float(box[0]), float(box[1]), float(box[2]), float(box[3])


def _box_area(box: Sequence[float]) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(
        0.0, float(box[3]) - float(box[1])
    )


def _overlap_stats(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0, 0.0
    area_a = _box_area(a)
    area_b = _box_area(b)
    union = area_a + area_b - inter
    min_area = min(area_a, area_b)
    iou = inter / union if union > 0.0 else 0.0
    over_min = inter / min_area if min_area > 0.0 else 0.0
    return iou, over_min


def _edge_distance(a: Sequence[float], b: Sequence[float]) -> float:
    dx = max(float(b[0]) - float(a[2]), float(a[0]) - float(b[2]), 0.0)
    dy = max(float(b[1]) - float(a[3]), float(a[1]) - float(b[3]), 0.0)
    return float(np.hypot(dx, dy))


def _system_space_for_point(layout: Any, x: float, y: float, fallback: float) -> float:
    systems = list(getattr(layout, "systems", ()) or ())
    best_system = None
    best_distance = float("inf")
    for system in systems:
        top = float(system.top_y_at(x))
        bottom = float(system.bottom_y_at(x))
        distance = 0.0
        if y < top:
            distance = top - y
        elif y > bottom:
            distance = y - bottom
        if distance < best_distance:
            best_distance = distance
            best_system = system
    if best_system is None:
        return fallback
    return max(1.0, float(getattr(best_system, "space", fallback) or fallback))


def cleanup_non_note_detections(
    detections: Sequence[Detection],
    layout: Any,
) -> tuple[list[Detection], NonNoteCleanupReport]:
    """Remove clear duplicate/fragment/unanchored beams and stems."""

    det_list = list(detections)
    raw_by_class = {
        cls: [det for det in det_list if det.class_name == cls]
        for cls in ("beam", "stem")
    }
    before = {cls: len(items) for cls, items in raw_by_class.items()}
    if not any(before.values()):
        return det_list, NonNoteCleanupReport(before, dict(before), {}, {})

    systems = list(getattr(layout, "systems", ()) or ())
    spaces = [
        float(getattr(system, "space", 0.0) or 0.0)
        for system in systems
        if float(getattr(system, "space", 0.0) or 0.0) > 0.0
    ]
    fallback_space = float(np.median(spaces)) if spaces else 20.0

    note_boxes = [
        _working_box(layout, det)
        for det in det_list
        if det.class_name.startswith("notehead_")
    ]

    replacements: dict[int, list[Detection]] = {}
    removed_by_class: dict[str, int] = {}
    removed_by_reason: dict[str, int] = {}
    for cls in ("beam", "stem"):
        items = raw_by_class[cls]
        if not items:
            removed_by_class[cls] = 0
            continue
        info = []
        for det in items:
            box = _working_box(layout, det)
            w = max(0.0, box[2] - box[0])
            h = max(0.0, box[3] - box[1])
            cx = (box[0] + box[2]) * 0.5
            cy = (box[1] + box[3]) * 0.5
            space = _system_space_for_point(layout, cx, cy, fallback_space)
            info.append((det, box, w, h, cx, cy, space))
        # Relaxed same-class duplicate suppression, highest confidence first.
        info.sort(
            key=lambda item: (
                -float(item[0].confidence),
                -_box_area(item[1]),
            )
        )
        deduped = []
        for entry in info:
            duplicate = False
            for prev in deduped:
                iou, over_min = _overlap_stats(entry[1], prev[1])
                if iou >= 0.10 or over_min >= 0.35:
                    duplicate = True
                    break
            if duplicate:
                removed_by_reason["duplicate"] = (
                    removed_by_reason.get("duplicate", 0) + 1
                )
                continue
            deduped.append(entry)

        kept: list[Detection] = []
        for det, box, w, h, cx, cy, space in deduped:
            conf = float(det.confidence)
            if cls == "beam":
                implausible = (
                    w < 0.85 * space
                    or h < 0.12 * space
                    or h > 1.8 * space
                    or (conf < 0.30 and w < 1.5 * space)
                )
                max_note_distance = 3.5 * space
            else:
                implausible = (
                    h < 1.0 * space
                    or w < 0.10 * space
                    or w > 1.2 * space
                    or (conf < 0.30 and h < 2.0 * space)
                )
                max_note_distance = 2.5 * space
            if implausible:
                removed_by_reason["fragment"] = (
                    removed_by_reason.get("fragment", 0) + 1
                )
                continue
            if note_boxes:
                nearest = min(_edge_distance(box, nb) for nb in note_boxes)
                if nearest > max_note_distance:
                    removed_by_reason["unanchored"] = (
                        removed_by_reason.get("unanchored", 0) + 1
                    )
                    continue
            kept.append(det)
        replacements[cls] = kept
        removed_by_class[cls] = len(items) - len(kept)

    # Rebuild preserving the original detection order for stable output.
    kept_ids: dict[int, set[int]] = {
        cls: {id(det) for det in items}
        for cls, items in replacements.items()
    }
    out: list[Detection] = []
    for det in det_list:
        if det.class_name in kept_ids:
            if id(det) not in kept_ids[det.class_name]:
                continue
        out.append(det)
    after = {cls: len(replacements[cls]) for cls in ("beam", "stem")}
    report = NonNoteCleanupReport(
        before=before,
        after=after,
        removed=removed_by_class,
        removed_by_reason=removed_by_reason,
    )
    return out, report


__all__ = [
    "NonNoteCleanupReport",
    "cleanup_non_note_detections",
]
