"""Geometric repeat-barline direction analysis.

The trained detector has a single ``repeat_barline`` class and cannot tell a
forward (start) repeat from a backward (end) repeat.  Standard notation is
unambiguous once the printed staff is inspected:

* a forward repeat has dots to the **right** of the thin/thick barline pair
  (inside the following measure),
* a backward repeat has dots to the **left** (inside the preceding measure),
* a double repeat has dots on **both** sides.

Everything here is deterministic OpenCV/numpy geometry on the deskewed working
image; no model or OCR is used.  Staff lines are removed using the fitted line
equations before looking for the two repeat dots, and vertical barline pairs
are found from column ink coverage over the staff height.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np

try:  # package import
    from . import text_ocr
except ImportError:  # pragma: no cover - direct script execution
    import text_ocr  # type: ignore


@dataclass(frozen=True)
class RepeatDirectionDetection:
    """Geometric direction decision for one repeat-barline candidate."""

    direction: str  # "forward" | "backward" | "both" | "unknown"
    confidence: float
    reason: str = ""
    barline_x: float | None = None
    dots_left: int = 0
    dots_right: int = 0
    barline_count: int = 0
    barline_pair: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "direction": self.direction,
            "confidence": round(float(self.confidence), 4),
            "reason": self.reason,
            "barline_x": (
                None if self.barline_x is None else round(float(self.barline_x), 2)
            ),
            "dots_left": int(self.dots_left),
            "dots_right": int(self.dots_right),
            "barline_count": int(self.barline_count),
            "barline_pair": bool(self.barline_pair),
        }


@dataclass(frozen=True)
class RepeatSignDetection:
    """A repeat sign recovered from a printed bar boundary."""

    bar_index: int
    direction: str  # "forward" | "backward" | "both"
    confidence: float
    box: tuple[float, float, float, float]
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "printed_bar": int(self.bar_index),
            "direction": self.direction,
            "confidence": round(float(self.confidence), 4),
            "box": [round(float(v), 2) for v in self.box],
            "reason": self.reason,
        }


def _gray_image(layout: Any) -> np.ndarray:
    image = np.asarray(layout.working_image)
    if image.ndim == 2:
        return image
    if image.shape[2] == 1:
        return image[..., 0]
    return cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2GRAY)


def _system_for_point(layout: Any, x: float, y: float) -> Any | None:
    systems = list(getattr(layout, "systems", ()) or ())
    if not systems:
        return None
    best = None
    best_distance = float("inf")
    for system in systems:
        top = float(system.top_y_at(x))
        bottom = float(system.bottom_y_at(x))
        space = max(1.0, float(system.space))
        if top - 1.5 * space <= y <= bottom + 1.5 * space:
            return system
        distance = 0.0
        if y < top:
            distance = top - y
        elif y > bottom:
            distance = y - bottom
        if distance < best_distance:
            best_distance = distance
            best = system
    if best is None:
        return None
    max_dist = max(4.0 * max(1.0, float(best.space)), 40.0)
    return best if best_distance <= max_dist else None


def _nearest_staff(system: Any, y: float) -> Any | None:
    staves = list(getattr(system, "staves", ()) or ())
    if not staves:
        return None
    best = None
    best_distance = float("inf")
    for staff in staves:
        x = float(getattr(staff, "x0", 0.0))
        top = float(staff.top_y_at(x))
        bottom = float(staff.bottom_y_at(x))
        distance = 0.0
        if y < top:
            distance = top - y
        elif y > bottom:
            distance = y - bottom
        if distance < best_distance:
            best_distance = distance
            best = staff
    return best


def _merge_runs(indices: np.ndarray) -> list[tuple[int, int]]:
    if indices.size == 0:
        return []
    runs: list[tuple[int, int]] = []
    start = int(indices[0])
    prev = int(indices[0])
    for value in indices[1:]:
        v = int(value)
        if v > prev + 1:
            runs.append((start, prev))
            start = v
        prev = v
    runs.append((start, prev))
    return runs


def _find_barline_runs(
    mask: np.ndarray,
    *,
    staff_top_rel: float,
    staff_bottom_rel: float,
    space: float,
    center_rel: float,
) -> list[dict[str, float]]:
    """Find tall vertical barline runs (full staff height ink columns)."""

    height, width = mask.shape[:2]
    y0 = max(0, int(np.floor(staff_top_rel)))
    y1 = min(height, int(np.ceil(staff_bottom_rel)))
    if y1 - y0 < max(4, int(round(2.0 * space))):
        return []
    band = mask[y0:y1, :]
    coverage = (band > 0).sum(axis=0).astype(np.float64) / float(max(1, band.shape[0]))
    threshold = 0.68
    cols = np.flatnonzero(coverage >= threshold)
    runs: list[dict[str, float]] = []
    for start, end in _merge_runs(cols):
        run_w = end - start + 1
        mid = (start + end) * 0.5
        if run_w < 1 or run_w > max(2.5, 1.05 * space):
            continue
        if abs(mid - center_rel) > 2.4 * space:
            continue
        runs.append(
            {
                "start": float(start),
                "end": float(end),
                "width": float(run_w),
                "center": float(mid),
                "peak": float(coverage[start : end + 1].max()),
            }
        )
    return runs


def _find_barline_pair(
    runs: Sequence[dict[str, float]],
    *,
    space: float,
) -> tuple[dict[str, float] | None, dict[str, float] | None]:
    """Pick the closest thin/thick barline pair, if one exists."""

    if len(runs) < 2:
        return None, (runs[0] if runs else None)
    best: tuple[float, dict[str, float], dict[str, float]] | None = None
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            left, right = runs[i], runs[j]
            gap = float(left["center"]) - float(right["center"])
            if gap < 0:
                left, right = right, left
                gap = -gap
            # Bars should be close neighbours, not unrelated glyphs/stems.
            center_gap = abs(float(right["center"]) - float(left["center"]))
            if center_gap > 1.15 * space:
                continue
            total_span = float(right["end"]) - float(left["start"]) + 1.0
            if total_span > 1.9 * space:
                continue
            if max(float(left["width"]), float(right["width"])) > 0.9 * space:
                continue
            gap_px = float(right["start"]) - float(left["end"]) - 1.0
            if gap_px < 0.0:
                gap_px = 0.0
            if gap_px > 0.9 * space:
                continue
            # Prefer a real thick+thin pair with a narrow white gap.
            thick = max(float(left["width"]), float(right["width"]))
            thin = min(float(left["width"]), float(right["width"]))
            score = center_gap + 0.5 * gap_px - 0.25 * (thick - thin)
            if best is None or score < best[0]:
                best = (score, left, right)
    if best is None:
        return None, None
    return best[1], best[2]


def _remove_staff_lines(
    mask: np.ndarray,
    staff: Any,
    *,
    x_abs0: int,
    y_abs0: int,
    space: float,
) -> np.ndarray:
    out = mask.copy()
    height, width = out.shape[:2]
    if height == 0 or width == 0:
        return out
    lines = list(getattr(staff, "lines", ()) or ())
    if lines:
        xs = np.arange(x_abs0, x_abs0 + width, dtype=np.float64)
        for line in lines:
            ys = line.y_at(xs) - float(y_abs0)
            tol = max(
                2,
                int(round(space * 0.08))
                + int(round(max(1.0, float(line.thickness)) * 0.4)),
            )
            for col in range(width):
                yc = int(round(float(ys[col])))
                ya = max(0, yc - tol)
                yb = min(height, yc + tol + 1)
                if yb > ya:
                    out[ya:yb, col] = 0
        return out
    # Fallback for unannotated crops: remove long horizontal runs.
    kernel_w = max(5, int(round(2.4 * space)))
    kernel_w = min(kernel_w, max(1, width - 1))
    horiz = cv2.morphologyEx(
        out,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 1)),
    )
    return cv2.subtract(out, horiz)


def _dot_pair_for_side(
    dots: Sequence[dict[str, float]],
    *,
    side: str,
    bar_min_x: float,
    bar_max_x: float,
    staff_mid_rel: float,
    space: float,
) -> tuple[bool, int]:
    """Return whether a two-dot pair exists on ``side`` and dot count."""

    if side == "left":
        candidates = [
            d
            for d in dots
            if bar_min_x - 1.8 * space <= d["cx"] <= bar_min_x - 0.10 * space
        ]
    else:
        candidates = [
            d
            for d in dots
            if bar_max_x + 0.10 * space <= d["cx"] <= bar_max_x + 1.8 * space
        ]
    if len(candidates) < 2:
        return False, len(candidates)
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            a, b = candidates[i], candidates[j]
            dx = abs(float(a["cx"]) - float(b["cx"]))
            dy = abs(float(a["cy"]) - float(b["cy"]))
            if dx > 0.30 * space:
                continue
            if not (0.50 * space <= dy <= 1.55 * space):
                continue
            mid_y = (float(a["cy"]) + float(b["cy"])) * 0.5
            if abs(mid_y - staff_mid_rel) > 0.85 * space:
                continue
            return True, len(candidates)
    return False, len(candidates)


def classify_repeat_direction(
    layout: Any,
    detection: Any | None = None,
    *,
    box: Sequence[float] | None = None,
    system: Any | None = None,
    staff: Any | None = None,
    working_coords: bool = False,
) -> RepeatDirectionDetection:
    """Classify a repeat-barline candidate's dot side from page geometry.

    The candidate box may be supplied either in original page coordinates
    (``working_coords=False``; the layout deskew transform is applied) or as an
    already-working-coordinate ``box``.  Returns a direction in
    ``forward``/``backward``/``both``/``unknown`` with confidence and evidence.
    """

    if box is None:
        if detection is None:
            return RepeatDirectionDetection(
                "unknown", 0.0, "no candidate box or detection"
            )
        raw_box = (
            detection.box
            if isinstance(getattr(detection, "box", None), (list, tuple))
            else [
                float(detection.x1),
                float(detection.y1),
                float(detection.x2),
                float(detection.y2),
            ]
        )
        if working_coords:
            box = tuple(float(v) for v in raw_box)
        else:
            transform = getattr(layout, "to_working_box", None)
            box = (
                tuple(float(v) for v in transform(raw_box))
                if callable(transform)
                else tuple(float(v) for v in raw_box)
            )
    if len(box) != 4:
        return RepeatDirectionDetection("unknown", 0.0, "invalid candidate box")
    bx1, by1, bx2, by2 = (float(v) for v in box)
    cx = (bx1 + bx2) * 0.5
    cy = (by1 + by2) * 0.5

    if system is None:
        system = _system_for_point(layout, cx, cy)
    if system is None:
        return RepeatDirectionDetection(
            "unknown", 0.0, "candidate outside detected systems"
        )
    if staff is None:
        staff = _nearest_staff(system, cy)
    if staff is None:
        return RepeatDirectionDetection("unknown", 0.0, "no staff for candidate")

    space = max(1.0, float(getattr(staff, "space", 0.0) or getattr(system, "space", 1.0)))
    top = float(staff.top_y_at(cx))
    bottom = float(staff.bottom_y_at(cx))
    staff_height = bottom - top
    if staff_height < 1.5 * space:
        return RepeatDirectionDetection(
            "unknown", 0.05, "staff too short / single-line staff"
        )

    gray = _gray_image(layout)
    image_h, image_w = gray.shape[:2]
    x_abs0 = max(0, int(np.floor(cx - 2.7 * space)))
    x_abs1 = min(image_w, int(np.ceil(cx + 2.7 * space)))
    y_abs0 = max(0, int(np.floor(top - 0.6 * space)))
    y_abs1 = min(image_h, int(np.ceil(bottom + 0.6 * space)))
    if x_abs1 - x_abs0 < int(2.0 * space) or y_abs1 - y_abs0 < int(2.0 * space):
        return RepeatDirectionDetection("unknown", 0.0, "crop outside image")
    crop = gray[y_abs0:y_abs1, x_abs0:x_abs1]
    mask = text_ocr.ink_mask(crop)
    if mask.size == 0 or not np.any(mask):
        return RepeatDirectionDetection("unknown", 0.0, "empty crop")

    top_rel = top - float(y_abs0)
    bottom_rel = bottom - float(y_abs0)
    center_rel = cx - float(x_abs0)
    runs = _find_barline_runs(
        mask,
        staff_top_rel=top_rel,
        staff_bottom_rel=bottom_rel,
        space=space,
        center_rel=center_rel,
    )
    left_run, right_run = _find_barline_pair(runs, space=space)
    barline_pair = left_run is not None and right_run is not None
    barline_count = 2 if barline_pair else len(runs)
    if barline_pair:
        bar_min_x = float(x_abs0) + float(left_run["start"])
        bar_max_x = float(x_abs0) + float(right_run["end"])
        barline_x = 0.5 * (bar_min_x + bar_max_x)
    elif runs:
        bar_min_x = float(x_abs0) + float(runs[0]["start"])
        bar_max_x = float(x_abs0) + float(runs[0]["end"])
        barline_x = 0.5 * (bar_min_x + bar_max_x)
    else:
        bar_min_x = bar_max_x = cx
        barline_x = None

    clean = _remove_staff_lines(
        mask, staff, x_abs0=x_abs0, y_abs0=y_abs0, space=space
    )
    num, _labels, stats, centroids = cv2.connectedComponentsWithStats(
        (clean > 0).astype(np.uint8) * 255, 8
    )
    dots: list[dict[str, float]] = []
    min_area = max(6.0, 0.010 * space * space)
    max_area = 0.20 * space * space
    min_dim = max(2.0, 0.10 * space)
    max_dim = max(4.0, 0.50 * space)
    for label in range(1, num):
        x, y, w, h, area = (int(v) for v in stats[label])
        if area < min_area or area > max_area:
            continue
        if w < min_dim or h < min_dim or w > max_dim or h > max_dim:
            continue
        aspect = float(w) / float(max(1, h))
        if not (0.40 <= aspect <= 2.50):
            continue
        fill = float(area) / float(max(1, w * h))
        if fill < 0.32:
            continue
        cy_rel = float(centroids[label][1])
        if not (
            top_rel + 0.12 * space <= cy_rel <= bottom_rel - 0.12 * space
        ):
            continue
        dots.append(
            {
                "cx": float(x_abs0) + float(centroids[label][0]),
                "cy": float(y_abs0) + cy_rel,
                "area": float(area),
            }
        )

    left_pair = False
    right_pair = False
    dots_left = 0
    dots_right = 0
    staff_mid = 0.5 * (top + bottom)
    if barline_pair:
        left_pair, dots_left = _dot_pair_for_side(
            dots,
            side="left",
            bar_min_x=bar_min_x,
            bar_max_x=bar_max_x,
            staff_mid_rel=staff_mid,
            space=space,
        )
        right_pair, dots_right = _dot_pair_for_side(
            dots,
            side="right",
            bar_min_x=bar_min_x,
            bar_max_x=bar_max_x,
            staff_mid_rel=staff_mid,
            space=space,
        )

    if left_pair and right_pair:
        direction = "both"
        reason = "dot pairs on both sides of double barline"
    elif left_pair:
        direction = "backward"
        reason = "dot pair left of double barline"
    elif right_pair:
        direction = "forward"
        reason = "dot pair right of double barline"
    else:
        direction = "unknown"
        if not barline_pair:
            reason = "no double barline pair"
        elif left_run is not None and right_run is not None:
            reason = "double barline without two-dot repeat pair"
        else:
            reason = "no repeat dots"

    if direction in {"forward", "backward", "both"}:
        confidence = 0.55 + (0.20 if barline_pair else 0.0) + (0.15 if left_pair or right_pair else 0.0)
        if direction == "both":
            confidence -= 0.05
        confidence = max(0.0, min(0.95, confidence))
    elif barline_pair:
        confidence = 0.35
    elif runs:
        confidence = 0.15
    else:
        confidence = 0.05
    return RepeatDirectionDetection(
        direction=direction,
        confidence=round(float(confidence), 4),
        reason=reason,
        barline_x=barline_x,
        dots_left=int(dots_left),
        dots_right=int(dots_right),
        barline_count=int(barline_count),
        barline_pair=bool(barline_pair),
    )


def detect_repeat_signs(
    layout: Any,
    *,
    min_confidence: float = 0.55,
) -> list[RepeatSignDetection]:
    """Scan printed bar starts/ends for repeat signs missed by the detector.

    Each bar's left edge is checked for a forward (or double) repeat and its
    right edge for a backward (or double) repeat using the same geometric
    dot-side classifier.  Only confident classifications are returned.
    """

    out: dict[tuple[int, str], RepeatSignDetection] = {}
    systems = list(getattr(layout, "systems", ()) or ())
    for system in systems:
        staves = list(getattr(system, "staves", ()) or ())
        if not staves:
            continue
        staff = staves[0]
        space = max(1.0, float(getattr(staff, "space", 0.0) or getattr(system, "space", 1.0)))
        for bar in list(getattr(system, "bars", ()) or ()):
            for edge, x in (("start", float(bar.x0)), ("end", float(bar.x1))):
                top = float(staff.top_y_at(x))
                bottom = float(staff.bottom_y_at(x))
                box = (
                    x - 2.2 * space,
                    top - 0.5 * space,
                    x + 2.2 * space,
                    bottom + 0.5 * space,
                )
                det = classify_repeat_direction(
                    layout,
                    box=box,
                    system=system,
                    staff=staff,
                    working_coords=True,
                )
                if det.confidence < float(min_confidence):
                    continue
                directions: list[str] = []
                if edge == "start" and det.direction in {"forward", "both"}:
                    directions.append("forward")
                if edge == "end" and det.direction in {"backward", "both"}:
                    directions.append("backward")
                if edge == "start" and det.direction == "backward":
                    # A backward repeat at the left edge of a bar belongs to
                    # the previous bar's end; handled by its end-edge scan.
                    continue
                if edge == "end" and det.direction == "forward":
                    continue
                for direction in directions:
                    key = (int(bar.bar_index), direction)
                    out.setdefault(
                        key,
                        RepeatSignDetection(
                            bar_index=int(bar.bar_index),
                            direction=direction,
                            confidence=float(det.confidence),
                            box=tuple(float(v) for v in box),
                            reason=det.reason,
                        ),
                    )
    return [out[key] for key in sorted(out)]


__all__ = [
    "RepeatDirectionDetection",
    "RepeatSignDetection",
    "classify_repeat_direction",
    "detect_repeat_signs",
]
