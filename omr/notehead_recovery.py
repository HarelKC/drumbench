"""Conservative recovery of open hi-hat (circle-x) glyphs.

The trained detector can miss above-staff open hi-hat glyphs (circle-x
noteheads) in three ways:

1. an open-hat box is mislabeled as a low/medium-confidence
   ``repeat_barline`` (repeat-direction analysis then rejects the box as an
   intra-bar false repeat, losing the notehead),
2. it is emitted as a plain closed ``notehead_x`` at the hi-hat position, or
3. no notehead detection is emitted at all.

All three paths use the same deterministic OpenCV pixel verification:

* staff lines are removed with the fitted staff equations,
* tall narrow stems are removed morphologically so the notehead becomes an
  isolated component,
* the component must sit at a valid above-staff hi-hat position, have
  notehead-like size/aspect/fill, contain enclosed ring/cross holes, and (for
  the very conservative one-hole fallback) a nearly full-width cross bar with
  ink in all four ring quadrants.

Verified ``repeat_barline`` seeds are replaced with ``notehead_circle_x``
detections (``source=geometric_open_hat_recovery``).  Plain ``notehead_x``
detections whose pixels show a ring/cross glyph are reclassified in place
keeping their original box and confidence
(``source=geometric_open_hat_reclass``).  Finally a seedless scan of each
staff's above-staff band recovers verified ring/cross components not covered
by any existing notehead/recovery box
(``source=geometric_open_hat_seedless``).  True barlines, stems, beams, text
and ambiguous shapes are left untouched; duplicate detections are suppressed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import cv2
import numpy as np

try:  # package import
    from . import repeats as repeat_geometry
    from . import text_ocr
    from .infer import CLASSES, Detection
except ImportError:  # pragma: no cover - direct script execution
    import repeats as repeat_geometry  # type: ignore
    import text_ocr  # type: ignore
    from infer import CLASSES, Detection  # type: ignore


#: Minimum confidence used when asking the detector for potential repeat seeds.
#: One of the Rosanna open-hat boxes is emitted at ~0.047 confidence, so the
#: scanner decodes down to this threshold and later applies the user's normal
#: confidence filter to everything except verified recovered noteheads.
SEED_CONF = 0.04

SOURCE_REPEAT = "geometric_open_hat_recovery"
SOURCE_RECLASS = "geometric_open_hat_reclass"
SOURCE_SEEDLESS = "geometric_open_hat_seedless"

NOTEHEAD_CLASSES = frozenset(
    {
        "notehead_normal_filled",
        "notehead_normal_open",
        "notehead_x",
        "notehead_circle_x",
        "notehead_diamond",
        "notehead_triangle",
    }
)


@dataclass(frozen=True)
class RecoveredNotehead:
    """One verified open-hat notehead emitted or reclassified geometrically."""

    seed_box: tuple[float, float, float, float]
    seed_confidence: float
    box: tuple[float, float, float, float]
    staff_position: float
    glyph_width: float
    glyph_height: float
    holes: int
    fill_ratio: float
    quality: float
    source: str = SOURCE_REPEAT

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed_box": [round(float(v), 2) for v in self.seed_box],
            "seed_confidence": round(float(self.seed_confidence), 6),
            "box": [round(float(v), 2) for v in self.box],
            "staff_position": round(float(self.staff_position), 3),
            "glyph_width": round(float(self.glyph_width), 2),
            "glyph_height": round(float(self.glyph_height), 2),
            "holes": int(self.holes),
            "fill_ratio": round(float(self.fill_ratio), 3),
            "quality": round(float(self.quality), 3),
            "source": self.source,
        }


@dataclass
class NoteheadRecoveryReport:
    """Summary of seed/reclass/seedless recoveries for ``detections.json``."""

    scanned_repeat_seeds: int = 0
    scanned_notehead_x: int = 0
    scanned_staves: int = 0
    recovered: list[RecoveredNotehead] = field(default_factory=list)
    rejected: dict[str, int] = field(default_factory=dict)
    suppressed_duplicates: int = 0
    seedless_suppressed_duplicates: int = 0

    @property
    def recovered_count(self) -> int:
        return len(self.recovered)

    @property
    def reclassified_count(self) -> int:
        return sum(1 for item in self.recovered if item.source == SOURCE_RECLASS)

    @property
    def seedless_recovered_count(self) -> int:
        return sum(1 for item in self.recovered if item.source == SOURCE_SEEDLESS)

    def to_dict(self) -> dict[str, Any]:
        by_source: dict[str, int] = {}
        for item in self.recovered:
            by_source[item.source] = by_source.get(item.source, 0) + 1
        return {
            "method": "geometric_open_hat_recovery",
            "seed_class": "repeat_barline",
            "seed_conf": SEED_CONF,
            "scanned_repeat_seeds": int(self.scanned_repeat_seeds),
            "scanned_notehead_x": int(self.scanned_notehead_x),
            "scanned_staves": int(self.scanned_staves),
            "recovered_count": int(self.recovered_count),
            "reclassified_count": int(self.reclassified_count),
            "seedless_recovered_count": int(self.seedless_recovered_count),
            "recovered_by_source": dict(sorted(by_source.items())),
            "suppressed_duplicates": int(self.suppressed_duplicates),
            "seedless_suppressed_duplicates": int(
                self.seedless_suppressed_duplicates
            ),
            "recovered": [item.to_dict() for item in self.recovered],
            "rejected_by_reason": {
                str(key): int(value)
                for key, value in sorted(self.rejected.items())
            },
        }


def _working_box(layout: Any, det: Detection) -> tuple[float, float, float, float]:
    transform = getattr(layout, "to_working_box", None)
    if callable(transform):
        box = transform(det.box)
        return tuple(float(v) for v in box)  # type: ignore[return-value]
    return (float(det.x1), float(det.y1), float(det.x2), float(det.y2))


def _to_original_box(
    layout: Any, box: Sequence[float]
) -> tuple[float, float, float, float]:
    transform = getattr(layout, "to_original_box", None)
    if callable(transform):
        mapped = transform(box)
        return tuple(float(v) for v in mapped)  # type: ignore[return-value]
    return tuple(float(v) for v in box)  # type: ignore[return-value]


def _gray_image(layout: Any) -> np.ndarray:
    image = np.asarray(layout.working_image)
    if image.ndim == 2:
        return image.astype(np.uint8, copy=False)
    if image.shape[2] == 1:
        return image[..., 0].astype(np.uint8, copy=False)
    return cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2GRAY)


def _staff_space(system: Any, staff: Any) -> float:
    return max(
        1.0,
        float(
            getattr(staff, "space", 0.0)
            or getattr(system, "space", 0.0)
            or 1.0
        ),
    )


def _find_staff_system(
    layout: Any,
    box: Sequence[float],
) -> tuple[Any | None, Any | None]:
    """Choose the system/staff whose vertical band is nearest the seed box."""

    bx1, by1, bx2, by2 = (float(v) for v in box)
    cx = (bx1 + bx2) * 0.5
    systems = list(getattr(layout, "systems", ()) or ())
    best: tuple[float, Any, Any] | None = None
    for system in systems:
        staves = list(getattr(system, "staves", ()) or ())
        if not staves:
            continue
        space = max(1.0, float(getattr(system, "space", 0.0) or 1.0))
        for staff in staves:
            # Systems span a horizontal range; reject boxes far outside it.
            x0 = float(getattr(staff, "x0", getattr(system, "x0", 0.0)))
            x1 = float(getattr(staff, "x1", getattr(system, "x1", 1e9)))
            if not (x0 - 2.0 * space <= cx <= x1 + 2.0 * space):
                continue
            top = float(staff.top_y_at(cx))
            bottom = float(staff.bottom_y_at(cx))
            band_top = top - 4.5 * space
            band_bottom = bottom + 1.0 * space
            if by2 < band_top or by1 > band_bottom:
                continue
            # Distance between the seed box vertical interval and staff span.
            distance = 0.0
            if by2 < top:
                distance = top - by2
            elif by1 > bottom:
                distance = by1 - bottom
            else:
                # Prefer systems whose staff overlaps the lower part of the box.
                overlap = min(by2, bottom) - max(by1, top)
                distance = -max(0.0, overlap)
            if best is None or distance < best[0]:
                best = (distance, system, staff)
    if best is None:
        return None, None
    return best[1], best[2]


def _component_holes(component: np.ndarray) -> tuple[int, float]:
    contours, hierarchy = cv2.findContours(
        component, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:
        return 0, 0.0
    holes = 0
    hole_area = 0.0
    for index, contour in enumerate(contours):
        if hierarchy[0][index][3] != -1:
            holes += 1
            hole_area += float(cv2.contourArea(contour))
    return holes, hole_area


def _component_geometry(
    component: np.ndarray,
    *,
    width: float,
    height: float,
    area: float,
    space: float,
) -> tuple[int, float, float] | None:
    """Verify hole/cross geometry of one isolated notehead component.

    Returns ``(holes, hole_frac, fill)`` or ``None``.  Zero-hole components
    (plain closed x noteheads, stems, beams) are always rejected.  Components
    with two or more enclosed holes use the original conservative thresholds.
    A one-hole fallback (needed when scan blur merges one ring hole) requires a
    much tighter size/aspect/fill match plus a full-width horizontal cross bar
    and ink in all four ring quadrants, so a plain closed x or random shape
    cannot pass.
    """

    if width <= 0.0 or height <= 0.0 or area <= 0.0:
        return None
    aspect = width / max(1.0, height)
    fill = float(area) / float(max(1.0, width * height))
    holes, hole_area = _component_holes(component)
    hole_frac = hole_area / float(max(1.0, width * height))
    if holes >= 2:
        if not (0.035 <= hole_frac <= 0.55):
            return None
        return int(holes), float(hole_frac), float(fill)
    if holes != 1:
        return None
    # Tight fallback for ring+cross glyphs whose upper/lower hole leaked due to
    # scan blur: narrower geometry and explicit ring/cross pixel checks.
    if not (0.004 <= hole_frac <= 0.35):
        return None
    if not (1.30 <= aspect <= 2.25):
        return None
    if not (0.34 <= fill <= 0.56):
        return None
    if not (1.40 * space <= width <= 2.35 * space):
        return None
    if not (0.80 * space <= height <= 1.50 * space):
        return None
    h, w = component.shape[:2]
    if h < 4 or w < 4:
        return None
    ink = component > 0
    ya = max(1, int(np.floor(0.20 * h)))
    yb = min(h - 1, int(np.ceil(0.80 * h)))
    if yb <= ya:
        return None
    row_cov = ink[ya:yb].sum(axis=1).astype(np.float64) / float(max(1, w))
    if float(row_cov.max()) < 0.85:
        return None
    mid_y = max(1, h // 2)
    mid_x = max(1, w // 2)
    quadrants = (
        ink[:mid_y, :mid_x],
        ink[:mid_y, mid_x:],
        ink[mid_y:, :mid_x],
        ink[mid_y:, mid_x:],
    )
    if any(
        q.size == 0 or float(q.mean()) < 0.12 for q in quadrants
    ):
        return None
    return int(holes), float(hole_frac), float(fill)


def _glyph_quality(aspect: float, fill: float, holes: int) -> float:
    aspect_score = max(0.0, 1.0 - abs(aspect - 1.55) / 1.25)
    fill_score = max(0.0, 1.0 - abs(fill - 0.58) / 0.35)
    hole_bonus = min(1.0, 0.65 + 0.12 * min(holes, 3))
    return max(
        0.0,
        min(1.0, 0.45 * aspect_score + 0.35 * fill_score + 0.20 * hole_bonus),
    )


def _extract_open_hat_glyph(
    gray: np.ndarray,
    staff: Any,
    seed_box: Sequence[float],
    space: float,
) -> dict[str, Any] | None:
    """Locate and verify a circle-x glyph above the staff near *seed_box*."""

    bx1, by1, bx2, by2 = (float(v) for v in seed_box)
    cx = (bx1 + bx2) * 0.5
    top_y = float(staff.top_y_at(cx))
    image_h, image_w = gray.shape[:2]

    xa = max(0, int(np.floor(bx1 - 1.0 * space)))
    xb = min(image_w, int(np.ceil(bx2 + 1.0 * space)))
    y0_candidates = [
        float(staff.top_y_at(float(x))) for x in (xa, cx, xb - 1)
    ]
    y1_candidates = list(y0_candidates)
    ya = max(0, int(np.floor(min(y0_candidates) - 4.0 * space)))
    # Restrict the search to above the top staff line; the glyph must sit in
    # the hi-hat zone above the staff, not on/below middle lines.
    yb = min(image_h, int(np.ceil(max(y1_candidates) - 0.02 * space)))
    if xb - xa < max(4, int(round(1.5 * space))) or yb - ya < max(
        4, int(round(1.0 * space))
    ):
        return None

    crop = gray[ya:yb, xa:xb]
    mask = text_ocr.ink_mask(crop)
    if mask.size == 0 or not np.any(mask):
        return None
    mask = repeat_geometry._remove_staff_lines(
        mask, staff, x_abs0=xa, y_abs0=ya, space=space
    )
    if not np.any(mask):
        return None

    # Strip tall narrow stems (including slightly slanted ones) so the
    # notehead becomes its own connected component.  The vertical kernel is
    # taller than an open-hat notehead (~1.1-1.2 staff spaces).
    stem_h = max(5, int(round(1.45 * space)))
    stem_w = max(1, int(round(0.10 * space)))
    vertical = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (stem_w, stem_h)),
    )
    if np.any(vertical):
        dw = max(3, int(round(0.25 * space)) | 1)
        dh = max(3, int(round(0.20 * space)) | 1)
        vertical = cv2.dilate(
            vertical,
            cv2.getStructuringElement(cv2.MORPH_RECT, (dw, dh)),
        )
        mask = cv2.subtract(mask, vertical)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    if not np.any(mask):
        return None

    num, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), 8
    )
    candidates: list[dict[str, Any]] = []
    seed_width = max(1.0, bx2 - bx1)
    for label in range(1, num):
        x, y, w, h, area = (int(v) for v in stats[label])
        if area < 0.25 * space * space:
            continue
        width = float(w)
        height = float(h)
        aspect = width / max(1.0, height)
        fill = float(area) / float(max(1, w * h))
        if not (0.75 * space <= width <= 2.8 * space):
            continue
        if not (0.45 * space <= height <= 1.75 * space):
            continue
        if not (1.05 <= aspect <= 2.60):
            continue
        if not (0.32 <= fill <= 0.85):
            continue
        component = (
            (labels[y : y + h, x : x + w] == label).astype(np.uint8) * 255
        )
        metrics = _component_geometry(
            component,
            width=width,
            height=height,
            area=float(area),
            space=space,
        )
        if metrics is None:
            continue
        holes, _hole_frac, fill = metrics

        gx1 = float(xa + x)
        gy1 = float(ya + y)
        gx2 = gx1 + width
        gy2 = gy1 + height
        gcx = (gx1 + gx2) * 0.5
        gcy = (gy1 + gy2) * 0.5
        # Require the glyph to sit entirely/nearly entirely above the top line
        # and at a valid above-staff drum position (top line = 0).
        line_y = float(staff.top_y_at(gcx))
        if gy2 > line_y + 0.12 * space:
            continue
        position = (gcy - line_y) / (space * 0.5)
        if not (-3.5 <= position <= 0.0):
            continue
        # The glyph must correspond to the repeat seed box, not an unrelated
        # nearby symbol in the crop.
        overlap_x = min(gx2, bx2) - max(gx1, bx1)
        if overlap_x < 0.30 * min(width, seed_width):
            continue
        if not (by1 - 1.0 * space <= gcy <= by2 + 1.0 * space):
            continue
        if not (bx1 - 0.75 * space <= gcx <= bx2 + 0.75 * space):
            continue

        quality = _glyph_quality(aspect, fill, holes)
        candidates.append(
            {
                "box": (gx1, gy1, gx2, gy2),
                "width": width,
                "height": height,
                "position": float(position),
                "holes": int(holes),
                "fill": float(fill),
                "quality": float(quality),
            }
        )
    if not candidates:
        return None
    candidates.sort(
        key=lambda item: (
            -float(item["quality"]),
            -float(item["width"]) * float(item["height"]),
            float(item["position"]),
        )
    )
    return candidates[0]


def _scan_staff_open_hat_glyphs(
    gray: np.ndarray,
    staff: Any,
    space: float,
) -> list[dict[str, Any]]:
    """Find all verified circle-x components in one staff's above-staff band."""

    image_h, image_w = gray.shape[:2]
    xa = max(0, int(np.floor(float(getattr(staff, "x0", 0.0)))))
    xb = min(image_w, int(np.ceil(float(getattr(staff, "x1", image_w)))))
    if xb - xa < max(4, int(round(1.5 * space))):
        return []
    sample_xs = np.linspace(xa, max(xa, xb - 1), num=5)
    tops = [float(staff.top_y_at(float(x))) for x in sample_xs]
    ya = max(0, int(np.floor(min(tops) - 4.0 * space)))
    yb = min(image_h, int(np.ceil(max(tops) - 0.02 * space)))
    if yb - ya < max(4, int(round(1.0 * space))):
        return []

    crop = gray[ya:yb, xa:xb]
    mask = text_ocr.ink_mask(crop)
    if mask.size == 0 or not np.any(mask):
        return []
    mask = repeat_geometry._remove_staff_lines(
        mask, staff, x_abs0=xa, y_abs0=ya, space=space
    )
    if not np.any(mask):
        return []
    stem_h = max(5, int(round(1.45 * space)))
    stem_w = max(1, int(round(0.10 * space)))
    vertical = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (stem_w, stem_h)),
    )
    if np.any(vertical):
        dw = max(3, int(round(0.25 * space)) | 1)
        dh = max(3, int(round(0.20 * space)) | 1)
        vertical = cv2.dilate(
            vertical,
            cv2.getStructuringElement(cv2.MORPH_RECT, (dw, dh)),
        )
        mask = cv2.subtract(mask, vertical)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    if not np.any(mask):
        return []

    num, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), 8
    )
    candidates: list[dict[str, Any]] = []
    for label in range(1, num):
        x, y, w, h, area = (int(v) for v in stats[label])
        if area < 0.25 * space * space:
            continue
        width = float(w)
        height = float(h)
        aspect = width / max(1.0, height)
        fill = float(area) / float(max(1, w * h))
        if not (0.75 * space <= width <= 2.8 * space):
            continue
        if not (0.45 * space <= height <= 1.75 * space):
            continue
        if not (1.05 <= aspect <= 2.60):
            continue
        if not (0.32 <= fill <= 0.85):
            continue
        component = (
            (labels[y : y + h, x : x + w] == label).astype(np.uint8) * 255
        )
        metrics = _component_geometry(
            component,
            width=width,
            height=height,
            area=float(area),
            space=space,
        )
        if metrics is None:
            continue
        holes, _hole_frac, fill = metrics
        gx1 = float(xa + x)
        gy1 = float(ya + y)
        gx2 = gx1 + width
        gy2 = gy1 + height
        gcx = (gx1 + gx2) * 0.5
        gcy = (gy1 + gy2) * 0.5
        line_y = float(staff.top_y_at(gcx))
        if gy2 > line_y + 0.12 * space:
            continue
        position = (gcy - line_y) / (space * 0.5)
        if not (-3.5 <= position <= 0.0):
            continue
        quality = _glyph_quality(aspect, fill, holes)
        candidates.append(
            {
                "box": (gx1, gy1, gx2, gy2),
                "width": width,
                "height": height,
                "position": float(position),
                "holes": int(holes),
                "fill": float(fill),
                "quality": float(quality),
            }
        )
    return candidates


def _overlaps_existing_notehead(
    glyph_box: Sequence[float],
    existing: Sequence[tuple[float, float, float, float]],
    space: float,
) -> bool:
    gx1, gy1, gx2, gy2 = (float(v) for v in glyph_box)
    gcx = (gx1 + gx2) * 0.5
    gcy = (gy1 + gy2) * 0.5
    for ex1, ey1, ex2, ey2 in existing:
        ecx = (ex1 + ex2) * 0.5
        ecy = (ey1 + ey2) * 0.5
        if abs(ecx - gcx) > 0.75 * space or abs(ecy - gcy) > 0.75 * space:
            continue
        iw = max(0.0, min(gx2, ex2) - max(gx1, ex1))
        ih = max(0.0, min(gy2, ey2) - max(gy1, ey1))
        inter = iw * ih
        min_area = min(
            max(1.0, (gx2 - gx1) * (gy2 - gy1)),
            max(1.0, (ex2 - ex1) * (ey2 - ey1)),
        )
        if inter / min_area >= 0.35:
            return True
    return False


def _inside_system_bar(
    system: Any,
    glyph_box: Sequence[float],
    space: float,
) -> bool:
    """Require an above-staff glyph to sit clearly inside a printed bar."""

    gx1, _gy1, gx2, _gy2 = (float(v) for v in glyph_box)
    gcx = (gx1 + gx2) * 0.5
    system_x0 = float(getattr(system, "x0", 0.0))
    system_x1 = float(getattr(system, "x1", 1e9))
    if gx2 <= system_x0 or gx1 >= system_x1:
        return False
    # Keep away from clef/time-signature material at the system start.
    if gcx < system_x0 + 1.0 * space:
        return False
    margin = 0.35 * space
    bars = list(getattr(system, "bars", ()) or ())
    if not bars:
        return (
            gx1 >= system_x0 + margin and gx2 <= system_x1 - margin
        )
    bar = next(
        (item for item in bars if item.x0 <= gcx <= item.x1),
        None,
    )
    if bar is None:
        return False
    if gx1 < float(bar.x0) + margin or gx2 > float(bar.x1) - margin:
        return False
    return True


def _detection_survivor_checker(
    det_list: Sequence[Detection],
    existing_noteheads: Sequence[Detection] | None,
) -> Any:
    if existing_noteheads is None:
        return lambda det: det.class_name in NOTEHEAD_CLASSES
    ids = {id(det) for det in existing_noteheads}
    keys = {
        (
            det.class_name,
            round(float(det.confidence), 6),
            round(float(det.x1), 3),
            round(float(det.y1), 3),
            round(float(det.x2), 3),
            round(float(det.y2), 3),
        )
        for det in existing_noteheads
    }

    def check(det: Detection) -> bool:
        if det.class_name not in NOTEHEAD_CLASSES:
            return False
        if id(det) in ids:
            return True
        return (
            det.class_name,
            round(float(det.confidence), 6),
            round(float(det.x1), 3),
            round(float(det.y1), 3),
            round(float(det.x2), 3),
            round(float(det.y2), 3),
        ) in keys

    return check


def recover_open_hat_noteheads(
    layout: Any,
    detections: Sequence[Detection],
    *,
    existing_noteheads: Sequence[Detection] | None = None,
) -> tuple[list[Detection], NoteheadRecoveryReport, list[str]]:
    """Recover/reclassify verified open hi-hat (circle-x) noteheads.

    Three conservative passes run in order:

    1. ``repeat_barline`` seeds enclosing a verified glyph are replaced by
       ``notehead_circle_x`` detections;
    2. surviving ``notehead_x`` detections at a verified ring/cross glyph are
       reclassified to ``notehead_circle_x`` keeping their box/confidence;
    3. each staff's above-staff band is scanned for residual verified glyphs
       not overlapping any existing notehead/recovery box.

    Returns ``(detections, report, warnings)``.  Duplicate detections are
    suppressed rather than emitted twice.
    """

    det_list = list(detections)
    report = NoteheadRecoveryReport()
    warnings: list[str] = []
    is_surviving = _detection_survivor_checker(det_list, existing_noteheads)

    # Only surviving (post-threshold) noteheads suppress duplicate recovery.
    # Low confidence mislabeled fragments are filtered out and must not block
    # a verified open-hat recovery.
    if existing_noteheads is None:
        existing = [
            _working_box(layout, det)
            for det in det_list
            if det.class_name in NOTEHEAD_CLASSES
        ]
    else:
        existing = [
            _working_box(layout, det)
            for det in existing_noteheads
            if det.class_name in NOTEHEAD_CLASSES
        ]

    gray = _gray_image(layout)
    recovered_by_index: dict[int, Detection] = {}
    removed_indices: set[int] = set()
    recovered_locations: list[tuple[float, float, float, float]] = []

    # --- Pass 1: repeat_barline seeds enclosing an open-hat glyph -----------
    seed_indices = [
        index
        for index, det in enumerate(det_list)
        if det.class_name == "repeat_barline"
    ]
    report.scanned_repeat_seeds = len(seed_indices)

    # Deterministic order: highest confidence first, then geometry.
    seed_indices.sort(
        key=lambda idx: (
            -float(det_list[idx].confidence),
            float(det_list[idx].y1),
            float(det_list[idx].x1),
        )
    )
    for index in seed_indices:
        seed = det_list[index]
        working = _working_box(layout, seed)
        bx1, by1, bx2, by2 = working
        if bx2 <= bx1 or by2 <= by1:
            report.rejected["invalid_box"] = (
                report.rejected.get("invalid_box", 0) + 1
            )
            continue
        system, staff = _find_staff_system(layout, working)
        if system is None or staff is None:
            report.rejected["outside_system"] = (
                report.rejected.get("outside_system", 0) + 1
            )
            continue
        space = _staff_space(system, staff)
        glyph = _extract_open_hat_glyph(gray, staff, working, space)
        if glyph is None:
            report.rejected["no_verified_glyph"] = (
                report.rejected.get("no_verified_glyph", 0) + 1
            )
            continue

        glyph_box = tuple(float(v) for v in glyph["box"])
        duplicate_of_existing = _overlaps_existing_notehead(
            glyph_box, existing, space
        )
        duplicate_of_recovered = _overlaps_existing_notehead(
            glyph_box, recovered_locations, space
        )
        removed_indices.add(index)
        if duplicate_of_existing or duplicate_of_recovered:
            report.suppressed_duplicates += 1
            report.rejected["duplicate_existing_notehead"] = (
                report.rejected.get("duplicate_existing_notehead", 0) + 1
            )
            if duplicate_of_existing:
                warnings.append(
                    "repeat_barline candidate near "
                    f"({(bx1 + bx2) * 0.5:.1f}, {(by1 + by2) * 0.5:.1f}) "
                    "overlaps an existing notehead; suppressed duplicate "
                    "open-hat recovery"
                )
            continue

        original_box = _to_original_box(layout, glyph_box)
        quality = float(glyph["quality"])
        # Pixel verification is strong; keep the recovered detection above
        # the standard confidence threshold while staying deterministic.
        confidence = round(max(float(seed.confidence), 0.72 + 0.18 * quality), 6)
        recovered = Detection(
            class_id=CLASSES.index("notehead_circle_x"),
            class_name="notehead_circle_x",
            confidence=confidence,
            x1=float(original_box[0]),
            y1=float(original_box[1]),
            x2=float(original_box[2]),
            y2=float(original_box[3]),
            source=SOURCE_REPEAT,
        )
        recovered_by_index[index] = recovered
        recovered_locations.append(glyph_box)
        report.recovered.append(
            RecoveredNotehead(
                seed_box=working,
                seed_confidence=float(seed.confidence),
                box=original_box,
                staff_position=float(glyph["position"]),
                glyph_width=float(glyph["width"]),
                glyph_height=float(glyph["height"]),
                holes=int(glyph["holes"]),
                fill_ratio=float(glyph["fill"]),
                quality=quality,
                source=SOURCE_REPEAT,
            )
        )

    out: list[Detection] = []
    for index, det in enumerate(det_list):
        if index in removed_indices:
            recovered = recovered_by_index.get(index)
            if recovered is not None:
                out.append(recovered)
            continue
        out.append(det)

    # --- Pass 2: reclassify surviving closed-X noteheads --------------------
    reclass_targets = [
        index
        for index, det in enumerate(out)
        if det.class_name == "notehead_x" and is_surviving(det)
    ]
    report.scanned_notehead_x = len(reclass_targets)
    for index in reclass_targets:
        det = out[index]
        working = _working_box(layout, det)
        if working[2] <= working[0] or working[3] <= working[1]:
            report.rejected["reclass_invalid_box"] = (
                report.rejected.get("reclass_invalid_box", 0) + 1
            )
            continue
        system, staff = _find_staff_system(layout, working)
        if system is None or staff is None:
            report.rejected["reclass_outside_system"] = (
                report.rejected.get("reclass_outside_system", 0) + 1
            )
            continue
        space = _staff_space(system, staff)
        glyph = _extract_open_hat_glyph(gray, staff, working, space)
        if glyph is None:
            report.rejected["reclass_plain_or_non_ring"] = (
                report.rejected.get("reclass_plain_or_non_ring", 0) + 1
            )
            continue
        glyph_box = tuple(float(v) for v in glyph["box"])
        other_circles = [
            _working_box(layout, other)
            for other_index, other in enumerate(out)
            if other_index != index
            and other.class_name == "notehead_circle_x"
            and is_surviving(other)
        ]
        if _overlaps_existing_notehead(glyph_box, other_circles, space):
            report.rejected["reclass_duplicate_existing_notehead"] = (
                report.rejected.get("reclass_duplicate_existing_notehead", 0) + 1
            )
            continue
        reclassified = Detection(
            class_id=CLASSES.index("notehead_circle_x"),
            class_name="notehead_circle_x",
            confidence=float(det.confidence),
            x1=float(det.x1),
            y1=float(det.y1),
            x2=float(det.x2),
            y2=float(det.y2),
            source=SOURCE_RECLASS,
        )
        out[index] = reclassified
        report.recovered.append(
            RecoveredNotehead(
                seed_box=working,
                seed_confidence=float(det.confidence),
                box=(
                    float(det.x1),
                    float(det.y1),
                    float(det.x2),
                    float(det.y2),
                ),
                staff_position=float(glyph["position"]),
                glyph_width=float(glyph["width"]),
                glyph_height=float(glyph["height"]),
                holes=int(glyph["holes"]),
                fill_ratio=float(glyph["fill"]),
                quality=float(glyph["quality"]),
                source=SOURCE_RECLASS,
            )
        )

    # --- Pass 3: seedless residual scan of above-staff bands ----------------
    occupied = [
        _working_box(layout, det)
        for det in out
        if det.class_name in NOTEHEAD_CLASSES
        and (
            is_surviving(det)
            or det.source in {SOURCE_REPEAT, SOURCE_RECLASS, SOURCE_SEEDLESS}
        )
    ]
    occupied.extend(recovered_locations)
    repeat_boxes = [
        _working_box(layout, det)
        for det in det_list
        if det.class_name == "repeat_barline"
    ]

    for system in list(getattr(layout, "systems", ()) or ()):
        for staff in list(getattr(system, "staves", ()) or ()):
            report.scanned_staves += 1
            space = _staff_space(system, staff)
            for glyph in _scan_staff_open_hat_glyphs(gray, staff, space):
                glyph_box = tuple(float(v) for v in glyph["box"])
                if _overlaps_existing_notehead(glyph_box, occupied, space):
                    report.seedless_suppressed_duplicates += 1
                    report.rejected["seedless_duplicate_existing_notehead"] = (
                        report.rejected.get(
                            "seedless_duplicate_existing_notehead", 0
                        )
                        + 1
                    )
                    continue
                if not _inside_system_bar(system, glyph_box, space):
                    report.rejected["seedless_near_barline"] = (
                        report.rejected.get("seedless_near_barline", 0) + 1
                    )
                    continue
                if _overlaps_existing_notehead(glyph_box, repeat_boxes, space):
                    report.rejected["seedless_near_repeat_box"] = (
                        report.rejected.get("seedless_near_repeat_box", 0) + 1
                    )
                    continue
                original_box = _to_original_box(layout, glyph_box)
                quality = float(glyph["quality"])
                confidence = round(min(0.97, 0.80 + 0.14 * quality), 6)
                detected = Detection(
                    class_id=CLASSES.index("notehead_circle_x"),
                    class_name="notehead_circle_x",
                    confidence=confidence,
                    x1=float(original_box[0]),
                    y1=float(original_box[1]),
                    x2=float(original_box[2]),
                    y2=float(original_box[3]),
                    source=SOURCE_SEEDLESS,
                )
                out.append(detected)
                occupied.append(glyph_box)
                recovered_locations.append(glyph_box)
                report.recovered.append(
                    RecoveredNotehead(
                        seed_box=glyph_box,
                        seed_confidence=0.0,
                        box=original_box,
                        staff_position=float(glyph["position"]),
                        glyph_width=float(glyph["width"]),
                        glyph_height=float(glyph["height"]),
                        holes=int(glyph["holes"]),
                        fill_ratio=float(glyph["fill"]),
                        quality=quality,
                        source=SOURCE_SEEDLESS,
                    )
                )

    return out, report, warnings


__all__ = [
    "NOTEHEAD_CLASSES",
    "SEED_CONF",
    "SOURCE_RECLASS",
    "SOURCE_REPEAT",
    "SOURCE_SEEDLESS",
    "NoteheadRecoveryReport",
    "RecoveredNotehead",
    "recover_open_hat_noteheads",
]
