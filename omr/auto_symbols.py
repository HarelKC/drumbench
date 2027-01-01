"""Classical analysis of page-level musical symbols (time signature, multi-rests, pickup).

Everything here is deterministic OpenCV/numpy plus the lightweight digit OCR
in :mod:`omr.text_ocr`; no network, trained model or extra dependency is used.

The routines work on a :class:`omr.layout.PageLayout` and its deskewed/working
image.  Coordinate values are working-image pixels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from . import text_ocr


@dataclass(frozen=True)
class TimeSignatureDetection:
    numerator: int | None
    denominator: int | None
    confidence: float
    uncertain: bool
    source: str = "ocr"
    candidates: tuple[dict[str, Any], ...] = ()

    @property
    def time_sig(self) -> tuple[int, int] | None:
        if self.numerator is None or self.denominator is None:
            return None
        return int(self.numerator), int(self.denominator)

    def to_dict(self) -> dict[str, Any]:
        return {
            "numerator": self.numerator,
            "denominator": self.denominator,
            "time_sig": (
                None
                if self.numerator is None or self.denominator is None
                else f"{int(self.numerator)}/{int(self.denominator)}"
            ),
            "confidence": round(float(self.confidence), 4),
            "uncertain": bool(self.uncertain),
            "source": self.source,
            "candidates": list(self.candidates),
        }


@dataclass(frozen=True)
class MultiRestDetection:
    bar_index: int
    count: int | None
    confidence: float
    uncertain: bool
    symbol_verified: bool
    source: str = "ocr"
    reason: str = ""
    digit_box: tuple[int, int, int, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "bar": int(self.bar_index),
            "count": None if self.count is None else int(self.count),
            "confidence": round(float(self.confidence), 4),
            "uncertain": bool(self.uncertain),
            "symbol_verified": bool(self.symbol_verified),
            "source": self.source,
            "reason": self.reason,
            "digit_box": (
                None if self.digit_box is None else [int(v) for v in self.digit_box]
            ),
        }


@dataclass(frozen=True)
class PickupDetection:
    detected: bool
    bar_index: int | None
    beats: float
    width_ratio: float = 0.0
    width: float = 0.0
    reference_width: float = 0.0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "detected": bool(self.detected),
            "bar": None if self.bar_index is None else int(self.bar_index),
            "beats": round(float(self.beats), 6),
            "width": round(float(self.width), 2),
            "reference_width": round(float(self.reference_width), 2),
            "width_ratio": round(float(self.width_ratio), 4),
            "reason": self.reason,
        }


def _gray_crop(layout: Any, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    image = np.asarray(layout.working_image)
    if image.ndim == 2:
        gray = image
    elif image.shape[2] == 1:
        gray = image[..., 0]
    else:
        gray = cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2GRAY)
    return np.ascontiguousarray(gray[y0:y1, x0:x1])


def _valid_time_signature(num: int | None, den: int | None) -> bool:
    if num is None or den is None:
        return False
    if not (1 <= int(num) <= 16):
        return False
    if int(den) not in (1, 2, 4, 8, 16):
        return False
    return True


# ---------------------------------------------------------------------------
# Time signature
# ---------------------------------------------------------------------------
def _time_signature_crops(
    layout: Any, system: Any
) -> list[tuple[np.ndarray, tuple[int, int, int, int], dict[str, Any]]]:
    """Return candidate stacked-glyph crops from a system's left region."""

    if not system.bars:
        return []
    image = np.asarray(layout.working_image)
    height, width = image.shape[:2]
    space = max(1.0, float(system.space))
    first_bar = system.bars[0]
    x_end = int(np.floor(first_bar.x0 - 0.15 * space))
    x_start = int(np.floor(max(0.0, first_bar.x0 - 4.25 * space)))
    if x_end - x_start < 12:
        return []
    x_end = min(width, x_end)
    x_start = max(0, x_start)
    sample_x = float(max(0, x_start + (x_end - x_start) * 0.5))
    top = min(
        system.top_y_at(float(x))
        for x in (x_start, sample_x, x_end)
    )
    bottom = max(
        system.bottom_y_at(float(x))
        for x in (x_start, sample_x, x_end)
    )
    y0 = int(np.floor(max(0.0, top - 2.2 * space)))
    y1 = int(np.ceil(min(float(height), bottom + 2.2 * space)))
    if y1 - y0 < 12:
        return []
    crop = _gray_crop(layout, x_start, y0, x_end, y1)
    mask = text_ocr.ink_mask(crop)
    if mask.size == 0:
        return []

    # Remove horizontal staff lines but keep digit strokes: a wide horizontal
    # opening cannot match a digit's horizontal bar (~1-1.5 spaces) when the
    # kernel spans >2 spaces.
    kernel_w = max(10, min(mask.shape[1] - 2, int(round(space * 2.6))))
    horiz = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 1)),
    )
    clean = cv2.subtract(mask, horiz)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(clean, 8)
    comps: list[tuple[int, int, int, int, int]] = []
    for label in range(1, num):
        x, y, w, h, area = (int(v) for v in stats[label])
        if area < max(8, int(0.02 * space * space)):
            continue
        # Drop residual long/thin staff fragments.
        if w > 2.2 * space and h < 0.55 * space:
            continue
        if h < 0.10 * space and w > 0.5 * space:
            continue
        comps.append((label, x, y, x + w, y + h))
    if not comps:
        return []

    # Cluster components by overlapping/adjacent x extents (top/bottom digits
    # share a column; clef bars form a separate cluster further left).
    comps.sort(key=lambda item: (item[1], item[2]))
    gap_tol = max(1.0, 0.12 * space)
    clusters: list[list[tuple[int, int, int, int, int]]] = []
    for comp in comps:
        placed = False
        for cluster in clusters:
            cx0 = min(item[1] for item in cluster)
            cx1 = max(item[3] for item in cluster)
            if comp[1] <= cx1 + gap_tol and comp[3] >= cx0 - gap_tol:
                cluster.append(comp)
                placed = True
                break
        if not placed:
            clusters.append([comp])

    out: list[tuple[np.ndarray, tuple[int, int, int, int], dict[str, Any]]] = []
    for cluster in clusters:
        bx0 = min(item[1] for item in cluster)
        by0 = min(item[2] for item in cluster)
        bx1 = max(item[3] for item in cluster)
        by1 = max(item[4] for item in cluster)
        labels_in_cluster = {item[0] for item in cluster}
        cluster_mask = np.zeros_like(labels, dtype=np.uint8)
        for label in labels_in_cluster:
            cluster_mask[labels == label] = 255
        sub = cluster_mask[by0:by1, bx0:bx1]
        if sub.size == 0:
            continue
        trim_x0 = 0
        trim_x1 = sub.shape[1]
        if (bx1 - bx0) > 2.8 * space:
            # Thin horizontal residuals from sloped staff lines can connect
            # the digit pair to neighbouring fragments.  Digit strokes have
            # much higher per-column ink than those 2-4 px line residues, so
            # trim the cluster horizontally by column density.
            col_sums = sub.astype(np.float64).sum(axis=0) / 255.0
            max_col = float(col_sums.max()) if col_sums.size else 0.0
            if max_col <= 0.0:
                continue
            col_threshold = max(0.35 * max_col, 0.45 * space)
            active_cols = np.flatnonzero(col_sums >= col_threshold)
            if active_cols.size == 0:
                continue
            trim_x0 = max(0, int(active_cols.min()) - 2)
            trim_x1 = min(sub.shape[1], int(active_cols.max()) + 3)
            sub = sub[:, trim_x0:trim_x1]
        row_sums = sub.astype(np.float64).sum(axis=1) / 255.0
        active_rows = np.flatnonzero(row_sums > 0.0)
        if active_rows.size == 0:
            continue
        trim_y0 = int(active_rows.min())
        trim_y1 = int(active_rows.max()) + 1
        sub = sub[trim_y0:trim_y1, :]
        new_bx0 = bx0 + trim_x0
        new_bx1 = bx0 + trim_x1
        new_by0 = by0 + trim_y0
        new_by1 = by0 + trim_y1
        cw = new_bx1 - new_bx0
        ch = new_by1 - new_by0
        if not (0.45 * space <= cw <= 3.6 * space):
            continue
        if not (2.20 * space <= ch <= 5.6 * space):
            continue
        center_x = x_start + (new_bx0 + new_bx1) * 0.5
        if center_x > first_bar.x0 - 0.05 * space:
            continue
        # A printed time signature sits between the clef and the first bar,
        # close to the barline; the clef sits nearer the left crop edge.
        if (x_start + new_bx1) < (first_bar.x0 - 3.0 * space):
            continue
        if new_bx0 < int(round(0.5 * space)):
            continue
        glyph = np.zeros((sub.shape[0] + 2, sub.shape[1] + 2), dtype=np.uint8)
        glyph[1 : 1 + sub.shape[0], 1 : 1 + sub.shape[1]] = sub
        glyph = cv2.morphologyEx(
            glyph,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
        )
        # Recognize expects dark ink on a white background.
        gray_glyph = 255 - glyph
        box = (
            x_start + new_bx0,
            y0 + new_by0,
            x_start + new_bx1,
            y0 + new_by1,
        )
        out.append(
            (
                gray_glyph,
                box,
                {
                    "system_index": int(system.index),
                    "cluster_width": int(cw),
                    "cluster_height": int(ch),
                },
            )
        )
    return out


def _time_signature_winner(
    accepted: Sequence[dict[str, Any]],
) -> tuple[tuple[int, int], float]:
    """Vote accepted candidates weighted by confidence; ties prefer confidence."""

    votes: dict[tuple[int, int], float] = {}
    best_conf: dict[tuple[int, int], float] = {}
    earliest_system: dict[tuple[int, int], int] = {}
    for cand in accepted:
        key = (int(cand["numerator"]), int(cand["denominator"]))
        votes[key] = votes.get(key, 0.0) + float(cand["confidence"])
        best_conf[key] = max(best_conf.get(key, 0.0), float(cand["confidence"]))
        sys_idx = int(cand.get("system_index", 0))
        earliest_system[key] = min(earliest_system.get(key, sys_idx), sys_idx)
    winner = max(
        votes,
        key=lambda key: (
            votes[key],
            best_conf[key],
            -earliest_system[key],
        ),
    )
    return winner, float(best_conf[winner])


def detect_time_signature(
    layout: Any,
    *,
    model_detections: Sequence[Any] | None = None,
    min_confidence: float = 0.45,
    min_margin: float = 0.015,
    min_similarity: float = 0.45,
) -> TimeSignatureDetection:
    """Read the printed time signature from the opening system via digit OCR.

    The opening time signature is normally printed only at the start of the
    first system, so that system is authoritative: if it yields a plausible
    valid signature, later systems are not scanned and cannot override it with
    unrelated bar-number/clef clusters.  Only when the first system has no
    plausible candidate do we fall back to later systems, and then candidates
    whose glyph cluster geometry looks like a bar number (too wide / wrong
    aspect ratio) are rejected.  ``model_detections`` is accepted for callers
    that have detector output, but the classical stacked-glyph path is
    authoritative (the detector's ``time_sig_digit`` box is unreliable on
    scans).
    """

    del model_detections  # kept in the signature for future hint fusion
    candidates: list[dict[str, Any]] = []
    systems = list(getattr(layout, "systems", ()) or ())
    if not systems:
        return TimeSignatureDetection(None, None, 0.0, True, "ocr")

    def _scan_system(system: Any) -> list[dict[str, Any]]:
        scanned: list[dict[str, Any]] = []
        for glyph_gray, box, meta in _time_signature_crops(layout, system):
            fraction = text_ocr.recognize_stacked_fraction(
                glyph_gray,
                min_confidence=min_confidence,
                min_margin=min_margin,
                min_similarity=min_similarity,
                deskew=False,
            )
            if fraction is None:
                continue
            valid = _valid_time_signature(
                fraction.numerator, fraction.denominator
            )
            cand = {
                **meta,
                "box": [int(v) for v in box],
                "numerator": int(fraction.numerator)
                if fraction.numerator is not None
                else None,
                "denominator": int(fraction.denominator)
                if fraction.denominator is not None
                else None,
                "confidence": round(float(fraction.confidence), 4),
                "uncertain": bool(fraction.uncertain or not valid),
                "numerator_text": fraction.numerator_text,
                "denominator_text": fraction.denominator_text,
            }
            scanned.append(cand)
        return scanned

    def _accepted(items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            cand
            for cand in items
            if not cand["uncertain"]
            and cand["numerator"] is not None
            and cand["denominator"] is not None
        ]

    # 1) Authoritative opening system.  Ignore later systems entirely when a
    # plausible signature is found here.
    primary_candidates = _scan_system(systems[0])
    candidates.extend(primary_candidates)
    primary_accepted = _accepted(primary_candidates)
    if primary_accepted:
        winner, winner_conf = _time_signature_winner(primary_accepted)
        return TimeSignatureDetection(
            numerator=winner[0],
            denominator=winner[1],
            confidence=winner_conf,
            uncertain=False,
            source="ocr",
            candidates=tuple(candidates),
        )

    # 2) Fallback: first system produced no plausible valid signature.  Scan
    # later systems but reject likely bar-number clusters (over-wide or wrong
    # stacked-glyph aspect ratio relative to real time-signature digits).
    for system in systems[1:]:
        space = max(1.0, float(getattr(system, "space", 1.0)))
        fallback_candidates = _scan_system(system)
        for cand in fallback_candidates:
            cw = float(cand.get("cluster_width", 0.0))
            ch = float(cand.get("cluster_height", 1.0))
            aspect = cw / max(1.0, ch)
            if aspect > 0.62 or cw > 2.6 * space:
                cand["uncertain"] = True
                cand["rejection"] = "likely_bar_number_geometry"
            cand["fallback_system"] = True
        candidates.extend(fallback_candidates)
    accepted = _accepted(candidates)
    if not accepted:
        best_conf = max((c["confidence"] for c in candidates), default=0.0)
        return TimeSignatureDetection(
            None,
            None,
            float(best_conf),
            True,
            "ocr",
            tuple(candidates),
        )

    winner, winner_conf = _time_signature_winner(accepted)
    return TimeSignatureDetection(
        numerator=winner[0],
        denominator=winner[1],
        confidence=winner_conf,
        uncertain=False,
        source="ocr",
        candidates=tuple(candidates),
    )


# ---------------------------------------------------------------------------
# Multi-measure rests
# ---------------------------------------------------------------------------
def _remove_staff_line_bands(
    mask: np.ndarray,
    system: Any,
    x_abs0: int,
    y_abs0: int,
) -> np.ndarray:
    """Zero narrow horizontal bands following every staff line equation."""

    out = mask.copy()
    h, w = out.shape[:2]
    if h == 0 or w == 0:
        return out
    space = max(1.0, float(system.space))
    xs = np.arange(x_abs0, x_abs0 + w, dtype=np.float64)
    for staff in system.staves:
        for line in staff.lines:
            ys = line.y_at(xs) - float(y_abs0)
            tol = max(
                2,
                int(round(space * 0.10))
                + int(round(max(1.0, float(line.thickness)) * 0.5)),
            )
            for col in range(w):
                yc = int(round(float(ys[col])))
                ya = max(0, yc - tol)
                yb = min(h, yc + tol + 1)
                if yb > ya:
                    out[ya:yb, col] = 0
    return out


def _diagonal_component_count(mask: np.ndarray, *, min_area: int) -> int:
    if mask.size == 0:
        return 0
    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8) * 255, 8
    )
    count = 0
    for label in range(1, num):
        x, y, w, h, area = (int(v) for v in stats[label])
        if area < int(min_area):
            continue
        ys, xs = np.nonzero(labels == label)
        if xs.size < 5:
            continue
        cov = np.cov(np.vstack([xs.astype(np.float64), ys.astype(np.float64)]))
        try:
            evals, evecs = np.linalg.eigh(cov)
        except np.linalg.LinAlgError:
            continue
        if evals.size < 2 or evals[1] <= 1e-9:
            continue
        direction = evecs[:, int(np.argmax(evals))]
        angle = abs(float(np.degrees(np.arctan2(direction[1], direction[0]))))
        if angle > 90.0:
            angle = 180.0 - angle
        elongation = float(np.sqrt(max(evals[1], 1e-9) / max(evals[0], 1e-9)))
        if 15.0 < angle < 80.0 and elongation > 1.35:
            count += 1
    return count


def _detect_multi_rest_bar(
    layout: Any,
    system: Any,
    bar: Any,
    *,
    min_confidence: float,
    min_margin: float,
    min_similarity: float,
) -> MultiRestDetection:
    image = np.asarray(layout.working_image)
    height, width = image.shape[:2]
    space = max(1.0, float(system.space))
    interior_x0 = float(bar.x0) + 1.0 * space
    interior_x1 = float(bar.x1) - 0.5 * space
    if interior_x1 <= interior_x0 + 1.5 * space:
        return MultiRestDetection(
            int(bar.bar_index), None, 0.0, True, False,
            reason="bar too narrow for multi-rest analysis",
        )
    x0 = int(max(0, np.floor(interior_x0)))
    x1 = int(min(width, np.ceil(interior_x1)))
    cx = (float(bar.x0) + float(bar.x1)) * 0.5
    top = float(system.top_y_at(cx))
    bottom = float(system.bottom_y_at(cx))
    y0 = int(max(0, np.floor(top - 3.8 * space)))
    y1 = int(min(height, np.ceil(bottom + 1.0 * space)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return MultiRestDetection(
            int(bar.bar_index), None, 0.0, True, False,
            reason="bar crop outside image",
        )
    gray = _gray_crop(layout, x0, y0, x1, y1)
    mask = text_ocr.ink_mask(gray)
    if mask.size == 0:
        return MultiRestDetection(
            int(bar.bar_index), None, 0.0, True, False, reason="empty crop"
        )

    # Non-staff ink in the staff band (slash bars/dots of a multi-rest).
    clean = _remove_staff_line_bands(mask, system, x0, y0)

    # The printed multi-rest count sits above the staff, usually centered
    # over the rest symbol.  There are no staff lines there, so read the
    # original crop for the tight digit bounding box.
    top_limit_abs = top - 0.15 * space
    top_limit = int(max(0, min(mask.shape[0], round(top_limit_abs - y0))))
    digit_boxes: list[tuple[int, int, int, int, int]] = []
    if top_limit > 4:
        top_mask = mask[:top_limit, :]
        num, _labels, stats, _ = cv2.connectedComponentsWithStats(top_mask, 8)
        min_component_area = max(12, int(0.06 * space * space))
        for label in range(1, num):
            x, y, w, h, area = (int(v) for v in stats[label])
            if area < min_component_area:
                continue
            if not (0.55 * space <= h <= 3.1 * space):
                continue
            if not (0.18 * space <= w <= 3.0 * space):
                continue
            # Ignore long thin beams / staff fragments.
            if w > 2.6 * h and h < 0.55 * space:
                continue
            digit_boxes.append((x, y, x + w, y + h, area))
    # Group side-by-side glyph pieces into digit lines by vertical overlap.
    digit_lines: list[list[tuple[int, int, int, int, int]]] = []
    for box in sorted(digit_boxes, key=lambda item: (item[1], item[0])):
        placed = False
        for line in digit_lines:
            ly0 = min(item[1] for item in line)
            ly1 = max(item[3] for item in line)
            overlap = min(ly1, box[3]) - max(ly0, box[1])
            min_h = max(1, min(ly1 - ly0, box[3] - box[1]))
            if overlap >= 0.45 * min_h:
                line.append(box)
                placed = True
                break
        if not placed:
            digit_lines.append([box])
    digit_line = None
    if digit_lines:
        digit_line = max(
            digit_lines,
            key=lambda line: sum(item[4] for item in line),
        )
        dx0 = min(item[0] for item in digit_line)
        dy0 = min(item[1] for item in digit_line)
        dx1 = max(item[2] for item in digit_line)
        dy1 = max(item[3] for item in digit_line)
        if dx1 - dx0 > 4.0 * space or dy1 - dy0 > 3.2 * space:
            digit_line = None
    digit_box_page: tuple[int, int, int, int] | None = None
    digit_pred: text_ocr.NumberPrediction | None = None
    digit_center_x = cx
    if digit_line is not None:
        dx0 = min(item[0] for item in digit_line)
        dy0 = min(item[1] for item in digit_line)
        dx1 = max(item[2] for item in digit_line)
        dy1 = max(item[3] for item in digit_line)
        digit_box_page = (x0 + dx0, y0 + dy0, x0 + dx1, y0 + dy1)
        digit_center_x = float(x0) + (dx0 + dx1) * 0.5
        pad = 2
        gx0 = max(0, dx0 - pad)
        gy0 = max(0, dy0 - pad)
        gx1 = min(gray.shape[1], dx1 + pad)
        gy1 = min(gray.shape[0], dy1 + pad)
        digit_crop = gray[gy0:gy1, gx0:gx1]
        digit_pred = text_ocr.recognize_number(
            digit_crop,
            max_digits=2,
            min_confidence=min_confidence,
            min_margin=min_margin,
            min_similarity=min_similarity,
            deskew=False,
        )

    # Geometry check: multi-rest symbol = diagonal strokes + dots around the
    # middle of the staff, below the count digit.
    bx0 = int(max(0, round(digit_center_x - 2.3 * space - x0)))
    bx1 = int(min(clean.shape[1], round(digit_center_x + 2.3 * space - x0)))
    by0 = int(max(0, round(top - 0.25 * space - y0)))
    by1 = int(min(clean.shape[0], round(bottom + 0.25 * space - y0)))
    band = clean[by0:by1, bx0:bx1] if by1 > by0 and bx1 > bx0 else np.zeros((0, 0))
    ink_fraction = (
        float(np.count_nonzero(band)) / float(band.size) if band.size else 0.0
    )
    min_diag_area = max(8, int(0.025 * space * space))
    diagonal_comps = _diagonal_component_count(band, min_area=min_diag_area)
    symbol_verified = bool(
        ink_fraction >= 0.045
        and (
            diagonal_comps >= 2
            or (diagonal_comps >= 1 and ink_fraction >= 0.075)
        )
    )

    if digit_pred is None:
        if symbol_verified:
            return MultiRestDetection(
                int(bar.bar_index),
                None,
                0.0,
                True,
                True,
                source="ocr",
                reason="multi-rest symbol found but count digit missing",
                digit_box=digit_box_page,
            )
        return MultiRestDetection(
            int(bar.bar_index), None, 0.0, True, False, reason="no multi-rest glyphs"
        )
    count = digit_pred.value
    if not digit_pred.uncertain and count is not None and count >= 1:
        if not symbol_verified:
            return MultiRestDetection(
                int(bar.bar_index),
                None,
                float(digit_pred.confidence),
                True,
                False,
                source="ocr",
                reason=(
                    "digit read but multi-rest slash geometry not confirmed; "
                    "use explicit multi-rest-counts override"
                ),
                digit_box=digit_box_page,
            )
        return MultiRestDetection(
            int(bar.bar_index),
            int(count),
            float(digit_pred.confidence),
            False,
            True,
            source="ocr",
            reason="",
            digit_box=digit_box_page,
        )
    return MultiRestDetection(
        int(bar.bar_index),
        None,
        float(digit_pred.confidence),
        True,
        bool(symbol_verified),
        source="ocr",
        reason=(
            "rest-count digit OCR uncertain "
            f"(text={digit_pred.text!r}, confidence={digit_pred.confidence:.2f})"
        ),
        digit_box=digit_box_page,
    )


def detect_multi_rests(
    layout: Any,
    empty_bar_indices: Sequence[int],
    *,
    overrides: Mapping[int, int] | None = None,
    min_confidence: float = 0.45,
    min_margin: float = 0.015,
    min_similarity: float = 0.45,
) -> tuple[dict[int, MultiRestDetection], list[str]]:
    """Detect printed multi-measure-rest bars among note-free bars.

    Returns ``(detections_by_printed_bar, warnings)``.  ``overrides`` maps a
    printed (layout) bar index to an explicit rest count; those bypass OCR and
    geometry (an override of 1 means an ordinary full-bar rest).
    """

    bar_map: dict[int, tuple[Any, Any]] = {}
    for system in layout.systems:
        for bar in system.bars:
            bar_map[int(bar.bar_index)] = (system, bar)
    detections: dict[int, MultiRestDetection] = {}
    warnings: list[str] = []
    override_map = {int(k): int(v) for k, v in (overrides or {}).items()}
    for raw_bar in empty_bar_indices:
        bar_index = int(raw_bar)
        if bar_index not in bar_map:
            continue
        if bar_index in override_map:
            count = override_map[bar_index]
            if count < 1:
                raise ValueError(
                    f"multi-rest count for bar {bar_index} must be >= 1, got {count}"
                )
            detections[bar_index] = MultiRestDetection(
                bar_index,
                int(count),
                1.0,
                False,
                bool(count >= 2),
                source="override",
            )
            continue
        system, bar = bar_map[bar_index]
        det = _detect_multi_rest_bar(
            layout,
            system,
            bar,
            min_confidence=min_confidence,
            min_margin=min_margin,
            min_similarity=min_similarity,
        )
        if det.uncertain:
            if det.symbol_verified or det.digit_box is not None:
                detections[bar_index] = det
                warnings.append(
                    f"printed bar {bar_index}: possible multi-measure rest was "
                    f"not expanded ({det.reason}); pass --multi-rest-counts "
                    f"{bar_index}=N to override"
                )
            continue
        detections[bar_index] = det
    return detections, warnings


# ---------------------------------------------------------------------------
# Pickup bar
# ---------------------------------------------------------------------------
def estimate_pickup_beats(
    width_ratio: float, bar_beats: float
) -> float:
    """Estimate a pickup's duration in beats from its width fraction.

    The first bar's width is proportional (roughly) to its duration relative
    to a full bar.  Raw ``width_ratio * bar_beats`` is snapped to common
    pickup durations (half-beat increments up to the bar, plus the whole
    bar's standard fractions) so e.g. Rosanna's ~0.31 width ratio in 2/2
    snaps to 1 quarter-note beat rather than an arbitrary fraction.
    """

    if not math.isfinite(float(bar_beats)) or float(bar_beats) <= 0.0:
        return 1.0
    bar_beats = float(bar_beats)
    ratio = max(0.0, min(1.0, float(width_ratio)))
    raw = ratio * bar_beats
    candidates: list[float] = []
    step = 0.5
    value = step
    while value < bar_beats - 1e-9:
        candidates.append(round(value, 6))
        value += step
    if bar_beats >= 0.75:
        candidates.append(round(bar_beats * 0.75, 6))
    if not candidates:
        candidates = [bar_beats]
    return float(min(candidates, key=lambda item: (abs(item - raw), item)))


def detect_pickup_bar(
    layout: Any,
    *,
    enabled: bool = True,
    beats: float | None = None,
    bar_beats: float = 4.0,
    max_width_ratio: float = 0.55,
    min_width_spaces: float = 8.0,
) -> PickupDetection:
    """Classify the page's first bar as a short pickup from its width.

    ``beats`` is an explicit override; when omitted the pickup duration is
    estimated from the width ratio against ``bar_beats`` (snapped to common
    pickup lengths such as 0.5, 1, 1.5, 2 or 3 beats).
    """

    if not enabled or not getattr(layout, "systems", None):
        return PickupDetection(False, None, 0.0, reason="disabled")
    first_system = layout.systems[0]
    if not first_system.bars:
        return PickupDetection(False, None, 0.0, reason="no first bar")
    first_bar = first_system.bars[0]
    all_bars = [bar for system in layout.systems for bar in system.bars]
    other_widths = [
        float(bar.width)
        for bar in all_bars
        if int(bar.bar_index) != int(first_bar.bar_index) and bar.width > 0.0
    ]
    if not other_widths:
        return PickupDetection(False, None, 0.0, reason="no reference bar width")
    reference = float(np.median(other_widths))
    width = float(first_bar.width)
    space = max(1.0, float(first_system.space))
    ratio = width / max(1e-6, reference)
    short = width < float(min_width_spaces) * space
    estimated_beats = (
        float(beats)
        if beats is not None
        else estimate_pickup_beats(ratio, float(bar_beats))
    )
    if ratio <= float(max_width_ratio) and not short:
        return PickupDetection(
            True,
            int(first_bar.bar_index),
            estimated_beats,
            width_ratio=ratio,
            width=width,
            reference_width=reference,
            reason=(
                "short first bar relative to median bar width; "
                f"estimated {estimated_beats:g} beat(s)"
            ),
        )
    reason = (
        f"width ratio {ratio:.2f} > {float(max_width_ratio):.2f}"
        if ratio > float(max_width_ratio)
        else f"bar width {width / space:.1f} spaces < {float(min_width_spaces):.1f}"
    )
    return PickupDetection(
        False,
        None,
        estimated_beats,
        width_ratio=ratio,
        width=width,
        reference_width=reference,
        reason=reason,
    )


__all__ = [
    "MultiRestDetection",
    "PickupDetection",
    "TimeSignatureDetection",
    "detect_multi_rests",
    "detect_pickup_bar",
    "estimate_pickup_beats",
    "detect_time_signature",
]
