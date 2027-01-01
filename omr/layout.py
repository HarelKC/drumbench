"""Page layout analysis for printed drum notation.

Pipeline:

1. (Optionally) render a PDF page with PyMuPDF to an RGB numpy image.
2. Estimate and remove small scan skew from the staff lines.
3. Detect long horizontal staff lines with OpenCV morphology, group them into
   five-line staves and systems, and detect barlines as full-height vertical
   strokes.
4. Tile each system into detector-sized horizontal crops (with overlap and
   vertical context), map detections back to page coordinates, and merge
   duplicates produced in overlapping tiles.

All layout geometry is computed in deskewed ("working") coordinates.  Public
detection boxes are mapped back to the original page image coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np
from PIL import Image

try:
    from .infer import Detection
except ImportError:  # pragma: no cover
    from infer import Detection  # type: ignore


@dataclass(frozen=True)
class StaffLine:
    y: float
    x0: float
    x1: float
    thickness: float = 1.0
    slope: float = 0.0
    x_ref: float = 0.0
    curvature: float = 0.0

    def y_at(self, x: float) -> float:
        dx = x - self.x_ref
        return self.y + self.slope * dx + self.curvature * dx * dx

    def slope_at(self, x: float) -> float:
        return self.slope + 2.0 * self.curvature * (x - self.x_ref)


@dataclass
class Staff:
    lines: tuple[StaffLine, ...]
    space: float
    x0: float
    x1: float

    @property
    def ref_x(self) -> float:
        return (self.x0 + self.x1) * 0.5

    @property
    def top_line(self) -> float:
        return self.top_y_at(self.ref_x)

    @property
    def bottom_line(self) -> float:
        return self.bottom_y_at(self.ref_x)

    @property
    def _top_line_obj(self) -> StaffLine:
        xref = self.ref_x
        return min(self.lines, key=lambda line: line.y_at(xref))

    @property
    def _bottom_line_obj(self) -> StaffLine:
        xref = self.ref_x
        return max(self.lines, key=lambda line: line.y_at(xref))

    def top_y_at(self, x: float) -> float:
        return float(self._top_line_obj.y_at(x))

    def bottom_y_at(self, x: float) -> float:
        return float(self._bottom_line_obj.y_at(x))

    def y_range(self, x0: float | None = None, x1: float | None = None) -> tuple[float, float]:
        xa = self.x0 if x0 is None else x0
        xb = self.x1 if x1 is None else x1
        ys = [
            self.top_y_at(xa),
            self.top_y_at(xb),
            self.bottom_y_at(xa),
            self.bottom_y_at(xb),
        ]
        return float(min(ys)), float(max(ys))

    @property
    def y_top(self) -> float:
        return self.top_line

    @property
    def y_bottom(self) -> float:
        return self.bottom_line

    @property
    def is_single_line(self) -> bool:
        return len(self.lines) < 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "lines": [
                {
                    "y": round(line.y, 2),
                    "x0": round(line.x0, 2),
                    "x1": round(line.x1, 2),
                    "thickness": round(line.thickness, 2),
                    "slope": round(line.slope, 6),
                    "curvature": round(line.curvature, 9),
                }
                for line in self.lines
            ],
            "space": round(self.space, 3),
            "x0": round(self.x0, 2),
            "x1": round(self.x1, 2),
        }


@dataclass
class Bar:
    bar_index: int
    system_index: int
    local_index: int
    x0: float
    x1: float
    y0: float
    y1: float
    barline_start: bool = True
    barline_end: bool = True

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bar_index": int(self.bar_index),
            "system_index": int(self.system_index),
            "local_index": int(self.local_index),
            "x0": round(self.x0, 2),
            "x1": round(self.x1, 2),
            "y0": round(self.y0, 2),
            "y1": round(self.y1, 2),
        }


@dataclass
class System:
    index: int
    staves: tuple[Staff, ...]
    barlines: tuple[float, ...]
    system_barlines: tuple[float, ...] = ()
    bars: tuple[Bar, ...] = ()
    space: float = 0.0

    @property
    def x0(self) -> float:
        return float(min(staff.x0 for staff in self.staves))

    @property
    def x1(self) -> float:
        return float(max(staff.x1 for staff in self.staves))

    @property
    def ref_x(self) -> float:
        return (self.x0 + self.x1) * 0.5

    @property
    def top_line(self) -> float:
        return self.top_y_at(self.ref_x)

    @property
    def bottom_line(self) -> float:
        return self.bottom_y_at(self.ref_x)

    @property
    def top_line_obj(self) -> StaffLine:
        xref = self.ref_x
        return min(
            (line for st in self.staves for line in st.lines),
            key=lambda line: line.y_at(xref),
        )

    @property
    def bottom_line_obj(self) -> StaffLine:
        xref = self.ref_x
        return max(
            (line for st in self.staves for line in st.lines),
            key=lambda line: line.y_at(xref),
        )

    def top_y_at(self, x: float) -> float:
        return float(min(st.top_y_at(x) for st in self.staves))

    def bottom_y_at(self, x: float) -> float:
        return float(max(st.bottom_y_at(x) for st in self.staves))

    def y_range(self, x0: float | None = None, x1: float | None = None) -> tuple[float, float]:
        xa = self.x0 if x0 is None else x0
        xb = self.x1 if x1 is None else x1
        xm = (xa + xb) * 0.5
        ys = [
            y
            for x in (xa, xm, xb)
            for y in (self.top_y_at(x), self.bottom_y_at(x))
        ]
        return float(min(ys)), float(max(ys))

    @property
    def y_top(self) -> float:
        return self.top_line

    @property
    def y_bottom(self) -> float:
        return self.bottom_line

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": int(self.index),
            "staves": [staff.to_dict() for staff in self.staves],
            "barlines": [round(x, 2) for x in self.barlines],
            "bars": [bar.to_dict() for bar in self.bars],
            "space": round(self.space, 3),
        }


@dataclass
class CropTile:
    system_index: int
    x0: int
    y0: int
    x1: int
    y1: int
    angle_deg: float = 0.0

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    def to_dict(self) -> dict[str, Any]:
        return {
            "system_index": int(self.system_index),
            "x0": int(self.x0),
            "y0": int(self.y0),
            "x1": int(self.x1),
            "y1": int(self.y1),
            "angle_deg": round(float(self.angle_deg), 4),
        }

    def rectification_matrix(self) -> np.ndarray:
        """Affine mapping crop pixels -> locally rectified tile pixels."""

        w = max(1, self.width)
        h = max(1, self.height)
        if abs(self.angle_deg) < 1e-6:
            return np.array(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
            )
        return cv2.getRotationMatrix2D(
            (w * 0.5, h * 0.5), float(self.angle_deg), 1.0
        ).astype(np.float64)


@dataclass
class PageLayout:
    original_image: np.ndarray
    working_image: np.ndarray
    deskew_angle_deg: float
    deskew_matrix: np.ndarray  # original -> working
    inverse_matrix: np.ndarray  # working -> original
    systems: tuple[System, ...]
    tiles: tuple[CropTile, ...]
    staves: tuple[Staff, ...] = field(default_factory=tuple)
    system_skew_angles_deg: tuple[float, ...] = field(default_factory=tuple)

    @property
    def width(self) -> int:
        return int(self.original_image.shape[1])

    @property
    def height(self) -> int:
        return int(self.original_image.shape[0])

    @property
    def working_width(self) -> int:
        return int(self.working_image.shape[1])

    @property
    def working_height(self) -> int:
        return int(self.working_image.shape[0])

    @property
    def bars(self) -> tuple[Bar, ...]:
        out: list[Bar] = []
        for system in self.systems:
            out.extend(system.bars)
        return tuple(out)

    def _transform_points(self, x: float, y: float, matrix: np.ndarray) -> tuple[float, float]:
        p = matrix @ np.array([x, y, 1.0], dtype=np.float64)
        return float(p[0]), float(p[1])

    def to_original_point(self, x: float, y: float) -> tuple[float, float]:
        return self._transform_points(x, y, self.inverse_matrix)

    def to_working_point(self, x: float, y: float) -> tuple[float, float]:
        return self._transform_points(x, y, self.deskew_matrix)

    @staticmethod
    def _transform_box(
        box: Sequence[float], matrix: np.ndarray, width: int | None = None, height: int | None = None
    ) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = (float(v) for v in box)
        corners = np.array(
            [[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]],
            dtype=np.float64,
        )
        mapped = corners @ matrix.T
        xs = mapped[:, 0]
        ys = mapped[:, 1]
        nx1, ny1, nx2, ny2 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
        if width is not None:
            nx1 = max(0.0, min(float(width), nx1))
            nx2 = max(0.0, min(float(width), nx2))
        if height is not None:
            ny1 = max(0.0, min(float(height), ny1))
            ny2 = max(0.0, min(float(height), ny2))
        return nx1, ny1, nx2, ny2

    def to_original_box(self, box: Sequence[float]) -> tuple[float, float, float, float]:
        return self._transform_box(box, self.inverse_matrix, self.width, self.height)

    def to_working_box(self, box: Sequence[float]) -> tuple[float, float, float, float]:
        return self._transform_box(box, self.deskew_matrix, self.working_width, self.working_height)

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "deskew_angle_deg": round(float(self.deskew_angle_deg), 4),
            "system_skew_angles_deg": [
                round(float(a), 4) for a in self.system_skew_angles_deg
            ],
            "systems": [system.to_dict() for system in self.systems],
            "bars": [bar.to_dict() for bar in self.bars],
            "tiles": [tile.to_dict() for tile in self.tiles],
        }


# ---------------------------------------------------------------------------
# Image loading and ink extraction
# ---------------------------------------------------------------------------
def _import_pymupdf() -> Any:
    try:
        import pymupdf

        return pymupdf
    except ImportError:  # pragma: no cover
        try:
            import fitz as pymupdf  # type: ignore

            return pymupdf
        except ImportError as exc:
            raise ImportError(
                "PyMuPDF is required to read PDF pages; install pymupdf"
            ) from exc


def page_count(input_path: str | Path) -> int:
    """Return the number of pages (PDF page count, or 1 for a raster image)."""

    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"input not found: {path}")
    if path.suffix.lower() != ".pdf":
        return 1
    pymupdf = _import_pymupdf()
    with pymupdf.open(str(path)) as doc:
        return int(doc.page_count)


def render_pdf_page(
    pdf_path: str | Path,
    page: int = 1,
    *,
    dpi: float = 150.0,
    max_width: int | None = None,
) -> np.ndarray:
    """Render a 1-based PDF page to an RGB uint8 numpy image with PyMuPDF."""

    pymupdf = _import_pymupdf()
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")
    page_number = int(page)
    if page_number < 1:
        raise ValueError(f"page numbers are 1-based; got {page!r}")
    with pymupdf.open(str(path)) as doc:
        if page_number > doc.page_count:
            raise ValueError(
                f"page {page_number} out of range for {path} ({doc.page_count} pages)"
            )
        pdf_page = doc.load_page(page_number - 1)
        scale = float(dpi) / 72.0
        if max_width is not None and max_width > 0:
            scale = min(scale, float(max_width) / max(1.0, pdf_page.rect.width))
        if scale <= 0:
            raise ValueError("dpi and max_width must be positive")
        pix = pdf_page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8)
        if pix.n == 1:
            arr = np.repeat(arr.reshape(pix.height, pix.width, 1), 3, axis=2)
        else:
            arr = arr.reshape(pix.height, pix.width, pix.n)[..., :3]
        return np.ascontiguousarray(arr, dtype=np.uint8)


def load_page_image(
    input_path: str | Path,
    page: int = 1,
    *,
    dpi: float = 150.0,
    max_width: int | None = None,
) -> np.ndarray:
    """Load a PDF page (via PyMuPDF) or a normal raster image as RGB uint8."""

    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"input not found: {path}")
    if path.suffix.lower() == ".pdf":
        return render_pdf_page(path, page=page, dpi=dpi, max_width=max_width)
    with Image.open(path) as im:
        return np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))


def _to_gray(rgb: np.ndarray) -> np.ndarray:
    if rgb.ndim == 2:
        return np.ascontiguousarray(rgb.astype(np.uint8))
    if rgb.shape[2] == 1:
        return np.ascontiguousarray(rgb[..., 0].astype(np.uint8))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def ink_binary(image: np.ndarray) -> np.ndarray:
    """Return a uint8 mask (255 = dark ink) for a page or RGB crop."""

    gray = _to_gray(image)
    # Light denoise helps scans without destroying 1-2 px staff lines.
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    return binary


# ---------------------------------------------------------------------------
# Skew estimation / deskew
# ---------------------------------------------------------------------------
def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    order = np.argsort(values)
    vals = np.asarray(values, dtype=np.float64)[order]
    wts = np.asarray(weights, dtype=np.float64)[order]
    total = wts.sum()
    if total <= 0:
        return float(np.median(vals))
    cum = np.cumsum(wts)
    idx = int(np.searchsorted(cum, total * 0.5))
    idx = max(0, min(len(vals) - 1, idx))
    return float(vals[idx])


def _hough_skew_estimate(binary: np.ndarray, max_angle: float = 8.0) -> float | None:
    h, w = binary.shape[:2]
    min_len = max(30, int(round(w * 0.07)))
    max_gap = max(5, int(round(w * 0.008)))
    lines = cv2.HoughLinesP(
        binary,
        1,
        np.pi / 720.0,
        threshold=max(40, int(w * 0.03)),
        minLineLength=min_len,
        maxLineGap=max_gap,
    )
    if lines is None:
        return None
    angles: list[float] = []
    weights: list[float] = []
    for raw in np.asarray(lines, dtype=np.float64).reshape(-1, 4):
        x1, y1, x2, y2 = (float(v) for v in raw)
        dx, dy = x2 - x1, y2 - y1
        length = float(np.hypot(dx, dy))
        if length < min_len * 0.8:
            continue
        angle = float(np.degrees(np.arctan2(dy, dx)))
        # Normalize to (-90, 90] and only keep near-horizontal lines.
        if angle > 90.0:
            angle -= 180.0
        elif angle <= -90.0:
            angle += 180.0
        if abs(angle) <= max_angle:
            angles.append(angle)
            weights.append(length)
    if len(angles) < 1:
        return None
    return _weighted_median(np.array(angles), np.array(weights))


def _projection_skew_score(binary_small: np.ndarray, angle_deg: float) -> float:
    h, w = binary_small.shape[:2]
    matrix = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
    rotated = cv2.warpAffine(
        binary_small,
        matrix,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    row_sums = (rotated > 0).sum(axis=1).astype(np.float64)
    # Sharp horizontal rows (staff lines) maximize the energy of row sums.
    return float(np.sum(row_sums * row_sums))


def _projection_skew_estimate(binary: np.ndarray, max_angle: float = 8.0) -> float:
    h, w = binary.shape[:2]
    scale = min(1.0, 1000.0 / max(1, w))
    if scale < 1.0:
        small = cv2.resize(
            binary, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = binary
    coarse = np.arange(-max_angle, max_angle + 1e-6, 0.5)
    scores = [_projection_skew_score(small, float(a)) for a in coarse]
    best = float(coarse[int(np.argmax(scores))])
    fine = np.arange(best - 0.6, best + 0.6 + 1e-6, 0.1)
    scores_fine = [_projection_skew_score(small, float(a)) for a in fine]
    return float(fine[int(np.argmax(scores_fine))])


def estimate_skew_angle(image: np.ndarray, max_angle: float = 8.0) -> float:
    """Estimate the small clockwise/counter-clockwise scan skew in degrees.

    Positive values mean the page lines slope down-to-the-right and should be
    corrected with ``cv2.getRotationMatrix2D(center, +angle, 1)`` (OpenCV's
    positive angle is counter-clockwise).
    """

    binary = ink_binary(image)
    hough_angle = _hough_skew_estimate(binary, max_angle=max_angle)
    if hough_angle is None:
        return _projection_skew_estimate(binary, max_angle=max_angle)
    # Refine around the Hough estimate with projection-profile energy.
    h, w = binary.shape[:2]
    scale = min(1.0, 900.0 / max(1, w))
    if scale < 1.0:
        small = cv2.resize(
            binary, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = binary
    angles = np.arange(hough_angle - 0.75, hough_angle + 0.75 + 1e-6, 0.1)
    scores = [_projection_skew_score(small, float(a)) for a in angles]
    refined = float(angles[int(np.argmax(scores))])
    # If refinement drifts implausibly far, trust the Hough estimate.
    if abs(refined - hough_angle) > 1.0:
        return hough_angle
    return refined


def deskew_image(
    image: np.ndarray,
    *,
    max_angle: float = 8.0,
    min_angle: float = 0.12,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Deskew *image* and return working image, angle, forward and inverse matrices."""

    rgb = np.asarray(image)
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, axis=2)
    rgb = rgb[..., :3]
    height, width = rgb.shape[:2]
    angle = estimate_skew_angle(rgb, max_angle=max_angle)
    if not np.isfinite(angle) or abs(angle) < min_angle:
        identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        return np.ascontiguousarray(rgb.astype(np.uint8)), 0.0, identity, identity.copy()
    matrix = cv2.getRotationMatrix2D((width * 0.5, height * 0.5), angle, 1.0)
    working = cv2.warpAffine(
        rgb,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    inverse = cv2.invertAffineTransform(matrix)
    return np.ascontiguousarray(working), float(angle), matrix.astype(np.float64), inverse.astype(np.float64)


# ---------------------------------------------------------------------------
# Staff, system and barline detection
# ---------------------------------------------------------------------------
def detect_staff_lines(image: np.ndarray, *, binary: np.ndarray | None = None) -> list[Staff]:
    """Detect horizontal staff lines and group them into five-line staves."""

    if binary is None:
        binary = ink_binary(image)
    height, width = binary.shape[:2]
    if width < 20 or height < 20:
        return []

    close_len = max(3, int(round(width * 0.004)))
    open_len = max(15, int(round(width * 0.032)))
    closed = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (close_len, 1)),
    )
    horizontal = cv2.morphologyEx(
        closed,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (open_len, 1)),
    )
    row_counts = (horizontal > 0).sum(axis=1)
    max_rows = int(row_counts.max()) if row_counts.size else 0
    if max_rows <= 0:
        return []
    threshold = max(width * 0.18, max_rows * 0.55)

    active = np.flatnonzero(row_counts >= threshold)
    if active.size == 0:
        return []
    groups: list[list[int]] = []
    current = [int(active[0])]
    for row in active[1:]:
        row_i = int(row)
        if row_i - current[-1] <= 2:
            current.append(row_i)
        else:
            groups.append(current)
            current = [row_i]
    groups.append(current)

    raw_lines: list[StaffLine] = []
    for rows in groups:
        weights = row_counts[rows].astype(np.float64)
        y = float(np.sum(np.asarray(rows, dtype=np.float64) * weights) / max(1.0, weights.sum()))
        columns = np.flatnonzero(np.any(horizontal[rows] > 0, axis=0))
        if columns.size == 0:
            continue
        x0 = float(columns[0])
        x1 = float(columns[-1])
        span = x1 - x0
        if span < width * 0.15:
            continue
        coverage = float(columns.size) / max(1.0, span + 1.0)
        if coverage < 0.35:
            continue
        thickness = float(len(rows))
        if len(rows) > max(6, int(round(width * 0.01))):
            # Thick blobs are not staff lines.
            continue
        raw_lines.append(StaffLine(y=y, x0=x0, x1=x1, thickness=thickness))

    if not raw_lines:
        return []
    raw_lines.sort(key=lambda line: line.y)
    used: set[int] = set()
    staves: list[Staff] = []

    def _x_overlap(a: StaffLine, b: StaffLine) -> bool:
        overlap = min(a.x1, b.x1) - max(a.x0, b.x0)
        return overlap > 0.45 * min(max(1.0, a.x1 - a.x0), max(1.0, b.x1 - b.x0))

    def _find_staff_from(start: int, nlines: int) -> list[int] | None:
        if start >= len(raw_lines) or start in used:
            return None
        base = raw_lines[start]
        best: tuple[float, list[int]] | None = None
        max_j = min(len(raw_lines), start + 6)
        for j in range(start + 1, max_j):
            if j in used:
                continue
            spacing = raw_lines[j].y - base.y
            if spacing < 2.0 or spacing > max(120.0, height * 0.25):
                continue
            if not _x_overlap(base, raw_lines[j]):
                continue
            group = [start]
            residual = 0.0
            cursor = start
            ok = True
            tolerance = max(1.3, spacing * 0.30)
            for k in range(1, nlines):
                target_y = base.y + k * spacing
                best_idx = None
                best_delta = 1e9
                # Search forward over a few candidate rows; this tolerates a
                # spurious rule inserted between staff lines.
                for idx in range(cursor + 1, min(len(raw_lines), cursor + 10)):
                    if idx in used or idx == start:
                        continue
                    if raw_lines[idx].y < raw_lines[cursor].y + spacing * 0.45:
                        continue
                    delta = abs(raw_lines[idx].y - target_y)
                    if delta < tolerance and delta < best_delta and _x_overlap(base, raw_lines[idx]):
                        best_idx = idx
                        best_delta = delta
                if best_idx is None:
                    ok = False
                    break
                group.append(best_idx)
                residual += best_delta
                cursor = best_idx
            if ok and len(group) == nlines:
                if best is None or residual < best[0]:
                    best = (residual, group)
        return None if best is None else best[1]

    # Prefer complete five-line staves, then accept four-line staves for
    # scans/prints where one faint line is partially missing.
    for target_n in (5, 4):
        index = 0
        while index < len(raw_lines):
            if index in used:
                index += 1
                continue
            group = _find_staff_from(index, target_n)
            if group is not None and len(group) == target_n:
                lines = sorted((raw_lines[i] for i in group), key=lambda line: line.y)
                used.update(group)
                ys = [line.y for line in lines]
                diffs = [ys[i + 1] - ys[i] for i in range(len(ys) - 1)]
                space = float(np.median(diffs))
                span = float(np.median([line.x1 for line in lines])) - float(
                    np.median([line.x0 for line in lines])
                )
                if space > 0 and span >= width * (0.20 if target_n == 4 else 0.15):
                    staves.append(
                        Staff(
                            lines=tuple(lines),
                            space=space,
                            x0=float(np.median([line.x0 for line in lines])),
                            x1=float(np.median([line.x1 for line in lines])),
                        )
                    )
            index += 1

    if staves:
        staves.sort(key=lambda staff: staff.top_line)
        return staves

    # Fallback for single-line percussion staves (used by some synthetic strips).
    long_lines = [line for line in raw_lines if (line.x1 - line.x0) > width * 0.45]
    if not long_lines:
        return []
    # Estimate interline space from the vertical barline height (~4.2 spaces).
    vertical = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(8, int(round(height * 0.12))))),
    )
    contours, _ = cv2.findContours(vertical, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    heights = []
    for contour in contours:
        _, _, cw, ch = cv2.boundingRect(contour)
        if 20 <= ch <= height * 0.85 and cw <= max(12, int(width * 0.02)):
            heights.append(float(ch))
    estimated_space = float(np.median(heights) / 4.2) if heights else max(12.0, height * 0.07)
    estimated_space = max(6.0, min(60.0, estimated_space))
    for line in long_lines:
        staves.append(
            Staff(
                lines=(line,),
                space=estimated_space,
                x0=line.x0,
                x1=line.x1,
            )
        )
    staves.sort(key=lambda staff: staff.top_line)
    return staves


@dataclass
class _LocalStaffSegment:
    lines: tuple[StaffLine, ...]
    space: float
    x0: float
    x1: float


def _map_cell_staff(
    raw_staff: Staff,
    angle_deg: float,
    cell_x0: int,
    cell_y0: int,
    cell_w: int,
    cell_h: int,
) -> _LocalStaffSegment | None:
    """Map a staff detected in a rectified cell back to page coordinates."""

    matrix = cv2.getRotationMatrix2D(
        (cell_w * 0.5, cell_h * 0.5), float(angle_deg), 1.0
    )
    inverse = cv2.invertAffineTransform(matrix)
    mapped: list[StaffLine] = []
    for line in raw_staff.lines:
        p1 = inverse @ np.array([line.x0, line.y, 1.0], dtype=np.float64)
        p2 = inverse @ np.array([line.x1, line.y, 1.0], dtype=np.float64)
        x1, y1 = float(p1[0] + cell_x0), float(p1[1] + cell_y0)
        x2, y2 = float(p2[0] + cell_x0), float(p2[1] + cell_y0)
        if x2 < x1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        dx = x2 - x1
        if dx <= 2.0:
            continue
        slope = (y2 - y1) / dx
        mapped.append(
            StaffLine(
                y=y1,
                x0=x1,
                x1=x2,
                thickness=float(line.thickness),
                slope=float(slope),
                x_ref=x1,
            )
        )
    if len(mapped) != len(raw_staff.lines) or len(mapped) < 4:
        return None
    x0 = float(np.median([line.x0 for line in mapped]))
    x1 = float(np.median([line.x1 for line in mapped]))
    xm = (x0 + x1) * 0.5
    mapped.sort(key=lambda line: line.y_at(xm))
    ys = [line.y_at(xm) for line in mapped]
    diffs = [ys[i + 1] - ys[i] for i in range(len(ys) - 1)]
    space = float(np.median(diffs)) if diffs else 0.0
    if not np.isfinite(space) or space <= 1.0:
        return None
    if any(d <= 0.25 * space for d in diffs):
        return None
    return _LocalStaffSegment(
        lines=tuple(mapped), space=space, x0=x0, x1=x1
    )


def _refine_staves_extent(staves: Sequence[Staff], binary: np.ndarray) -> list[Staff]:
    """Trim fitted staff x extents to columns that actually contain staff ink."""

    height, width = binary.shape[:2]
    xs = np.arange(width, dtype=np.float64)
    refined: list[Staff] = []
    for staff in staves:
        li_x0 = max(0, int(np.floor(staff.x0)))
        li_x1 = min(width - 1, int(np.ceil(staff.x1)))
        if li_x1 - li_x0 < 8:
            refined.append(staff)
            continue
        line_hits = np.zeros((len(staff.lines), width), dtype=bool)
        v_tol = max(3, int(round(staff.space * 0.42)))
        for li, line in enumerate(staff.lines):
            dx = xs - line.x_ref
            yi = np.rint(
                line.y + line.slope * dx + line.curvature * dx * dx
            ).astype(np.int64)
            valid = (yi >= v_tol + 1) & (yi < height - v_tol - 1)
            idx = np.flatnonzero(valid)
            if idx.size:
                for off in range(-v_tol, v_tol + 1):
                    line_hits[li, idx] |= (
                        binary[yi[idx] + off, idx] > 0
                    )
        frac = line_hits.mean(axis=0)
        win = max(9, int(round(staff.space * 0.6)))
        if win % 2 == 0:
            win += 1
        kernel = np.ones(win, dtype=np.float64) / float(win)
        smooth = np.convolve(frac, kernel, mode="same")
        active = smooth[li_x0 : li_x1 + 1] >= 0.75
        runs: list[tuple[int, int]] = []
        run_start: int | None = None
        for idx, flag in enumerate(active.tolist()):
            if flag and run_start is None:
                run_start = idx
            elif not flag and run_start is not None:
                runs.append((run_start, idx - 1))
                run_start = None
        if run_start is not None:
            runs.append((run_start, len(active) - 1))
        if not runs:
            refined.append(staff)
            continue
        # Longest run of actual staff-line ink (ignores page-edge shadows).
        best_run = max(runs, key=lambda pair: pair[1] - pair[0])
        new_x0 = float(li_x0 + best_run[0])
        new_x1 = float(li_x0 + best_run[1])
        if new_x1 - new_x0 < max(8.0, staff.space * 2.0):
            refined.append(staff)
            continue
        new_lines = tuple(
            StaffLine(
                y=line.y,
                x0=new_x0,
                x1=new_x1,
                thickness=line.thickness,
                slope=line.slope,
                x_ref=line.x_ref,
                curvature=line.curvature,
            )
            for line in staff.lines
        )
        refined.append(
            Staff(
                lines=new_lines,
                space=staff.space,
                x0=new_x0,
                x1=new_x1,
            )
        )
    return refined


def _scan_local_staff_segments(
    binary: np.ndarray,
    *,
    max_angle: float = 8.0,
) -> list[_LocalStaffSegment]:
    """Scan overlapping page cells, locally deskew each, and collect staves."""

    height, width = binary.shape[:2]
    if width < 40 or height < 40:
        return []
    band_h = min(height, max(220, int(round(width * 0.13))))
    band_w = min(width, max(600, int(round(width * 0.40))))
    if band_h < 24 or band_w < 24:
        return []
    stride_y = max(40, band_h // 2)
    stride_x = max(80, band_w // 2)
    max_y0 = max(0, height - band_h)
    max_x0 = max(0, width - band_w)
    y_starts = list(range(0, max_y0 + 1, stride_y))
    if not y_starts or y_starts[-1] + band_h < height:
        y_starts.append(max_y0)
    x_starts = list(range(0, max_x0 + 1, stride_x))
    if not x_starts or x_starts[-1] + band_w < width:
        x_starts.append(max_x0)

    segments: list[_LocalStaffSegment] = []
    for y0 in sorted(set(y_starts)):
        y1 = min(height, y0 + band_h)
        if y1 - y0 < 24:
            continue
        for x0 in sorted(set(x_starts)):
            x1 = min(width, x0 + band_w)
            if x1 - x0 < 24:
                continue
            sub = binary[y0:y1, x0:x1]
            if np.count_nonzero(sub) < max(60, int(0.001 * sub.size)):
                continue
            angle = _projection_skew_estimate(sub, max_angle=max_angle)
            bh, bw = sub.shape[:2]
            matrix = cv2.getRotationMatrix2D((bw * 0.5, bh * 0.5), angle, 1.0)
            rotated = cv2.warpAffine(
                sub,
                matrix,
                (bw, bh),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            raw_staves = detect_staff_lines(sub, binary=rotated)
            for raw_staff in raw_staves:
                if len(raw_staff.lines) not in (4, 5):
                    continue
                min_span = min(60.0, 0.25 * (x1 - x0))
                if raw_staff.x1 - raw_staff.x0 < min_span:
                    continue
                mapped = _map_cell_staff(
                    raw_staff, angle, x0, y0, bw, bh
                )
                if mapped is not None:
                    segments.append(mapped)
    return segments


def _segments_same_staff(
    a: _LocalStaffSegment, b: _LocalStaffSegment
) -> bool:
    if len(a.lines) != len(b.lines):
        return False
    ox0 = max(a.x0, b.x0)
    ox1 = min(a.x1, b.x1)
    min_width = max(1.0, min(a.x1 - a.x0, b.x1 - b.x0))
    if ox1 - ox0 <= 0.15 * min_width:
        return False
    space = min(a.space, b.space)
    if abs(a.space - b.space) > max(2.5, 0.28 * max(a.space, b.space)):
        return False
    xm = (ox0 + ox1) * 0.5
    tol = max(3.0, 0.65 * space)
    for idx in sorted({0, len(a.lines) // 2, len(a.lines) - 1}):
        if abs(a.lines[idx].y_at(xm) - b.lines[idx].y_at(xm)) > tol:
            return False
    return True


def _fit_staff_line(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    x0: float,
    x1: float,
    x_ref: float,
    thickness: float,
) -> StaffLine:
    xarr = np.asarray(xs, dtype=np.float64)
    yarr = np.asarray(ys, dtype=np.float64)
    dx = xarr - x_ref
    span = float(xarr.max() - xarr.min()) if xarr.size else 0.0
    use_quad = False
    coeffs = np.polyfit(dx, yarr, 1)
    if xarr.size >= 6 and span > 120.0:
        quad = np.polyfit(dx, yarr, 2)
        pred_lin = np.polyval(coeffs, dx)
        pred_quad = np.polyval(quad, dx)
        rms_lin = float(np.sqrt(np.mean((pred_lin - yarr) ** 2)))
        rms_quad = float(np.sqrt(np.mean((pred_quad - yarr) ** 2)))
        # Only bend when the quadratic clearly improves a curved scan.
        if rms_lin > 0.8 and rms_quad < max(0.55, 0.85 * rms_lin):
            coeffs = quad
            use_quad = True
    if use_quad:
        curvature, slope, intercept = (float(coeffs[0]), float(coeffs[1]), float(coeffs[2]))
    else:
        curvature = 0.0
        slope = float(coeffs[0])
        intercept = float(coeffs[1])
    return StaffLine(
        y=intercept,
        x0=x0,
        x1=x1,
        thickness=thickness,
        slope=slope,
        x_ref=x_ref,
        curvature=curvature,
    )


def _merge_local_staff_segments(
    segments: Sequence[_LocalStaffSegment],
) -> list[Staff]:
    """Cluster cell segments into page staves and fit curved staff lines."""

    n = len(segments)
    if n == 0:
        return []
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(n):
        for j in range(i + 1, n):
            if _segments_same_staff(segments[i], segments[j]):
                union(i, j)

    clusters: dict[int, list[_LocalStaffSegment]] = {}
    for i, seg in enumerate(segments):
        clusters.setdefault(find(i), []).append(seg)

    staves: list[Staff] = []
    for group in clusters.values():
        nlines = len(group[0].lines)
        if any(len(seg.lines) != nlines for seg in group):
            group = [seg for seg in group if len(seg.lines) == nlines]
        if not group:
            continue
        x0 = float(min(seg.x0 for seg in group))
        x1 = float(max(seg.x1 for seg in group))
        if x1 - x0 < 8.0:
            continue
        x_ref = (x0 + x1) * 0.5
        fitted: list[StaffLine] = []
        for k in range(nlines):
            xs: list[float] = []
            ys: list[float] = []
            thicknesses: list[float] = []
            for seg in group:
                line = seg.lines[k]
                for sample_x in (
                    line.x0,
                    (line.x0 + line.x1) * 0.5,
                    line.x1,
                ):
                    xs.append(sample_x)
                    ys.append(line.y_at(sample_x))
                thicknesses.append(float(line.thickness))
            fitted.append(
                _fit_staff_line(
                    xs,
                    ys,
                    x0=x0,
                    x1=x1,
                    x_ref=x_ref,
                    thickness=float(np.median(thicknesses)),
                )
            )
        fitted.sort(key=lambda line: line.y_at(x_ref))
        ys_at_ref = [line.y_at(x_ref) for line in fitted]
        diffs = [ys_at_ref[i + 1] - ys_at_ref[i] for i in range(nlines - 1)]
        space = float(np.median(diffs)) if diffs else 0.0
        if space <= 1.0 or any(d <= 0.2 * space for d in diffs):
            continue
        staves.append(
            Staff(
                lines=tuple(fitted),
                space=space,
                x0=x0,
                x1=x1,
            )
        )

    # Prefer complete 5-line staves when a 4-line or partial fragment
    # duplicates one (e.g. one faint/missing line in some cells).
    staves.sort(key=lambda st: (-len(st.lines), -(st.x1 - st.x0), st.top_line))
    kept: list[Staff] = []
    for staff in staves:
        duplicate = False
        for other in kept:
            ox0 = max(staff.x0, other.x0)
            ox1 = min(staff.x1, other.x1)
            if ox1 - ox0 <= 0.20 * min(staff.x1 - staff.x0, other.x1 - other.x0):
                continue
            if len(staff.lines) > len(other.lines):
                continue
            xm = (ox0 + ox1) * 0.5
            tol = max(3.0, 0.75 * min(staff.space, other.space))
            other_ys = [line.y_at(xm) for line in other.lines]
            matched = sum(
                1
                for line in staff.lines
                if min(abs(line.y_at(xm) - oy) for oy in other_ys) <= tol
            )
            if matched >= len(staff.lines):
                duplicate = True
                break
        if not duplicate:
            kept.append(staff)
    kept.sort(key=lambda staff: staff.top_line)
    return kept


def group_staves_into_systems(
    staves: Sequence[Staff],
    *,
    max_gap_spaces: float = 4.0,
) -> list[list[Staff]]:
    """Group vertically close, horizontally aligned staves into systems."""

    ordered = sorted(staves, key=lambda staff: staff.top_line)
    if not ordered:
        return []
    groups: list[list[Staff]] = [[ordered[0]]]
    for staff in ordered[1:]:
        previous = groups[-1][-1]
        x_overlap = min(previous.x1, staff.x1) - max(previous.x0, staff.x0)
        width_ref = max(1.0, min(previous.x1 - previous.x0, staff.x1 - staff.x0))
        x_ref = (
            (max(previous.x0, staff.x0) + min(previous.x1, staff.x1)) * 0.5
            if x_overlap > 0
            else (staff.ref_x + previous.ref_x) * 0.5
        )
        gap = staff.top_y_at(x_ref) - previous.bottom_y_at(x_ref)
        ref_space = max(1.0, min(previous.space, staff.space))
        if gap <= max_gap_spaces * ref_space and x_overlap > 0.4 * width_ref:
            groups[-1].append(staff)
        else:
            groups.append([staff])
    return groups


def _detect_barlines_rect(
    binary: np.ndarray, system_staves: Sequence[Staff]
) -> list[float]:
    """Original axis-aligned morphological barline detector (straight staves)."""

    height, width = binary.shape[:2]
    top_line = min(staff.top_line for staff in system_staves)
    bottom_line = max(staff.bottom_line for staff in system_staves)
    x0 = min(staff.x0 for staff in system_staves)
    x1 = max(staff.x1 for staff in system_staves)
    space = float(np.median([staff.space for staff in system_staves]))
    space = max(1.0, space)
    staff_height = max(1.0, bottom_line - top_line)
    margin_y = max(2.0, space * 1.0)
    roi_y0 = max(0, int(np.floor(top_line - margin_y)))
    roi_y1 = min(height, int(np.ceil(bottom_line + margin_y)))
    roi_x0 = max(0, int(np.floor(x0 - space * 1.0)))
    roi_x1 = min(width, int(np.ceil(x1 + space * 1.0)))
    if roi_y1 - roi_y0 < 5 or roi_x1 - roi_x0 < 5:
        return []
    roi = binary[roi_y0:roi_y1, roi_x0:roi_x1]
    kernel_h = max(5, int(round(staff_height * 0.72)))
    vertical = cv2.morphologyEx(
        roi,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, kernel_h)),
    )
    vertical = cv2.morphologyEx(
        vertical,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(
            cv2.MORPH_RECT, (1, max(3, int(round(space * 0.25))))
        ),
    )
    num, _, stats, _ = cv2.connectedComponentsWithStats(vertical, connectivity=8)
    raw_xs: list[float] = []
    band_y0 = max(0, int(np.floor(top_line)))
    band_y1 = min(height, int(np.ceil(bottom_line)) + 1)
    for label in range(1, num):
        cx, cy, cw, ch, _area = (int(v) for v in stats[label])
        if ch < staff_height * 0.88 or ch > staff_height * 1.30:
            continue
        if cw > max(5, int(round(space * 0.9))):
            continue
        top = roi_y0 + cy
        bottom = roi_y0 + cy + ch
        if top < top_line - space * 0.55 - 1.0:
            continue
        if bottom > bottom_line + space * 0.55 + 1.0:
            continue
        if top > top_line + space * 0.45:
            continue
        if bottom < bottom_line - space * 0.45:
            continue
        component = vertical[cy : cy + ch, cx : cx + cw]
        column_coverage = (component > 0).sum(axis=0).max() / max(1.0, float(ch))
        if column_coverage < 0.90:
            continue
        abs_x1 = roi_x0 + cx
        abs_x2 = roi_x0 + cx + cw
        band = binary[band_y0:band_y1, max(0, abs_x1) : min(width, abs_x2)]
        if band.size == 0:
            continue
        band_cov = float((band > 0).sum(axis=0).max()) / max(1.0, float(band.shape[0]))
        if band_cov < 0.92:
            continue
        raw_xs.append(float(roi_x0 + cx + cw * 0.5))
    if not raw_xs:
        return []
    raw_xs.sort()
    merged: list[float] = []
    group: list[float] = [raw_xs[0]]
    merge_gap = max(5.0, space * 1.0)
    for x in raw_xs[1:]:
        if x - group[-1] <= merge_gap:
            group.append(x)
        else:
            merged.append(float(np.mean(group)))
            group = [x]
    merged.append(float(np.mean(group)))
    return merged


def detect_barlines(
    image: np.ndarray,
    system_staves: Sequence[Staff],
    *,
    binary: np.ndarray | None = None,
) -> list[float]:
    """Detect barlines of one system as merged x coordinates.

    Straight, nearly horizontal systems use the fast morphological detector;
    tilted/curved systems use local staff-normal coverage with step filtering.
    """

    if not system_staves:
        return []
    if binary is None:
        binary = ink_binary(image)
    height, width = binary.shape[:2]
    space = max(1.0, float(np.median([staff.space for staff in system_staves])))
    x0 = min(staff.x0 for staff in system_staves)
    x1 = max(staff.x1 for staff in system_staves)
    if x1 - x0 < 8:
        return []
    ref_x = (x0 + x1) * 0.5
    top_at = lambda x: float(min(st.top_y_at(x) for st in system_staves))
    bottom_at = lambda x: float(max(st.bottom_y_at(x) for st in system_staves))
    staff_height = max(1.0, bottom_at(ref_x) - top_at(ref_x))
    ys_span = max(
        abs(top_at(x) - top_at(ref_x)) + abs(bottom_at(x) - bottom_at(ref_x))
        for x in (x0, ref_x, x1)
    )
    max_curv = max(
        abs(line.curvature)
        for st in system_staves
        for line in st.lines
    )
    if max_curv < 1e-9 and ys_span < 0.30 * space:
        return _detect_barlines_rect(binary, system_staves)
    margin_x = space * 2.0
    margin_y = space * 1.8
    roi_x0 = max(0, int(np.floor(x0 - margin_x)))
    roi_x1 = min(width - 1, int(np.ceil(x1 + margin_x)))
    if roi_x1 - roi_x0 < 5:
        return []
    margin_y = max(2.0, space * 1.0)
    y_top_roi = min(top_at(x) for x in (roi_x0, ref_x, roi_x1))
    y_bot_roi = max(bottom_at(x) for x in (roi_x0, ref_x, roi_x1))
    if y_bot_roi - y_top_roi < 8:
        return []
    # Per-column vertical ink coverage through the staff band, following the
    # local staff normal so tilted book-page scans still score full barlines.
    x_vals = np.arange(roi_x0, roi_x1 + 1, dtype=np.float64)
    all_lines = [line for st in system_staves for line in st.lines]
    line_ys = np.stack(
        [
            line.y
            + line.slope * (x_vals - line.x_ref)
            + line.curvature * (x_vals - line.x_ref) ** 2
            for line in all_lines
        ],
        axis=0,
    )
    line_slopes = np.stack(
        [line.slope + 2.0 * line.curvature * (x_vals - line.x_ref) for line in all_lines],
        axis=0,
    )
    top_vals = line_ys.min(axis=0)
    bottom_vals = line_ys.max(axis=0)
    local_slopes = np.median(line_slopes, axis=0)
    n_steps = max(12, int(round(max(staff_height, space * 3.0))))
    ts = np.linspace(0.0, 1.0, n_steps + 1, dtype=np.float64)
    ys = top_vals[:, None] + ts[None, :] * (bottom_vals - top_vals)[:, None]
    y_mid = (top_vals + bottom_vals) * 0.5
    x_expected = x_vals[:, None] - local_slopes[:, None] * (
        ys - y_mid[:, None]
    )
    iy = np.rint(ys).astype(np.int64)
    ix = np.rint(x_expected).astype(np.int64)
    tol = max(1, int(round(space * 0.06)))
    valid = (iy >= 0) & (iy < height)
    hits = np.zeros_like(iy, dtype=bool)
    for dx in range(-tol, tol + 1):
        ixc = np.clip(ix + dx, 0, width - 1)
        ok = valid & (binary[np.clip(iy, 0, height - 1), ixc] > 0)
        hits |= ok
    coverage = hits.mean(axis=1)

    mask = coverage >= 0.86
    raw_groups: list[list[int]] = []
    current: list[int] = []
    for offset, flag in enumerate(mask.tolist()):
        if flag:
            current.append(offset)
        elif current:
            raw_groups.append(current)
            current = []
    if current:
        raw_groups.append(current)
    raw_xs: list[float] = []
    max_group_width = max(20.0, space * 1.6)
    for group in raw_groups:
        if len(group) > max_group_width:
            continue
        weights = coverage[group]
        x_weights = np.array([roi_x0 + g for g in group], dtype=np.float64)
        center = float(np.sum(x_weights * weights) / max(1e-9, weights.sum()))
        # Reject note stems that extend well above/below the staff.
        m_center = float(
            np.median(
                [line.slope_at(center) for line in all_lines]
            )
        )
        yt_c = top_at(center)
        yb_c = bottom_at(center)
        ym_c = (yt_c + yb_c) * 0.5
        tol_ext = max(2, int(round(space * 0.12)))
        extended = False
        for direction in (-1.0, 1.0):
            # Note stems/beams that pass through the whole staff (and are not
            # full-height barlines) usually continue just past the outer staff
            # lines.  Probe close to the staff edges rather than only far out,
            # since a stem can end at a beam ~0.5-1 space away.
            probe_ys = np.linspace(0.40 * space, 1.6 * space, 12)
            hits_ext = 0
            for d in probe_ys:
                yy = (yt_c - d) if direction < 0 else (yb_c + d)
                iy = int(round(float(yy)))
                if iy < 0 or iy >= height:
                    continue
                x_line = center - m_center * (float(yy) - ym_c)
                ix = int(round(float(x_line)))
                lo = max(0, ix - tol_ext)
                hi = min(width, ix + tol_ext + 1)
                if np.any(binary[iy, lo:hi] > 0):
                    hits_ext += 1
            if hits_ext >= 2:
                extended = True
                break
        if extended:
            continue
        raw_xs.append(center)

    if not raw_xs:
        return []
    raw_xs.sort()
    merged: list[float] = []
    group_x: list[float] = [raw_xs[0]]
    merge_gap = max(5.0, space * 0.85)
    for x in raw_xs[1:]:
        if x - group_x[-1] <= merge_gap:
            group_x.append(x)
        else:
            merged.append(float(np.mean(group_x)))
            group_x = [x]
    merged.append(float(np.mean(group_x)))
    return merged


def build_system_bars(
    system_index: int,
    staves: Sequence[Staff],
    barlines: Sequence[float],
    *,
    next_bar_index: int,
    min_bar_width: float = 8.0,
) -> tuple[list[Bar], int]:
    """Turn detected barline x coordinates into contiguous bars."""

    if not staves:
        return [], next_bar_index
    x0 = float(np.median([staff.x0 for staff in staves]))
    x1 = float(np.median([staff.x1 for staff in staves]))
    space = float(np.median([staff.space for staff in staves]))
    top_line = min(staff.top_line for staff in staves)
    bottom_line = max(staff.bottom_line for staff in staves)
    width = max(1.0, x1 - x0)
    xs = [float(x) for x in barlines if x0 - space <= x <= x1 + space]
    xs = sorted(xs)
    # Merge near-duplicates that can appear after clipping.
    deduped: list[float] = []
    for x in xs:
        if not deduped or x - deduped[-1] > max(3.0, space * 0.35):
            deduped.append(x)
    xs = deduped
    if not xs:
        xs = [x0, x1]
    else:
        # A prefix before the first barline is normally only clef/time
        # signature (~4-6 staff spaces).  If it is unusually wide (e.g. a
        # pickup/intro group before a double barline) start the first bar at
        # the staff origin so initial notes are not dropped.
        prefix_width = xs[0] - x0
        if prefix_width > width * 0.16 or prefix_width > space * 8.0:
            xs.insert(0, x0)
        # Only append the staff's right edge when the last detected barline is
        # at/near the engraving's end.  Synthetic strips can leave a long
        # blank stretch of staff after their final barline.
        if xs[-1] < x1 - max(space * 2.5, width * 0.02):
            pass
    if len(xs) < 2:
        if xs[0] <= x0 + width * 0.2:
            xs.append(x1)
        else:
            xs.insert(0, x0)
    boundaries: list[float] = [xs[0]]
    for x in xs[1:]:
        if x - boundaries[-1] >= min_bar_width:
            boundaries.append(x)
    if len(boundaries) < 2:
        boundaries = [x0, x1]
    bars: list[Bar] = []
    local = 0
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        if right - left < max(min_bar_width, space * 0.8):
            continue
        bars.append(
            Bar(
                bar_index=next_bar_index,
                system_index=system_index,
                local_index=local,
                x0=float(left),
                x1=float(right),
                y0=float(top_line),
                y1=float(bottom_line),
            )
        )
        local += 1
        next_bar_index += 1
    return bars, next_bar_index


def build_tiles(
    systems: Sequence[System],
    image_width: int,
    image_height: int,
    *,
    max_tile_width: int = 1000,
    horizontal_overlap: int = 120,
    vertical_context_spaces: float = 3.5,
) -> list[CropTile]:
    """Create detector crop tiles for every system."""

    if max_tile_width <= 0:
        raise ValueError("max_tile_width must be positive")
    horizontal_overlap = max(0, min(int(horizontal_overlap), max_tile_width - 1))
    stride = max(1, max_tile_width - horizontal_overlap)
    tiles: list[CropTile] = []
    for system in systems:
        space = max(1.0, system.space)
        x_context = max(4.0, space * 1.5)
        y_context = space * vertical_context_spaces
        sys_x0 = max(0, int(np.floor(system.x0 - x_context)))
        sys_x1 = min(image_width, int(np.ceil(system.x1 + x_context)))
        if sys_x1 - sys_x0 < 8:
            continue

        def _tile_angle(cx: float) -> float:
            slopes = [
                line.slope_at(cx)
                for staff in system.staves
                for line in staff.lines
            ]
            if not slopes:
                return 0.0
            return float(np.degrees(np.arctan(float(np.median(slopes)))))

        total_w = sys_x1 - sys_x0
        if total_w <= max_tile_width:
            starts = [sys_x0]
        else:
            starts = [sys_x0]
            while starts[-1] + max_tile_width < sys_x1:
                nxt = starts[-1] + stride
                if nxt + max_tile_width >= sys_x1:
                    final_start = sys_x1 - max_tile_width
                    if final_start > starts[-1] + 1:
                        starts.append(final_start)
                    break
                starts.append(nxt)
        for start in starts:
            end = min(sys_x1, start + max_tile_width)
            if end - start < 4:
                continue
            sample_xs = (float(start), (start + end) * 0.5, float(end))
            top_min = min(system.top_y_at(x) for x in sample_xs)
            bot_max = max(system.bottom_y_at(x) for x in sample_xs)
            y0 = max(0, int(np.floor(top_min - y_context)))
            y1 = min(image_height, int(np.ceil(bot_max + y_context)))
            if end - start < 8 or y1 - y0 < 8:
                continue
            center_x = (start + end) * 0.5
            tiles.append(
                CropTile(
                    system_index=int(system.index),
                    x0=int(start),
                    y0=int(y0),
                    x1=int(end),
                    y1=int(y1),
                    angle_deg=_tile_angle(center_x),
                )
            )
    return tiles


def analyze_layout(
    image: np.ndarray,
    *,
    max_deskew_angle: float = 8.0,
    min_staff_gap_spaces: float = 4.0,
    max_tile_width: int = 1000,
    horizontal_overlap: int = 120,
    vertical_context_spaces: float = 3.5,
    binary: np.ndarray | None = None,
) -> PageLayout:
    """Run full deskew + staff/system/barline detection + tiling."""

    rgb = np.asarray(image)
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, axis=2)
    rgb = np.ascontiguousarray(rgb[..., :3].astype(np.uint8))

    # Fast global deskew path (also exact for synthetic/low-skew strips).
    working_g, angle_g, fwd_g, inv_g = deskew_image(
        rgb, max_angle=max_deskew_angle
    )
    ink_g = binary if binary is not None else ink_binary(working_g)
    global_staves = detect_staff_lines(working_g, binary=ink_g)
    global_groups = group_staves_into_systems(
        global_staves, max_gap_spaces=min_staff_gap_spaces
    )

    # Local per-cell deskew path for curved/tilted book pages.
    ink_orig = binary if binary is not None else ink_binary(rgb)
    segments = _scan_local_staff_segments(ink_orig, max_angle=max_deskew_angle)
    local_staves = _merge_local_staff_segments(segments)
    if local_staves:
        local_staves = _refine_staves_extent(local_staves, ink_orig)
    local_groups = group_staves_into_systems(
        local_staves, max_gap_spaces=min_staff_gap_spaces
    )

    use_local = False
    if local_groups and not global_groups:
        use_local = True
    elif local_groups and global_groups:
        if len(local_groups) > len(global_groups):
            use_local = True
        elif len(local_groups) == len(global_groups):
            local_cov = sum(
                max(st.x1 for st in grp) - min(st.x0 for st in grp)
                for grp in local_groups
            )
            global_cov = sum(
                max(st.x1 for st in grp) - min(st.x0 for st in grp)
                for grp in global_groups
            )
            if local_cov > 1.15 * global_cov:
                use_local = True

    if use_local:
        working = rgb
        identity = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
        )
        forward, inverse = identity, identity.copy()
        ink = ink_orig
        staves = local_staves
        grouped = local_groups
        angle = float(
            np.median(
                [
                    np.degrees(
                        np.arctan(
                            float(
                                np.median(
                                    [
                                        line.slope_at(staff.ref_x)
                                        for line in staff.lines
                                    ]
                                )
                            )
                        )
                    )
                    for staff in local_staves
                ]
            )
            if local_staves
            else 0.0
        )
    else:
        working, angle, forward, inverse = (
            working_g,
            angle_g,
            fwd_g,
            inv_g,
        )
        ink = ink_g
        staves = global_staves
        grouped = global_groups

    systems: list[System] = []
    next_bar_index = 0
    system_angles: list[float] = []
    for system_index, system_staves in enumerate(grouped):
        barlines = detect_barlines(working, system_staves, binary=ink)
        space = float(np.median([staff.space for staff in system_staves]))
        bars, next_bar_index = build_system_bars(
            system_index,
            system_staves,
            barlines,
            next_bar_index=next_bar_index,
        )
        systems.append(
            System(
                index=system_index,
                staves=tuple(system_staves),
                barlines=tuple(barlines),
                bars=tuple(bars),
                space=space,
            )
        )
        angles = [
            np.degrees(np.arctan(line.slope_at(staff.ref_x)))
            for staff in system_staves
            for line in staff.lines
        ]
        system_angles.append(float(np.median(angles)) if angles else float(angle))
    # Re-index bars across systems in case a system contributed none.
    tiles = build_tiles(
        systems,
        working.shape[1],
        working.shape[0],
        max_tile_width=max_tile_width,
        horizontal_overlap=horizontal_overlap,
        vertical_context_spaces=vertical_context_spaces,
    )
    return PageLayout(
        original_image=rgb,
        working_image=working,
        deskew_angle_deg=angle,
        deskew_matrix=forward,
        inverse_matrix=inverse,
        systems=tuple(systems),
        tiles=tuple(tiles),
        staves=tuple(staves),
        system_skew_angles_deg=tuple(system_angles),
    )


# ---------------------------------------------------------------------------
# Detection post-processing for tiled pages
# ---------------------------------------------------------------------------
def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _box_inter_over_min(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    min_area = min(area_a, area_b)
    return float(inter / min_area) if min_area > 0 else 0.0


def merge_detections(
    detections: Iterable[Detection],
    *,
    iou_threshold: float = 0.35,
    containment_threshold: float = 0.65,
) -> list[Detection]:
    """Merge duplicate same-class detections from overlapping crops."""

    ordered = sorted(
        detections,
        key=lambda d: (-float(d.confidence), -float(d.area)),
    )
    kept: list[Detection] = []
    by_class: dict[str, list[Detection]] = {}
    for det in ordered:
        group = by_class.setdefault(det.class_name, [])
        duplicate = False
        for previous in group:
            # Cheap spatial rejection.
            if (
                det.x2 < previous.x1 - 2
                or det.x1 > previous.x2 + 2
                or det.y2 < previous.y1 - 2
                or det.y1 > previous.y2 + 2
            ):
                continue
            if _box_iou(det.box, previous.box) >= iou_threshold:
                duplicate = True
                break
            if _box_inter_over_min(det.box, previous.box) >= containment_threshold:
                # Require centres to be relatively close so a tiny accidental
                # contained box does not suppress a separate symbol.
                prev_cx = (previous.x1 + previous.x2) * 0.5
                prev_cy = (previous.y1 + previous.y2) * 0.5
                dist = float(np.hypot(det.cx - prev_cx, det.cy - prev_cy))
                size = max(det.width, det.height, previous.width, previous.height, 1.0)
                if dist <= 0.45 * size:
                    duplicate = True
                    break
        if not duplicate:
            group.append(det)
            kept.append(det)
    kept.sort(key=lambda d: (d.cy, d.cx, d.class_name))
    return kept


def detect_layout_tiles(
    layout: PageLayout,
    detector: Any,
    *,
    conf: float = 0.25,
    iou: float = 0.45,
    max_det: int = 1500,
    merge_iou: float = 0.35,
) -> list[Detection]:
    """Run *detector* over all layout tiles and return page-coordinate boxes.

    Detector boxes are first mapped into deskewed working coordinates, then
    back through the inverse deskew transform to original page pixel
    coordinates.  Duplicates from overlapping tiles are merged.
    """

    raw_detections: list[Detection] = []
    working_h, working_w = layout.working_image.shape[:2]
    for tile in layout.tiles:
        crop = layout.working_image[tile.y0 : tile.y1, tile.x0 : tile.x1]
        if crop.size == 0:
            continue
        matrix = tile.rectification_matrix()
        has_rotation = abs(float(tile.angle_deg)) >= 1e-6
        if has_rotation:
            ch, cw = crop.shape[:2]
            crop_input = cv2.warpAffine(
                crop,
                matrix,
                (cw, ch),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(255, 255, 255),
            )
            inverse = cv2.invertAffineTransform(matrix)
        else:
            crop_input = crop
            inverse = None
        crop_dets = detector.detect_array(
            crop_input, conf=conf, iou=iou, max_det=max_det
        )
        for det in crop_dets:
            bx1, by1, bx2, by2 = det.x1, det.y1, det.x2, det.y2
            if inverse is not None:
                corners = np.array(
                    [
                        [bx1, by1, 1.0],
                        [bx2, by1, 1.0],
                        [bx2, by2, 1.0],
                        [bx1, by2, 1.0],
                    ],
                    dtype=np.float64,
                )
                mapped = corners @ inverse.T
                bx1 = float(mapped[:, 0].min())
                bx2 = float(mapped[:, 0].max())
                by1 = float(mapped[:, 1].min())
                by2 = float(mapped[:, 1].max())
            wx1 = bx1 + tile.x0
            wy1 = by1 + tile.y0
            wx2 = bx2 + tile.x0
            wy2 = by2 + tile.y0
            wx1 = max(0.0, min(float(working_w), wx1))
            wx2 = max(0.0, min(float(working_w), wx2))
            wy1 = max(0.0, min(float(working_h), wy1))
            wy2 = max(0.0, min(float(working_h), wy2))
            if wx2 <= wx1 or wy2 <= wy1:
                continue
            ox1, oy1, ox2, oy2 = layout.to_original_box([wx1, wy1, wx2, wy2])
            if ox2 <= ox1 or oy2 <= oy1:
                continue
            raw_detections.append(
                Detection(
                    class_id=det.class_id,
                    class_name=det.class_name,
                    confidence=det.confidence,
                    x1=ox1,
                    y1=oy1,
                    x2=ox2,
                    y2=oy2,
                )
            )
    return merge_detections(raw_detections, iou_threshold=merge_iou)


__all__ = [
    "Bar",
    "CropTile",
    "PageLayout",
    "Staff",
    "StaffLine",
    "System",
    "analyze_layout",
    "build_system_bars",
    "build_tiles",
    "deskew_image",
    "detect_barlines",
    "detect_layout_tiles",
    "detect_staff_lines",
    "estimate_skew_angle",
    "group_staves_into_systems",
    "ink_binary",
    "load_page_image",
    "merge_detections",
    "page_count",
    "render_pdf_page",
]
