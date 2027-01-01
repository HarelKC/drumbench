"""Lightweight deterministic printed-digit OCR for OMR.

This module recognizes printed digits (0-9) in small score crops without any
network access, trained weights or heavy OCR dependency.  A compact precomputed
template bank (:file:`ocr_templates.npz`, derived from open Linux fonts DejaVu,
Liberation and URW base35) is loaded unconditionally so recognition is stable
across platforms, and PIL-synthesized templates from locally installed system
fonts (macOS Arial/Georgia/Times, Windows Arial/Times, Linux DejaVu, ...) are
appended when available.  Input crops and templates go through the same
normalization path (ink threshold, connected-component isolation, optional
small-angle deskew, aspect-preserving resize) and are matched with cosine
similarity over blurred normalized glyph images.

The public API is intentionally conservative about uncertainty:

* :func:`recognize_digit` returns a :class:`DigitPrediction` whose ``digit`` is
  ``None`` when confidence/margin/similarity thresholds are not met.
* :func:`recognize_number` segments and reads a horizontal multi-digit number
  (e.g. ``12`` or ``2``).
* :func:`recognize_stacked_fraction` reads a vertically stacked pair of
  numbers, as used by printed time signatures (e.g. ``2/2``, ``12/8``).

All image arguments accept RGB/gray ``uint8`` numpy arrays or PIL images.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Normalized glyph canvas used for feature comparison.  Aspect ratio is
# preserved inside the canvas so narrow "1" stays distinct from round digits.
CANVAS_WIDTH = 24
CANVAS_HEIGHT = 32
_CANVAS_PAD = 2

# Curated locally installed fonts; missing paths are skipped.  Order is stable.
# Paths for all supported platforms are listed so the same bank builder works
# on Linux, macOS and Windows without platform-specific imports.
_TEMPLATE_FONT_CANDIDATES: tuple[str, ...] = (
    # Linux (Debian/Ubuntu/Fedora-like locations)
    "/usr/share/fonts/truetype/dejavu/DejaVuSerifCondensed-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/opentype/urw-base35/NimbusRoman-Bold.otf",
    "/usr/share/fonts/opentype/urw-base35/C059-Bold.otf",
    "/usr/share/fonts/opentype/urw-base35/P052-Bold.otf",
    # macOS system/user fonts (.ttc collections are handled by PIL)
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
    "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Helvetica.ttc",
    "/Library/Fonts/Arial Bold.ttf",
    "/Library/Fonts/Arial.ttf",
    "/Library/Fonts/Georgia Bold.ttf",
    "/Library/Fonts/Georgia.ttf",
    "/Library/Fonts/Times New Roman Bold.ttf",
    # Windows
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/timesbd.ttf",
    "C:/Windows/Fonts/times.ttf",
    "C:/Windows/Fonts/georgiab.ttf",
    "C:/Windows/Fonts/georgia.ttf",
    "C:/Windows/Fonts/courbd.ttf",
    "C:/Windows/Fonts/calibrib.ttf",
)
_FALLBACK_FONT_GLOBS: tuple[str, ...] = (
    # Linux
    "/usr/share/fonts/truetype/*/*Bold*.ttf",
    "/usr/share/fonts/truetype/dejavu/*.ttf",
    "/usr/share/fonts/opentype/urw-base35/*Bold*.otf",
    # macOS
    "/System/Library/Fonts/Supplemental/*.ttf",
    "/System/Library/Fonts/*.ttf",
    "/System/Library/Fonts/*.ttc",
    "/Library/Fonts/*.ttf",
    "/Library/Fonts/*.ttc",
    # Windows
    "C:/Windows/Fonts/*.ttf",
    "C:/Windows/Fonts/*.ttc",
)
_MAX_FONT_FILES = 8

# Precomputed template bank baked from the Linux open-source font set used by
# development/CI runs (DejaVu, Liberation and URW base35; see the names in
# ``source_fonts`` inside the .npz).  Templates are quantized glyph feature
# arrays (not font outlines/files), stored compressed as int8 + per-template
# scale, and loaded unconditionally so macOS/Windows hosts get the same core
# templates even when those Linux fonts are not installed.  Runtime system
# fonts remain supported and are appended to the bank (without duplicating the
# fonts already represented here).
_BAKED_TEMPLATE_PATH = Path(__file__).with_name("ocr_templates.npz")
_BAKED_TEMPLATE_VERSION = 1
_BAKED_TEMPLATE_FONT_NAMES: frozenset[str] = frozenset(
    {
        "DejaVuSerifCondensed-Bold.ttf",
        "DejaVuSerif-Bold.ttf",
        "DejaVuSansCondensed-Bold.ttf",
        "DejaVuSans-Bold.ttf",
        "LiberationSerif-Bold.ttf",
        "LiberationSans-Bold.ttf",
        "NimbusRoman-Bold.otf",
        "C059-Bold.otf",
    }
)

# Minimal 5x7 bitmap digits used only when no usable TrueType/OpenType font is
# available.  They guarantee that a complete template bank always exists.
_FALLBACK_DIGIT_BITMAPS: dict[int, tuple[str, ...]] = {
    0: (".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."),
    1: ("..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."),
    2: (".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"),
    3: (".###.", "#...#", "....#", "..##.", "....#", "#...#", ".###."),
    4: ("...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."),
    5: ("#####", "#....", "####.", "....#", "....#", "#...#", ".###."),
    6: (".###.", "#....", "#....", "####.", "#...#", "#...#", ".###."),
    7: ("#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."),
    8: (".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."),
    9: (".###.", "#...#", "#...#", ".####", "....#", "....#", ".###."),
}


@dataclass(frozen=True)
class DigitPrediction:
    """Result of classifying one glyph crop as a printed digit."""

    digit: int | None
    top_digit: int
    confidence: float
    similarity: float
    margin: float
    uncertain: bool
    top_scores: tuple[tuple[int, float], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "digit": None if self.digit is None else int(self.digit),
            "top_digit": int(self.top_digit),
            "confidence": round(float(self.confidence), 4),
            "similarity": round(float(self.similarity), 4),
            "margin": round(float(self.margin), 4),
            "uncertain": bool(self.uncertain),
            "top_scores": [
                [int(d), round(float(s), 4)] for d, s in self.top_scores
            ],
        }


@dataclass(frozen=True)
class NumberPrediction:
    """Result of reading a horizontal multi-digit number."""

    text: str
    digits: tuple[int | None, ...]
    confidence: float
    uncertain: bool
    digit_predictions: tuple[DigitPrediction, ...] = ()

    @property
    def value(self) -> int | None:
        if not self.text or any(ch not in "0123456789" for ch in self.text):
            return None
        try:
            return int(self.text)
        except ValueError:
            return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "value": self.value,
            "digits": [None if d is None else int(d) for d in self.digits],
            "confidence": round(float(self.confidence), 4),
            "uncertain": bool(self.uncertain),
            "glyphs": [p.to_dict() for p in self.digit_predictions],
        }


@dataclass(frozen=True)
class FractionPrediction:
    """Result of reading two vertically stacked numbers (time signature)."""

    numerator: int | None
    denominator: int | None
    numerator_text: str
    denominator_text: str
    confidence: float
    uncertain: bool
    split_y: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "numerator": self.numerator,
            "denominator": self.denominator,
            "numerator_text": self.numerator_text,
            "denominator_text": self.denominator_text,
            "confidence": round(float(self.confidence), 4),
            "uncertain": bool(self.uncertain),
            "split_y": int(self.split_y),
        }


# ---------------------------------------------------------------------------
# Image normalization
# ---------------------------------------------------------------------------
def _as_gray(image: Any) -> np.ndarray:
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("L"), dtype=np.uint8)
    else:
        arr = np.asarray(image)
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = arr[..., 0]
        elif arr.shape[2] >= 3:
            arr = cv2.cvtColor(
                np.ascontiguousarray(arr[..., :3].astype(np.uint8)),
                cv2.COLOR_RGB2GRAY,
            )
        else:
            arr = arr[..., 0]
    arr = np.asarray(arr, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2D grayscale or 3-channel image, got {arr.shape}")
    return arr


def ink_mask(image: Any, *, threshold: int | None = None) -> np.ndarray:
    """Return a binary uint8 mask (255 = ink) for a printed crop."""

    gray = _as_gray(image)
    if gray.size == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    if threshold is not None:
        return np.where(gray <= int(threshold), 255, 0).astype(np.uint8)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    return binary


def _bbox_of_ink(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask > 0)
    if xs.size == 0 or ys.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _isolate_components(
    mask: np.ndarray,
    *,
    largest: bool = True,
    min_area: int = 4,
    y_min: int | None = None,
    y_max: int | None = None,
) -> np.ndarray:
    """Remove specks and optionally keep only the main connected glyph."""

    if mask.size == 0:
        return mask
    binary = (mask > 0).astype(np.uint8) * 255
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    if num <= 1:
        return np.zeros_like(binary)
    candidates: list[tuple[int, int, int, int, int]] = []
    for label in range(1, num):
        x, y, w, h, area = (int(v) for v in stats[label])
        if area < int(min_area):
            continue
        if y_max is not None and y >= y_max:
            continue
        if y_min is not None and y + h <= y_min:
            continue
        candidates.append((label, x, y, w, h, area))
    if not candidates:
        return np.zeros_like(binary)
    if not largest:
        out = np.zeros_like(binary)
        for label, *_rest in candidates:
            out[labels == label] = 255
        return out
    # Prefer the largest-area component; ties prefer central, compact blobs.
    h_total, w_total = binary.shape[:2]
    center_x = w_total * 0.5
    center_y = h_total * 0.5
    best = max(
        candidates,
        key=lambda item: (
            item[5],
            -abs((item[1] + item[3] * 0.5) - center_x)
            - abs((item[2] + item[4] * 0.5) - center_y),
        ),
    )
    out = np.zeros_like(binary)
    out[labels == best[0]] = 255
    return out


def _projection_sharpness(mask: np.ndarray) -> float:
    f = (mask > 0).astype(np.float64)
    row = f.sum(axis=1)
    col = f.sum(axis=0)
    return float(np.sum(row * row) + np.sum(col * col))


def deskew_glyph(mask: np.ndarray, *, max_angle: float = 8.0) -> np.ndarray:
    """Correct a small rotation (degrees) by maximizing projection sharpness."""

    if mask.size == 0 or max_angle <= 0.0:
        return mask
    binary = (mask > 0).astype(np.uint8) * 255
    bbox = _bbox_of_ink(binary)
    if bbox is None:
        return binary
    x0, y0, x1, y1 = bbox
    pad = 4
    crop = np.zeros((y1 - y0 + 2 * pad, x1 - x0 + 2 * pad), dtype=np.uint8)
    crop[pad : pad + (y1 - y0), pad : pad + (x1 - x0)] = binary[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    center = (w * 0.5, h * 0.5)
    angles = np.arange(-float(max_angle), float(max_angle) + 1e-6, 1.0)
    best_angle = 0.0
    best_score = _projection_sharpness(crop)
    for angle in angles:
        if abs(float(angle)) < 1e-9:
            continue
        matrix = cv2.getRotationMatrix2D(center, float(angle), 1.0)
        rotated = cv2.warpAffine(
            crop,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        score = _projection_sharpness(rotated)
        if score > best_score + 1e-9:
            best_score = score
            best_angle = float(angle)
    # Only apply a rotation when projection sharpness improves clearly;
    # otherwise tiny noise can rotate an already upright glyph.
    baseline = _projection_sharpness(crop)
    if abs(best_angle) < 1e-9 or best_score <= baseline * 1.015:
        return binary
    matrix = cv2.getRotationMatrix2D(center, best_angle, 1.0)
    rotated = cv2.warpAffine(
        crop,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    rotated = np.where(rotated >= 96, 255, 0).astype(np.uint8)
    bbox2 = _bbox_of_ink(rotated)
    if bbox2 is None:
        return binary
    rx0, ry0, rx1, ry1 = bbox2
    corrected = np.zeros_like(binary)
    ch = min(binary.shape[0], ry1 - ry0)
    cw = min(binary.shape[1], rx1 - rx0)
    corrected[:ch, :cw] = rotated[ry0 : ry0 + ch, rx0 : rx0 + cw]
    return corrected


def glyph_feature(
    image: Any,
    *,
    deskew: bool = True,
    isolate_largest: bool = True,
    threshold: int | None = None,
    max_angle: float = 8.0,
) -> np.ndarray | None:
    """Normalize a glyph crop into a unit-norm feature vector.

    Returns ``None`` when the crop contains no usable ink.  The feature uses
    the same aspect-preserving 24x32 canvas as the synthetic templates.
    """

    mask = ink_mask(image, threshold=threshold)
    if mask.size == 0:
        return None
    mask = _isolate_components(mask, largest=bool(isolate_largest))
    bbox = _bbox_of_ink(mask)
    if bbox is None:
        return None
    x0, y0, x1, y1 = bbox
    crop = mask[y0:y1, x0:x1]
    if deskew:
        crop = deskew_glyph(crop, max_angle=max_angle)
        bbox = _bbox_of_ink(crop)
        if bbox is None:
            return None
        x0, y0, x1, y1 = bbox
        crop = crop[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    if h <= 0 or w <= 0:
        return None
    target_w = CANVAS_WIDTH - 2 * _CANVAS_PAD
    target_h = CANVAS_HEIGHT - 2 * _CANVAS_PAD
    scale = min(target_w / float(w), target_h / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(
        crop, (new_w, new_h), interpolation=cv2.INTER_AREA
    ).astype(np.float32) / 255.0
    canvas = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH), dtype=np.float32)
    ox = _CANVAS_PAD + (target_w - new_w) // 2
    oy = _CANVAS_PAD + (target_h - new_h) // 2
    canvas[oy : oy + new_h, ox : ox + new_w] = resized
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.65)
    vector = canvas.reshape(-1).astype(np.float64)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-9:
        return None
    return vector / norm


# ---------------------------------------------------------------------------
# Synthetic template bank
# ---------------------------------------------------------------------------
def _available_font_paths(
    candidates: Sequence[str] | None = None,
    globs: Sequence[str] | None = None,
    *,
    max_fonts: int = _MAX_FONT_FILES,
) -> tuple[str, ...]:
    """Return usable local font paths from curated OS candidates or globs.

    Missing paths and unreadable entries are skipped.  The function accepts
    explicit *candidates*/*globs* overrides so discovery can be tested without
    depending on the host OS font layout.
    """

    candidate_list = (
        _TEMPLATE_FONT_CANDIDATES if candidates is None else tuple(candidates)
    )
    glob_list = _FALLBACK_FONT_GLOBS if globs is None else tuple(globs)
    found: list[str] = []
    seen: set[str] = set()
    for path in candidate_list:
        text = str(path)
        if text in seen:
            continue
        try:
            is_file = Path(text).is_file()
        except OSError:
            is_file = False
        if is_file:
            found.append(text)
            seen.add(text)
    if found:
        return tuple(found[: max(1, int(max_fonts))])
    import glob as glob_module

    for pattern in glob_list:
        try:
            matches = sorted(glob_module.glob(str(pattern)))
        except OSError:
            continue
        for path in matches:
            text = str(path)
            if text in seen:
                continue
            try:
                is_file = Path(text).is_file()
            except OSError:
                is_file = False
            if is_file:
                found.append(text)
                seen.add(text)
                if len(found) >= max(1, int(max_fonts)):
                    return tuple(found)
    return tuple(found)


def _load_template_font(font_path: str, size: int) -> Any | None:
    """Load a TrueType/OpenType font (including .ttc collections) safely."""

    path_text = str(font_path)
    attempts: list[dict[str, int]] = []
    if path_text.lower().endswith((".ttc", ".otc")):
        # Try several faces of a collection before giving up on the file.
        attempts.extend({"index": idx} for idx in range(4))
        attempts.append({})
    else:
        attempts.append({})
    for kwargs in attempts:
        try:
            return ImageFont.truetype(path_text, size=int(size), **kwargs)
        except Exception:
            continue
    return None


def _render_mask_with_font(
    font: Any, digit: int, *, size: int = 96, shear: float = 0.0
) -> np.ndarray | None:
    if font is None:
        return None
    try:
        canvas = Image.new("L", (size * 2, size * 2), 255)
        draw = ImageDraw.Draw(canvas)
        text = str(int(digit))
        draw.text((size * 0.4, size * 0.3), text, fill=0, font=font)
        arr = np.asarray(canvas, dtype=np.uint8)
    except Exception:
        return None
    if abs(shear) > 1e-6:
        h, w = arr.shape[:2]
        # horizontal shear around the vertical centre
        matrix = np.array(
            [[1.0, shear, -shear * h * 0.5], [0.0, 1.0, 0.0]], dtype=np.float64
        )
        arr = cv2.warpAffine(
            arr,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )
    mask = np.where(arr < 160, 255, 0).astype(np.uint8)
    if not np.any(mask):
        return None
    return mask


def _render_template_mask(
    font_path: str, digit: int, *, size: int = 96, shear: float = 0.0
) -> np.ndarray | None:
    font = _load_template_font(font_path, size)
    if font is None:
        return None
    return _render_mask_with_font(font, digit, size=size, shear=shear)


def _fallback_bitmap_mask(digit: int, *, cell: int = 10) -> np.ndarray:
    rows = _FALLBACK_DIGIT_BITMAPS[int(digit) % 10]
    pattern = np.array(
        [[1 if ch == "#" else 0 for ch in row] for row in rows], dtype=np.uint8
    )
    mask = (pattern * 255).astype(np.uint8)
    mask = cv2.resize(
        mask,
        (mask.shape[1] * cell, mask.shape[0] * cell),
        interpolation=cv2.INTER_NEAREST,
    )
    pad = 2 * cell
    return np.pad(mask, ((pad, pad), (pad, pad)), mode="constant", constant_values=0)


def _append_template_variants(
    vectors: list[np.ndarray], mask: np.ndarray | None
) -> None:
    if mask is None:
        return
    # Stroke-weight augmentations help scanned thin/bold prints.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    variants = [mask, cv2.dilate(mask, kernel), cv2.erode(mask, kernel)]
    for variant in variants:
        # glyph_feature expects dark ink on a light background (invert here).
        vec = glyph_feature(
            255 - variant,
            deskew=False,
            isolate_largest=True,
            threshold=127,
        )
        if vec is not None:
            vectors.append(vec)


@lru_cache(maxsize=1)
def baked_template_bank() -> dict[int, np.ndarray] | None:
    """Load the committed platform-independent digit template bank.

    The file is a compressed numpy archive containing quantized normalized
    glyph features derived from open-source Linux fonts (DejaVu, Liberation,
    URW base35).  Returns ``None`` if the file is missing/corrupt so the caller
    can still fall back to runtime fonts or the built-in bitmap digits.
    """

    path = _BAKED_TEMPLATE_PATH
    try:
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as data:
            version = int(np.asarray(data["version"]).reshape(-1)[0])
            if version != _BAKED_TEMPLATE_VERSION:
                return None
            canvas = np.asarray(data["canvas"]).reshape(-1)
            if canvas.size != 2 or (
                int(canvas[0]) != CANVAS_WIDTH or int(canvas[1]) != CANVAS_HEIGHT
            ):
                return None
            digits = np.asarray(data["digits"]).reshape(-1)
            if digits.tolist() != list(range(10)):
                return None
            templates = np.asarray(data["templates"])
            scales = np.asarray(data["scales"], dtype=np.float32)
        feature_dim = CANVAS_WIDTH * CANVAS_HEIGHT
        if templates.ndim != 3 or templates.shape[0] != 10:
            return None
        if templates.shape[1] < 1 or templates.shape[2] != feature_dim:
            return None
        scales = scales.reshape(templates.shape[0], templates.shape[1], 1)
        bank: dict[int, np.ndarray] = {}
        for digit in range(10):
            quantized = templates[digit].astype(np.float32)
            scale = scales[digit].astype(np.float32)
            vectors = (quantized / 127.0) * scale
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            if not np.all(np.isfinite(vectors)) or np.any(norms <= 1e-9):
                return None
            bank[digit] = (vectors / norms).astype(np.float32)
        return bank
    except Exception:
        return None


@lru_cache(maxsize=1)
def template_bank() -> dict[int, np.ndarray]:
    """Build and cache the synthetic digit template bank.

    Returns a mapping ``digit -> array of shape (n_templates, feature_dim)``.
    The committed baked bank (DejaVu/Liberation/URW templates) is always
    loaded first for cross-platform stability, then templates rendered at
    runtime from additional local system fonts are appended in deterministic
    order.  If the baked bank is unavailable and no system font is usable,
    PIL's built-in default font and a minimal built-in bitmap digit set keep
    the recognizer functional (weak matches simply remain uncertain).
    """

    baked = baked_template_bank()
    vectors: dict[int, list[np.ndarray]] = {d: [] for d in range(10)}
    if baked is not None:
        for digit in range(10):
            vectors[digit].extend(list(baked[digit]))
    # Runtime fallback fonts are appended after the deterministic baked bank;
    # skip fonts already baked so Linux reproduces the baked bank exactly and
    # other platforms do not double-count identical templates.
    font_paths = tuple(
        path
        for path in _available_font_paths()
        if Path(path).name not in _BAKED_TEMPLATE_FONT_NAMES
    )
    for font_path in font_paths:
        for digit in range(10):
            for shear in (0.0, -0.08, 0.08):
                mask = _render_template_mask(
                    font_path, digit, size=96, shear=shear
                )
                _append_template_variants(vectors[digit], mask)
    # Guarantee a complete bank even when no external font loaded / rendered
    # and the baked bank is missing or incomplete.
    if any(not vectors[d] for d in range(10)):
        default_font = None
        try:
            default_font = ImageFont.load_default(size=96)
        except TypeError:
            try:
                default_font = ImageFont.load_default()
            except Exception:
                default_font = None
        except Exception:
            default_font = None
        for digit in range(10):
            if vectors[digit]:
                continue
            if default_font is not None:
                for shear in (0.0, -0.08, 0.08):
                    mask = _render_mask_with_font(
                        default_font, digit, size=96, shear=shear
                    )
                    _append_template_variants(vectors[digit], mask)
            if not vectors[digit]:
                _append_template_variants(
                    vectors[digit], _fallback_bitmap_mask(digit)
                )
    bank: dict[int, np.ndarray] = {}
    for digit, items in vectors.items():
        if not items:
            _append_template_variants(items, _fallback_bitmap_mask(digit))
        if not items:
            raise RuntimeError(f"no templates could be built for digit {digit}")
        bank[digit] = np.stack(items, axis=0)
    return bank


# ---------------------------------------------------------------------------
# Recognition
# ---------------------------------------------------------------------------
def _cosine_scores(feature: np.ndarray, bank: dict[int, np.ndarray]) -> list[float]:
    scores: list[float] = []
    for digit in range(10):
        templates = bank[digit]
        sims = templates @ feature
        # Average the best two templates per digit: more stable than a single
        # outlier while still allowing font/shape variation.
        top = np.sort(sims)[-2:]
        scores.append(float(np.mean(top)))
    return scores


def _score_to_prediction(
    scores: Sequence[float],
    *,
    min_confidence: float,
    min_margin: float,
    min_similarity: float,
    temperature: float = 0.08,
) -> DigitPrediction:
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return DigitPrediction(
            digit=None,
            top_digit=-1,
            confidence=0.0,
            similarity=0.0,
            margin=0.0,
            uncertain=True,
        )
    order = np.argsort(-arr)
    best_idx = int(order[0])
    second_idx = int(order[1]) if order.size > 1 else best_idx
    best = float(arr[best_idx])
    second = float(arr[second_idx]) if order.size > 1 else -1.0
    margin = max(0.0, best - second)
    # Cosine similarities between different printed digits are all fairly
    # high (blurred glyph shapes overlap); confidence therefore blends
    # absolute similarity with the margin over the runner-up class instead of
    # a raw softmax over near-equal scores.  ``temperature`` is accepted for
    # API compatibility and used as a mild sharpening scale.
    sim_quality = max(0.0, min(1.0, (best - 0.45) / 0.50))
    margin_scale = max(0.02, 0.14 * max(0.25, min(2.0, float(temperature) / 0.08)))
    margin_quality = max(0.0, min(1.0, margin / margin_scale))
    confidence = float(0.55 * sim_quality + 0.45 * margin_quality)
    uncertain = (
        confidence < float(min_confidence)
        or margin < float(min_margin)
        or best < float(min_similarity)
    )
    predicted = None if uncertain else int(best_idx)
    top_order = order[:3]
    return DigitPrediction(
        digit=predicted,
        top_digit=int(best_idx),
        confidence=confidence,
        similarity=best,
        margin=margin,
        uncertain=bool(uncertain),
        top_scores=tuple((int(i), float(arr[int(i)])) for i in top_order),
    )


def recognize_digit(
    image: Any,
    *,
    min_confidence: float = 0.45,
    min_margin: float = 0.015,
    min_similarity: float = 0.45,
    temperature: float = 0.08,
    deskew: bool = False,
    isolate_largest: bool = True,
    threshold: int | None = None,
    max_angle: float = 8.0,
) -> DigitPrediction:
    """Recognize one printed digit from an image crop.

    If the crop is empty or the match is not confident enough, the returned
    ``digit`` is ``None`` and ``uncertain`` is ``True``; ``top_digit`` still
    records the best-scoring class for diagnostics.
    """

    feature = glyph_feature(
        image,
        deskew=bool(deskew),
        isolate_largest=bool(isolate_largest),
        threshold=threshold,
        max_angle=float(max_angle),
    )
    if feature is None:
        return DigitPrediction(
            digit=None,
            top_digit=-1,
            confidence=0.0,
            similarity=0.0,
            margin=0.0,
            uncertain=True,
        )
    scores = _cosine_scores(feature, template_bank())
    return _score_to_prediction(
        scores,
        min_confidence=min_confidence,
        min_margin=min_margin,
        min_similarity=min_similarity,
        temperature=temperature,
    )


def find_glyph_boxes(
    image: Any,
    *,
    threshold: int | None = None,
    min_area: int = 12,
    min_height_ratio: float = 0.12,
    merge_overlap_ratio: float = 0.35,
    remove_horizontal_lines: bool = False,
) -> list[tuple[int, int, int, int]]:
    """Find approximate glyph bounding boxes in a horizontal text crop.

    Returns boxes as ``(x0, y0, x1, y1)`` sorted left-to-right.  Connected
    pieces that overlap strongly in x/y (e.g. a detached dot/stroke belonging
    to one digit) are merged into a single glyph box.
    """

    mask = ink_mask(image, threshold=threshold)
    if mask.size == 0:
        return []
    h, w = mask.shape[:2]
    # Suppress long horizontal residual staff-line fragments only when
    # requested; on tight number crops a long kernel would erase the
    # horizontal strokes of digits such as 2, 5 and 7.
    if remove_horizontal_lines and w >= 24:
        kernel_w = max(8, int(w * 0.45))
        horiz = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 1)),
        )
        if horiz.size == mask.size:
            mask = cv2.subtract(mask, horiz)
    mask = _isolate_components(mask, largest=False, min_area=int(min_area))
    num, _labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8) * 255, 8
    )
    raw: list[list[int]] = []
    for label in range(1, num):
        x, y, bw, bh, area = (int(v) for v in stats[label])
        if area < int(min_area):
            continue
        if h > 0 and bh < max(2.0, float(min_height_ratio) * h):
            continue
        raw.append([x, y, x + bw, y + bh])
    if not raw:
        return []
    # Merge components belonging to the same glyph column.
    merged: list[list[int]] = []
    for box in sorted(raw, key=lambda b: (b[0], b[1])):
        placed = False
        for target in merged:
            ox = min(target[2], box[2]) - max(target[0], box[0])
            oy = min(target[3], box[3]) - max(target[1], box[1])
            min_w = max(1, min(target[2] - target[0], box[2] - box[0]))
            min_h = max(1, min(target[3] - target[1], box[3] - box[1]))
            if ox > 0 and oy > 0 and (
                ox >= float(merge_overlap_ratio) * min_w
                or oy >= float(merge_overlap_ratio) * min_h
            ):
                target[0] = min(target[0], box[0])
                target[1] = min(target[1], box[1])
                target[2] = max(target[2], box[2])
                target[3] = max(target[3], box[3])
                placed = True
                break
        if not placed:
            merged.append(list(box))
    # Final pass: merge boxes whose column intervals overlap strongly.
    merged.sort(key=lambda b: b[0])
    out: list[list[int]] = []
    for box in merged:
        if out:
            prev = out[-1]
            overlap = min(prev[2], box[2]) - max(prev[0], box[0])
            min_w = max(1, min(prev[2] - prev[0], box[2] - box[0]))
            if overlap > 0 and overlap >= float(merge_overlap_ratio) * min_w:
                prev[0] = min(prev[0], box[0])
                prev[1] = min(prev[1], box[1])
                prev[2] = max(prev[2], box[2])
                prev[3] = max(prev[3], box[3])
                continue
        out.append(box)
    return [tuple(int(v) for v in box) for box in out]


def recognize_number(
    image: Any,
    *,
    max_digits: int = 4,
    min_confidence: float = 0.45,
    min_margin: float = 0.015,
    min_similarity: float = 0.45,
    temperature: float = 0.08,
    deskew: bool = False,
    threshold: int | None = None,
) -> NumberPrediction:
    """Segment and recognize a horizontal printed number (e.g. ``12``, ``2``)."""

    arr = np.asarray(image) if not isinstance(image, Image.Image) else np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        gray = _as_gray(arr)
    else:
        gray = _as_gray(arr)
    # Determine ink crop for tight glyph segmentation.
    mask = ink_mask(gray, threshold=threshold)
    bbox = _bbox_of_ink(mask)
    if bbox is None:
        return NumberPrediction("", (), 0.0, True, ())
    x0, y0, x1, y1 = bbox
    crop_gray = gray[y0:y1, x0:x1]
    boxes = find_glyph_boxes(crop_gray, threshold=threshold)
    if not boxes:
        boxes = [(0, 0, x1 - x0, y1 - y0)]
    boxes = boxes[: max(1, int(max_digits))]
    predictions: list[DigitPrediction] = []
    texts: list[str] = []
    for bx0, by0, bx1, by1 in boxes:
        glyph = crop_gray[by0:by1, bx0:bx1]
        pred = recognize_digit(
            glyph,
            min_confidence=min_confidence,
            min_margin=min_margin,
            min_similarity=min_similarity,
            temperature=temperature,
            deskew=deskew,
            threshold=threshold,
        )
        predictions.append(pred)
        if pred.digit is None:
            texts.append("?")
        else:
            texts.append(str(pred.digit))
    uncertain = any(pred.uncertain for pred in predictions)
    confidence = (
        float(np.mean([pred.confidence for pred in predictions]))
        if predictions
        else 0.0
    )
    return NumberPrediction(
        text="".join(texts),
        digits=tuple(pred.digit for pred in predictions),
        confidence=confidence,
        uncertain=bool(uncertain),
        digit_predictions=tuple(predictions),
    )


def recognize_stacked_fraction(
    image: Any,
    *,
    min_confidence: float = 0.45,
    min_margin: float = 0.015,
    min_similarity: float = 0.45,
    temperature: float = 0.08,
    deskew: bool = False,
    threshold: int | None = None,
    split_fraction: float | None = None,
) -> FractionPrediction | None:
    """Read two vertically stacked numbers (printed time signature).

    The crop should contain both numerator and denominator (and little else).
    If the two digits touch, the ink bounding box is split near mid-height;
    when *split_fraction* is ``None`` a small range of candidate split heights
    is tried and the best consistent reading is chosen, combining both halves'
    confidence, digit margins and a preference for low-ink split rows (the
    natural gap/valley between the stacked digits).  Horizontal segmentation
    is handled by :func:`recognize_number` for multi-digit numerators and
    denominators.
    """

    gray = _as_gray(image)
    if gray.size == 0:
        return None
    mask = ink_mask(gray, threshold=threshold)
    bbox = _bbox_of_ink(mask)
    if bbox is None:
        return None
    x0, y0, x1, y1 = bbox
    # Remove tiny specks before splitting.
    mask = _isolate_components(mask, largest=False, min_area=6)
    bbox = _bbox_of_ink(mask)
    if bbox is None:
        return None
    x0, y0, x1, y1 = bbox
    height = y1 - y0
    if height < 8:
        return None
    if split_fraction is None:
        fractions = (0.42, 0.44, 0.46, 0.48, 0.5, 0.52, 0.54, 0.56)
    else:
        fractions = (max(0.05, min(0.95, float(split_fraction))),)
    row_ink = (mask[y0:y1, x0:x1] > 0).sum(axis=1).astype(np.float64)
    max_row_ink = float(row_ink.max()) if row_ink.size else 0.0
    best: tuple[float, int, Any, Any] | None = None
    for fraction in fractions:
        split_y = y0 + int(round(height * float(fraction)))
        split_y = max(y0 + 1, min(y1 - 1, split_y))
        top_orig = gray[y0:split_y, x0:x1]
        bottom_orig = gray[split_y:y1, x0:x1]
        # Mask out residual ink belonging to the other half.
        top_mask = mask[y0:split_y, x0:x1]
        bottom_mask = mask[split_y:y1, x0:x1]
        top = np.where(top_mask > 0, top_orig, 255).astype(np.uint8)
        bottom = np.where(bottom_mask > 0, bottom_orig, 255).astype(np.uint8)
        if top_mask.size == 0 or bottom_mask.size == 0:
            continue
        if not np.any(top_mask > 0) or not np.any(bottom_mask > 0):
            continue
        top_pred = recognize_number(
            top,
            max_digits=2,
            min_confidence=min_confidence,
            min_margin=min_margin,
            min_similarity=min_similarity,
            temperature=temperature,
            deskew=deskew,
        )
        bottom_pred = recognize_number(
            bottom,
            max_digits=2,
            min_confidence=min_confidence,
            min_margin=min_margin,
            min_similarity=min_similarity,
            temperature=temperature,
            deskew=deskew,
        )
        both_ok = (
            not top_pred.uncertain
            and not bottom_pred.uncertain
            and top_pred.value is not None
            and bottom_pred.value is not None
            and top_pred.value > 0
            and bottom_pred.value > 0
        )
        score = float(top_pred.confidence) + float(bottom_pred.confidence)
        if both_ok:
            score += 0.5
        else:
            score -= 0.1
        # Tie-break near-equal split heights by using both halves' digit
        # margins (decisive shape matches) and preferring a low-ink cut row
        # between numerator and denominator rather than slicing through ink.
        top_margin = min(
            (float(pred.margin) for pred in top_pred.digit_predictions),
            default=0.0,
        )
        bottom_margin = min(
            (float(pred.margin) for pred in bottom_pred.digit_predictions),
            default=0.0,
        )
        margin_bonus = 0.5 * min(top_margin, bottom_margin) + 0.25 * (
            top_margin + bottom_margin
        )
        cut_idx = max(0, min(row_ink.size - 1, split_y - y0 - 1))
        cut_ratio = (
            float(row_ink[cut_idx]) / max_row_ink if max_row_ink > 0.0 else 0.0
        )
        score += margin_bonus - 0.12 * cut_ratio
        if best is None or score > best[0]:
            best = (score, split_y, top_pred, bottom_pred)
    if best is None:
        return None
    _score, split_y, top_pred, bottom_pred = best
    numerator = top_pred.value
    denominator = bottom_pred.value
    uncertain = bool(
        top_pred.uncertain
        or bottom_pred.uncertain
        or numerator is None
        or denominator is None
        or numerator <= 0
        or denominator <= 0
    )
    confidence = 0.5 * (float(top_pred.confidence) + float(bottom_pred.confidence))
    return FractionPrediction(
        numerator=numerator,
        denominator=denominator,
        numerator_text=top_pred.text,
        denominator_text=bottom_pred.text,
        confidence=confidence,
        uncertain=uncertain,
        split_y=int(split_y),
    )


__all__ = [
    "CANVAS_HEIGHT",
    "CANVAS_WIDTH",
    "DigitPrediction",
    "FractionPrediction",
    "NumberPrediction",
    "baked_template_bank",
    "deskew_glyph",
    "find_glyph_boxes",
    "glyph_feature",
    "ink_mask",
    "recognize_digit",
    "recognize_number",
    "recognize_stacked_fraction",
    "template_bank",
]
