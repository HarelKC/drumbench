"""Synthetic printed drum-notation strip generator for YOLO OMR training.

Everything is drawn geometrically (no music fonts needed), so every symbol's
bounding box is known exactly.  The output follows the Ultralytics YOLO
detection layout::

    out_dir/images/{train,val}/synth_00001.jpg
    out_dir/labels/{train,val}/synth_00001.txt

Each label line is ``class_id cx cy w h`` with coordinates normalised to 0..1.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Keep this list as the single source of truth.  DeepScoresV2 classes are
# mapped onto the same names in drum_omr_prepare.py.
CLASSES: list[str] = [
    "percussion_clef",
    "barline",
    "repeat_barline",
    "time_sig_digit",
    "notehead_normal_filled",
    "notehead_normal_open",
    "notehead_x",
    "notehead_circle_x",
    "notehead_diamond",
    "notehead_triangle",
    "stem",
    "beam",
    "flag",
    "dot",
    "rest_quarter",
    "rest_eighth",
    "rest_other",
    "tuplet_number",
    "accent",
    "dynamic",
    "text",
]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}

# (label, staff-position in spaces from top line 0..8, notehead shape,
#  weight)
#  positions: 0 = top line, 2 = second line, 4 = middle line, 5 = third
#  space, 7 = bottom space, 8 = bottom line, -0.5 = above top line, etc.
INSTRUMENTS = [
    ("kick", 7.0, "normal", 1.00),
    ("snare", 5.0, "normal", 1.00),
    ("hihat", -0.5, "x", 1.00),
    ("ride", 0.0, "x", 1.10),
    ("crash", -1.0, "x", 1.15),
    ("open_hat", -0.5, "circle_x", 1.10),
    ("ride_bell", 0.0, "diamond", 1.00),
    ("cross_stick", 5.0, "x", 1.00),
    ("cowbell", 1.0, "triangle", 0.95),
    ("tom1", 3.0, "normal", 1.00),
    ("tom2", 2.0, "normal", 1.00),
    ("floor_tom", 6.5, "normal", 1.00),
    ("ghost_snare", 5.0, "normal", 0.80),
]

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial.ttf",
    "/Library/Fonts/Arial Bold.ttf",
]
_FONT_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}


def _load_font(size_px: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    key = (int(size_px), bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    candidates = [p for p in FONT_CANDIDATES if ("Bold" in p) == bold]
    if not bold:
        candidates += [p for p in FONT_CANDIDATES if "Bold" in p]
    for path in candidates:
        if Path(path).exists():
            try:
                font = ImageFont.truetype(path, size_px)
                _FONT_CACHE[key] = font
                return font
            except OSError:
                pass
    font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def _rot_ellipse(
    cx: float, cy: float, rx: float, ry: float, angle_deg: float, n: int = 28
) -> list[tuple[float, float]]:
    angle = math.radians(angle_deg)
    ca, sa = math.cos(angle), math.sin(angle)
    points = []
    for i in range(n):
        t = 2.0 * math.pi * i / n
        x = rx * math.cos(t)
        y = ry * math.sin(t)
        points.append((cx + x * ca - y * sa, cy + x * sa + y * ca))
    return points


class Canvas:
    """Small supersampled drawing canvas that records symbol boxes."""

    def __init__(self, width: int, height: int, ss: int = 2):
        self.width = width
        self.height = height
        self.ss = ss
        self.image = Image.new("RGB", (width * ss, height * ss), (250, 248, 243))
        self.draw = ImageDraw.Draw(self.image)
        self.labels: list[tuple[str, float, float, float, float]] = []

    def bbox(self, name: str, x1: float, y1: float, x2: float, y2: float) -> None:
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        x1 = max(0.0, min(float(self.width), x1))
        x2 = max(0.0, min(float(self.width), x2))
        y1 = max(0.0, min(float(self.height), y1))
        y2 = max(0.0, min(float(self.height), y2))
        if x2 - x1 >= 1.5 and y2 - y1 >= 1.5:
            self.labels.append((name, x1, y1, x2, y2))

    def line(self, points, fill=(25, 25, 30), width: float = 1.6) -> None:
        s = self.ss
        pts = [(x * s, y * s) for x, y in points]
        self.draw.line(
            pts,
            fill=fill,
            width=max(1, int(round(width * s))),
            joint="curve",
        )

    def polygon(self, points, fill=None, outline=None, width: float = 1.0) -> None:
        s = self.ss
        pts = [(x * s, y * s) for x, y in points]
        self.draw.polygon(pts, fill=fill, outline=outline)
        if outline is not None and width > 0:
            self.draw.line(
                pts + [pts[0]],
                fill=outline,
                width=max(1, int(round(width * s))),
                joint="curve",
            )

    def rectangle(
        self, x1, y1, x2, y2, fill=None, outline=None, width: float = 1.0
    ) -> None:
        s = self.ss
        self.draw.rectangle(
            [x1 * s, y1 * s, x2 * s, y2 * s],
            fill=fill,
            outline=outline,
            width=max(1, int(round(width * s))) if outline else 0,
        )

    def ellipse(
        self, cx, cy, rx, ry, fill=None, outline=None, width: float = 1.0
    ) -> None:
        s = self.ss
        self.draw.ellipse(
            [(cx - rx) * s, (cy - ry) * s, (cx + rx) * s, (cy + ry) * s],
            fill=fill,
            outline=outline,
            width=max(1, int(round(width * s))) if outline else 0,
        )

    def text(
        self,
        x: float,
        y: float,
        value: str,
        size: float,
        name: str,
        anchor: str = "mm",
        bold: bool = False,
        color=(25, 25, 30),
    ) -> None:
        s = self.ss
        font = _load_font(max(6, int(round(size * s))), bold=bold)
        px = (x * s, y * s)
        self.draw.text(px, value, font=font, fill=color, anchor=anchor)
        try:
            x1, y1, x2, y2 = self.draw.textbbox(px, value, font=font, anchor=anchor)
            self.bbox(name, x1 / s, y1 / s, x2 / s, y2 / s)
        except Exception:
            self.bbox(name, x - size * 2, y - size, x + size * 2, y + size)

    def final_image(self) -> Image.Image:
        return self.image.resize((self.width, self.height), Image.Resampling.LANCZOS)


def _notehead(
    canvas: Canvas,
    shape: str,
    cx: float,
    cy: float,
    size: float,
    open_head: bool = False,
) -> None:
    color = (22, 22, 28)
    if shape == "normal":
        rx, ry = size * 0.64, size * 0.44
        pts = _rot_ellipse(cx, cy, rx, ry, -24.0)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        name = "notehead_normal_open" if open_head else "notehead_normal_filled"
        if open_head:
            canvas.polygon(pts, fill=(250, 248, 243))
            canvas.line(pts + [pts[0]], fill=color, width=max(1.6, size * 0.15))
        else:
            canvas.polygon(pts, fill=color)
        canvas.bbox(name, min(xs), min(ys), max(xs), max(ys))
    elif shape == "x":
        half_x, half_y = size * 0.46, size * 0.42
        wt = max(2.0, size * 0.19)
        p1 = (cx - half_x, cy - half_y)
        p2 = (cx + half_x, cy + half_y)
        p3 = (cx - half_x, cy + half_y)
        p4 = (cx + half_x, cy - half_y)
        canvas.line([p1, p2], fill=color, width=wt)
        canvas.line([p3, p4], fill=color, width=wt)
        pad = wt / 2.0
        canvas.bbox(
            "notehead_x",
            cx - half_x - pad,
            cy - half_y - pad,
            cx + half_x + pad,
            cy + half_y + pad,
        )
    elif shape == "circle_x":
        r = size * 0.44
        wt = max(1.6, size * 0.11)
        canvas.ellipse(cx, cy, r, r, outline=color, width=wt)
        inner = r * 0.55
        canvas.line(
            [(cx - inner, cy - inner), (cx + inner, cy + inner)],
            fill=color,
            width=max(1.6, size * 0.14),
        )
        canvas.line(
            [(cx - inner, cy + inner), (cx + inner, cy - inner)],
            fill=color,
            width=max(1.6, size * 0.14),
        )
        pad = r + wt / 2.0
        canvas.bbox("notehead_circle_x", cx - pad, cy - pad, cx + pad, cy + pad)
    elif shape == "diamond":
        w, h = size * 0.52, size * 0.48
        pts = [(cx, cy - h), (cx + w, cy), (cx, cy + h), (cx - w, cy)]
        if open_head:
            canvas.polygon(pts, fill=(250, 248, 243))
            canvas.line(pts + [pts[0]], fill=color, width=max(1.6, size * 0.14))
        else:
            canvas.polygon(pts, fill=color)
        canvas.bbox("notehead_diamond", cx - w, cy - h, cx + w, cy + h)
    elif shape == "triangle":
        w, h = size * 0.50, size * 0.46
        pts = [(cx, cy - h), (cx + w, cy + h), (cx - w, cy + h)]
        canvas.polygon(pts, fill=color)
        canvas.bbox("notehead_triangle", cx - w, cy - h, cx + w, cy + h)
    else:
        raise ValueError(f"unknown notehead shape: {shape}")


def _draw_clef(canvas: Canvas, x: float, y_mid: float, space: float) -> None:
    color = (22, 22, 28)
    half = space * 1.55
    for dx in (-space * 0.26, space * 0.26):
        canvas.line(
            [(x + dx, y_mid - half), (x + dx, y_mid + half)],
            fill=color,
            width=max(3.0, space * 0.26),
        )
    canvas.bbox(
        "percussion_clef",
        x - space * 0.45,
        y_mid - half,
        x + space * 0.45,
        y_mid + half,
    )


def _draw_time_signature(
    canvas: Canvas, x: float, y_top: float, space: float, num: int, den: int
) -> None:
    size = space * 2.05
    y_num = y_top + space * 1.05
    y_den = y_top + space * 2.95
    canvas.text(x, y_num, str(num), size, "time_sig_digit", bold=True)
    canvas.text(x, y_den, str(den), size, "time_sig_digit", bold=True)


def _draw_rest(canvas: Canvas, x: float, y_top: float, space: float, kind: str) -> None:
    color = (22, 22, 28)
    mid = y_top + space * 2.0
    if kind == "eighth":
        x1 = x + space * 0.30
        y1 = mid - space * 0.85
        canvas.ellipse(x1 - space * 0.18, y1 + space * 0.15, space * 0.20, space * 0.16, fill=color)
        canvas.line(
            [(x1 + space * 0.05, y1 + space * 0.15), (x - space * 0.28, mid + space * 0.75)],
            fill=color,
            width=max(1.6, space * 0.13),
        )
        canvas.bbox(
            "rest_eighth",
            x - space * 0.48,
            y1 - space * 0.10,
            x1 + space * 0.22,
            mid + space * 0.90,
        )
    else:
        # Stylised quarter rest (zig-zag).
        pts = [
            (x + space * 0.15, mid - space * 0.95),
            (x - space * 0.28, mid - space * 0.35),
            (x + space * 0.24, mid + space * 0.05),
            (x - space * 0.20, mid + space * 0.55),
            (x + space * 0.18, mid + space * 0.95),
        ]
        canvas.line(pts, fill=color, width=max(2.0, space * 0.20))
        canvas.bbox(
            "rest_quarter",
            x - space * 0.38,
            mid - space * 1.05,
            x + space * 0.32,
            mid + space * 1.05,
        )


def _draw_accent(canvas: Canvas, x: float, y: float, space: float) -> None:
    color = (22, 22, 28)
    half = space * 0.36
    top = y - space * 0.32
    bottom = y + space * 0.32
    canvas.line([(x - half, top), (x + half, y)], fill=color, width=max(1.6, space * 0.13))
    canvas.line([(x - half, bottom), (x + half, y)], fill=color, width=max(1.6, space * 0.13))
    canvas.bbox("accent", x - half, top, x + half, bottom)


def _choose_meter(rng: random.Random) -> tuple[int, int]:
    return rng.choices(
        [(4, 4), (3, 4), (2, 4), (6, 8), (12, 8), (5, 4)],
        weights=[48, 16, 6, 12, 8, 4],
        k=1,
    )[0]


def _beat_subdivisions(meter: tuple[int, int]) -> tuple[int, list[int], list[int]]:
    num, den = meter
    if den == 8:
        beats = max(1, num // 3)
        return beats, [3, 6], [6, 4]
    return num, [1, 2, 4, 3], [14, 40, 34, 12]


def _pick_instruments(
    rng: random.Random, bar_mode: str, is_first_onset: bool, is_offbeat: bool
) -> list[tuple[str, float, str, float]]:
    """Return a list of instruments for one rhythm onset."""
    chosen: list[tuple[str, float, str, float]] = []

    if bar_mode == "fill":
        pool = [
            ("kick", 7.0, "normal", 1.0),
            ("snare", 5.0, "normal", 1.0),
            ("tom1", 3.0, "normal", 1.0),
            ("tom2", 2.0, "normal", 1.0),
            ("floor_tom", 6.5, "normal", 1.0),
            ("ride", 0.0, "x", 1.1),
            ("crash", -1.0, "x", 1.15),
        ]
        weights = [15, 22, 18, 15, 15, 8, 7]
        k = rng.choices([1, 2], weights=[60, 40], k=1)[0]
        picks = rng.choices(pool, weights=weights, k=k)
        seen = set()
        for inst in picks:
            if inst[0] not in seen:
                chosen.append(inst)
                seen.add(inst[0])
    else:
        # One cymbal / hi-hat layer.
        cymbal_roll = rng.random()
        if cymbal_roll < 0.64:
            chosen.append(("hihat", -0.5, "x", 1.0))
        elif cymbal_roll < 0.80:
            chosen.append(("ride", 0.0, "x", 1.1))
        elif cymbal_roll < 0.88:
            chosen.append(("open_hat", -0.5, "circle_x", 1.1))
        elif cymbal_roll < 0.92:
            chosen.append(("ride_bell", 0.0, "diamond", 1.0))
        elif cymbal_roll < 0.96:
            chosen.append(("crash", -1.0, "x", 1.15))
        else:
            chosen.append(("hihat", -0.5, "x", 1.0))

        # Drum layer: kick and/or snare/ghost/cross-stick.
        if rng.random() < 0.70:
            chosen.append(("kick", 7.0, "normal", 1.0))
        if is_offbeat and rng.random() < 0.28:
            chosen.append(("ghost_snare", 5.0, "normal", 0.8))
        elif rng.random() < 0.68:
            if rng.random() < 0.10:
                chosen.append(("cross_stick", 5.0, "x", 1.0))
            elif rng.random() < 0.06:
                chosen.append(("cowbell", 1.0, "triangle", 0.95))
            else:
                chosen.append(("snare", 5.0, "normal", 1.0))
        # Rare tom in a groove.
        if rng.random() < 0.04:
            chosen.append(rng.choice([("tom1", 3.0, "normal", 1.0), ("tom2", 2.0, "normal", 1.0)]))

    if not chosen:
        chosen.append(("snare", 5.0, "normal", 1.0))

    # Remove exact duplicates (same y position and same notehead shape).
    uniq = []
    seen_key = set()
    for inst in chosen:
        key = (round(inst[1], 1), inst[2])
        if key in seen_key:
            continue
        seen_key.add(key)
        uniq.append(inst)
    return uniq or [("snare", 5.0, "normal", 1.0)]

def render_strip(seed: int) -> tuple[Image.Image, list[tuple[str, float, float, float, float]]]:
    rng = random.Random(seed)

    meter = _choose_meter(rng)
    num, den = meter
    one_line = rng.random() < 0.08
    space = rng.uniform(19.0, 26.0)
    staff_lines = 1 if one_line else 5
    beats, sub_options, sub_weights = _beat_subdivisions(meter)

    n_bars = rng.choices([1, 2, 3, 4], weights=[18, 38, 28, 16], k=1)[0]
    beat_px = rng.uniform(76.0, 108.0)

    # Plan every bar: each beat is a rest or a subdivision count.
    bars_plan = []
    for bar_idx in range(n_bars):
        bar_mode = "fill" if rng.random() < (0.35 if bar_idx == n_bars - 1 else 0.12) else "groove"
        beat_plan = []
        for _beat_idx in range(beats):
            if rng.random() < 0.07:
                beat_plan.append(None)  # rest beat
            else:
                beat_plan.append(
                    rng.choices(sub_options, weights=sub_weights, k=1)[0]
                )
        bars_plan.append({"mode": bar_mode, "beats": beat_plan})

    # Compute canvas geometry.
    left_margin = 42.0
    clef_x = left_margin + 26.0
    time_x = clef_x + 46.0
    content_x0 = time_x + 48.0
    # Width per bar depends on subdivision density so dense bars get more room.
    bar_widths = []
    for bar in bars_plan:
        total_slots = 0
        for sub in bar["beats"]:
            total_slots += max(1, sub or 1)
        bar_widths.append(max(beats * 0.55, total_slots * (beat_px / 4.0)) * rng.uniform(0.93, 1.08))
    right_margin = 46.0
    width = int(round(content_x0 + sum(bar_widths) + right_margin))
    if width > 2200:
        scale = (2200.0 - content_x0 - right_margin) / max(1.0, sum(bar_widths))
        bar_widths = [w * scale for w in bar_widths]
        width = 2200
    width = max(900, width)
    height = int(round(max(300, min(480, space * 15.2))))
    y_top = height * 0.5 - (max(4, staff_lines - 1) * space) * 0.5

    canvas = Canvas(width, height, ss=2)
    # Paper tint variation + subtle horizontal fibres.
    ink = (
        rng.randint(18, 38),
        rng.randint(18, 38),
        rng.randint(22, 44),
    )
    # Slight background texture.
    bg = np.array(canvas.image, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, bg.shape[0], dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, bg.shape[1], dtype=np.float32)[None, :]
    shade = 1.0 + rng.uniform(-0.025, 0.025) * xs + rng.uniform(-0.03, 0.03) * ys
    bg = np.clip(bg * shade[..., None], 0, 255).astype(np.uint8)
    canvas.image = Image.fromarray(bg, "RGB")
    canvas.draw = ImageDraw.Draw(canvas.image)

    # Staff lines.
    staff_x0 = left_margin - 6.0
    staff_x1 = width - right_margin + 8.0
    if one_line:
        y_mid = height * 0.5
        canvas.line([(staff_x0, y_mid), (staff_x1, y_mid)], fill=ink, width=1.7)
    else:
        for line_idx in range(5):
            y = y_top + line_idx * space
            canvas.line([(staff_x0, y), (staff_x1, y)], fill=ink, width=1.6)

    y_mid_staff = height * 0.5 if one_line else y_top + 2.0 * space
    _draw_clef(canvas, clef_x, y_mid_staff, space)
    _draw_time_signature(canvas, time_x, y_top if not one_line else y_mid_staff - 2 * space, space, num, den)

    def staff_y(pos: float) -> float:
        if one_line:
            # On a 1-line percussion staff notes mostly sit on the line with
            # tiny vertical spread for different voices.
            offset = (pos - 4.0) * space * 0.10
            return y_mid_staff + offset
        return y_top + pos * space * 0.5

    def add_note(inst, cx, cy, nh, open_head=False):
        _, _, shape, scale = inst
        _notehead(canvas, shape, cx, cy, nh * scale, open_head=open_head)

    x_bar = content_x0

    # Start barline.
    bar_y1 = y_mid_staff - space * 2.1
    bar_y2 = y_mid_staff + space * 2.1
    canvas.line([(x_bar, bar_y1), (x_bar, bar_y2)], fill=ink, width=1.6)
    canvas.bbox("barline", x_bar - 2.5, bar_y1 - 2, x_bar + 2.5, bar_y2 + 2)

    for bar_idx, bar in enumerate(bars_plan):
        bar_w = bar_widths[bar_idx]
        beat_w = bar_w / beats
        show_sticking = rng.random() < 0.28
        show_bar_number = bar_idx > 0 or rng.random() < 0.25
        if show_bar_number:
            canvas.text(
                x_bar + 5.0,
                bar_y1 - space * 1.15,
                str(bar_idx + 1 + rng.randint(0, 16)),
                space * 0.95,
                "text",
                anchor="lm",
                color=ink,
            )
        if rng.random() < 0.22:
            dyn = rng.choice(["p", "mp", "mf", "f", "ff"])
            canvas.text(
                x_bar + bar_w * 0.35,
                y_mid_staff + space * (2.75 if not one_line else 2.2),
                dyn,
                space * 1.25,
                "dynamic",
                anchor="mm",
                bold=True,
                color=ink,
            )

        x_beat = x_bar
        for beat_idx, sub in enumerate(bar["beats"]):
            if sub is None:
                rest_kind = "eighth" if den == 8 or rng.random() < 0.3 else "quarter"
                _draw_rest(canvas, x_beat + beat_w * 0.5, y_top, space, rest_kind)
                x_beat += beat_w
                continue

            # Number of note events in this beat = sub.
            n_onsets = sub
            # Positions inside the beat (evenly spaced slots).
            slot_w = beat_w / n_onsets
            xs = [x_beat + slot_w * (i + 0.5) + rng.uniform(-2.0, 2.0) for i in range(n_onsets)]
            edges = [x_beat + slot_w * i for i in range(n_onsets + 1)]
            beat_x_start = x_beat

            note_groups = []
            for onset_idx in range(n_onsets):
                is_offbeat = onset_idx > 0 and n_onsets >= 2
                insts = _pick_instruments(
                    rng,
                    bar["mode"],
                    is_first_onset=(bar_idx == 0 and beat_idx == 0 and onset_idx == 0),
                    is_offbeat=is_offbeat,
                )
                note_groups.append(insts)

            # Stem/beam geometry: compute top and bottom note extents.
            nh = space * 1.02
            open_head = False
            if sub == 1 and rng.random() < 0.12:
                open_head = True
            if bar["mode"] == "fill" and rng.random() < 0.10:
                open_head = True

            y_tops = []
            y_bottoms = []
            for insts in note_groups:
                y_list = [staff_y(inst[1]) for inst in insts]
                y_tops.append(min(y_list) - nh * 0.75)
                y_bottoms.append(max(y_list) + nh * 0.35)

            beamed = n_onsets >= 2
            stem_tops = [y - space * rng.uniform(1.05, 1.35) for y in y_tops]
            beam_top = min(stem_tops) if beamed else None

            # Noteheads.
            for onset_idx, insts in enumerate(note_groups):
                cx = xs[onset_idx]
                sizes = []
                for inst in insts:
                    cy = staff_y(inst[1])
                    add_note(inst, cx, cy, nh, open_head=open_head)
                # Sticking letters below staff.
                if show_sticking:
                    canvas.text(
                        cx,
                        y_mid_staff + space * (3.25 + 0.15 * (onset_idx % 2)),
                        rng.choice(["R", "L"]),
                        space * 0.95,
                        "text",
                        anchor="mm",
                        bold=True,
                        color=ink,
                    )

            # Stems.
            for onset_idx, insts in enumerate(note_groups):
                cx = xs[onset_idx]
                stem_x = cx + nh * 0.55
                top_y = beam_top + space * 0.25 if beamed else stem_tops[onset_idx]
                bottom_y = y_bottoms[onset_idx]
                canvas.line([(stem_x, bottom_y), (stem_x, top_y)], fill=ink, width=max(1.6, space * 0.09))
                # Stem bbox including the line thickness.
                canvas.bbox(
                    "stem",
                    stem_x - 1.8,
                    top_y - 1.0,
                    stem_x + 1.8,
                    bottom_y + 1.0,
                )

            # Beams or flags.
            if beamed:
                x_left = xs[0] + nh * 0.55
                x_right = xs[-1] + nh * 0.55
                thick = space * 0.42
                y_b = beam_top
                # Main beam.
                canvas.polygon(
                    [
                        (x_left, y_b),
                        (x_right, y_b + rng.uniform(-0.10, 0.10) * space),
                        (x_right, y_b + thick),
                        (x_left, y_b + thick),
                    ],
                    fill=ink,
                )
                beam_bbox = [x_left, y_b, x_right, y_b + thick]
                # Second beam for sixteenths or more.
                if sub in (4, 6):
                    y2 = y_b + thick * 1.55
                    canvas.polygon(
                        [
                            (x_left, y2),
                            (x_right, y2),
                            (x_right, y2 + thick * 0.8),
                            (x_left, y2 + thick * 0.8),
                        ],
                        fill=ink,
                    )
                    beam_bbox[3] = max(beam_bbox[3], y2 + thick * 0.8)
                canvas.bbox("beam", *beam_bbox)
                # Tuplet number.
                if sub == 3 or (den == 8 and sub == 3):
                    canvas.text(
                        (x_left + x_right) * 0.5,
                        y_b - space * 0.55,
                        "3",
                        space * 1.05,
                        "tuplet_number",
                        bold=True,
                        color=ink,
                    )
            elif sub == 1:
                # Quarter note; occasionally add a dot and/or accent.
                if rng.random() < 0.16:
                    cx = xs[0] + nh * 0.95
                    cy = staff_y(note_groups[0][0][1])
                    r = max(1.8, space * 0.13)
                    canvas.ellipse(cx, cy, r, r, fill=ink)
                    canvas.bbox("dot", cx - r - 0.5, cy - r - 0.5, cx + r + 0.5, cy + r + 0.5)
            else:
                # A single eighth/sixteenth with a flag.
                stem_x = xs[0] + nh * 0.55
                fy = stem_tops[0]
                canvas.polygon(
                    [
                        (stem_x, fy),
                        (stem_x + space * 0.55, fy + space * 0.45),
                        (stem_x + space * 0.50, fy + space * 0.68),
                        (stem_x, fy + space * 0.55),
                    ],
                    fill=ink,
                )
                canvas.bbox("flag", stem_x - 1.5, fy - 1.0, stem_x + space * 0.65, fy + space * 0.80)

            # Accents above a random subset of onsets.
            for onset_idx in range(n_onsets):
                if rng.random() < 0.11:
                    ax = xs[onset_idx] + nh * 0.15
                    ay = y_tops[onset_idx] - space * (0.45 if beamed else 0.55)
                    _draw_accent(canvas, ax, ay, space)

            x_beat += beat_w

        # End-of-bar barline / repeat.
        x_end = x_bar + bar_w
        is_last_bar = bar_idx == n_bars - 1
        if is_last_bar and rng.random() < 0.22:
            # Repeat sign: thin line, thick line and two dots.
            thin_x = x_end - 12.0
            thick_x = x_end - 4.0
            canvas.line([(thin_x, bar_y1), (thin_x, bar_y2)], fill=ink, width=1.6)
            canvas.line([(thick_x, bar_y1), (thick_x, bar_y2)], fill=ink, width=5.0)
            for dy in (-space * 0.55, space * 0.55):
                cy = y_mid_staff + dy
                r = max(1.8, space * 0.16)
                canvas.ellipse(thin_x - space * 0.55, cy, r, r, fill=ink)
            canvas.bbox(
                "repeat_barline",
                thin_x - space * 0.8,
                bar_y1 - 2,
                thick_x + 3.5,
                bar_y2 + 2,
            )
        else:
            canvas.line([(x_end, bar_y1), (x_end, bar_y2)], fill=ink, width=1.6)
            canvas.bbox("barline", x_end - 2.5, bar_y1 - 2, x_end + 2.5, bar_y2 + 2)

        x_bar = x_end

    return canvas.final_image(), canvas.labels


def augment_and_save(
    image: Image.Image,
    labels: list[tuple[str, float, float, float, float]],
    rng: random.Random,
) -> tuple[Image.Image, list[tuple[str, float, float, float, float]]]:
    """Apply mild scan/photo distortion and transform boxes."""
    img = np.array(image)  # RGB uint8
    h, w = img.shape[:2]
    boxes = []
    for name, x1, y1, x2, y2 in labels:
        boxes.append([name, x1, y1, x2, y2])

    # Colour / lighting variation.
    if rng.random() < 0.8:
        arr = img.astype(np.float32)
        gain = rng.uniform(0.90, 1.06)
        bias = rng.uniform(-10.0, 10.0)
        arr = np.clip(arr * gain + bias, 0, 255)
        # Uneven illumination gradient.
        gy = np.linspace(rng.uniform(0.94, 1.0), rng.uniform(0.98, 1.06), h, dtype=np.float32)[:, None, None]
        gx = np.linspace(rng.uniform(0.96, 1.02), rng.uniform(0.96, 1.02), w, dtype=np.float32)[None, :, None]
        arr = np.clip(arr * gx * gy, 0, 255).astype(np.uint8)
        img = arr

    # Affine: rotation + scale + shift.
    if rng.random() < 0.85:
        angle = rng.uniform(-2.8, 2.8)
        scale = rng.uniform(0.96, 1.04)
        tx = rng.uniform(-10.0, 10.0)
        ty = rng.uniform(-6.0, 6.0)
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty
        img = cv2.warpAffine(
            img,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(248, 246, 240),
        )
        for box in boxes:
            x1, y1, x2, y2 = box[1:]
            corners = np.array(
                [[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]],
                dtype=np.float64,
            )
            pts = corners @ mat.T
            box[1] = max(0.0, float(pts[:, 0].min()))
            box[2] = max(0.0, float(pts[:, 1].min()))
            box[3] = min(float(w), float(pts[:, 0].max()))
            box[4] = min(float(h), float(pts[:, 1].max()))

    # Mild perspective.
    if rng.random() < 0.22:
        jitter = 14.0
        src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        dst = src + np.array(
            [
                [rng.uniform(-jitter, jitter), rng.uniform(-jitter * 0.5, jitter * 0.5)],
                [rng.uniform(-jitter, jitter), rng.uniform(-jitter * 0.5, jitter * 0.5)],
                [rng.uniform(-jitter, jitter), rng.uniform(-jitter * 0.5, jitter * 0.5)],
                [rng.uniform(-jitter, jitter), rng.uniform(-jitter * 0.5, jitter * 0.5)],
            ],
            dtype=np.float32,
        )
        mat = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(
            img,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(248, 246, 240),
        )
        for box in boxes:
            x1, y1, x2, y2 = box[1:]
            corners = np.array(
                [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32
            )
            pts = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), mat).reshape(-1, 2)
            box[1] = max(0.0, float(pts[:, 0].min()))
            box[2] = max(0.0, float(pts[:, 1].min()))
            box[3] = min(float(w), float(pts[:, 0].max()))
            box[4] = min(float(h), float(pts[:, 1].max()))

    # Blur / noise / JPEG artefacts.
    if rng.random() < 0.30:
        k = rng.choice([3, 3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.35:
        sigma = rng.uniform(2.0, 7.0)
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, sigma, img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Drop boxes that got clipped away.
    kept = []
    for name, x1, y1, x2, y2 in boxes:
        if x2 - x1 >= 1.5 and y2 - y1 >= 1.5:
            kept.append((name, x1, y1, x2, y2))
    return Image.fromarray(img, "RGB"), kept


def write_yolo_label(path: Path, labels, width: int, height: int) -> None:
    lines = []
    for name, x1, y1, x2, y2 in labels:
        cls_id = CLASS_TO_ID[name]
        x1 = max(0.0, min(1.0, x1 / width))
        x2 = max(0.0, min(1.0, x2 / width))
        y1 = max(0.0, min(1.0, y1 / height))
        y2 = max(0.0, min(1.0, y2 / height))
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 0.0005 or bh <= 0.0005:
            continue
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def generate_dataset(
    out_dir: str | Path,
    n_train: int,
    n_val: int,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, int]:
    """Generate synthetic strips into ``out_dir`` (Ultralytics layout)."""
    root = Path(out_dir)
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0}
    for split, count, base_seed in (
        ("train", n_train, seed),
        ("val", n_val, seed + 1_000_000),
    ):
        for idx in range(count):
            strip_seed = base_seed + idx * 7919
            img, labels = render_strip(strip_seed)
            aug_rng = random.Random(strip_seed * 31 + 7)
            img, labels = augment_and_save(img, labels, aug_rng)
            stem = f"synth_{idx:05d}"
            img.save(root / "images" / split / f"{stem}.jpg", quality=92)
            write_yolo_label(
                root / "labels" / split / f"{stem}.txt",
                labels,
                img.width,
                img.height,
            )
            counts[split] += 1
            if verbose and (idx + 1) % 100 == 0:
                print(f"[{split}] {idx + 1}/{count} synthetic images")
    return counts


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Output dataset root directory")
    parser.add_argument("--train", type=int, default=800)
    parser.add_argument("--val", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    counts = generate_dataset(args.out, args.train, args.val, seed=args.seed)
    print("Generated:", counts)


if __name__ == "__main__":
    main()
