"""Command-line scanner: printed drum-notation page -> chart + MusicXML.

Example::

    python -m omr.scan_page omr/samples/rosanna.pdf \
        --model omr/models/best.onnx --page 1 --time-sig 2/2 \
        --out /tmp/omr_rosanna
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from . import (
    auto_symbols,
    cleanup,
    corrections as corrections_mod,
    notehead_recovery,
    notation,
    review,
)
from .assemble import (
    DEFAULT_VOICE_MAP,
    assemble_page,
    load_kit_profile,
    load_voice_map_file,
    render_musicxml,
    validate_voice_map,
)
from .infer import CLASSES, Detection, Detector
from .layout import (
    PageLayout,
    analyze_layout,
    detect_layout_tiles,
    load_page_image,
    page_count,
)


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (value or "").strip().lower()).strip("-")
    return slug[:64].rstrip("-") or "page"


def parse_time_signature(value: str) -> tuple[int, int]:
    text = str(value).strip().replace(" ", "")
    match = re.fullmatch(r"(\d+)/(\d+)", text)
    if not match:
        raise ValueError(f"time signature must look like '4/4' or '12/8', got {value!r}")
    num, den = int(match.group(1)), int(match.group(2))
    if num <= 0 or den <= 0:
        raise ValueError(f"time signature values must be positive, got {value!r}")
    return num, den


def parse_time_signature_option(value: str) -> tuple[int, int] | None:
    """Parse ``--time-sig``: explicit NUM/DEN or ``auto`` (returns None)."""

    text = str(value).strip().lower()
    if text == "auto":
        return None
    return parse_time_signature(str(value))


def parse_pages_option(
    value: str | None,
    total_pages: int,
    *,
    default_page: int = 1,
) -> list[int]:
    """Resolve a ``--pages`` specification into 1-based page numbers.

    Accepted forms: ``None``/empty (use *default_page*), ``all``/``*`` (all
    pages of the input), comma/space separated numbers (``1,3,5``) and
    inclusive ranges (``1-4``), including mixed forms like ``1-2,5``.
    Explicit numbers are not silently clamped: out-of-range pages are kept so
    batch callers can report them as per-page errors without aborting the run.
    """

    if value is None or not str(value).strip():
        return [int(default_page)]
    text = str(value).strip().lower()
    if text in {"all", "*"}:
        return list(range(1, max(1, int(total_pages)) + 1))
    pages: list[int] = []
    seen: set[int] = set()
    for token in re.split(r"[,;\s]+", text):
        if not token:
            continue
        match = re.fullmatch(r"(\d+)\s*-\s*(\d+)", token)
        if match:
            start, end = int(match.group(1)), int(match.group(2))
            if start < 1 or end < start:
                raise ValueError(
                    f"invalid page range {token!r}: expected START-END with 1 <= START <= END"
                )
            numbers = range(start, end + 1)
        elif re.fullmatch(r"\d+", token):
            numbers = (int(token),)
        else:
            raise ValueError(
                "pages must be 'all', comma-separated numbers or ranges "
                f"(e.g. '1-4' or '1,3,5'), got {value!r}"
            )
        for number in numbers:
            page_number = int(number)
            if page_number < 1:
                raise ValueError(
                    f"page numbers are 1-based; got {page_number!r}"
                )
            if page_number not in seen:
                seen.add(page_number)
                pages.append(page_number)
    if not pages:
        raise ValueError(f"no pages selected from --pages {value!r}")
    return pages


def parse_multi_rest_counts(value: Any) -> dict[int, int] | None:
    """Parse multi-rest overrides: JSON object or ``bar=count,...`` pairs."""

    if value is None:
        return None
    if isinstance(value, dict):
        return {int(k): int(v) for k, v in value.items()}
    text = str(value).strip()
    if not text:
        return None
    if text.startswith("{"):
        import json

        raw = json.loads(text)
        if not isinstance(raw, dict):
            raise ValueError("multi-rest counts JSON must be an object")
        return {int(k): int(v) for k, v in raw.items()}
    counts: dict[int, int] = {}
    for item in re.split(r"[,;\s]+", text):
        if not item:
            continue
        match = re.fullmatch(r"(\d+)\s*[:=]\s*(\d+)", item)
        if not match:
            raise ValueError(
                "multi-rest counts must be bar=count pairs or a JSON object, "
                f"got {item!r}"
            )
        bar, count = int(match.group(1)), int(match.group(2))
        if count < 1:
            raise ValueError(
                f"multi-rest count for bar {bar} must be >= 1, got {count}"
            )
        counts[bar] = count
    return counts or None


#: Default half-width of the confidence dead-band around the active threshold.
#: Detections whose confidence falls inside ``[threshold - eps, threshold + eps]``
#: are rejected deterministically so tiny cross-platform floating-point /
#: rendering / inference differences cannot silently flip an event across the
#: threshold.  Kept detections are strictly above ``threshold + eps``.
DEFAULT_CONF_DEADBAND = 0.005


def _confidence_threshold_for_detection(
    det: Detection, base: float, accent_threshold: float
) -> float:
    return accent_threshold if det.class_name == "accent" else base


def apply_confidence_threshold(
    detections: Sequence[Detection],
    conf: float,
    accent_conf: float | None = None,
    *,
    deadband: float = 0.0,
) -> tuple[list[Detection], dict[str, Any]]:
    """Apply confidence thresholds with a deterministic dead-band.

    Any detection within ``deadband`` of its class threshold is treated as
    ambiguous and rejected (both just-above and just-below the boundary), so an
    infinitesimal score perturbation cannot flip whether it is kept.  Kept
    detections retain their input order.  Returns ``(kept, report)`` where the
    report records rejected-borderline counts and details for audit/CLI.
    """

    base = float(conf)
    accent_threshold = base if accent_conf is None else float(accent_conf)
    eps = max(0.0, float(deadband))
    kept: list[Detection] = []
    dropped_above = 0
    below_in_band = 0
    by_class: dict[str, int] = {}
    dropped_items: list[dict[str, Any]] = []
    for det in detections:
        threshold = _confidence_threshold_for_detection(
            det, base, accent_threshold
        )
        confidence = float(det.confidence)
        if confidence >= threshold:
            if eps > 0.0 and confidence - threshold <= eps + 1e-12:
                dropped_above += 1
                by_class[det.class_name] = by_class.get(det.class_name, 0) + 1
                dropped_items.append(
                    {
                        "class_name": str(det.class_name),
                        "confidence": round(confidence, 6),
                        "threshold": round(threshold, 6),
                        "reason": "within_deadband_above_threshold",
                        "box": [round(float(v), 3) for v in det.box],
                    }
                )
                continue
            kept.append(det)
        elif eps > 0.0 and threshold - confidence <= eps + 1e-12:
            below_in_band += 1
            by_class[det.class_name] = by_class.get(det.class_name, 0) + 1
    report: dict[str, Any] = {
        "deadband": eps,
        "base_threshold": base,
        "accent_threshold": accent_threshold,
        "dropped_above_threshold": dropped_above,
        "below_threshold_in_band": below_in_band,
        "rejected_borderline": dropped_above + below_in_band,
        "rejected_by_class": dict(sorted(by_class.items())),
        "dropped_items": dropped_items,
    }
    return kept, report


def filter_detections_by_class_conf(
    detections: Sequence[Detection],
    conf: float,
    accent_conf: float | None = None,
    *,
    deadband: float = 0.0,
) -> list[Detection]:
    """Apply the base confidence threshold with an optional accent override."""

    kept, _report = apply_confidence_threshold(
        detections, conf, accent_conf, deadband=deadband
    )
    return kept


def _class_color(class_name: str) -> tuple[int, int, int]:
    # Deterministic BGR colour from the class name.
    seed = sum(ord(ch) * (i + 1) for i, ch in enumerate(class_name))
    hue = seed % 180
    hsv = np.uint8([[[hue, 220, 230]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def draw_debug(
    layout: PageLayout,
    detections: list[Detection],
    output_path: Path,
) -> Path:
    """Save a debug overlay with detections, staves, bars and systems."""

    image = cv2.cvtColor(layout.working_image, cv2.COLOR_RGB2BGR)
    scale = max(0.38, min(1.2, layout.working_width / 2400.0))
    thickness = max(1, int(round(scale * 1.5)))
    font_scale = max(0.35, min(0.85, scale * 0.55))

    # Systems (bounding boxes) and staff lines.
    for system in layout.systems:
        ys_top = []
        ys_bottom = []
        # sample y extents across staff x range
        for x in np.linspace(system.x0, system.x1, num=5):
            ys_top.append(system.top_y_at(float(x)))
            ys_bottom.append(system.bottom_y_at(float(x)))
        y_min = min(ys_top)
        y_max = max(ys_bottom)
        pad = max(2.0, 1.0 * system.space)
        cv2.rectangle(
            image,
            (int(round(system.x0)), int(round(y_min - pad))),
            (int(round(system.x1)), int(round(y_max + pad))),
            (0, 170, 0),
            max(1, thickness),
        )
        for staff in system.staves:
            for line in staff.lines:
                pts = [
                    (
                        int(round(x)),
                        int(round(line.y_at(float(x)))),
                    )
                    for x in np.linspace(line.x0, line.x1, num=7)
                ]
                for p1, p2 in zip(pts[:-1], pts[1:]):
                    cv2.line(image, p1, p2, (255, 120, 0), max(1, thickness))
        # Bar boundaries in magenta.
        for bar in system.bars:
            top_y = system.top_y_at(bar.x0)
            bottom_y = system.bottom_y_at(bar.x0)
            cv2.line(
                image,
                (int(round(bar.x0)), int(round(top_y - pad))),
                (int(round(bar.x0)), int(round(bottom_y + pad))),
                (200, 0, 200),
                max(1, thickness),
            )
            cv2.putText(
                image,
                f"bar {bar.bar_index}",
                (int(round(bar.x0 + 4)), int(round(top_y - pad - 4))),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.32, font_scale * 0.75),
                (200, 0, 200),
                max(1, thickness - 1),
                cv2.LINE_AA,
            )
        cv2.putText(
            image,
            f"sys {system.index}",
            (max(0, int(round(system.x0))), max(18, int(round(y_min - pad - 18)))),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale * 0.8,
            (0, 140, 0),
            max(1, thickness),
            cv2.LINE_AA,
        )

    # Detections: map page coordinates back to working image for the overlay.
    colors: dict[str, tuple[int, int, int]] = {}
    for det in detections:
        wx1, wy1, wx2, wy2 = layout.to_working_box(det.box)
        color = colors.setdefault(det.class_name, _class_color(det.class_name))
        cv2.rectangle(
            image,
            (int(round(wx1)), int(round(wy1))),
            (int(round(wx2)), int(round(wy2))),
            color,
            max(1, thickness),
        )
        label = f"{det.class_name} {det.confidence:.2f}"
        tx = int(round(wx1))
        ty = max(12, int(round(wy1)) - 4)
        cv2.putText(
            image,
            label,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.3, font_scale * 0.72),
            color,
            max(1, thickness),
            cv2.LINE_AA,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)
    return output_path


def run_scan(
    input_path: str | Path,
    *,
    model_path: str | Path,
    out_dir: str | Path,
    name: str = "",
    book: str = "",
    page: int = 1,
    time_sig: tuple[int, int] | str = (4, 4),
    conf: float = 0.25,
    accent_conf: float | None = None,
    conf_deadband: float = DEFAULT_CONF_DEADBAND,
    iou: float = 0.45,
    max_det: int = 1500,
    dpi: float = 150.0,
    tile_width: int = 1000,
    overlap: int = 120,
    grid_per_beat: int = 12,
    profile_name: str = "roland_default",
    voice_map: Any | None = None,
    ghost_area_ratio: float | None = None,
    vertical_context_spaces: float = 3.5,
    multi_rest_counts: Any | None = None,
    auto_pickup: bool = True,
    detect_multi_rests: bool = True,
    corrections: Any | None = None,
    write_corrections_template: bool = True,
    progress: bool = False,
    write_html: bool = True,
) -> dict[str, Any]:
    """Run the entire page scan and write MusicXML/JSON/debug outputs."""

    input_path = Path(input_path)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    auto_time_sig = False
    num, den = 4, 4
    if isinstance(time_sig, str):
        parsed = parse_time_signature_option(time_sig)
        if parsed is None:
            auto_time_sig = True
        else:
            num, den = parsed
    else:
        num, den = int(time_sig[0]), int(time_sig[1])
    if num <= 0 or den <= 0:
        raise ValueError(f"invalid time signature {time_sig!r}")
    resolved_multi_rest = parse_multi_rest_counts(multi_rest_counts)

    if progress:
        print(f"[omr] loading {input_path} page {page} ...", file=sys.stderr)
    image = load_page_image(input_path, page=page, dpi=dpi)

    if progress:
        print(
            f"[omr] layout: image {image.shape[1]}x{image.shape[0]} ...",
            file=sys.stderr,
        )
    layout = analyze_layout(
        image,
        max_tile_width=int(tile_width),
        horizontal_overlap=int(overlap),
        vertical_context_spaces=float(vertical_context_spaces),
    )

    if progress:
        print(
            f"[omr] detect: {len(layout.systems)} system(s), "
            f"{len(layout.bars)} bar(s), {len(layout.tiles)} tile(s) ...",
            file=sys.stderr,
        )
    detector = Detector(model_path)
    base_conf = float(conf)
    accent_threshold = (
        base_conf if accent_conf is None else float(accent_conf)
    )
    decode_conf = min(
        base_conf, accent_threshold, notehead_recovery.SEED_CONF
    )
    raw_detections = detect_layout_tiles(
        layout, detector, conf=decode_conf, iou=float(iou), max_det=int(max_det)
    )
    if conf_deadband < 0:
        raise ValueError("conf_deadband must be >= 0")
    stabilizing_deadband = max(0.0, float(conf_deadband))
    surviving_before_recovery, conf_report_pre = apply_confidence_threshold(
        raw_detections, base_conf, accent_conf, deadband=stabilizing_deadband
    )
    detections, recovery_report, recovery_warnings = (
        notehead_recovery.recover_open_hat_noteheads(
            layout,
            raw_detections,
            existing_noteheads=surviving_before_recovery,
        )
    )
    detections, conf_report_post = apply_confidence_threshold(
        detections, base_conf, accent_conf, deadband=stabilizing_deadband
    )
    # recover_open_hat_noteheads returns the full raw detection sequence with
    # replacements plus any recovered additions, so the post-recovery report
    # already audits every candidate exactly once (pre-filter report is only
    # used to choose surviving noteheads for recovery).
    confidence_stabilization = dict(conf_report_post)
    confidence_stabilization["pre_recovery_dropped_above_threshold"] = int(
        conf_report_pre.get("dropped_above_threshold", 0)
    )
    detections, cleanup_report = cleanup.cleanup_non_note_detections(
        detections, layout
    )

    extra_warnings: list[str] = list(recovery_warnings)
    if confidence_stabilization["rejected_borderline"] > 0:
        extra_warnings.append(
            "confidence dead-band "
            f"+/-{stabilizing_deadband:g} around threshold stabilized "
            f"{confidence_stabilization['rejected_borderline']} borderline "
            "detection(s) ("
            f"{confidence_stabilization['dropped_above_threshold']} above "
            "threshold dropped, "
            f"{confidence_stabilization['below_threshold_in_band']} below "
            "threshold ignored)"
        )
    if auto_time_sig:
        ts_detection = auto_symbols.detect_time_signature(
            layout, model_detections=detections
        )
        ts_payload = {
            "mode": "auto",
            "detected": bool(
                ts_detection.time_sig is not None and not ts_detection.uncertain
            ),
            "fallback": None,
            **ts_detection.to_dict(),
        }
        if ts_detection.time_sig is not None and not ts_detection.uncertain:
            num, den = ts_detection.time_sig
            ts_payload["numerator"] = int(num)
            ts_payload["denominator"] = int(den)
            ts_payload["time_sig"] = f"{num}/{den}"
        else:
            num, den = 4, 4
            ts_payload["numerator"] = int(num)
            ts_payload["denominator"] = int(den)
            ts_payload["time_sig"] = f"{num}/{den}"
            ts_payload["fallback"] = "4/4"
            extra_warnings.append(
                "automatic time-signature detection was uncertain "
                f"(best confidence {ts_detection.confidence:.2f}); "
                "falling back to 4/4 (use --time-sig NUM/DEN to override)"
            )
    else:
        ts_payload = {
            "mode": "explicit",
            "detected": False,
            "time_sig": f"{num}/{den}",
            "numerator": int(num),
            "denominator": int(den),
            "confidence": 1.0,
            "uncertain": False,
            "source": "cli",
            "candidates": [],
        }

    title = (name or "").strip() or input_path.stem
    result = assemble_page(
        layout,
        detections,
        name=title,
        book=book,
        page=int(page),
        source_path=str(input_path),
        time_sig=(num, den),
        grid_per_beat=int(grid_per_beat),
        profile_name=profile_name,
        voice_map=voice_map,
        ghost_area_ratio=ghost_area_ratio,
        multi_rest_counts=resolved_multi_rest,
        detect_multi_rests=bool(detect_multi_rests),
        auto_pickup=bool(auto_pickup),
    )
    if extra_warnings:
        result.warnings = tuple(result.warnings) + tuple(extra_warnings)
    corrections_summary: dict[str, Any] | None = None
    corrections_source: str | None = None
    if corrections is not None:
        if isinstance(corrections, (str, Path)):
            corrections_source = str(corrections)
        result = corrections_mod.apply_corrections(
            result, corrections, profile_name=profile_name
        )
        corrections_summary = dict(result.corrections_summary or {})
        if corrections_source is not None:
            corrections_summary["source"] = corrections_source
        result.corrections_summary = corrections_summary
    result.rhythm_summary["time_signature"] = ts_payload
    score = result.score if result.score is not None else result.chart
    musicxml = render_musicxml(score, profile_name=profile_name)
    xml_errors = notation.validate_musicxml(musicxml)

    slug = _slugify(title)
    musicxml_path = out_path / f"{slug}.musicxml"
    chart_json_path = out_path / "chart.json"
    detections_json_path = out_path / "detections.json"
    score_json_path = out_path / "score.json"
    debug_path = out_path / "debug.png"
    corrections_template_path: Path | None = None
    if write_corrections_template:
        template_path = out_path / f"{slug}-corrections.json"
        skip_write = (
            corrections_source is not None
            and template_path.exists()
            and Path(corrections_source).resolve() == template_path.resolve()
        )
        if skip_write:
            corrections_template_path = template_path
        else:
            corrections_template_path = corrections_mod.write_corrections_template(
                template_path, result
            )

    musicxml_path.write_text(musicxml, encoding="utf-8")

    chart_payload = result.chart.to_dict()
    chart_payload["rhythm_summary"] = result.rhythm_summary
    chart_payload["repeats"] = [
        mark.to_dict() for mark in result.repeat_markers
    ]
    if corrections_summary is not None:
        chart_payload["corrections"] = corrections_summary
    chart_json_path.write_text(
        json.dumps(chart_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    score_payload = {
        "score": (
            result.score.to_dict()
            if result.score is not None
            else result.chart.to_dict()
        ),
        "rhythm_summary": result.rhythm_summary,
        "musicxml_validation": {
            "valid": not xml_errors,
            "errors": list(xml_errors),
        },
        "corrections": corrections_summary,
    }
    score_json_path.write_text(
        json.dumps(score_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    counts = Counter(det.class_name for det in detections)
    detection_payload = {
        "input": str(input_path),
        "model": str(model_path),
        "page": int(page),
        "image_size": [layout.width, layout.height],
        "conf": float(conf),
        "accent_conf": (
            None if accent_conf is None else float(accent_conf)
        ),
        "conf_deadband": stabilizing_deadband,
        "confidence_stabilization": confidence_stabilization,
        "iou": float(iou),
        "time_sig": f"{num}/{den}",
        "time_signature": ts_payload,
        "multi_rest_counts_override": (
            {str(k): int(v) for k, v in sorted(resolved_multi_rest.items())}
            if resolved_multi_rest
            else None
        ),
        "profile": profile_name,
        "layout": layout.to_dict(),
        "detection_counts": {name: int(counts.get(name, 0)) for name in CLASSES},
        "detection_counts_nonzero": {
            name: int(count) for name, count in sorted(counts.items())
        },
        "non_note_cleanup": (
            cleanup_report.to_dict() if cleanup_report is not None else None
        ),
        "notehead_recovery": recovery_report.to_dict(),
        "detections": [det.to_dict() for det in detections],
        "events": list(result.event_records),
        "summary": {
            **result.counts,
            "detection_counts": dict(sorted(counts.items())),
            "rhythm_summary": result.rhythm_summary,
            "musicxml_validation": {
                "valid": not xml_errors,
                "error_count": len(xml_errors),
            },
        },
        "rhythm_summary": result.rhythm_summary,
        "warnings": list(result.warnings),
        "corrections": corrections_summary,
        "corrections_template_path": (
            str(corrections_template_path)
            if corrections_template_path is not None
            else None
        ),
    }
    detections_json_path.write_text(
        json.dumps(detection_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    draw_debug(layout, detections, debug_path)

    review_html_path_value: str | None = None
    if write_html:
        review_path = out_path / f"{slug}-review.html"
        review.write_review_report(
            review_path,
            layout=layout,
            detections=detections,
            assembly=result,
            rhythm_summary=result.rhythm_summary,
            time_signature=ts_payload,
            musicxml_validation={
                "valid": not xml_errors,
                "errors": list(xml_errors),
            },
            title=title,
            input_path=input_path,
            page=int(page),
            musicxml_path=musicxml_path,
            chart_json_path=chart_json_path,
            score_json_path=score_json_path,
            detections_json_path=detections_json_path,
            debug_path=debug_path,
            corrections_summary=corrections_summary,
            corrections_path=corrections_source,
            corrections_template_path=corrections_template_path,
            generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        review_html_path_value = str(review_path)

    output = {
        "musicxml_path": str(musicxml_path),
        "chart_json_path": str(chart_json_path),
        "detections_json_path": str(detections_json_path),
        "score_json_path": str(score_json_path),
        "debug_path": str(debug_path),
        "review_html_path": review_html_path_value,
        "corrections_template_path": (
            str(corrections_template_path)
            if corrections_template_path is not None
            else None
        ),
        "corrections_summary": corrections_summary,
        "chart": result.chart,
        "score": result.score,
        "detections": detections,
        "assembly": result,
        "rhythm_summary": result.rhythm_summary,
        "time_signature": ts_payload,
        "musicxml_validation": {"valid": not xml_errors, "errors": xml_errors},
        "layout": layout,
        "counts": dict(sorted(counts.items())),
        "non_note_cleanup": (
            cleanup_report.to_dict() if cleanup_report is not None else None
        ),
        "notehead_recovery": recovery_report.to_dict(),
        "confidence_stabilization": confidence_stabilization,
    }
    return output


def run_scan_batch(
    inputs: Sequence[str | Path],
    *,
    model_path: str | Path,
    out_dir: str | Path,
    pages: str | None = None,
    page: int = 1,
    name: str = "",
    book: str = "",
    time_sig: tuple[int, int] | str = (4, 4),
    conf: float = 0.25,
    accent_conf: float | None = None,
    conf_deadband: float = DEFAULT_CONF_DEADBAND,
    iou: float = 0.45,
    max_det: int = 1500,
    dpi: float = 150.0,
    tile_width: int = 1000,
    overlap: int = 120,
    grid_per_beat: int = 12,
    profile_name: str = "roland_default",
    voice_map: Any | None = None,
    ghost_area_ratio: float | None = None,
    vertical_context_spaces: float = 3.5,
    multi_rest_counts: Any | None = None,
    auto_pickup: bool = True,
    detect_multi_rests: bool = True,
    corrections: Any | None = None,
    write_corrections_template: bool = True,
    progress: bool = False,
    write_html: bool = True,
) -> dict[str, Any]:
    """Scan one or more inputs/pages, isolating failures per page.

    Single-output runs keep the historical flat output directory.  When more
    than one output is planned (multi-page PDF, explicit multi-page selection
    or several input files), each page is written to ``<out>/<slug>-p<N>/``
    and a top-level ``batch_summary.json`` is written.  Errors on one page are
    recorded and reported without aborting the remaining pages.
    """

    input_paths = [Path(p) for p in inputs]
    if not input_paths:
        raise ValueError("no input files provided")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    started_all = time.perf_counter()

    input_page_counts: dict[str, Any] = {}
    page_specs: list[tuple[int, Path, int, int]] = []
    setup_errors: list[dict[str, Any]] = []
    for input_index, input_path in enumerate(input_paths):
        try:
            total_pages = int(page_count(input_path))
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            input_page_counts[str(input_path)] = {"error": message}
            setup_errors.append(
                {
                    "input": str(input_path),
                    "input_index": int(input_index),
                    "page": None,
                    "input_page_count": None,
                    "ok": False,
                    "out_dir": None,
                    "elapsed_seconds": 0.0,
                    "error": message,
                }
            )
            continue
        input_page_counts[str(input_path)] = int(total_pages)
        try:
            selected = parse_pages_option(pages, total_pages, default_page=page)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            setup_errors.append(
                {
                    "input": str(input_path),
                    "input_index": int(input_index),
                    "page": None,
                    "input_page_count": int(total_pages),
                    "ok": False,
                    "out_dir": None,
                    "elapsed_seconds": 0.0,
                    "error": message,
                }
            )
            continue
        for page_number in selected:
            page_specs.append(
                (int(input_index), input_path, int(page_number), int(total_pages))
            )

    multi_mode = (
        len(input_paths) > 1
        or len(page_specs) > 1
        or len(setup_errors) > 0
    )
    total_planned = len(page_specs) + len(setup_errors)
    items: list[dict[str, Any]] = []
    used_dirs: set[Path] = set()
    sequential_index = 0

    for input_index, input_path, page_number, total_pages in page_specs:
        sequential_index += 1
        started = time.perf_counter()
        item: dict[str, Any] = {
            "input": str(input_path),
            "input_index": int(input_index),
            "page": int(page_number),
            "input_page_count": int(total_pages),
            "ok": False,
            "out_dir": None,
            "elapsed_seconds": 0.0,
        }
        try:
            if page_number < 1 or page_number > total_pages:
                raise ValueError(
                    f"page {page_number} out of range for {input_path} "
                    f"({total_pages} page(s))"
                )
            base_title = (
                name if len(input_paths) == 1 else (name or input_path.stem)
            )
            base_slug = _slugify(base_title or input_path.stem)
            if len(input_paths) > 1:
                base_slug = _slugify(input_path.stem)
            if multi_mode:
                page_out_dir = out_path / f"{base_slug}-p{page_number}"
                suffix = 2
                while page_out_dir in used_dirs:
                    page_out_dir = out_path / f"{base_slug}-p{page_number}-{suffix}"
                    suffix += 1
                used_dirs.add(page_out_dir)
            else:
                page_out_dir = out_path
            if progress:
                print(
                    f"[omr] ({sequential_index}/{total_planned}) "
                    f"{input_path} page {page_number}/{total_pages} -> {page_out_dir}",
                    file=sys.stderr,
                )
            scan_name = (
                name
                if len(input_paths) == 1
                else f"{name} {input_path.stem}".strip()
            )
            output = run_scan(
                input_path,
                model_path=model_path,
                out_dir=page_out_dir,
                name=scan_name,
                book=book,
                page=int(page_number),
                time_sig=time_sig,
                conf=float(conf),
                accent_conf=accent_conf,
                conf_deadband=float(conf_deadband),
                iou=float(iou),
                max_det=int(max_det),
                dpi=float(dpi),
                tile_width=int(tile_width),
                overlap=int(overlap),
                grid_per_beat=int(grid_per_beat),
                profile_name=profile_name,
                voice_map=voice_map,
                ghost_area_ratio=ghost_area_ratio,
                vertical_context_spaces=float(vertical_context_spaces),
                multi_rest_counts=multi_rest_counts,
                auto_pickup=bool(auto_pickup),
                detect_multi_rests=bool(detect_multi_rests),
                corrections=corrections,
                write_corrections_template=bool(write_corrections_template),
                progress=bool(progress),
                write_html=bool(write_html),
            )
            assembly = output.get("assembly")
            assembly_counts = dict(getattr(assembly, "counts", {}) or {})
            detection_counts = dict(output.get("counts") or {})
            elapsed = time.perf_counter() - started
            item.update(
                {
                    "ok": True,
                    "out_dir": str(page_out_dir),
                    "elapsed_seconds": round(elapsed, 3),
                    "musicxml_path": output.get("musicxml_path"),
                    "chart_json_path": output.get("chart_json_path"),
                    "score_json_path": output.get("score_json_path"),
                    "detections_json_path": output.get("detections_json_path"),
                    "debug_path": output.get("debug_path"),
                    "review_html_path": output.get("review_html_path"),
                    "corrections_template_path": output.get(
                        "corrections_template_path"
                    ),
                    "corrections_summary": output.get("corrections_summary"),
                    "time_signature": output.get("time_signature"),
                    "counts": assembly_counts,
                    "detection_counts": detection_counts,
                    "systems": len(output["layout"].systems),
                    "printed_bars": assembly_counts.get("printed_bars"),
                    "expanded_bars": assembly_counts.get("expanded_bars"),
                    "events": assembly_counts.get("events"),
                    "warnings": (
                        list(getattr(assembly, "warnings", ()))
                        if assembly is not None
                        else []
                    ),
                    "output": output,
                }
            )
        except Exception as exc:
            elapsed = time.perf_counter() - started
            item.update(
                {
                    "ok": False,
                    "elapsed_seconds": round(elapsed, 3),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        items.append(item)

    items.extend(setup_errors)
    total_elapsed = time.perf_counter() - started_all
    succeeded = sum(1 for item in items if item.get("ok"))
    failed = len(items) - succeeded

    batch_summary_payload = {
        "inputs": [str(path) for path in input_paths],
        "pages_spec": pages,
        "planned_pages": int(total_planned),
        "succeeded": int(succeeded),
        "failed": int(failed),
        "elapsed_seconds": round(total_elapsed, 3),
        "input_page_counts": input_page_counts,
        "items": [
            {
                key: value
                for key, value in item.items()
                if key not in {"output"}
            }
            for item in items
        ],
        "warnings": [
            f"{item.get('input')} page {item.get('page')}: {item.get('error')}"
            for item in items
            if not item.get("ok")
        ],
    }
    batch_summary_path: Path | None = None
    if multi_mode:
        batch_summary_path = out_path / "batch_summary.json"
        batch_summary_path.write_text(
            json.dumps(batch_summary_payload, indent=2, ensure_ascii=False, default=str)
            + "\n",
            encoding="utf-8",
        )

    return {
        "multi_mode": bool(multi_mode),
        "inputs": [str(path) for path in input_paths],
        "planned_pages": int(total_planned),
        "succeeded": int(succeeded),
        "failed": int(failed),
        "elapsed_seconds": round(total_elapsed, 3),
        "input_page_counts": input_page_counts,
        "items": items,
        "batch_summary": batch_summary_payload,
        "batch_summary_path": (
            str(batch_summary_path) if batch_summary_path is not None else None
        ),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Scan a printed/scanned drum-notation page into MusicXML"
    )
    parser.add_argument(
        "input",
        nargs="+",
        help="PDF or raster image path(s)",
    )
    parser.add_argument(
        "--model",
        default=str(Path(__file__).resolve().parent / "models" / "best.onnx"),
        help="Path to the exported ONNX detector (default: omr/models/best.onnx)",
    )
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--name", default="", help="Chart/output name (default: input stem)")
    parser.add_argument("--book", default="", help="Optional book title metadata")
    parser.add_argument(
        "--page",
        type=int,
        default=1,
        help="1-based PDF page number for single-page scans (default: 1)",
    )
    parser.add_argument(
        "--pages",
        default=None,
        help=(
            "Multi-page selection: 'all', a range '1-4', comma list '1,3,5' "
            "or mixed '1-2,5'. When omitted, --page is used (single output)."
        ),
    )
    parser.add_argument(
        "--html",
        dest="write_html",
        action="store_true",
        default=True,
        help="Write self-contained <slug>-review.html next to outputs (default)",
    )
    parser.add_argument(
        "--no-html",
        dest="write_html",
        action="store_false",
        help="Skip the self-contained HTML review report",
    )
    parser.add_argument(
        "--time-sig",
        default="auto",
        help=(
            "Time signature NUM/DEN (e.g. 4/4, 12/8) or 'auto' to read printed "
            "digits with safe 4/4 fallback (default: auto)"
        ),
    )
    parser.add_argument(
        "--multi-rest-counts",
        default="",
        help=(
            "Optional printed-bar multi-rest overrides as bar=count pairs "
            "(e.g. '7=2,10=2') or a JSON object"
        ),
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument(
        "--accent-conf",
        type=float,
        default=None,
        help=(
            "Optional confidence threshold override for accent detections "
            "(default: use --conf; lower values can catch faint accents)"
        ),
    )
    parser.add_argument(
        "--conf-deadband",
        type=float,
        default=DEFAULT_CONF_DEADBAND,
        help=(
            "Reject detections within +/- this band of their confidence "
            "threshold for cross-platform stability "
            f"(default: {DEFAULT_CONF_DEADBAND:g})"
        ),
    )
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--max-det", type=int, default=1500, help="Max detections per tile")
    parser.add_argument("--dpi", type=float, default=150.0, help="PDF render DPI")
    parser.add_argument("--tile-width", type=int, default=1000, help="Max tile width in px")
    parser.add_argument("--overlap", type=int, default=120, help="Tile overlap in px")
    parser.add_argument(
        "--grid",
        type=int,
        default=12,
        help="Quantization grid subdivisions per quarter beat (default: 12)",
    )
    parser.add_argument(
        "--profile",
        default="roland_default",
        help="Kit profile name (default: roland_default)",
    )
    parser.add_argument(
        "--voice-map",
        default="",
        help="Optional JSON voice-map override (class -> position/group/pad/midi anchors)",
    )
    parser.add_argument(
        "--ghost-area-ratio",
        type=float,
        default=None,
        help="Optional: mark normal noteheads below this fraction of median area as ghost",
    )
    parser.add_argument(
        "--vertical-context",
        type=float,
        default=3.5,
        help="System tile vertical context in staff spaces (default: 3.5)",
    )
    parser.add_argument(
        "--corrections",
        default=None,
        help="Optional manual corrections JSON file (events/repeat markers/pickup)",
    )
    parser.add_argument(
        "--no-corrections-template",
        dest="write_corrections_template",
        action="store_false",
        default=True,
        help="Do not write <slug>-corrections.json template (written by default)",
    )
    parser.add_argument(
        "--write-corrections-template",
        dest="write_corrections_template",
        action="store_true",
        help="Write <slug>-corrections.json editable template (default)",
    )
    return parser


def _print_scan_summary(
    output: dict[str, Any],
    *,
    input_path: str | Path,
    page: int,
    header: str = "OMR scan complete",
) -> None:
    assembly = output["assembly"]
    summary = assembly.counts
    print(header)
    print(f"  input:        {input_path} (page {page})")
    print(f"  image:        {output['layout'].width}x{output['layout'].height}")
    ts_info = output.get("time_signature", {})
    ts_mode = ts_info.get("mode", "explicit")
    ts_conf = ts_info.get("confidence")
    ts_line = f"{assembly.chart.time_sig_num}/{assembly.chart.time_sig_den}"
    if ts_mode == "auto":
        if ts_info.get("detected"):
            ts_line += f" (auto OCR, confidence {float(ts_conf or 0.0):.2f})"
        else:
            ts_line += " (auto fallback to 4/4, detection uncertain)"
    else:
        ts_line += " (explicit)"
    print(f"  time sig:     {ts_line}")
    print(f"  deskew:       {output['layout'].deskew_angle_deg:.2f} deg (median local)")
    skews = output["layout"].system_skew_angles_deg
    if skews:
        print(
            f"  local skew:   {min(skews):.2f} .. {max(skews):.2f} deg "
            f"across {len(skews)} system(s)"
        )
    print(f"  systems:      {summary['systems']}")
    print(
        f"  printed bars: {summary.get('printed_bars', summary['bars'])} -> "
        f"expanded measures: {summary['bars']}"
    )
    print(f"  detections:   {summary['detections']}")
    print(f"  events:       {summary['events']}")
    stabilization = output.get("confidence_stabilization") or {}
    if stabilization.get("deadband"):
        print(
            "  conf deadband: "
            f"+/-{stabilization['deadband']:g}, "
            f"dropped_above={stabilization.get('dropped_above_threshold', 0)}, "
            f"below_in_band={stabilization.get('below_threshold_in_band', 0)}"
        )
    rhythm = output["rhythm_summary"]
    if rhythm:
        print(
            f"  triplets:     {rhythm['triplet_groups']} group(s), "
            f"{rhythm['triplet_events']} event(s)"
        )
        print(
            "  durations:    "
            + ", ".join(
                f"{key}x{count}"
                for key, count in rhythm["duration_distribution"].items()
            )
        )
        print(
            "  events/bar:   "
            + " ".join(
                f"{bar}:{count}"
                for bar, count in rhythm["events_per_bar"].items()
            )
        )
        pickup = rhythm.get("pickup")
        if pickup and pickup.get("detected"):
            print(
                f"  pickup:       printed bar {pickup['printed_bar']} -> "
                f"measure 0 implicit, {pickup['beats']:g} beat(s), "
                f"triplet={pickup.get('triplet')} "
                f"(width ratio {pickup.get('width_ratio')})"
            )
        multi_rests = rhythm.get("multi_rest_bars") or []
        if multi_rests:
            print(
                "  multi-rests:  "
                + ", ".join(
                    f"bar {item['printed_bar']} x{item['count']} "
                    f"-> measures {item['final_bars'][0]}..{item['final_bars'][-1]}"
                    for item in multi_rests
                )
            )
        empty_bars = rhythm["empty_bars"]
        print(
            f"  empty bars:   {rhythm['empty_bar_count']}"
            + (f" ({', '.join(str(b) for b in empty_bars)})" if empty_bars else "")
        )
        print(f"  full-bar rests: {rhythm.get('full_bar_rest_bars')}")
        repeat_markers = rhythm["repeat_markers"]
        print(
            "  repeats:      "
            + (
                ", ".join(
                    f"bar {mark['bar']} {mark['direction']}"
                    + (f" x{mark['times']}" if mark.get("times") else "")
                    for mark in repeat_markers
                )
                if repeat_markers
                else "none"
            )
        )
        accent_info = rhythm.get("accent_matching")
        if accent_info:
            print(
                "  accents:      "
                f"{accent_info.get('matched_onsets', 0)} matched / "
                f"{accent_info.get('detections', 0)} detection(s)"
                + (
                    f", {accent_info.get('rejected_overlap', 0)} rejected overlap"
                    if accent_info.get("rejected_overlap")
                    else ""
                )
            )
    recovery_info = output.get("notehead_recovery") or {}
    if recovery_info.get("recovered_count"):
        by_source = recovery_info.get("recovered_by_source") or {}
        repeat_count = by_source.get(
            "geometric_open_hat_recovery",
            int(recovery_info.get("recovered_count", 0))
            - int(recovery_info.get("reclassified_count", 0))
            - int(recovery_info.get("seedless_recovered_count", 0)),
        )
        print(
            "  notehead recovery: "
            f"{recovery_info.get('recovered_count')} open-hat circle-x "
            f"(repeat seeds {repeat_count}, reclassified "
            f"{recovery_info.get('reclassified_count', 0)}, seedless "
            f"{recovery_info.get('seedless_recovered_count', 0)}) from "
            f"{recovery_info.get('scanned_repeat_seeds', 0)} repeat seed(s), "
            f"{recovery_info.get('scanned_notehead_x', 0)} notehead_x and "
            f"{recovery_info.get('scanned_staves', 0)} staff band(s)"
        )
    cleanup_info = output.get("non_note_cleanup") or {}
    if cleanup_info:
        before = cleanup_info.get("before") or {}
        after = cleanup_info.get("after") or {}
        print(
            "  cleanup:      "
            + ", ".join(
                f"{cls} {before.get(cls, 0)}->{after.get(cls, 0)}"
                for cls in ("beam", "stem")
            )
        )
    if "musicxml_validation" in output:
        validation = output["musicxml_validation"]
        if validation["valid"]:
            print("  xml validation: OK")
        else:
            print(
                f"  xml validation: {len(validation['errors'])} error(s)"
            )
            for error in validation["errors"][:8]:
                print(f"    - {error}")
    print("  counts by class:")
    for class_name, count in sorted(output["counts"].items()):
        print(f"    {class_name:24s} {count}")
    voice_counts: dict[str, int] = {}
    for record in assembly.event_records:
        key = f"{record['group']}/{record['pad']}"
        voice_counts[key] = voice_counts.get(key, 0) + 1
    if voice_counts:
        print("  voices:")
        for key, count in sorted(
            voice_counts.items(), key=lambda kv: (-kv[1], kv[0])
        ):
            print(f"    {key:24s} {count}")
    if assembly.warnings:
        print("  warnings:")
        for warning in assembly.warnings:
            print(f"    - {warning}")
    cs = output.get("corrections_summary")
    if cs:
        ops = cs.get("operations") or {}
        print(
            f"  corrections:  applied (events {cs.get('events_before')}->"
            f"{cs.get('events_after')}, added={cs.get('events_added')}, "
            f"removed={cs.get('events_removed')}, "
            f"modified={cs.get('events_modified')}, ops={ops.get('total', 0)}, "
            f"repeats_changed={cs.get('repeats_changed')}, "
            f"pickup_changed={cs.get('pickup_beats_changed')})"
        )
    if output.get("corrections_template_path"):
        print(f"  corrections json: {output['corrections_template_path']}")
    print(f"  musicxml:     {output['musicxml_path']}")
    print(f"  chart json:   {output['chart_json_path']}")
    print(f"  score json:   {output['score_json_path']}")
    print(f"  detections:   {output['detections_json_path']}")
    print(f"  debug image:  {output['debug_path']}")
    if output.get("review_html_path"):
        print(f"  review html:  {output['review_html_path']}")


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    inputs = [str(item) for item in args.input]
    try:
        parsed_time_sig = parse_time_signature_option(args.time_sig)
        time_sig: tuple[int, int] | str = (
            "auto" if parsed_time_sig is None else parsed_time_sig
        )
        voice_map = (
            load_voice_map_file(args.voice_map) if args.voice_map else None
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    common_kwargs: dict[str, Any] = {
        "model_path": args.model,
        "out_dir": args.out,
        "name": args.name,
        "book": args.book,
        "time_sig": time_sig,
        "conf": args.conf,
        "accent_conf": args.accent_conf,
        "conf_deadband": args.conf_deadband,
        "iou": args.iou,
        "max_det": args.max_det,
        "dpi": args.dpi,
        "tile_width": args.tile_width,
        "overlap": args.overlap,
        "grid_per_beat": args.grid,
        "profile_name": args.profile,
        "voice_map": voice_map,
        "ghost_area_ratio": args.ghost_area_ratio,
        "vertical_context_spaces": args.vertical_context,
        "multi_rest_counts": args.multi_rest_counts or None,
        "corrections": args.corrections or None,
        "write_corrections_template": bool(args.write_corrections_template),
        "progress": True,
        "write_html": bool(args.write_html),
    }

    batch_requested = len(inputs) > 1 or args.pages is not None
    if not batch_requested:
        try:
            output = run_scan(
                inputs[0],
                page=args.page,
                **common_kwargs,
            )
        except Exception as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        _print_scan_summary(
            output, input_path=inputs[0], page=args.page
        )
        return 0

    summary = run_scan_batch(
        inputs,
        pages=args.pages,
        page=args.page,
        **common_kwargs,
    )
    print("OMR batch scan complete")
    print(f"  inputs:       {len(inputs)} file(s)")
    for input_path in inputs:
        info = summary["input_page_counts"].get(input_path)
        if isinstance(info, dict):
            print(
                f"    {input_path}: unknown page count ({info.get('error')})"
            )
        else:
            print(f"    {input_path}: {info} page(s)")
    print(
        f"  pages:        {summary['planned_pages']} planned, "
        f"{summary['succeeded']} OK, {summary['failed']} failed"
    )
    print(f"  total time:   {float(summary['elapsed_seconds']):.2f}s")
    if summary.get("batch_summary_path"):
        print(f"  batch json:   {summary['batch_summary_path']}")
    total_items = len(summary["items"])
    for index, item in enumerate(summary["items"], start=1):
        elapsed = float(item.get("elapsed_seconds") or 0.0)
        status = "OK" if item.get("ok") else "FAILED"
        page_label = item.get("page")
        print(
            f"\n[{index}/{total_items}] {item.get('input')} "
            f"page {page_label} ({status}, {elapsed:.2f}s)"
        )
        if not item.get("ok"):
            print(f"  error:        {item.get('error')}")
            continue
        output = item.get("output")
        if output is not None:
            _print_scan_summary(
                output,
                input_path=item.get("input", ""),
                page=int(page_label or args.page),
                header=(
                    f"  page {page_label} -> {item.get('out_dir')}"
                ),
            )
    return 0 if summary["succeeded"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
