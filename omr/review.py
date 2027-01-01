"""Self-contained HTML review report for a scanned OMR page.

The report embeds the rendered original page and the detection debug overlay as
base64 data URIs, so the generated ``*-review.html`` file can be opened
directly in a browser without a server, network access or side-car assets.
Only inline CSS and a tiny inline script (for switching image views) are used.
"""

from __future__ import annotations

import base64
import html
import io
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image


def _b64_bytes(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _resize_for_embed(pil: Image.Image, max_width: int | None) -> Image.Image:
    if max_width is None or max_width <= 0 or pil.width <= int(max_width):
        return pil
    height = max(1, int(round(pil.height * (float(max_width) / pil.width))))
    return pil.resize((int(max_width), height), Image.Resampling.LANCZOS)


def encode_rgb_jpeg_base64(
    image: np.ndarray,
    *,
    quality: int = 85,
    max_width: int | None = 2200,
) -> str:
    """Encode an RGB/gray numpy array as base64 JPEG data."""

    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        pil = Image.fromarray(arr, mode="L").convert("RGB")
    elif arr.ndim == 3 and arr.shape[2] == 1:
        pil = Image.fromarray(arr[..., 0], mode="L").convert("RGB")
    else:
        pil = Image.fromarray(arr[..., :3], mode="RGB")
    pil = _resize_for_embed(pil, max_width)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=int(quality), optimize=True)
    return _b64_bytes(buf.getvalue())


def encode_file_base64(path: str | Path | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    return _b64_bytes(p.read_bytes())


def encode_debug_image_base64(
    path: str | Path | None,
    *,
    max_width: int | None = 1600,
) -> str | None:
    """Read a debug overlay image, downscale it for embedding and encode PNG."""

    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    try:
        with Image.open(p) as opened:
            pil = opened.convert("RGB")
        pil = _resize_for_embed(pil, max_width)
        buf = io.BytesIO()
        pil.save(buf, format="PNG", optimize=True)
        return _b64_bytes(buf.getvalue())
    except Exception:
        return encode_file_base64(p)


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _fmt_float(value: Any, digits: int = 2) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def _record_value(record: Any, key: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(key, default)
    return getattr(record, key, default)


def _collect_warnings(
    assembly: Any,
    rhythm: Mapping[str, Any],
    time_sig: Mapping[str, Any],
) -> list[str]:
    warnings: list[str] = []
    if assembly is not None:
        warnings.extend(str(w) for w in getattr(assembly, "warnings", ()) or ())
    for item in rhythm.get("multi_rest_detections") or []:
        if not isinstance(item, Mapping):
            continue
        if item.get("uncertain") and item.get("reason"):
            warnings.append(
                f"multi-rest bar {item.get('bar')}: {item.get('reason')}"
            )
    ts_mode = time_sig.get("mode")
    if ts_mode == "auto" and time_sig.get("fallback"):
        warnings.append(
            "automatic time-signature detection fell back to "
            f"{time_sig.get('fallback')} (confidence "
            f"{_fmt_float(time_sig.get('confidence'))})"
        )
    # Deduplicate while preserving order.
    seen: set[str] = set()
    out: list[str] = []
    for warning in warnings:
        if warning not in seen:
            seen.add(warning)
            out.append(warning)
    return out


def _measure_rows(
    assembly: Any,
    rhythm: Mapping[str, Any],
) -> list[dict[str, Any]]:
    chart = getattr(assembly, "chart", None)
    score = getattr(assembly, "score", None)
    bars_count = 0
    if chart is not None:
        bars_count = max(bars_count, int(getattr(chart, "bars", 0) or 0))
    if score is not None:
        bars_count = max(bars_count, int(getattr(score, "bars", 0) or 0))
    events_per_bar = rhythm.get("events_per_bar") or {}
    if isinstance(events_per_bar, Mapping):
        for key in events_per_bar:
            try:
                bars_count = max(bars_count, int(key) + 1)
            except (TypeError, ValueError):
                pass
    if bars_count <= 0:
        return []

    records: list[Any] = list(getattr(assembly, "event_records", ()) or ())
    if not records and score is not None:
        records = list(getattr(score, "events", ()) or ())
    if not records and chart is not None:
        records = list(getattr(chart, "events", ()) or ())

    by_bar: dict[int, list[Any]] = defaultdict(list)
    for record in records:
        try:
            bar = int(_record_value(record, "bar", 0))
        except (TypeError, ValueError):
            continue
        by_bar[bar].append(record)

    printed_map: dict[int, int] = {}
    raw_map = rhythm.get("printed_to_final_bar") or {}
    if isinstance(raw_map, Mapping):
        for printed, final in raw_map.items():
            try:
                printed_map[int(final)] = int(printed)
            except (TypeError, ValueError):
                continue
    expansion_lookup: dict[int, str] = {}
    for item in rhythm.get("multi_rest_bars") or []:
        if not isinstance(item, Mapping):
            continue
        final_bars = item.get("final_bars") or []
        printed_bar = item.get("printed_bar")
        count = int(item.get("count") or len(final_bars) or 1)
        for index, final_bar in enumerate(final_bars):
            try:
                expansion_lookup[int(final_bar)] = (
                    f"printed {printed_bar} (multi-rest {index + 1}/{count})"
                )
            except (TypeError, ValueError):
                continue

    empty_bars = {int(b) for b in rhythm.get("empty_bars") or []}
    full_rest_bars = {
        int(b) for b in rhythm.get("full_bar_rest_bars") or []
    }
    rows: list[dict[str, Any]] = []
    for bar in range(bars_count):
        bar_records = by_bar.get(bar, [])
        voices: set[int] = set()
        triplets = 0
        triplet_groups: set[Any] = set()
        hit_summaries: list[str] = []
        for record in bar_records:
            voice = _record_value(record, "voice", 1)
            try:
                voices.add(int(voice))
            except (TypeError, ValueError):
                voices.add(1)
            tuplet_position = _record_value(record, "tuplet_position")
            tuplet_obj = _record_value(record, "tuplet")
            is_triplet = bool(
                tuplet_position is not None or tuplet_obj is not None
            )
            if is_triplet:
                triplets += 1
                group = _record_value(
                    record,
                    "tuplet_group",
                    getattr(tuplet_obj, "group_id", None) if tuplet_obj else None,
                )
                if group is not None:
                    triplet_groups.add(group)
            group_name = _record_value(
                record, "group", _record_value(record, "target_group", "")
            )
            pad_name = _record_value(
                record, "pad", _record_value(record, "target_pad", "")
            )
            beat = _fmt_float(_record_value(record, "beat_offset", 0.0), 2)
            duration = _fmt_float(
                _record_value(record, "duration_beats", 0.0), 2
            )
            flags: list[str] = []
            if _record_value(record, "accent", False):
                flags.append("accent")
            if _record_value(record, "ghost", False):
                flags.append("ghost")
            if is_triplet:
                flags.append("triplet")
            if _record_value(record, "chord", False):
                flags.append("chord")
            suffix = f" [{', '.join(flags)}]" if flags else ""
            hit_summaries.append(
                f"@{beat} {group_name}/{pad_name} ({duration}b){suffix}"
            )
        if bar in expansion_lookup:
            printed_label = expansion_lookup[bar]
        elif bar in printed_map:
            printed_label = f"printed {printed_map[bar]}"
        else:
            printed_label = "—"
        if bar in full_rest_bars or bar in empty_bars:
            rest_label = "full-bar rest"
        else:
            rest_label = "—"
        rows.append(
            {
                "bar": bar,
                "printed": printed_label,
                "events": len(bar_records),
                "voices": ", ".join(str(v) for v in sorted(voices)) or "—",
                "rest": rest_label,
                "triplets": (
                    f"{triplets} ({len(triplet_groups)} group(s))"
                    if triplets
                    else "—"
                ),
                "hits": "; ".join(hit_summaries) if hit_summaries else "—",
                "empty": bar in empty_bars or bar in full_rest_bars,
            }
        )
    return rows


def _event_detail_rows(assembly: Any) -> list[dict[str, Any]]:
    records = list(getattr(assembly, "event_records", ()) or ())
    out: list[dict[str, Any]] = []
    for record in records:
        out.append(
            {
                "bar": _record_value(record, "bar", ""),
                "printed_bar": _record_value(record, "printed_bar", "—"),
                "beat": _fmt_float(_record_value(record, "beat_offset", 0.0), 3),
                "duration": _fmt_float(
                    _record_value(record, "duration_beats", 0.0), 3
                ),
                "voice": _record_value(record, "voice", 1),
                "voice_group": _record_value(
                    record,
                    "group",
                    _record_value(record, "target_group", ""),
                ),
                "pad": _record_value(
                    record, "pad", _record_value(record, "target_pad", "")
                ),
                "sticking": _record_value(record, "sticking", ""),
                "notehead": _record_value(record, "notehead", ""),
                "note_type": _record_value(record, "note_type", ""),
                "tuplet": (
                    _record_value(record, "tuplet_position")
                    or (
                        "yes"
                        if _record_value(record, "tuplet") is not None
                        else ""
                    )
                ),
                "confidence": _fmt_float(
                    _record_value(record, "confidence", 0.0), 2
                ),
                "flags": ", ".join(
                    flag
                    for flag, key in (
                        ("accent", "accent"),
                        ("ghost", "ghost"),
                        ("chord", "chord"),
                    )
                    if _record_value(record, key, False)
                ),
            }
        )
    return out


def build_review_html(
    *,
    layout: Any,
    detections: Sequence[Any] = (),
    assembly: Any | None = None,
    rhythm_summary: Mapping[str, Any] | None = None,
    time_signature: Mapping[str, Any] | None = None,
    musicxml_validation: Mapping[str, Any] | None = None,
    title: str = "",
    input_path: str | Path = "",
    page: int = 1,
    musicxml_path: str | Path | None = None,
    chart_json_path: str | Path | None = None,
    score_json_path: str | Path | None = None,
    detections_json_path: str | Path | None = None,
    debug_path: str | Path | None = None,
    batch_summary_path: str | Path | None = None,
    corrections_summary: Mapping[str, Any] | None = None,
    corrections_path: str | Path | None = None,
    corrections_template_path: str | Path | None = None,
    generated_at: str | None = None,
) -> str:
    """Build the complete self-contained HTML review report as a string."""

    chart = getattr(assembly, "chart", None)
    score = getattr(assembly, "score", None)
    rhythm = dict(rhythm_summary or getattr(assembly, "rhythm_summary", {}) or {})
    ts_info = dict(time_signature or {})
    validation = dict(musicxml_validation or {})
    corrections = dict(corrections_summary or {})
    warnings = _collect_warnings(assembly, rhythm, ts_info)
    measures = _measure_rows(assembly, rhythm)
    event_rows = _event_detail_rows(assembly)

    chart_title = str(title or getattr(chart, "name", "") or "OMR scan")
    time_sig_text = ts_info.get("time_sig")
    if not time_sig_text and chart is not None:
        time_sig_text = (
            f"{getattr(chart, 'time_sig_num', '?')}/"
            f"{getattr(chart, 'time_sig_den', '?')}"
        )
    ts_mode = ts_info.get("mode", "explicit")
    ts_conf = ts_info.get("confidence")
    ts_detected = ts_info.get("detected")
    if ts_mode == "auto":
        if ts_detected:
            ts_status = f"auto OCR detected (confidence {_fmt_float(ts_conf)})"
        else:
            ts_status = (
                "auto OCR uncertain; fell back to "
                f"{ts_info.get('fallback', '4/4')} "
                f"(confidence {_fmt_float(ts_conf)})"
            )
    else:
        ts_status = "explicit CLI override"

    counts = getattr(assembly, "counts", {}) if assembly is not None else {}
    printed_bars = rhythm.get("printed_bars", counts.get("printed_bars", "—"))
    expanded_bars = rhythm.get(
        "expanded_bars", counts.get("expanded_bars", counts.get("bars", "—"))
    )
    events_total = counts.get("events", len(getattr(assembly, "events", ()) or ()))
    triplets_groups = rhythm.get("triplet_groups", counts.get("triplet_groups", 0))
    triplet_events = rhythm.get("triplet_events", counts.get("triplet_events", 0))
    detection_count = (
        counts.get("detections", len(detections)) if counts else len(detections)
    )
    systems = len(getattr(layout, "systems", ()) or ())
    bars_layout = len(getattr(layout, "bars", ()) or ())

    original_b64 = encode_rgb_jpeg_base64(layout.original_image)
    debug_b64 = encode_debug_image_base64(debug_path)
    debug_mime = "image/png"
    if debug_b64 is None:
        debug_b64 = original_b64
        debug_mime = "image/jpeg"

    pickup = rhythm.get("pickup") or {}
    multi_rests = rhythm.get("multi_rest_bars") or []
    multi_rest_detections = rhythm.get("multi_rest_detections") or []
    ts_candidates = ts_info.get("candidates") or []

    # Output links: relative filenames (same directory as the report) plus paths.
    output_items: list[tuple[str, Path]] = []
    for label, candidate in (
        ("MusicXML", musicxml_path),
        ("Chart JSON", chart_json_path),
        ("Score JSON", score_json_path),
        ("Detections JSON", detections_json_path),
        ("Debug overlay PNG", debug_path),
        ("Batch summary JSON", batch_summary_path),
        ("Corrections template JSON", corrections_template_path),
        ("Corrections input JSON", corrections_path),
    ):
        if candidate:
            output_items.append((label, Path(candidate)))

    parts: list[str] = []
    parts.append("<!DOCTYPE html>")
    parts.append('<html lang="en">')
    parts.append("<head>")
    parts.append('<meta charset="utf-8">')
    parts.append(
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
    )
    parts.append(f"<title>{_esc(chart_title)} — OMR review</title>")
    parts.append(
        """
<style>
  :root {
    --bg: #f4f6f8;
    --panel: #ffffff;
    --ink: #1d2733;
    --muted: #5d6b7a;
    --line: #d6dee7;
    --accent: #1f6feb;
    --warn: #9a5b00;
    --warn-bg: #fff4d6;
    --ok-bg: #e7f6ec;
    --ok: #1a7f37;
    --bad-bg: #fdecec;
    --bad: #b42318;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 20px;
    background: var(--bg);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
      Helvetica, Arial, sans-serif;
    line-height: 1.45;
  }
  h1 { margin: 0 0 4px; font-size: 1.6rem; }
  h2 { margin: 28px 0 10px; font-size: 1.18rem; }
  h3 { margin: 16px 0 6px; font-size: 1rem; }
  .meta { color: var(--muted); font-size: 0.9rem; margin-bottom: 14px; }
  .panel {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 14px 16px;
    margin-bottom: 14px;
  }
  .cards {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 10px;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 10px 12px;
  }
  .card .label {
    color: var(--muted);
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .card .value { font-size: 1.2rem; font-weight: 600; margin-top: 2px; }
  .card .sub { color: var(--muted); font-size: 0.8rem; }
  .pill {
    display: inline-block;
    border-radius: 999px;
    padding: 2px 9px;
    font-size: 0.78rem;
    font-weight: 600;
  }
  .pill.ok { background: var(--ok-bg); color: var(--ok); }
  .pill.bad { background: var(--bad-bg); color: var(--bad); }
  .pill.warn { background: var(--warn-bg); color: var(--warn); }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.86rem;
  }
  th, td {
    border-bottom: 1px solid var(--line);
    padding: 6px 8px;
    text-align: left;
    vertical-align: top;
  }
  th { background: #eef2f6; font-weight: 600; white-space: nowrap; }
  td.num { text-align: right; font-variant-numeric: tabular-nums; }
  tr.empty-measure td { background: #fafbf4; }
  code, .mono {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.82rem;
  }
  ul.warnings { margin: 0; padding-left: 20px; }
  ul.warnings li { color: var(--warn); margin: 4px 0; }
  .toolbar { margin-bottom: 10px; display: flex; gap: 8px; flex-wrap: wrap; }
  .toolbar button {
    border: 1px solid var(--line);
    background: #fff;
    color: var(--ink);
    border-radius: 6px;
    padding: 6px 12px;
    cursor: pointer;
    font-size: 0.86rem;
  }
  .toolbar button.active {
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }
  .image-stage { display: grid; gap: 12px; }
  .image-stage.mode-original { grid-template-columns: 1fr; }
  .image-stage.mode-original .figure-overlay { display: none; }
  .image-stage.mode-overlay { grid-template-columns: 1fr; }
  .image-stage.mode-overlay .figure-original { display: none; }
  .image-stage.mode-both { grid-template-columns: 1fr 1fr; }
  .image-stage figure { margin: 0; min-width: 0; }
  .page-frame {
    border: 1px solid var(--line);
    border-radius: 6px;
    overflow: auto;
    max-height: 82vh;
    background: #fff;
  }
  .page-frame img { display: block; max-width: 100%; height: auto; }
  .caption { color: var(--muted); font-size: 0.8rem; margin: 4px 0 8px; }
  details summary { cursor: pointer; font-weight: 600; margin: 8px 0; }
  .scroll-x { overflow-x: auto; }
  .two-col { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; }
  @media (max-width: 900px) {
    .image-stage.mode-both { grid-template-columns: 1fr; }
  }
</style>
"""
    )
    parts.append("</head>")
    parts.append("<body>")

    # Header and metadata.
    parts.append(f"<h1>{_esc(chart_title)}</h1>")
    meta_bits = []
    if input_path:
        meta_bits.append(f"Input: <code>{_esc(input_path)}</code>")
    meta_bits.append(f"Page: {_esc(page)}")
    if generated_at:
        meta_bits.append(f"Generated: {_esc(generated_at)}")
    parts.append(f'<div class="meta">{" · ".join(meta_bits)}</div>')

    # Summary cards.
    parts.append('<div class="cards">')

    def _card(label: str, value: Any, sub: str = "") -> str:
        sub_html = f'<div class="sub">{_esc(sub)}</div>' if sub else ""
        return (
            '<div class="card">'
            f'<div class="label">{_esc(label)}</div>'
            f'<div class="value">{_esc(value)}</div>'
            f"{sub_html}</div>"
        )

    parts.append(
        _card(
            "Time signature",
            time_sig_text or "—",
            ts_status,
        )
    )
    parts.append(
        _card(
            "Printed bars → measures",
            f"{printed_bars} → {expanded_bars}",
            f"{bars_layout} layout barline regions",
        )
    )
    parts.append(
        _card(
            "Systems / detections",
            f"{systems} / {detection_count}",
            f"{len(getattr(assembly, 'events', ()) or ())} events"
            if assembly is not None
            else "",
        )
    )
    parts.append(
        _card(
            "Triplets",
            f"{triplets_groups} groups",
            f"{triplet_events} events",
        )
    )
    pickup_value = "yes" if pickup.get("detected") else "no"
    pickup_sub = ""
    if pickup.get("detected"):
        pickup_sub = (
            f"printed bar {pickup.get('printed_bar')} → measure "
            f"{pickup.get('final_bar')}, {pickup.get('beats')} beat(s)"
        )
    parts.append(_card("Pickup", pickup_value, pickup_sub))
    xml_ok = validation.get("valid")
    if xml_ok is None:
        xml_text = "—"
        xml_sub = ""
        xml_pill = ""
    elif xml_ok:
        xml_text = "valid"
        xml_sub = "MusicXML structure check passed"
        xml_pill = "ok"
    else:
        xml_text = f"{len(validation.get('errors') or [])} error(s)"
        xml_sub = "; ".join(str(e) for e in (validation.get("errors") or [])[:3])
        xml_pill = "bad"
    if xml_pill:
        parts.append(
            '<div class="card">'
            '<div class="label">MusicXML validation</div>'
            f'<div class="value"><span class="pill {xml_pill}">'
            f"{_esc(xml_text)}</span></div>"
            f'<div class="sub">{_esc(xml_sub)}</div>'
            "</div>"
        )
    else:
        parts.append(_card("MusicXML validation", xml_text, xml_sub))
    if corrections.get("applied"):
        parts.append(
            _card(
                "Corrections",
                "applied",
                f"events {corrections.get('events_before', '—')} → "
                f"{corrections.get('events_after', '—')}, "
                f"{corrections.get('operations', {}).get('total', 0)} op(s)",
            )
        )
    else:
        parts.append(_card("Corrections", "none applied", ""))
    parts.append("</div>")

    # Page image viewer.
    parts.append('<h2 id="page-image">Page image and detections</h2>')
    parts.append('<div class="panel">')
    parts.append(
        '<div class="toolbar" role="tablist" aria-label="Image view">'
        '<button type="button" data-view="original" class="active" '
        'aria-pressed="true">Original page</button>'
        '<button type="button" data-view="overlay" aria-pressed="false">'
        "Detection overlay</button>"
        '<button type="button" data-view="both" aria-pressed="false">'
        "Side by side</button>"
        "</div>"
    )
    parts.append(
        '<div class="image-stage mode-original" id="image-stage">'
    )
    parts.append('<figure class="figure-original">')
    parts.append(
        '<div class="caption">Original page (rendered input, embedded JPEG, '
        "no external assets).</div>"
    )
    parts.append(
        '<div class="page-frame"><img alt="Original scanned page" '
        f'src="data:image/jpeg;base64,{original_b64}"></div>'
    )
    parts.append("</figure>")
    parts.append('<figure class="figure-overlay">')
    parts.append(
        '<div class="caption">Detection overlay: systems (green), staff lines '
        "(blue), bar boundaries (magenta) and detections (class labels).</div>"
    )
    parts.append(
        '<div class="page-frame"><img alt="Detection debug overlay" '
        f'src="data:{debug_mime};base64,{debug_b64}"></div>'
    )
    parts.append("</figure>")
    parts.append("</div>")
    parts.append("</div>")

    # Time signature details.
    parts.append('<h2 id="time-signature">Time signature</h2>')
    parts.append('<div class="panel">')
    parts.append(
        "<p><strong>Detected/selected:</strong> "
        f"<span class=\"mono\">{_esc(time_sig_text or '—')}</span> — "
        f"{_esc(ts_status)}"
    )
    if ts_info.get("source"):
        parts.append(
            f" · source: <code>{_esc(ts_info.get('source'))}</code>"
        )
    parts.append("</p>")
    uncertain_val = ts_info.get("uncertain")
    if uncertain_val is not None:
        pill = "bad" if uncertain_val else "ok"
        parts.append(
            f'<p>Uncertain: <span class="pill {pill}">'
            f"{'yes' if uncertain_val else 'no'}</span></p>"
        )
    if ts_candidates:
        parts.append('<div class="scroll-x"><table>')
        parts.append(
            "<thead><tr><th>numerator</th><th>denominator</th>"
            "<th>confidence</th><th>uncertain</th><th>source</th></tr></thead>"
        )
        parts.append("<tbody>")
        for cand in ts_candidates:
            if not isinstance(cand, Mapping):
                continue
            parts.append(
                "<tr>"
                f"<td>{_esc(cand.get('numerator', cand.get('numerator_text', '')))}</td>"
                f"<td>{_esc(cand.get('denominator', cand.get('denominator_text', '')))}</td>"
                f"<td class=\"num\">{_fmt_float(cand.get('confidence'), 3)}</td>"
                f"<td>{_esc(cand.get('uncertain', ''))}</td>"
                f"<td>{_esc(cand.get('source', ''))}</td>"
                "</tr>"
            )
        parts.append("</tbody></table></div>")
    parts.append("</div>")

    # Multi-rest expansions and pickup.
    parts.append('<h2 id="multi-rests">Multi-rest expansions and pickup</h2>')
    parts.append('<div class="two-col">')
    parts.append('<div class="panel">')
    parts.append("<h3>Multi-rests</h3>")
    if multi_rests:
        parts.append('<div class="scroll-x"><table>')
        parts.append(
            "<thead><tr><th>printed bar</th><th>count</th>"
            "<th>final measures</th><th>source</th><th>confidence</th>"
            "<th>symbol verified</th></tr></thead><tbody>"
        )
        for item in multi_rests:
            if not isinstance(item, Mapping):
                continue
            final_bars = item.get("final_bars") or []
            final_label = (
                f"{final_bars[0]}..{final_bars[-1]}"
                if len(final_bars) > 1
                else (str(final_bars[0]) if final_bars else "—")
            )
            parts.append(
                "<tr>"
                f"<td class=\"num\">{_esc(item.get('printed_bar'))}</td>"
                f"<td class=\"num\">{_esc(item.get('count'))}</td>"
                f"<td>{_esc(final_label)}</td>"
                f"<td>{_esc(item.get('source', ''))}</td>"
                f"<td class=\"num\">{_fmt_float(item.get('confidence'), 2)}</td>"
                f"<td>{_esc(item.get('symbol_verified', ''))}</td>"
                "</tr>"
            )
        parts.append("</tbody></table></div>")
    else:
        parts.append("<p>No multi-rest expansions on this page.</p>")
    if multi_rest_detections:
        parts.append("<details><summary>Multi-rest detection details</summary>")
        parts.append('<div class="scroll-x"><table>')
        parts.append(
            "<thead><tr><th>bar</th><th>count</th><th>confidence</th>"
            "<th>uncertain</th><th>symbol verified</th><th>source</th>"
            "<th>reason</th></tr></thead><tbody>"
        )
        for item in multi_rest_detections:
            if not isinstance(item, Mapping):
                continue
            parts.append(
                "<tr>"
                f"<td class=\"num\">{_esc(item.get('bar'))}</td>"
                f"<td class=\"num\">{_esc(item.get('count'))}</td>"
                f"<td class=\"num\">{_fmt_float(item.get('confidence'), 3)}</td>"
                f"<td>{_esc(item.get('uncertain'))}</td>"
                f"<td>{_esc(item.get('symbol_verified'))}</td>"
                f"<td>{_esc(item.get('source', ''))}</td>"
                f"<td>{_esc(item.get('reason', ''))}</td>"
                "</tr>"
            )
        parts.append("</tbody></table></div></details>")
    parts.append("</div>")

    parts.append('<div class="panel">')
    parts.append("<h3>Pickup</h3>")
    if pickup:
        parts.append("<table><tbody>")
        for key in (
            "detected",
            "printed_bar",
            "final_bar",
            "beats",
            "triplet",
            "implicit_measure",
            "onset_columns",
            "width_ratio",
            "reason",
        ):
            if key in pickup:
                parts.append(
                    f"<tr><th>{_esc(key)}</th>"
                    f"<td>{_esc(pickup.get(key))}</td></tr>"
                )
        parts.append("</tbody></table>")
    else:
        parts.append("<p>No pickup information available.</p>")
    parts.append("</div>")
    parts.append("</div>")

    # Warnings / OCR confidence notes.
    parts.append('<h2 id="warnings">Warnings and OCR notes</h2>')
    parts.append('<div class="panel">')
    if warnings:
        parts.append('<ul class="warnings">')
        for warning in warnings:
            parts.append(f"<li>{_esc(warning)}</li>")
        parts.append("</ul>")
    else:
        parts.append("<p>No warnings recorded for this page.</p>")
    parts.append("</div>")

    # Manual corrections summary.
    parts.append('<h2 id="corrections">Manual corrections</h2>')
    parts.append('<div class="panel">')
    if corrections.get("applied"):
        parts.append(
            "<p><strong>Corrections applied.</strong> "
            f"Events {_esc(corrections.get('events_before', '—'))} → "
            f"{_esc(corrections.get('events_after', '—'))} "
            f"(added {_esc(corrections.get('events_added', 0))}, "
            f"removed {_esc(corrections.get('events_removed', 0))}, "
            f"modified {_esc(corrections.get('events_modified', 0))}); "
            f"granular ops {_esc((corrections.get('operations') or {}).get('total', 0))}; "
            f"repeat markers changed: {_esc(corrections.get('repeats_changed', False))}; "
            f"pickup beats changed: {_esc(corrections.get('pickup_beats_changed', False))}.</p>"
        )
        if corrections.get("full_event_replacement"):
            parts.append("<p>Full event list replacement was supplied.</p>")
        if corrections.get("source"):
            parts.append(
                f"<p>Source corrections file: <span class=\"mono\">"
                f"{_esc(corrections.get('source'))}</span></p>"
            )
        correction_warnings = corrections.get("warnings") or []
        if correction_warnings:
            parts.append('<ul class="warnings">')
            for warning in correction_warnings:
                parts.append(f"<li>{_esc(warning)}</li>")
            parts.append("</ul>")
    else:
        parts.append(
            "<p>No corrections were applied to this scan. An editable "
            "<code>&lt;slug&gt;-corrections.json</code> template is written "
            "next to the outputs; edit it and re-run with "
            "<code>--corrections PATH</code>.</p>"
        )
    if corrections_template_path:
        template_p = Path(corrections_template_path)
        label = (
            f'<a href="{_esc(template_p.name)}">{_esc(template_p.name)}</a>'
            if template_p.is_file()
            else f'<span class="mono">{_esc(template_p)}</span>'
        )
        parts.append(f"<p>Corrections template: {label}</p>")
    parts.append("</div>")

    # Per-measure table.
    parts.append('<h2 id="measures">Per-measure events, voices, rests and triplets</h2>')
    parts.append('<div class="panel scroll-x">')
    if measures:
        parts.append("<table>")
        parts.append(
            "<thead><tr><th>measure</th><th>printed bar</th>"
            "<th>events</th><th>voices</th><th>rest</th>"
            "<th>triplets</th><th>events (beat, voice/pad, duration)</th>"
            "</tr></thead><tbody>"
        )
        for row in measures:
            cls = ' class="empty-measure"' if row["empty"] else ""
            parts.append(
                f"<tr{cls}>"
                f"<td class=\"num\">{_esc(row['bar'])}</td>"
                f"<td>{_esc(row['printed'])}</td>"
                f"<td class=\"num\">{_esc(row['events'])}</td>"
                f"<td>{_esc(row['voices'])}</td>"
                f"<td>{_esc(row['rest'])}</td>"
                f"<td>{_esc(row['triplets'])}</td>"
                f"<td class=\"mono\">{_esc(row['hits'])}</td>"
                "</tr>"
            )
        parts.append("</tbody></table>")
    else:
        parts.append("<p>No measures were assembled.</p>")
    parts.append("</div>")

    # Detailed event records.
    parts.append('<h2 id="events">Event records</h2>')
    parts.append('<div class="panel">')
    if event_rows:
        parts.append(
            f"<details><summary>Show {len(event_rows)} event records</summary>"
        )
        parts.append('<div class="scroll-x"><table>')
        parts.append(
            "<thead><tr><th>measure</th><th>printed bar</th><th>beat</th>"
            "<th>duration</th><th>voice</th><th>voice/pad</th><th>sticking</th>"
            "<th>notehead</th><th>type</th><th>tuplet</th>"
            "<th>confidence</th><th>flags</th></tr></thead><tbody>"
        )
        for row in event_rows:
            parts.append(
                "<tr>"
                f"<td class=\"num\">{_esc(row['bar'])}</td>"
                f"<td class=\"num\">{_esc(row['printed_bar'])}</td>"
                f"<td class=\"num\">{_esc(row['beat'])}</td>"
                f"<td class=\"num\">{_esc(row['duration'])}</td>"
                f"<td class=\"num\">{_esc(row['voice'])}</td>"
                f"<td>{_esc(row['voice_group'])}/{_esc(row['pad'])}</td>"
                f"<td>{_esc(row['sticking'])}</td>"
                f"<td>{_esc(row['notehead'])}</td>"
                f"<td>{_esc(row['note_type'])}</td>"
                f"<td>{_esc(row['tuplet'])}</td>"
                f"<td class=\"num\">{_esc(row['confidence'])}</td>"
                f"<td>{_esc(row['flags'])}</td>"
                "</tr>"
            )
        parts.append("</tbody></table></div></details>")
    else:
        parts.append("<p>No event records available.</p>")
    parts.append("</div>")

    # Rhythm summary distributions.
    parts.append('<h2 id="rhythm">Rhythm summary</h2>')
    parts.append('<div class="panel two-col">')
    duration_dist = rhythm.get("duration_distribution") or {}
    parts.append("<div><h3>Duration distribution (beats)</h3>")
    if isinstance(duration_dist, Mapping) and duration_dist:
        parts.append("<table><tbody>")
        for key, value in duration_dist.items():
            parts.append(
                f"<tr><th class=\"mono\">{_esc(key)}</th>"
                f"<td class=\"num\">{_esc(value)}</td></tr>"
            )
        parts.append("</tbody></table>")
    else:
        parts.append("<p>—</p>")
    parts.append("</div>")
    events_per_bar = rhythm.get("events_per_bar") or {}
    parts.append("<div><h3>Events per measure</h3>")
    if isinstance(events_per_bar, Mapping) and events_per_bar:
        parts.append("<table><tbody><tr>")
        for key, value in events_per_bar.items():
            parts.append(
                f"<th>{_esc(key)}</th>"
            )
        parts.append("</tr><tr>")
        for key, value in events_per_bar.items():
            parts.append(f"<td class=\"num\">{_esc(value)}</td>")
        parts.append("</tr></tbody></table>")
    else:
        parts.append("<p>—</p>")
    parts.append("</div>")
    parts.append("</div>")

    # Output files.
    parts.append('<h2 id="outputs">Output files</h2>')
    parts.append('<div class="panel">')
    if output_items:
        parts.append("<ul>")
        for label, path in output_items:
            filename = path.name
            if path.is_file():
                parts.append(
                    f"<li><strong>{_esc(label)}:</strong> "
                    f'<a href="{_esc(filename)}">{_esc(filename)}</a> '
                    f'<span class="mono">({_esc(path)})</span></li>'
                )
            else:
                parts.append(
                    f"<li><strong>{_esc(label)}:</strong> "
                    f'<span class="mono">{_esc(path)}</span></li>'
                )
        parts.append("</ul>")
    else:
        parts.append("<p>No side-car output paths were provided.</p>")
    parts.append(
        "<p class=\"caption\">This review HTML is self-contained: page images "
        "are embedded as base64 data URIs and no network resources are "
        "loaded.</p>"
    )
    parts.append("</div>")

    # Tiny inline view-switching script.
    parts.append(
        """
<script>
(function () {
  var buttons = document.querySelectorAll(".toolbar button[data-view]");
  var stage = document.getElementById("image-stage");
  function select(view) {
    buttons.forEach(function (btn) {
      var active = btn.getAttribute("data-view") === view;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });
    if (stage) {
      stage.classList.remove("mode-original", "mode-overlay", "mode-both");
      stage.classList.add("mode-" + view);
    }
  }
  buttons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      select(btn.getAttribute("data-view"));
    });
  });
})();
</script>
"""
    )
    parts.append("</body>")
    parts.append("</html>")
    return "\n".join(parts)


def write_review_report(
    output_path: str | Path,
    **kwargs: Any,
) -> Path:
    """Write the self-contained review HTML report and return its path."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_review_html(**kwargs), encoding="utf-8")
    return path


__all__ = [
    "build_review_html",
    "encode_debug_image_base64",
    "encode_file_base64",
    "encode_rgb_jpeg_base64",
    "write_review_report",
]
