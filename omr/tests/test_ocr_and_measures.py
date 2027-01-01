"""Tests for lightweight digit OCR, auto time signature, multi-rests and pickup."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from omr import auto_symbols, layout, notation, text_ocr
from omr.assemble import assemble_page, render_musicxml
from omr.drum_omr_synth import render_strip
from omr.infer import Detection
from types import SimpleNamespace

FONT_SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_SERIF = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
FONT_LIBERATION = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
FONT_NIMBUS = "/usr/share/fonts/opentype/urw-base35/NimbusRoman-Bold.otf"
OCR_FONTS = (FONT_SANS, FONT_SERIF, FONT_LIBERATION, FONT_NIMBUS)


def _render_digit(digit: int, font_path: str, size: int):
    image = Image.new("L", (90, 90), 248)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(font_path, size)
    draw.text((22, 18), str(digit), fill=18, font=font)
    return np.asarray(image)


def test_ocr_recognizes_digits_across_fonts_sizes_and_noise():
    total = 0
    accepted_correct = 0
    for font_path in OCR_FONTS:
        for size in (24, 36, 48):
            for digit in range(10):
                array = _render_digit(digit, font_path, size)
                rng = np.random.default_rng(size * 100 + digit)
                noisy = np.clip(
                    array.astype(np.float32) + rng.normal(0.0, 6.0, array.shape),
                    0,
                    255,
                ).astype(np.uint8)
                if digit % 3 == 0:
                    noisy = cv2.GaussianBlur(noisy, (3, 3), 0.5)
                prediction = text_ocr.recognize_digit(noisy)
                total += 1
                if prediction.digit == digit:
                    accepted_correct += 1
                    assert not prediction.uncertain
                    assert 0.0 <= prediction.confidence <= 1.0
                # Wrong confident answers are worse than an uncertain reject.
                assert prediction.digit in (None, digit)
    assert total == 120
    assert accepted_correct >= 108

    blank = np.full((64, 64), 248, dtype=np.uint8)
    rejected = text_ocr.recognize_digit(blank)
    assert rejected.digit is None
    assert rejected.uncertain is True


def test_ocr_multi_digit_number_and_stacked_fraction():
    image = Image.new("L", (180, 100), 250)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(FONT_SERIF, 42)
    draw.text((20, 18), "12", fill=12, font=font)
    number = text_ocr.recognize_number(np.asarray(image))
    assert number.text == "12"
    assert number.value == 12
    assert not number.uncertain
    assert len(number.digit_predictions) == 2

    for font_path in (FONT_SANS, FONT_SERIF, FONT_NIMBUS):
        for num_text, den_text in (("2", "2"), ("4", "4"), ("3", "4"), ("6", "8"), ("12", "8")):
            stacked = Image.new("L", (150, 175), 248)
            draw = ImageDraw.Draw(stacked)
            font = ImageFont.truetype(font_path, 44)
            draw.text((32, 8), num_text, fill=12, font=font)
            draw.text((32, 88), den_text, fill=12, font=font)
            fraction = text_ocr.recognize_stacked_fraction(np.asarray(stacked))
            assert fraction is not None
            assert fraction.numerator == int(num_text)
            assert fraction.denominator == int(den_text)
            assert fraction.uncertain is False


def test_real_rosanna_ocr_time_signature_multirest_and_pickup(rosanna_pdf):
    image = layout.load_page_image(rosanna_pdf, page=1, dpi=150)
    page = layout.analyze_layout(image)
    ts = auto_symbols.detect_time_signature(page)
    assert ts.time_sig == (2, 2)
    assert not ts.uncertain
    assert 0.45 <= ts.confidence <= 1.0

    empty_printed = [7, 10, 11, 12, 13, 14]
    detections, warnings = auto_symbols.detect_multi_rests(page, empty_printed)
    assert warnings == []
    assert set(detections) == set(empty_printed)
    for bar_index in empty_printed:
        detection = detections[bar_index]
        assert detection.count == 2
        assert not detection.uncertain
        assert detection.symbol_verified
        assert detection.source == "ocr"

    pickup = auto_symbols.detect_pickup_bar(page)
    assert pickup.detected
    assert pickup.bar_index == 0
    assert pickup.beats == pytest.approx(1.0)
    assert pickup.width_ratio < 0.55


def test_auto_time_signature_fallback_warning(monkeypatch, model_path, tmp_path):
    from omr import scan_page

    image, _ = render_strip(1)
    input_path = tmp_path / "strip_auto.png"
    image.save(input_path)

    def _uncertain(*args, **kwargs):
        return auto_symbols.TimeSignatureDetection(None, None, 0.2, True)

    monkeypatch.setattr(scan_page.auto_symbols, "detect_time_signature", _uncertain)
    result = scan_page.run_scan(
        input_path,
        model_path=model_path,
        out_dir=tmp_path / "out_auto",
        name="Auto Fallback",
        time_sig="auto",
        conf=0.25,
    )
    info = result["time_signature"]
    assert info["mode"] == "auto"
    assert info["detected"] is False
    assert info["fallback"] == "4/4"
    assert result["chart"].time_sig_num == 4
    assert result["chart"].time_sig_den == 4
    assert any(
        "automatic time-signature detection was uncertain" in warning
        for warning in result["assembly"].warnings
    )
    assert notation.validate_musicxml(
        open(result["musicxml_path"], encoding="utf-8").read()
    ) == []


def test_multi_rest_override_expands_measures_and_remaps_chart_and_score():
    image, _ = render_strip(1)
    page = layout.analyze_layout(np.asarray(image))
    system = page.systems[0]
    target_bar = system.bars[-1]
    staff = system.staves[0]
    cx = target_bar.x0 + 0.25 * (target_bar.x1 - target_bar.x0)
    cy = staff.top_y_at(cx) - 0.5 * staff.space
    det = Detection(6, "notehead_x", 0.95, cx - 6, cy - 6, cx + 6, cy + 6)

    result = assemble_page(
        page,
        [det],
        name="override-expansion",
        time_sig=(4, 4),
        auto_pickup=False,
        detect_multi_rests=False,
        multi_rest_counts={0: 3},
    )
    # Printed bars: bar 0 expands to 3 rest measures + bar 1 with event.
    assert result.chart.bars == 4
    assert result.score is not None and result.score.bars == 4
    assert [event.bar for event in result.events] == [3]
    assert [event.bar for event in result.chart.events] == [3]
    assert [event.bar for event in result.score.events] == [3]
    assert [record["bar"] for record in result.event_records] == [3]
    assert [record["printed_bar"] for record in result.event_records] == [1]
    assert result.rhythm_summary["printed_bars"] == 2
    assert result.rhythm_summary["expanded_bars"] == 4
    assert result.rhythm_summary["printed_to_final_bar"] == {"0": 0, "1": 3}
    assert result.rhythm_summary["multi_rest_bars"] == [
        {
            "printed_bar": 0,
            "count": 3,
            "final_bars": [0, 1, 2],
            "confidence": 1.0,
            "source": "override",
            "symbol_verified": True,
        }
    ]
    assert result.rhythm_summary["empty_bars"] == [0, 1, 2]
    assert [(r.bar, r.whole_measure) for r in result.score.rests] == [
        (0, True),
        (1, True),
        (2, True),
    ]
    xml = render_musicxml(result.score)
    assert notation.validate_musicxml(xml) == []
    root = ET.fromstring(xml)
    measures = root.findall(".//part/measure")
    assert len(measures) == 4
    assert [m.attrib["number"] for m in measures] == ["1", "2", "3", "4"]
    full_rest_measures = [
        m for m in measures if m.find("note/rest[@measure='yes']") is not None
    ]
    assert len(full_rest_measures) == 3


def test_uncertain_multi_rest_digit_is_not_expanded(monkeypatch, tmp_path):
    image, _ = render_strip(1)
    page = layout.analyze_layout(np.asarray(image))
    monkeypatch.setattr(
        auto_symbols,
        "_detect_multi_rest_bar",
        lambda *args, **kwargs: auto_symbols.MultiRestDetection(
            0, None, 0.2, True, True, reason="synthetic uncertain digit"
        ),
    )
    detections, warnings = auto_symbols.detect_multi_rests(page, [0])
    assert detections[0].uncertain is True
    assert detections[0].count is None
    assert warnings and "not expanded" in warnings[0]
    # assemble_page must keep an uncertain detection as a single measure.
    result = assemble_page(
        page,
        [],
        name="uncertain",
        time_sig=(4, 4),
        auto_pickup=False,
        detect_multi_rests=True,
    )
    # The monkeypatch returns a single uncertain detection; no expansion occurs.
    assert result.chart.bars == len(page.bars)
    assert any("not expanded" in warning for warning in result.warnings)


def test_cli_option_parsers():
    from omr.scan_page import parse_multi_rest_counts, parse_time_signature_option

    assert parse_time_signature_option("auto") is None
    assert parse_time_signature_option("AUTO") is None
    assert parse_time_signature_option("12/8") == (12, 8)
    with pytest.raises(ValueError):
        parse_time_signature_option("4/4/4")
    assert parse_multi_rest_counts("7=2,10=2") == {7: 2, 10: 2}
    assert parse_multi_rest_counts("7:2 11:3") == {7: 2, 11: 3}
    assert parse_multi_rest_counts('{"7": 2, "10": 2}') == {7: 2, 10: 2}
    assert parse_multi_rest_counts("") is None


def test_font_discovery_includes_macos_windows_and_globs(tmp_path):
    candidates = text_ocr._TEMPLATE_FONT_CANDIDATES
    globs = text_ocr._FALLBACK_FONT_GLOBS
    # Curated discovery covers all three desktop OS layouts.
    assert any(path.startswith("/System/Library/Fonts/") for path in candidates)
    assert "/System/Library/Fonts/Supplemental/Arial Bold.ttf" in candidates
    assert "/System/Library/Fonts/Helvetica.ttc" in candidates
    assert "/Library/Fonts/Arial Bold.ttf" in candidates
    assert "C:/Windows/Fonts/arialbd.ttf" in candidates
    assert "C:/Windows/Fonts/timesbd.ttf" in candidates
    assert any("Supplemental/*.ttf" in pattern for pattern in globs)
    assert any("/Library/Fonts/*.ttf" in pattern for pattern in globs)
    assert any("C:/Windows/Fonts/*.ttf" in pattern for pattern in globs)

    # Explicit candidate overrides: existing files are returned in order and
    # missing paths are skipped safely.
    mac = tmp_path / "Arial Bold.ttf"
    win = tmp_path / "arialbd.ttf"
    mac.write_bytes(b"not a real font")
    win.write_bytes(b"not a real font")
    found = text_ocr._available_font_paths(
        candidates=[
            "/does/not/exist/Arial Bold.ttf",
            str(mac),
            "C:/Windows/Fonts/arialbd.ttf",
            str(win),
        ],
        globs=[],
    )
    assert found == (str(mac), str(win))

    # Globs are used when curated candidates are missing; results are unique
    # and sorted per pattern.
    glob_dir = tmp_path / "glob"
    glob_dir.mkdir()
    first = glob_dir / "Bold.ttf"
    second = glob_dir / "Regular.ttf"
    first.write_bytes(b"x")
    second.write_bytes(b"x")
    found_glob = text_ocr._available_font_paths(
        candidates=[str(tmp_path / "missing.ttf")],
        globs=[str(glob_dir / "*.ttf"), str(glob_dir / "*.ttc")],
    )
    assert found_glob == (str(first), str(second))
    assert text_ocr._available_font_paths(
        candidates=[str(tmp_path / "missing.ttf")],
        globs=[str(tmp_path / "nope" / "*.ttf")],
    ) == ()


def test_font_discovery_handles_ttc_faces_and_unusable_fakes(monkeypatch):
    # Unusable/corrupt fonts are skipped instead of crashing the bank builder.
    bogus = "/nonexistent/FakeFont.ttf"
    assert text_ocr._render_template_mask(bogus, 1) is None
    assert text_ocr._load_template_font(bogus, 32) is None

    # .ttc collections try multiple faces before giving up.
    calls: list[int | None] = []
    real_truetype = text_ocr.ImageFont.truetype
    real_font = FONT_SANS if path_exists(FONT_SANS) else FONT_SERIF

    def fake_truetype(path, size=10, index=None, **kwargs):
        calls.append(index)
        if str(path).lower().endswith(".ttc") and index == 0:
            raise OSError("invalid collection face 0")
        return real_truetype(real_font, size=size, **kwargs)

    monkeypatch.setattr(text_ocr.ImageFont, "truetype", fake_truetype)
    mask = text_ocr._render_template_mask(
        "/System/Library/Fonts/Helvetica.ttc", 2, size=48
    )
    assert mask is not None and np.any(mask > 0)
    assert calls[0] == 0
    assert 1 in calls


def path_exists(path: str) -> bool:
    from pathlib import Path

    return Path(path).is_file()


def test_baked_ocr_template_bank_is_compact_deterministic_and_cross_platform(
    monkeypatch,
):
    path = text_ocr._BAKED_TEMPLATE_PATH
    assert path.is_file()
    # Compact precomputed template data file (< 500 KB preferred budget).
    assert path.stat().st_size < 500_000

    baked = text_ocr.baked_template_bank()
    assert baked is not None
    assert set(baked) == set(range(10))
    feature_dim = text_ocr.CANVAS_WIDTH * text_ocr.CANVAS_HEIGHT
    for digit, templates in baked.items():
        assert templates.ndim == 2
        assert templates.shape[1] == feature_dim
        assert templates.shape[0] >= 10
        assert np.all(np.isfinite(templates))
        norms = np.linalg.norm(templates, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)

    # Stable ordering/features across repeated loads.
    text_ocr.baked_template_bank.cache_clear()
    reloaded = text_ocr.baked_template_bank()
    assert reloaded is not None
    for digit in range(10):
        np.testing.assert_array_equal(baked[digit], reloaded[digit])

    # Simulate a Mac-like restriction: runtime discovery sees only Mac paths
    # that do not exist on this Linux host.  The baked DejaVu/Liberation/URW
    # bank must still load and recognize rendered digits reliably.
    monkeypatch.setattr(
        text_ocr,
        "_available_font_paths",
        lambda *args, **kwargs: (
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ),
    )
    text_ocr.template_bank.cache_clear()
    try:
        restricted_bank = text_ocr.template_bank()
        for digit in range(10):
            np.testing.assert_array_equal(restricted_bank[digit], baked[digit])

        font_path = next(
            (p for p in OCR_FONTS if path_exists(p)),
            None,
        )
        assert font_path is not None
        for digit in (2, 4, 7, 8):
            rendered = _render_digit(digit, font_path, 36)
            prediction = text_ocr.recognize_digit(rendered)
            assert prediction.digit == digit
            assert prediction.uncertain is False
    finally:
        text_ocr.template_bank.cache_clear()

    # Runtime font fallback still works for fonts not represented in the baked
    # bank: they are appended after the stable baked templates.
    runtime_font = Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf")
    if runtime_font.is_file():
        monkeypatch.setattr(
            text_ocr,
            "_available_font_paths",
            lambda *args, **kwargs: (str(runtime_font),),
        )
        text_ocr.template_bank.cache_clear()
        try:
            combined = text_ocr.template_bank()
            for digit in range(10):
                assert combined[digit].shape[0] == baked[digit].shape[0] + 9
                np.testing.assert_array_equal(
                    combined[digit][: baked[digit].shape[0]], baked[digit]
                )
        finally:
            text_ocr.template_bank.cache_clear()
    else:
        text_ocr.template_bank.cache_clear()


def test_rosanna_auto_time_signature_with_mac_like_restricted_fonts(
    monkeypatch, rosanna_pdf
):
    # Only nonexistent Mac font paths are exposed at runtime; the baked bank
    # must still read the opening Rosanna crop as 2/2 and ignore later systems.
    monkeypatch.setattr(
        text_ocr,
        "_available_font_paths",
        lambda *args, **kwargs: (
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
            "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
        ),
    )
    text_ocr.template_bank.cache_clear()
    try:
        image = layout.load_page_image(rosanna_pdf, page=1, dpi=150)
        page = layout.analyze_layout(image)
        detection = auto_symbols.detect_time_signature(page)
        assert detection.time_sig == (2, 2)
        assert detection.uncertain is False
        assert 0.45 <= detection.confidence <= 1.0
        # Only the opening system is scanned/accepted; later bar-number-like
        # clusters cannot enter the candidate pool or override 2/2.
        assert [c["system_index"] for c in detection.candidates] == [0]
        assert detection.candidates[0]["numerator"] == 2
        assert detection.candidates[0]["denominator"] == 2
        assert detection.candidates[0]["box"] == [238, 892, 271, 979]
    finally:
        text_ocr.template_bank.cache_clear()


def test_time_signature_primary_source_beats_later_and_fallback_rejects_bar_numbers(
    monkeypatch,
):
    primary_glyph = np.full((20, 20), 10, dtype=np.uint8)
    later_glyph = np.full((20, 20), 20, dtype=np.uint8)

    def fake_crops(fake_layout, system):
        if system.index == 0:
            if not fake_layout.primary_crops:
                return []
            return [
                (
                    primary_glyph,
                    (10, 10, 40, 100),
                    {
                        "system_index": 0,
                        "cluster_width": 30,
                        "cluster_height": 88,
                    },
                )
            ]
        if system.index == 2 and fake_layout.later_crops:
            return [
                (
                    later_glyph,
                    (10, 10, 10 + fake_layout.later_width, 10 + fake_layout.later_height),
                    {
                        "system_index": 2,
                        "cluster_width": fake_layout.later_width,
                        "cluster_height": fake_layout.later_height,
                    },
                )
            ]
        return []

    def fake_fraction(gray, **kwargs):
        if int(gray[0, 0]) == 10:
            return text_ocr.FractionPrediction(2, 2, "2", "2", 0.55, False)
        return text_ocr.FractionPrediction(4, 4, "4", "4", 0.99, False)

    monkeypatch.setattr(auto_symbols, "_time_signature_crops", fake_crops)
    monkeypatch.setattr(
        auto_symbols.text_ocr, "recognize_stacked_fraction", fake_fraction
    )

    # 1) Plausible opening-system candidate wins even though a later system has
    # a higher-confidence valid-looking cluster; later system is never scanned.
    fake_layout = SimpleNamespace(
        systems=[
            SimpleNamespace(index=0, space=20.0),
            SimpleNamespace(index=2, space=20.0),
        ],
        primary_crops=True,
        later_crops=True,
        later_width=33,
        later_height=87,
    )
    ts = auto_symbols.detect_time_signature(fake_layout)
    assert ts.time_sig == (2, 2)
    assert ts.uncertain is False
    assert len(ts.candidates) == 1
    assert ts.candidates[0]["system_index"] == 0

    # 2) Opening system has no candidate: later bar-number-like wide cluster
    # (aspect ~0.71) is rejected even though OCR says 4/4 confidently.
    fake_layout.primary_crops = False
    fake_layout.later_width = 56
    fake_layout.later_height = 78
    ts_fallback = auto_symbols.detect_time_signature(fake_layout)
    assert ts_fallback.time_sig is None
    assert ts_fallback.uncertain is True
    assert ts_fallback.candidates
    assert (
        ts_fallback.candidates[0].get("rejection")
        == "likely_bar_number_geometry"
    )
    assert ts_fallback.candidates[0]["fallback_system"] is True

    # 3) A plausible later cluster (time-signature-like aspect) is accepted as
    # a true fallback when the opening system yields nothing.
    fake_layout.later_width = 33
    fake_layout.later_height = 87
    ts_real_fallback = auto_symbols.detect_time_signature(fake_layout)
    assert ts_real_fallback.time_sig == (4, 4)
    assert ts_real_fallback.uncertain is False
    assert ts_real_fallback.candidates[0]["fallback_system"] is True


def test_ocr_template_bank_falls_back_when_no_fonts_available(monkeypatch):
    monkeypatch.setattr(text_ocr, "_available_font_paths", lambda *a, **k: ())
    text_ocr.template_bank.cache_clear()
    try:
        bank = text_ocr.template_bank()
        assert set(bank) == set(range(10))
        for digit, templates in bank.items():
            assert templates.ndim == 2
            assert templates.shape[0] >= 1
            assert templates.shape[1] == (
                text_ocr.CANVAS_WIDTH * text_ocr.CANVAS_HEIGHT
            )
            assert np.all(np.isfinite(templates))

        # Rendering/recognition still works (weak/uncertain results allowed).
        mask = text_ocr._fallback_bitmap_mask(5)
        prediction = text_ocr.recognize_digit(
            255 - mask, threshold=127, min_confidence=0.99, min_margin=0.99
        )
        assert prediction.uncertain is True
        assert prediction.digit is None
        assert 0 <= prediction.top_digit <= 9
        uncertain_default = text_ocr.recognize_digit(
            np.full((48, 48), 250, dtype=np.uint8)
        )
        assert uncertain_default.digit is None
        assert uncertain_default.uncertain is True
    finally:
        text_ocr.template_bank.cache_clear()


def test_ocr_template_bank_skips_unusable_font_paths(monkeypatch):
    monkeypatch.setattr(
        text_ocr,
        "_available_font_paths",
        lambda *a, **k: ("/nonexistent/broken.ttf", "/nonexistent/Font.ttc"),
    )
    text_ocr.template_bank.cache_clear()
    try:
        bank = text_ocr.template_bank()
        assert set(bank) == set(range(10))
        max_digit = Image.new("L", (72, 72), 248)
        draw = ImageDraw.Draw(max_digit)
        if path_exists(FONT_SANS):
            font = ImageFont.truetype(FONT_SANS, 40)
            draw.text((20, 12), "7", fill=15, font=font)
            prediction = text_ocr.recognize_digit(np.asarray(max_digit))
            assert 0 <= prediction.top_digit <= 9
    finally:
        text_ocr.template_bank.cache_clear()


def test_pickup_triplet_timing_and_implicit_measure_on_rosanna_layout(rosanna_pdf):
    image = layout.load_page_image(rosanna_pdf, page=1, dpi=150)
    page = layout.analyze_layout(image)
    system = page.systems[0]
    pickup_bar = system.bars[0]
    staff = system.staves[0]
    detections = []
    for fraction in (0.12, 0.42, 0.72):
        cx = pickup_bar.x0 + fraction * pickup_bar.width
        # X noteheads in the space above the top line (hi-hat position).
        cy = staff.top_y_at(cx) - 0.5 * staff.space
        detections.append(
            Detection(6, "notehead_x", 0.95, cx - 6, cy - 6, cx + 6, cy + 6)
        )

    result = assemble_page(
        page,
        detections,
        name="pickup-test",
        time_sig=(2, 2),
        detect_multi_rests=False,
        auto_pickup=True,
    )
    # 17 printed bars including the pickup; the pickup occupies measure 0 and
    # becomes a 1-beat implicit measure instead of a full 4-beat bar.
    assert result.chart.bars == 17
    assert result.score is not None and result.score.bars == 17
    assert result.score.pickup_beats == pytest.approx(1.0)
    assert result.rhythm_summary["pickup"]["detected"] is True
    assert result.rhythm_summary["pickup"]["triplet"] is True
    assert result.rhythm_summary["pickup"]["final_bar"] == 0
    assert result.rhythm_summary["pickup"]["implicit_measure"] is True

    pickup_events = [e for e in result.events if e.bar == 0]
    assert len(pickup_events) == 3
    assert sorted(e.beat_offset for e in pickup_events) == pytest.approx(
        [0.0, 1.0 / 3.0, 2.0 / 3.0], abs=1e-6
    )
    assert all(e.duration_beats == pytest.approx(1.0 / 3.0, abs=1e-6) for e in pickup_events)
    records = [r for r in result.event_records if r["bar"] == 0]
    assert all(r["printed_bar"] == 0 for r in records)
    assert all(r["tuplet_group"] is not None for r in records)
    assert {r["tuplet_position"] for r in records} == {"start", "middle", "stop"}
    assert {r["duration_beats"] for r in records} == {round(1.0 / 3.0, 6)}
    score_pickup = [e for e in result.score.events if e.bar == 0]
    assert len(score_pickup) == 3
    assert all(e.tuplet is not None for e in score_pickup)

    xml = render_musicxml(result.score)
    assert notation.validate_musicxml(xml) == []
    root = ET.fromstring(xml)
    measures = root.findall(".//part/measure")
    assert len(measures) == 17
    first = measures[0]
    assert first.attrib["number"] == "0"
    assert first.attrib["implicit"] == "yes"
    assert first.find("attributes/time/beats").text == "2"
    assert [m.attrib["number"] for m in measures[1:]] == [
        str(i) for i in range(1, 17)
    ]
    # Pickup notes use triplet time-modification in MusicXML.
    divisions = int(first.findtext("attributes/divisions"))
    first_durations = [
        int(n.findtext("duration")) for n in first.findall("note")
        if n.find("chord") is None
    ]
    # Three triplet eighths filling the 1-beat pickup (1/3 beat each).
    assert divisions % 3 == 0
    assert first_durations and set(first_durations) == {divisions // 3}
    assert sum(first_durations) == divisions
    assert len(first.findall(".//time-modification")) >= 1


def test_pickup_beats_estimated_from_width_ratio_and_snapped():
    def fake_layout(first_width, reference=800.0, space=5.0):
        first = SimpleNamespace(bar_index=0, width=first_width)
        other = SimpleNamespace(bar_index=1, width=reference)
        system = SimpleNamespace(bars=[first, other], space=space)
        return SimpleNamespace(systems=[system])

    # 1/8 of a 4-beat bar -> 0.5 beat; 3/8 -> 1.5; 1/2 -> 2; 3 of 6 -> 3.
    assert auto_symbols.detect_pickup_bar(
        fake_layout(100.0), bar_beats=4.0
    ).beats == pytest.approx(0.5)
    assert auto_symbols.detect_pickup_bar(
        fake_layout(300.0), bar_beats=4.0
    ).beats == pytest.approx(1.5)
    assert auto_symbols.detect_pickup_bar(
        fake_layout(400.0), bar_beats=4.0
    ).beats == pytest.approx(2.0)
    assert auto_symbols.detect_pickup_bar(
        fake_layout(400.0), bar_beats=6.0
    ).beats == pytest.approx(3.0)
    # Explicit beats still win, and a full-width bar is not a pickup.
    assert auto_symbols.detect_pickup_bar(
        fake_layout(100.0), beats=1.25, bar_beats=4.0
    ).beats == pytest.approx(1.25)
    assert not auto_symbols.detect_pickup_bar(
        fake_layout(700.0), bar_beats=4.0
    ).detected


@pytest.mark.parametrize(
    ("fractions", "expected_offsets", "expected_durations", "expected_type"),
    [
        (
            (0.20, 0.70),
            [0.0, 0.5],
            [0.5, 0.5],
            "eighth",
        ),
        (
            (0.10, 0.35, 0.59, 0.83),
            [0.0, 0.25, 0.5, 0.75],
            [0.25, 0.25, 0.25, 0.25],
            "16th",
        ),
    ],
)
def test_generalized_pickup_maps_other_onset_counts(
    rosanna_pdf,
    fractions,
    expected_offsets,
    expected_durations,
    expected_type,
):
    image = layout.load_page_image(rosanna_pdf, page=1, dpi=150)
    page = layout.analyze_layout(image)
    system = page.systems[0]
    pickup_bar = system.bars[0]
    staff = system.staves[0]
    detections = []
    for fraction in fractions:
        cx = pickup_bar.x0 + fraction * pickup_bar.width
        cy = staff.top_y_at(cx) - 0.5 * staff.space
        detections.append(
            Detection(6, "notehead_x", 0.95, cx - 6, cy - 6, cx + 6, cy + 6)
        )
    result = assemble_page(
        page,
        detections,
        name="pickup-generalized",
        time_sig=(2, 2),
        detect_multi_rests=False,
        auto_pickup=True,
    )
    pickup_events = sorted(
        (e for e in result.events if e.bar == 0),
        key=lambda e: e.beat_offset,
    )
    assert len(pickup_events) == len(expected_offsets)
    assert [e.beat_offset for e in pickup_events] == pytest.approx(
        expected_offsets, abs=1e-6
    )
    assert [e.duration_beats for e in pickup_events] == pytest.approx(
        expected_durations, abs=1e-6
    )
    assert result.score.pickup_beats == pytest.approx(1.0)
    assert result.rhythm_summary["pickup"]["detected"] is True
    assert result.rhythm_summary["pickup"]["triplet"] is False
    records = [r for r in result.event_records if r["bar"] == 0]
    assert {r["note_type"] for r in records} == {expected_type}
    xml = render_musicxml(result.score)
    assert notation.validate_musicxml(xml) == []
    root = ET.fromstring(xml)
    first = root.findall(".//part/measure")[0]
    assert first.attrib["number"] == "0"
    assert first.attrib["implicit"] == "yes"
    divisions = int(first.findtext("attributes/divisions"))
    durations = [
        int(n.findtext("duration"))
        for n in first.findall("note")
        if n.find("chord") is None
    ]
    assert sum(durations) == divisions


def test_generalized_pickup_non_unit_duration_three_even_notes(rosanna_pdf):
    from dataclasses import replace

    image = layout.load_page_image(rosanna_pdf, page=1, dpi=150)
    page = layout.analyze_layout(image)
    other_widths = [
        bar.width for bar in page.bars if bar.bar_index != 0
    ]
    median_width = float(np.median(other_widths))
    system = page.systems[0]
    first_bar = system.bars[0]
    # Width ratio 0.375 in 4-beat bars snaps to a 1.5-beat pickup.
    new_first = replace(
        first_bar, x1=first_bar.x0 + 0.375 * median_width
    )
    new_bars = (new_first,) + tuple(system.bars[1:])
    new_system = replace(system, bars=new_bars)
    page = replace(page, systems=(new_system,) + tuple(page.systems[1:]))
    staff = new_system.staves[0]
    detections = []
    for fraction in (0.2, 0.5, 0.8):
        cx = new_first.x0 + fraction * new_first.width
        cy = staff.top_y_at(cx) - 0.5 * staff.space
        detections.append(
            Detection(6, "notehead_x", 0.95, cx - 6, cy - 6, cx + 6, cy + 6)
        )
    result = assemble_page(
        page,
        detections,
        name="pickup-1.5",
        time_sig=(2, 2),
        detect_multi_rests=False,
        auto_pickup=True,
    )
    pickup_events = sorted(
        (e for e in result.events if e.bar == 0),
        key=lambda e: e.beat_offset,
    )
    assert result.score.pickup_beats == pytest.approx(1.5)
    assert [e.beat_offset for e in pickup_events] == pytest.approx(
        [0.0, 0.5, 1.0], abs=1e-6
    )
    assert [e.duration_beats for e in pickup_events] == pytest.approx(
        [0.5, 0.5, 0.5], abs=1e-6
    )
    assert result.rhythm_summary["pickup"]["triplet"] is False
    xml = render_musicxml(result.score)
    assert notation.validate_musicxml(xml) == []
    root = ET.fromstring(xml)
    first = root.findall(".//part/measure")[0]
    assert first.attrib["implicit"] == "yes"
    divisions = int(first.findtext("attributes/divisions"))
    first_durations = [
        int(n.findtext("duration"))
        for n in first.findall("note")
        if n.find("chord") is None
    ]
    assert sum(first_durations) == int(round(1.5 * divisions))
