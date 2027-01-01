"""End-to-end model tests on synthetic strips, CLI and the sample scan."""

from __future__ import annotations

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from omr import layout as layout_mod
from omr.drum_omr_synth import render_strip
from omr.scan_page import run_scan

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("seed", [1, 4])
def test_synthetic_strip_end_to_end_with_model(model_path, tmp_path, seed):
    image, _labels = render_strip(seed)
    input_path = tmp_path / f"synth_{seed}.png"
    image.save(input_path)
    out_dir = tmp_path / f"out_{seed}"
    result = run_scan(
        input_path,
        model_path=model_path,
        out_dir=out_dir,
        name=f"synth-{seed}",
        time_sig=(4, 4),
        conf=0.25,
    )
    assert len(result["layout"].systems) >= 1
    assert len(result["layout"].bars) >= 1
    assert len(result["detections"]) > 0
    note_counts = {
        name: count
        for name, count in result["counts"].items()
        if name.startswith("notehead_")
    }
    assert note_counts, result["counts"]
    assert sum(note_counts.values()) > 0
    assert result["assembly"].counts["events"] > 0

    musicxml = Path(result["musicxml_path"])
    assert musicxml.is_file()
    xml_text = musicxml.read_text(encoding="utf-8")
    root = ET.fromstring(xml_text)
    assert root.tag == "score-partwise"
    assert len(root.findall(".//measure")) >= 1
    assert Path(result["chart_json_path"]).is_file()
    chart_data = json.loads(Path(result["chart_json_path"]).read_text(encoding="utf-8"))
    assert chart_data["events"]
    assert Path(result["detections_json_path"]).is_file()
    det_data = json.loads(
        Path(result["detections_json_path"]).read_text(encoding="utf-8")
    )
    assert det_data["detections"]
    debug_path = Path(result["debug_path"])
    assert debug_path.is_file() and debug_path.stat().st_size > 1000
    review_path = Path(result["review_html_path"])
    assert review_path.is_file()
    review_html = review_path.read_text(encoding="utf-8")
    assert "data:image/jpeg;base64," in review_html
    assert 'id="measures"' in review_html
    assert "http://" not in review_html and "https://" not in review_html


def test_cli_smoke_to_temp_dir(model_path, tmp_path):
    image, _ = render_strip(1)
    input_path = tmp_path / "strip.png"
    image.save(input_path)
    out_dir = tmp_path / "cli_out"
    cmd = [
        sys.executable,
        "-m",
        "omr.scan_page",
        str(input_path),
        "--model",
        str(model_path),
        "--out",
        str(out_dir),
        "--name",
        "CLI Smoke",
        "--time-sig",
        "4/4",
        "--conf",
        "0.25",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert "OMR scan complete" in proc.stdout
    assert "systems:" in proc.stdout
    assert (out_dir / "chart.json").is_file()
    assert (out_dir / "detections.json").is_file()
    assert (out_dir / "debug.png").is_file()
    musicxml_files = list(out_dir.glob("*.musicxml"))
    assert len(musicxml_files) == 1
    root = ET.fromstring(musicxml_files[0].read_text(encoding="utf-8"))
    assert root.tag == "score-partwise"
    review_files = list(out_dir.glob("*-review.html"))
    assert len(review_files) == 1
    assert "data:image/jpeg;base64," in review_files[0].read_text(
        encoding="utf-8"
    )
    assert "review html:" in proc.stdout


def test_real_rosanna_pdf_smoke(model_path, rosanna_pdf, tmp_path, capsys):
    out_dir = tmp_path / "rosanna"
    result = run_scan(
        rosanna_pdf,
        model_path=model_path,
        out_dir=out_dir,
        name="Rosanna Drum Intro",
        book="Rosanna",
        page=1,
        time_sig="auto",
        conf=0.25,
    )
    page = result["layout"]
    # The sample page visibly contains six systems (including two multi-rest
    # systems); local per-system skew must recover all of them.
    assert len(page.systems) == 6
    assert 15 <= len(page.bars) <= 20
    for system in page.systems:
        for bar in system.bars:
            assert bar.width > system.space * 8.0
    # Auto time-signature OCR reads the printed 2/2 on the opening system.
    ts_info = result["time_signature"]
    assert ts_info["mode"] == "auto"
    assert ts_info["detected"] is True
    assert ts_info["time_sig"] == "2/2"
    assert ts_info["confidence"] >= 0.45
    assert result["assembly"].chart.time_sig_num == 2
    assert result["assembly"].chart.time_sig_den == 2

    rhythm = result["rhythm_summary"]
    # 17 printed bars (pickup + 16 printed measures); six printed bars are
    # 2-measure rests and expand by +1 each => 23 measure elements in total:
    # implicit pickup measure 0 + 22 numbered measures.
    assert rhythm["printed_bars"] == 17
    assert rhythm["expanded_bars"] == 23
    assert result["assembly"].chart.bars == 23
    assert result["assembly"].score is not None
    assert result["assembly"].score.bars == 23
    assert rhythm["printed_empty_bars"] == [7, 10, 11, 12, 13, 14]
    assert rhythm["empty_bars"] == [7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
    assert rhythm["full_bar_rest_bars"] == rhythm["empty_bars"]
    assert result["assembly"].score.rests and all(
        rest.whole_measure for rest in result["assembly"].score.rests
    )
    assert len(result["assembly"].score.rests) == 12

    multi_rests = rhythm["multi_rest_bars"]
    assert [item["printed_bar"] for item in multi_rests] == [7, 10, 11, 12, 13, 14]
    assert all(item["count"] == 2 for item in multi_rests)
    assert [item["final_bars"] for item in multi_rests] == [
        [7, 8],
        [11, 12],
        [13, 14],
        [15, 16],
        [17, 18],
        [19, 20],
    ]
    printed_to_final = rhythm["printed_to_final_bar"]
    assert printed_to_final["8"] == 9
    assert printed_to_final["9"] == 10
    assert printed_to_final["15"] == 21
    assert printed_to_final["16"] == 22

    events_per_bar = rhythm["events_per_bar"]
    assert len(events_per_bar) == 23
    for empty_bar in rhythm["empty_bars"]:
        assert events_per_bar[str(empty_bar)] == 0
    assert sum(events_per_bar.values()) == len(result["assembly"].events)
    for record in result["assembly"].event_records:
        assert record["bar"] == printed_to_final[str(record["printed_bar"])]
        assert record["bar"] < result["assembly"].chart.bars
    assert {event.bar for event in result["assembly"].events} == {
        event.bar for event in result["assembly"].chart.events
    }
    assert {event.bar for event in result["assembly"].score.events} == {
        event.bar for event in result["assembly"].events
    }

    pickup = rhythm["pickup"]
    assert pickup["detected"] is True
    assert pickup["printed_bar"] == 0
    assert pickup["final_bar"] == 0
    assert pickup["beats"] == pytest.approx(1.0)
    assert pickup["triplet"] is True
    pickup_events = [
        event for event in result["assembly"].score.events if event.bar == 0
    ]
    assert pickup_events
    assert sorted({round(e.beat_offset, 6) for e in pickup_events}) == pytest.approx(
        [0.0, round(1.0 / 3.0, 6), round(2.0 / 3.0, 6)], abs=1e-5
    )
    assert all(
        e.duration_beats == pytest.approx(1.0 / 3.0, abs=1e-5)
        for e in pickup_events
    )
    assert all(e.tuplet is not None for e in pickup_events)
    assert any(e.bar == 22 for e in result["assembly"].events)

    note_counts = {
        name: count
        for name, count in result["counts"].items()
        if name.startswith("notehead_")
    }
    assert sum(note_counts.values()) > 0, result["counts"]

    musicxml_files = list(out_dir.glob("*.musicxml"))
    assert len(musicxml_files) == 1
    xml_text = musicxml_files[0].read_text(encoding="utf-8")
    root = ET.fromstring(xml_text)
    assert root.tag == "score-partwise"
    measures = root.findall(".//part/measure")
    assert len(measures) == 23
    assert measures[0].attrib["number"] == "0"
    assert measures[0].attrib["implicit"] == "yes"
    assert [m.attrib["number"] for m in measures[1:]] == [
        str(i) for i in range(1, 23)
    ]
    full_bar_rests = root.findall(".//part/measure/note/rest[@measure='yes']")
    assert len(full_bar_rests) == 12
    chart_data = json.loads((out_dir / "chart.json").read_text(encoding="utf-8"))
    assert chart_data["time_sig_num"] == 2
    assert chart_data["time_sig_den"] == 2
    assert chart_data["bars"] == 23
    score_data = json.loads((out_dir / "score.json").read_text(encoding="utf-8"))
    assert score_data["score"]["bars"] == 23
    assert score_data["score"]["pickup_beats"] == pytest.approx(1.0)
    assert score_data["musicxml_validation"]["valid"] is True
    det_data = json.loads((out_dir / "detections.json").read_text(encoding="utf-8"))
    assert det_data["time_signature"]["detected"] is True
    assert len(det_data["rhythm_summary"]["multi_rest_bars"]) == 6
    # Geometric repeat classification: forward signs at printed bars 5 and 8
    # (final measures 5 and 9), backward at printed bar 7 (measure 7); the
    # final double barline has no repeat dots so it falls back to the
    # backward heuristic with a warning (measure 22).  Two intra-bar false
    # positive repeat detections remain and are ignored with warnings; the
    # third bar-16 repeat box enclosed an open hi-hat glyph and was recovered
    # as a notehead_circle_x before repeat classification.
    repeat_marks = {
        (mark["bar"], mark["direction"])
        for mark in rhythm["repeat_markers"]
    }
    assert repeat_marks == {
        (5, "forward"),
        (7, "backward"),
        (9, "forward"),
        (22, "backward"),
    }
    classifications = rhythm["repeat_classifications"]
    assert len(classifications) == 4
    ignored = [
        w for w in result["assembly"].warnings
        if "ignored intra-bar repeat_barline" in w
    ]
    assert len(ignored) == 2
    assert any(
        "could not be classified geometrically" in w
        for w in result["assembly"].warnings
    )
    recovery = result["notehead_recovery"]
    assert recovery["recovered_count"] == 5
    assert recovery["reclassified_count"] == 0
    assert recovery["seedless_recovered_count"] == 3
    assert recovery["recovered_by_source"] == {
        "geometric_open_hat_recovery": 2,
        "geometric_open_hat_seedless": 3,
    }
    assert all(
        item["source"]
        in {"geometric_open_hat_recovery", "geometric_open_hat_seedless"}
        for item in recovery["recovered"]
    )
    assert result["counts"]["notehead_circle_x"] == 5
    bar22 = [e for e in result["assembly"].events if e.bar == 22]
    assert sum(e.target_pad == "hihat_open_bow" for e in bar22) == 2
    assert sum(e.target_pad == "snare_head" for e in bar22) == 5
    assert sum(e.target_pad == "hihat_closed_bow" for e in bar22) == 3
    assert sum(e.target_pad == "kick" for e in bar22) == 1
    bar22_open = sorted(
        (e.beat_offset, e.duration_beats)
        for e in bar22
        if e.target_pad == "hihat_open_bow"
    )
    assert [beat for beat, _duration in bar22_open] == pytest.approx(
        [2.0, 3.0], abs=1e-5
    )
    assert [duration for _beat, duration in bar22_open] == pytest.approx(
        [1.0, 1.0], abs=1e-5
    )
    # Seedless pixel scan recovers the three additional printed open hats at
    # the starts of printed bars 1, 5 and 8 (final measures 1, 5 and 9).
    for measure in (1, 5, 9):
        assert sum(
            e.bar == measure and e.target_pad == "hihat_open_bow"
            for e in result["assembly"].events
        ) == 1
    # Non-note cleanup reduced noisy beams/stems without changing events.
    cleanup_report = result["non_note_cleanup"]
    assert cleanup_report["before"] == {"beam": 372, "stem": 93}
    assert cleanup_report["after"] == {"beam": 302, "stem": 88}
    assert cleanup_report["after"]["beam"] < cleanup_report["before"]["beam"]
    assert cleanup_report["after"]["stem"] < cleanup_report["before"]["stem"]
    assert result["counts"]["beam"] == cleanup_report["after"]["beam"]
    assert result["counts"]["stem"] == cleanup_report["after"]["stem"]
    # Cross-platform confidence stabilization: the dead-band around --conf
    # drops the ambiguous 0.25202 hi-hat in printed bar 9 (bar 9 has 16
    # unstabilized events, 15 stabilized).  Exact deterministic structure on
    # the bundled Rosanna page:
    assert len(result["assembly"].events) == 141
    assert events_per_bar == {
        "0": 4,
        "1": 14,
        "2": 13,
        "3": 12,
        "4": 14,
        "5": 16,
        "6": 14,
        "7": 0,
        "8": 0,
        "9": 15,
        "10": 13,
        "11": 0,
        "12": 0,
        "13": 0,
        "14": 0,
        "15": 0,
        "16": 0,
        "17": 0,
        "18": 0,
        "19": 0,
        "20": 0,
        "21": 15,
        "22": 11,
    }
    assert len(result["detections"]) == 649
    assert result["counts"] == {
        "accent": 1,
        "barline": 1,
        "beam": 302,
        "notehead_circle_x": 5,
        "notehead_normal_filled": 184,
        "notehead_normal_open": 5,
        "notehead_x": 56,
        "repeat_barline": 4,
        "stem": 88,
        "time_sig_digit": 3,
    }
    stabilization = det_data["confidence_stabilization"]
    assert det_data["conf_deadband"] == pytest.approx(0.005)
    assert stabilization["deadband"] == pytest.approx(0.005)
    assert stabilization["dropped_above_threshold"] == 10
    assert stabilization["below_threshold_in_band"] == 13
    assert stabilization["rejected_borderline"] == 23
    assert stabilization["rejected_by_class"]["notehead_x"] == 2
    dropped = stabilization["dropped_items"]
    assert len(dropped) == 10
    note_dropped = [d for d in dropped if d["class_name"] == "notehead_x"]
    assert len(note_dropped) == 1
    assert note_dropped[0]["confidence"] == pytest.approx(0.25202, abs=1e-5)
    assert note_dropped[0]["reason"] == "within_deadband_above_threshold"
    assert any("confidence dead-band" in w for w in result["assembly"].warnings)
    # Default accent handling must not create false accents on this page.
    assert rhythm["accent_matching"]["matched_onsets"] == 0
    assert not any(record.get("accent") for record in result["assembly"].event_records)
    assert (out_dir / "debug.png").is_file()
    review_path = Path(result["review_html_path"])
    assert review_path.is_file()
    review_html = review_path.read_text(encoding="utf-8")
    assert "data:image/jpeg;base64," in review_html
    assert "data:image/png;base64," in review_html
    assert "2/2" in review_html
    assert 'id="multi-rests"' in review_html
    assert "http://" not in review_html and "https://" not in review_html

    with capsys.disabled():
        print(
            "\nRosanna smoke counts:",
            {
                "systems": len(page.systems),
                "printed_bars": len(page.bars),
                "expanded_bars": result["assembly"].chart.bars,
                "detections": len(result["detections"]),
                "noteheads": sum(note_counts.values()),
                "events": len(result["assembly"].events),
                "time_sig": ts_info["time_sig"],
                "class_counts": result["counts"],
            },
        )
