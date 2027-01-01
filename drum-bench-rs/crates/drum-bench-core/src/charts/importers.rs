//! Unified chart-file importer and common import result.
//!
//! Dispatches by file suffix to the sibling parsers (MusicXML/MXL, MIDI, ABC
//! and ASCII tab), applies explicit metadata overrides, optionally slices a
//! 1-based inclusive bar range and wraps parse errors with the source path.

use crate::charts::abc::parse_abc_chart_with_options;
use crate::charts::ascii_tab::{parse_ascii_chart_with_options, AsciiChartOptions};
use crate::charts::compile::slice_chart;
use crate::charts::midi_chart::parse_midi_chart_with_options;
use crate::charts::model::Chart;
use crate::charts::musicxml::parse_musicxml_chart;
use crate::models::KitProfile;
use std::fs;
use std::path::{Path, PathBuf};

/// Suffixes accepted by [`import_chart_file`], in documentation order.
pub const SUPPORTED_IMPORT_SUFFIXES: &[&str] = &[
    ".musicxml", ".xml", ".mxl", ".mid", ".midi", ".abc", ".txt", ".tab",
];

const MUSICXML_SUFFIXES: &[&str] = &[".musicxml", ".xml", ".mxl"];
const MIDI_SUFFIXES: &[&str] = &[".mid", ".midi"];
const ABC_SUFFIXES: &[&str] = &[".abc"];
const ASCII_SUFFIXES: &[&str] = &[".txt", ".tab"];

/// Parsed chart plus any non-fatal warnings and the detected format.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportResult {
    pub chart: Chart,
    pub warnings: Vec<String>,
    pub source_format: String,
}

/// Explicit metadata overrides and import options.
///
/// Empty strings (and `None` for `page`, `part`, `start_bar`, `end_bar`) keep
/// the value parsed from the file. `tags` overrides only when non-empty. When
/// only `start_bar` is given the slice runs to the chart's last bar; when only
/// `end_bar` is given it starts at bar 1.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImportOptions {
    pub name: String,
    pub description: String,
    pub book: String,
    pub page: Option<i32>,
    pub tags: Vec<String>,
    pub notes: String,
    /// MusicXML part selector: id, 1-based index or id/name substring.
    pub part: Option<String>,
    /// First bar to keep (1-based inclusive).
    pub start_bar: Option<i32>,
    /// Last bar to keep (1-based inclusive).
    pub end_bar: Option<i32>,
}

fn expand_tilde(path: &Path) -> PathBuf {
    if let Ok(rest) = path.strip_prefix("~") {
        if let Ok(home) = std::env::var("HOME") {
            return Path::new(&home).join(rest);
        }
    }
    path.to_path_buf()
}

fn suffix_of(path: &Path) -> String {
    match path.extension().and_then(|ext| ext.to_str()) {
        Some(ext) => format!(".{}", ext.to_lowercase()),
        None => String::new(),
    }
}

fn file_stem(path: &Path) -> String {
    path.file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("")
        .to_string()
}

fn wrap_parse_error(source_path: &str, error: String) -> String {
    if error.contains(source_path) {
        error
    } else {
        format!("failed to import {source_path}: {error}")
    }
}

/// Import a chart file, detecting the format from its suffix.
///
/// # Errors
///
/// Returns a clear error when the path does not exist or is not a file, when
/// the suffix is unsupported, when parsing fails, or when the metadata/bar
/// overrides are invalid. Parse errors include the source path.
pub fn import_chart_file(
    path: impl AsRef<Path>,
    profile: &KitProfile,
    options: &ImportOptions,
) -> Result<ImportResult, String> {
    let source = expand_tilde(path.as_ref());
    if !source.exists() {
        return Err(format!("chart file not found: {}", source.display()));
    }
    if !source.is_file() {
        return Err(format!("chart path is not a file: {}", source.display()));
    }

    let suffix = suffix_of(&source);
    if !SUPPORTED_IMPORT_SUFFIXES.contains(&suffix.as_str()) {
        let supported = SUPPORTED_IMPORT_SUFFIXES.join(", ");
        return Err(format!(
            "unsupported chart file suffix '{suffix}' for {}; supported suffixes: {supported}",
            source.display()
        ));
    }

    let source_path = source.to_string_lossy().into_owned();
    let explicit_name = options.name.trim().to_string();
    let default_name = file_stem(&source);

    let (mut chart, warnings, source_format) = (|| -> Result<(Chart, Vec<String>, String), String> {
        if MUSICXML_SUFFIXES.contains(&suffix.as_str()) {
            let (chart, warnings) = parse_musicxml_chart(
                &source,
                profile,
                &explicit_name,
                options.part.as_deref(),
            )?;
            Ok((chart, warnings, "musicxml".to_string()))
        } else if MIDI_SUFFIXES.contains(&suffix.as_str()) {
            let (chart, warnings) = parse_midi_chart_with_options(
                &source,
                profile,
                Some(explicit_name.as_str()),
                Some(default_name.as_str()),
                Some(source_path.as_str()),
            )?;
            Ok((chart, warnings, "midi".to_string()))
        } else if ABC_SUFFIXES.contains(&suffix.as_str()) {
            let text = fs::read_to_string(&source).map_err(|error| {
                format!("failed to read chart file {}: {error}", source.display())
            })?;
            let (chart, warnings) = parse_abc_chart_with_options(
                &text,
                profile,
                Some(explicit_name.as_str()),
                Some(default_name.as_str()),
                Some(source_path.as_str()),
            )?;
            Ok((chart, warnings, "abc".to_string()))
        } else if ASCII_SUFFIXES.contains(&suffix.as_str()) {
            let text = fs::read_to_string(&source).map_err(|error| {
                format!("failed to read chart file {}: {error}", source.display())
            })?;
            let ascii_name = if !explicit_name.is_empty() {
                explicit_name.clone()
            } else {
                default_name.clone()
            };
            let ascii_options = AsciiChartOptions {
                name: ascii_name,
                source_path: Some(source_path.clone()),
                ..AsciiChartOptions::default()
            };
            let chart = parse_ascii_chart_with_options(&text, &ascii_options)?;
            Ok((chart, Vec::new(), "ascii".to_string()))
        } else {
            unreachable!("suffix was checked against SUPPORTED_IMPORT_SUFFIXES");
        }
    })()
    .map_err(|error| wrap_parse_error(&source_path, error))?;

    chart.source_path = Some(source_path.clone());
    if !explicit_name.is_empty() {
        chart.name = explicit_name;
    }
    if !options.book.is_empty() {
        chart.book = options.book.clone();
    }
    if let Some(page) = options.page {
        chart.page = Some(page);
    }
    if !options.description.is_empty() {
        chart.description = options.description.clone();
    }
    if !options.tags.is_empty() {
        chart.tags = options.tags.clone();
    }
    if !options.notes.is_empty() {
        chart.notes = options.notes.clone();
    }

    if options.start_bar.is_some() || options.end_bar.is_some() {
        let start = options.start_bar.unwrap_or(1);
        chart = slice_chart(&chart, start, options.end_bar, None)
            .map_err(|error| wrap_parse_error(&source_path, error))?;
    }
    chart
        .validate()
        .map_err(|error| wrap_parse_error(&source_path, error))?;

    Ok(ImportResult {
        chart,
        warnings,
        source_format,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::charts::abc::emit_abc_chart;
    use crate::charts::midi_chart::emit_midi_chart;
    use crate::charts::musicxml::emit_musicxml;
    use crate::profiles::load_builtin_profile;
    use std::io::Write;

    const TWO_BAR_TAB: &str = "NAME: Header Name
M: 4/4
BPM: 100
SUB: 4
BOOK: Header Book
PAGE: 3
HH|x-x-x-x-x-x-x-x-|x-x-x-x-x-x-x-x-|
SD|----o-------o---|----o-------o---|
BD|o-------o-------|o-------o-------|
";

    fn profile() -> KitProfile {
        load_builtin_profile("roland_default").unwrap()
    }

    fn sample_chart() -> Chart {
        crate::charts::ascii_tab::parse_ascii_chart(TWO_BAR_TAB).unwrap()
    }

    #[test]
    fn ascii_dispatch_metadata_and_slicing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("file-stem.txt");
        fs::write(&path, TWO_BAR_TAB).unwrap();

        let result = import_chart_file(&path, &profile(), &ImportOptions::default()).unwrap();
        assert_eq!(result.source_format, "ascii");
        assert!(result.warnings.is_empty());
        assert_eq!(result.chart.name, "file-stem");
        assert_eq!(result.chart.source, "ascii");
        assert_eq!(
            result.chart.source_path.as_deref(),
            Some(path.to_str().unwrap())
        );
        assert_eq!(result.chart.book, "Header Book");
        assert_eq!(result.chart.page, Some(3));
        assert_eq!(result.chart.bars, 2);
        assert_eq!(result.chart.events.len(), 24);

        let options = ImportOptions {
            name: "Custom".to_string(),
            book: "Custom Book".to_string(),
            page: Some(9),
            description: "Desc".to_string(),
            tags: vec!["rock".to_string(), "hard".to_string()],
            notes: "Practice slow".to_string(),
            start_bar: Some(2),
            end_bar: Some(2),
            ..ImportOptions::default()
        };
        let overridden = import_chart_file(&path, &profile(), &options).unwrap();
        let chart = overridden.chart;
        assert_eq!(chart.name, "Custom");
        assert_eq!(chart.book, "Custom Book");
        assert_eq!(chart.page, Some(9));
        assert_eq!(chart.description, "Desc");
        assert_eq!(chart.tags, vec!["rock".to_string(), "hard".to_string()]);
        assert_eq!(chart.notes, "Practice slow");
        assert_eq!(chart.bars, 1);
        assert_eq!(chart.events.len(), 12);
        assert!(chart.events.iter().all(|event| event.bar == 0));
        assert_eq!(
            chart.source_path.as_deref(),
            Some(path.to_str().unwrap())
        );

        let first_bar = import_chart_file(
            &path,
            &profile(),
            &ImportOptions {
                end_bar: Some(1),
                ..ImportOptions::default()
            },
        )
        .unwrap();
        assert_eq!(first_bar.chart.bars, 1);
        assert_eq!(first_bar.chart.events.len(), 12);
        assert!(first_bar.chart.events.iter().all(|event| event.bar == 0));

        let tab_path = dir.path().join("other.tab");
        fs::write(
            &tab_path,
            "M: 4/4\nSUB: 4\nHH|x-x-x-x-x-x-x-x-|\n",
        )
        .unwrap();
        let tab_result = import_chart_file(
            &tab_path,
            &profile(),
            &ImportOptions {
                name: "Tab".to_string(),
                ..ImportOptions::default()
            },
        )
        .unwrap();
        assert_eq!(tab_result.source_format, "ascii");
        assert_eq!(tab_result.chart.name, "Tab");
    }

    #[test]
    fn dispatch_musicxml_mxl_midi_and_abc() {
        let dir = tempfile::tempdir().unwrap();
        let profile = profile();
        let chart = sample_chart();

        let xml = emit_musicxml(&chart).unwrap();
        let xml_path = dir.path().join("song.musicxml");
        fs::write(&xml_path, &xml).unwrap();
        let xml_result = import_chart_file(
            &xml_path,
            &profile,
            &ImportOptions {
                name: "Imported XML".to_string(),
                tags: vec!["a".to_string(), "b".to_string()],
                part: Some("1".to_string()),
                ..ImportOptions::default()
            },
        )
        .unwrap();
        assert_eq!(xml_result.source_format, "musicxml");
        assert_eq!(xml_result.chart.name, "Imported XML");
        assert_eq!(xml_result.chart.tags, vec!["a".to_string(), "b".to_string()]);
        assert_eq!(
            xml_result.chart.source_path.as_deref(),
            Some(xml_path.to_str().unwrap())
        );
        assert_eq!(xml_result.chart.bars, 2);
        assert_eq!(xml_result.chart.events.len(), 24);

        let xml_suffix_path = dir.path().join("song.xml");
        fs::write(&xml_suffix_path, &xml).unwrap();
        let xml_suffix = import_chart_file(&xml_suffix_path, &profile, &ImportOptions::default())
            .unwrap();
        assert_eq!(xml_suffix.source_format, "musicxml");

        let mxl_path = dir.path().join("song.mxl");
        {
            let file = fs::File::create(&mxl_path).unwrap();
            let mut archive = zip::ZipWriter::new(file);
            archive
                .start_file("main.xml", zip::write::SimpleFileOptions::default())
                .unwrap();
            archive.write_all(xml.as_bytes()).unwrap();
            archive.finish().unwrap();
        }
        let mxl_result = import_chart_file(&mxl_path, &profile, &ImportOptions::default()).unwrap();
        assert_eq!(mxl_result.source_format, "musicxml");
        assert_eq!(mxl_result.chart.bars, 2);

        let midi_data = emit_midi_chart(&chart).unwrap();
        let midi_path = dir.path().join("song.mid");
        fs::write(&midi_path, &midi_data).unwrap();
        let midi_result = import_chart_file(&midi_path, &profile, &ImportOptions::default()).unwrap();
        assert_eq!(midi_result.source_format, "midi");
        assert_eq!(
            midi_result.chart.source_path.as_deref(),
            Some(midi_path.to_str().unwrap())
        );
        assert!(!midi_result.chart.events.is_empty());
        assert_eq!(midi_result.chart.bars, 2);

        let mut unnamed = chart.clone();
        unnamed.name.clear();
        let unnamed_data = emit_midi_chart(&unnamed).unwrap();
        let midi_named_path = dir.path().join("stem-name.midi");
        fs::write(&midi_named_path, &unnamed_data).unwrap();
        let named_result =
            import_chart_file(&midi_named_path, &profile, &ImportOptions::default()).unwrap();
        assert_eq!(named_result.chart.name, "stem-name");

        let abc_text = emit_abc_chart(&chart).unwrap();
        let abc_path = dir.path().join("song.abc");
        fs::write(&abc_path, &abc_text).unwrap();
        let abc_result = import_chart_file(
            &abc_path,
            &profile,
            &ImportOptions {
                description: "An ABC chart".to_string(),
                ..ImportOptions::default()
            },
        )
        .unwrap();
        assert_eq!(abc_result.source_format, "abc");
        assert_eq!(abc_result.chart.description, "An ABC chart");
        assert_eq!(
            abc_result.chart.source_path.as_deref(),
            Some(abc_path.to_str().unwrap())
        );
        assert_eq!(abc_result.chart.name, chart.name);

        let header_abc = dir.path().join("titled.abc");
        fs::write(&header_abc, "T:ABC File\nM:4/4\nL:1/8\ng c |\n").unwrap();
        let header_result =
            import_chart_file(&header_abc, &profile, &ImportOptions::default()).unwrap();
        assert_eq!(header_result.source_format, "abc");
        assert_eq!(header_result.chart.name, "ABC File");
    }

    #[test]
    fn import_errors_are_clear_and_include_path() {
        let dir = tempfile::tempdir().unwrap();
        let profile = profile();

        let missing = dir.path().join("missing.abc");
        let error = import_chart_file(&missing, &profile, &ImportOptions::default()).unwrap_err();
        assert!(error.contains("chart file not found"));
        assert!(error.contains(missing.to_str().unwrap()));

        let folder = dir.path().join("folder");
        fs::create_dir(&folder).unwrap();
        let error = import_chart_file(&folder, &profile, &ImportOptions::default()).unwrap_err();
        assert!(error.contains("not a file"));
        assert!(error.contains(folder.to_str().unwrap()));

        let unsupported = dir.path().join("chart.foo");
        fs::write(&unsupported, "x").unwrap();
        let error = import_chart_file(&unsupported, &profile, &ImportOptions::default()).unwrap_err();
        assert!(error.contains("unsupported chart file suffix"));
        assert!(error.contains(unsupported.to_str().unwrap()));
        for suffix in [".abc", ".midi", ".mxl", ".musicxml"] {
            assert!(error.contains(suffix), "missing {suffix} in {error}");
        }

        let bad_xml = dir.path().join("bad.musicxml");
        fs::write(&bad_xml, "<score-partwise>").unwrap();
        let error = import_chart_file(&bad_xml, &profile, &ImportOptions::default()).unwrap_err();
        assert!(error.contains(bad_xml.to_str().unwrap()));
        assert!(error.contains("invalid MusicXML"));

        let bad_abc = dir.path().join("bad.abc");
        fs::write(&bad_abc, "X:1\n").unwrap();
        let error = import_chart_file(&bad_abc, &profile, &ImportOptions::default()).unwrap_err();
        assert!(error.contains(bad_abc.to_str().unwrap()));
        assert!(error.contains("no music body"));

        let bad_midi = dir.path().join("bad.mid");
        fs::write(&bad_midi, b"junk").unwrap();
        let error = import_chart_file(&bad_midi, &profile, &ImportOptions::default()).unwrap_err();
        assert!(error.contains(bad_midi.to_str().unwrap()));
        assert!(error.contains("invalid MIDI file"));

        let path = dir.path().join("slice.txt");
        fs::write(&path, TWO_BAR_TAB).unwrap();
        let error = import_chart_file(
            &path,
            &profile,
            &ImportOptions {
                start_bar: Some(3),
                ..ImportOptions::default()
            },
        )
        .unwrap_err();
        assert!(error.contains("start_bar"));
        assert!(error.contains(path.to_str().unwrap()));

        let error = import_chart_file(
            &path,
            &profile,
            &ImportOptions {
                start_bar: Some(2),
                end_bar: Some(3),
                ..ImportOptions::default()
            },
        )
        .unwrap_err();
        assert!(error.contains("end_bar"));
        assert!(error.contains(path.to_str().unwrap()));

        let error = import_chart_file(
            &path,
            &profile,
            &ImportOptions {
                page: Some(-1),
                ..ImportOptions::default()
            },
        )
        .unwrap_err();
        assert!(error.contains("page must be >= 0"));
        assert!(error.contains(path.to_str().unwrap()));

        let xml = emit_musicxml(&sample_chart()).unwrap();
        let xml_path = dir.path().join("parts.musicxml");
        fs::write(&xml_path, xml).unwrap();
        let error = import_chart_file(
            &xml_path,
            &profile,
            &ImportOptions {
                part: Some("missing-part".to_string()),
                ..ImportOptions::default()
            },
        )
        .unwrap_err();
        assert!(error.contains("missing-part"));
        assert!(error.contains(xml_path.to_str().unwrap()));
    }
}
