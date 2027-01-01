//! Canonical, framework-independent chart model.
//!
//! A [`Chart`] is an ordered grid of musical events anchored to bars and
//! quarter-note beats inside each bar. The model is deliberately independent
//! of MIDI files, MusicXML or ASCII tab syntax so any importer can target the
//! same representation and the drill engine can compile it to a
//! [`crate::models::DrillPattern`].

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Cue velocities shared with the MIDI generator.
pub const VEL_ACCENT: i32 = 112;
pub const VEL_NORMAL: i32 = 76;
pub const VEL_GHOST: i32 = 32;

const MAX_SUBDIVISIONS: i32 = 96;

fn default_sticking() -> String {
    "R".to_string()
}

fn default_midi_note() -> i32 {
    38
}

fn default_duration_beats() -> f64 {
    0.25
}

fn default_time_sig_num() -> i32 {
    4
}

fn default_time_sig_den() -> i32 {
    4
}

fn default_bars() -> i32 {
    1
}

fn default_subdivisions_per_beat() -> i32 {
    4
}

fn require_int_range(
    name: &str,
    value: i32,
    minimum: Option<i32>,
    maximum: Option<i32>,
) -> Result<(), String> {
    if let Some(minimum) = minimum {
        if value < minimum {
            return Err(format!("{name} must be >= {minimum}, got {value}"));
        }
    }
    if let Some(maximum) = maximum {
        if value > maximum {
            return Err(format!("{name} must be <= {maximum}, got {value}"));
        }
    }
    Ok(())
}

/// Return quarter-note beats per bar, matching the drill engine rules.
pub fn beats_per_bar(time_sig_num: i32, time_sig_den: i32) -> f64 {
    time_sig_num as f64 * (4.0 / time_sig_den as f64)
}

/// Turn a chart name into a stable, URL-friendly identifier.
///
/// Lowercases the name, keeps only ASCII letters/digits, collapses every other
/// run to a single hyphen, strips leading/trailing hyphens and caps the result
/// at 64 characters. An empty or symbol-only name falls back to `"chart"`.
pub fn slugify_chart_id(name: &str) -> String {
    let lowered = name.to_lowercase();
    let mut slug = String::new();
    let mut pending_separator = false;
    for ch in lowered.chars() {
        if ch.is_ascii_lowercase() || ch.is_ascii_digit() {
            if pending_separator && !slug.is_empty() {
                slug.push('-');
            }
            pending_separator = false;
            slug.push(ch);
        } else {
            pending_separator = true;
        }
    }
    if slug.is_empty() {
        return "chart".to_string();
    }
    if slug.len() > 64 {
        slug.truncate(64);
    }
    let slug = slug.trim_end_matches('-').to_string();
    if slug.is_empty() {
        "chart".to_string()
    } else {
        slug
    }
}

fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

fn json_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::String(text) => format!("'{text}'"),
        other => other.to_string(),
    }
}

fn parse_json_int(name: &str, value: &Value) -> Result<i64, String> {
    match value {
        Value::Number(number) => number
            .as_i64()
            .ok_or_else(|| format!("{name} must be an integer, got {}", json_repr(value))),
        other => Err(format!(
            "{name} must be an integer, got {}",
            json_repr(other)
        )),
    }
}

fn parse_json_i32(name: &str, value: &Value) -> Result<i32, String> {
    let parsed = parse_json_int(name, value)?;
    i32::try_from(parsed).map_err(|_| format!("{name} is out of range, got {parsed}"))
}

fn truthy_json(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(number) => number.as_f64().map(|n| n != 0.0).unwrap_or(true),
        Value::String(text) => !text.is_empty(),
        Value::Array(_) | Value::Object(_) => true,
    }
}

fn coerce_json_string(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// One drum hit placed inside a bar of a [`Chart`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChartEvent {
    pub bar: i32,
    pub beat_offset: f64,
    pub target_group: String,
    pub target_pad: String,
    #[serde(default = "default_sticking")]
    pub sticking: String,
    #[serde(default)]
    pub accent: bool,
    #[serde(default)]
    pub ghost: bool,
    #[serde(default = "default_midi_note")]
    pub midi_note: i32,
    #[serde(default)]
    pub velocity: Option<i32>,
    #[serde(default = "default_duration_beats")]
    pub duration_beats: f64,
}

impl ChartEvent {
    /// Construct a validated event using the model defaults for optional fields.
    pub fn new(
        bar: i32,
        beat_offset: f64,
        target_group: impl Into<String>,
        target_pad: impl Into<String>,
    ) -> Result<Self, String> {
        let event = Self {
            bar,
            beat_offset,
            target_group: target_group.into(),
            target_pad: target_pad.into(),
            sticking: default_sticking(),
            accent: false,
            ghost: false,
            midi_note: default_midi_note(),
            velocity: None,
            duration_beats: default_duration_beats(),
        };
        event.validate()?;
        Ok(event)
    }

    /// Return an error when a field is out of range.
    pub fn validate(&self) -> Result<(), String> {
        require_int_range("event bar", self.bar, Some(0), None)?;
        if !self.beat_offset.is_finite() || self.beat_offset < 0.0 {
            return Err(format!(
                "event beat_offset must be a finite number >= 0, got {}",
                self.beat_offset
            ));
        }
        if self.target_group.trim().is_empty() {
            return Err(format!(
                "event target_group must be a non-empty string, got {:?}",
                self.target_group
            ));
        }
        if self.target_pad.trim().is_empty() {
            return Err(format!(
                "event target_pad must be a non-empty string, got {:?}",
                self.target_pad
            ));
        }
        if !matches!(self.sticking.as_str(), "R" | "L" | "F") {
            return Err(format!(
                "event sticking must be one of 'R', 'L' or 'F', got {:?}",
                self.sticking
            ));
        }
        require_int_range("event midi_note", self.midi_note, Some(0), Some(127))?;
        if let Some(velocity) = self.velocity {
            require_int_range("event velocity", velocity, Some(1), Some(127))?;
        }
        Ok(())
    }

    /// Build a validated event from a JSON value produced by `to_dict`/serde.
    pub fn from_value(value: &Value) -> Result<Self, String> {
        let object = value
            .as_object()
            .ok_or_else(|| format!("chart event must be an object, got {}", json_type_name(value)))?;
        if !object.contains_key("bar") || !object.contains_key("beat_offset") {
            return Err("chart event requires 'bar' and 'beat_offset'".to_string());
        }
        if !object.contains_key("target_group") || !object.contains_key("target_pad") {
            return Err("chart event requires 'target_group' and 'target_pad'".to_string());
        }

        let bar = parse_json_i32("event bar", object.get("bar").unwrap())?;
        let beat_offset = match object.get("beat_offset").unwrap() {
            Value::Number(number) => number.as_f64().ok_or_else(|| {
                format!(
                    "event beat_offset must be a finite number >= 0, got {}",
                    json_repr(object.get("beat_offset").unwrap())
                )
            })?,
            other => {
                return Err(format!(
                    "event beat_offset must be a finite number >= 0, got {}",
                    json_repr(other)
                ))
            }
        };

        let target_group = match object.get("target_group").unwrap() {
            Value::String(text) if !text.trim().is_empty() => text.clone(),
            other => {
                return Err(format!(
                    "event target_group must be a non-empty string, got {}",
                    json_repr(other)
                ))
            }
        };
        let target_pad = match object.get("target_pad").unwrap() {
            Value::String(text) if !text.trim().is_empty() => text.clone(),
            other => {
                return Err(format!(
                    "event target_pad must be a non-empty string, got {}",
                    json_repr(other)
                ))
            }
        };
        let sticking = match object.get("sticking") {
            None => default_sticking(),
            Some(Value::String(text)) => text.clone(),
            Some(other) => {
                return Err(format!(
                    "event sticking must be one of 'R', 'L' or 'F', got {}",
                    json_repr(other)
                ))
            }
        };
        let accent = object.get("accent").map(truthy_json).unwrap_or(false);
        let ghost = object.get("ghost").map(truthy_json).unwrap_or(false);
        let midi_note = match object.get("midi_note") {
            None => default_midi_note(),
            Some(value) => parse_json_i32("event midi_note", value)?,
        };
        let velocity = match object.get("velocity") {
            None | Some(Value::Null) => None,
            Some(value) => Some(parse_json_i32("event velocity", value)?),
        };
        let duration_beats = match object.get("duration_beats") {
            None => default_duration_beats(),
            Some(Value::Number(number)) => number.as_f64().ok_or_else(|| {
                format!(
                    "event duration_beats must be a number, got {}",
                    json_repr(object.get("duration_beats").unwrap())
                )
            })?,
            Some(other) => {
                return Err(format!(
                    "event duration_beats must be a number, got {}",
                    json_repr(other)
                ))
            }
        };

        let event = Self {
            bar,
            beat_offset,
            target_group,
            target_pad,
            sticking,
            accent,
            ghost,
            midi_note,
            velocity,
            duration_beats,
        };
        event.validate()?;
        Ok(event)
    }

    /// Return a JSON-ready value for this event.
    pub fn to_value(&self) -> Result<Value, String> {
        serde_json::to_value(self)
            .map_err(|error| format!("failed to serialize chart event: {error}"))
    }
}

/// Canonical drum chart: metadata plus bar/beat-anchored events.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Chart {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_time_sig_num")]
    pub time_sig_num: i32,
    #[serde(default = "default_time_sig_den")]
    pub time_sig_den: i32,
    #[serde(default = "default_bars")]
    pub bars: i32,
    #[serde(default = "default_subdivisions_per_beat")]
    pub subdivisions_per_beat: i32,
    #[serde(default)]
    pub events: Vec<ChartEvent>,
    #[serde(default)]
    pub tempo_bpm: Option<f64>,
    #[serde(default)]
    pub book: String,
    #[serde(default)]
    pub page: Option<i32>,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub source_path: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub id: String,
}

impl Chart {
    /// Validate metadata and every event; return a clear error on failure.
    pub fn validate(&self) -> Result<(), String> {
        require_int_range("chart time_sig_num", self.time_sig_num, Some(1), None)?;
        require_int_range("chart time_sig_den", self.time_sig_den, Some(1), None)?;
        require_int_range("chart bars", self.bars, Some(1), None)?;
        require_int_range(
            "chart subdivisions_per_beat",
            self.subdivisions_per_beat,
            Some(1),
            Some(MAX_SUBDIVISIONS),
        )?;
        if let Some(page) = self.page {
            require_int_range("chart page", page, Some(0), None)?;
        }
        if let Some(tempo_bpm) = self.tempo_bpm {
            if !tempo_bpm.is_finite() || tempo_bpm <= 0.0 {
                return Err(format!(
                    "chart tempo_bpm must be a positive finite number, got {tempo_bpm}"
                ));
            }
        }

        let bar_beats = beats_per_bar(self.time_sig_num, self.time_sig_den);
        for (index, event) in self.events.iter().enumerate() {
            event.validate()?;
            if event.bar < 0 || event.bar >= self.bars {
                return Err(format!(
                    "chart event {index} bar {} is out of range 0..{}",
                    event.bar,
                    self.bars - 1
                ));
            }
            if event.beat_offset < 0.0 || event.beat_offset >= bar_beats {
                return Err(format!(
                    "chart event {index} beat_offset {} is out of bar range 0 <= offset < {}",
                    event.beat_offset, bar_beats
                ));
            }
        }
        Ok(())
    }

    /// Return a JSON-ready value representation of the chart.
    pub fn to_value(&self) -> Result<Value, String> {
        serde_json::to_value(self).map_err(|error| format!("failed to serialize chart: {error}"))
    }

    /// Serialize the chart to a JSON string.
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string(self)
            .map_err(|error| format!("failed to serialize chart JSON: {error}"))
    }

    /// Build and validate a chart from a JSON value.
    pub fn from_value(value: &Value) -> Result<Self, String> {
        let object = value
            .as_object()
            .ok_or_else(|| format!("chart data must be an object, got {}", json_type_name(value)))?;
        if !object.contains_key("name") {
            return Err("chart data missing required field 'name'".to_string());
        }

        let name = match object.get("name").unwrap() {
            Value::String(text) => text.clone(),
            other => {
                return Err(format!(
                    "chart name must be a string, got {}",
                    json_repr(other)
                ))
            }
        };
        let description = match object.get("description") {
            None => String::new(),
            Some(Value::String(text)) => text.clone(),
            Some(other) => {
                return Err(format!(
                    "chart description must be a string, got {}",
                    json_repr(other)
                ))
            }
        };

        let get_int = |key: &str, field: &str, default: i32| -> Result<i32, String> {
            match object.get(key) {
                None => Ok(default),
                Some(value) => parse_json_i32(field, value),
            }
        };
        let time_sig_num = get_int("time_sig_num", "chart time_sig_num", 4)?;
        let time_sig_den = get_int("time_sig_den", "chart time_sig_den", 4)?;
        let bars = get_int("bars", "chart bars", 1)?;
        let subdivisions_per_beat =
            get_int("subdivisions_per_beat", "chart subdivisions_per_beat", 4)?;

        let tempo_bpm = match object.get("tempo_bpm") {
            None | Some(Value::Null) => None,
            Some(Value::Number(number)) => Some(number.as_f64().ok_or_else(|| {
                format!(
                    "chart tempo_bpm must be a positive finite number, got {number}"
                )
            })?),
            Some(other) => {
                return Err(format!(
                    "chart tempo_bpm must be a positive finite number, got {}",
                    json_repr(other)
                ))
            }
        };

        let get_string = |key: &str, field: &str| -> Result<String, String> {
            match object.get(key) {
                None => Ok(String::new()),
                Some(Value::String(text)) => Ok(text.clone()),
                Some(other) => Err(format!(
                    "chart {field} must be a string, got {}",
                    json_repr(other)
                )),
            }
        };
        let book = get_string("book", "book")?;
        let source = get_string("source", "source")?;
        let notes = get_string("notes", "notes")?;
        let id = get_string("id", "id")?;

        let page = match object.get("page") {
            None | Some(Value::Null) => None,
            Some(value) => Some(parse_json_i32("chart page", value)?),
        };
        let source_path = match object.get("source_path") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) => Some(text.clone()),
            Some(other) => {
                return Err(format!(
                    "chart source_path must be a string or null, got {}",
                    json_repr(other)
                ))
            }
        };

        let events = match object.get("events") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(items)) => {
                let mut events = Vec::with_capacity(items.len());
                for item in items {
                    if !item.is_object() {
                        return Err(format!(
                            "chart events must contain objects, got {}",
                            json_type_name(item)
                        ));
                    }
                    events.push(ChartEvent::from_value(item)?);
                }
                events
            }
            Some(other) => {
                return Err(format!(
                    "chart events must be a list of objects, got {}",
                    json_type_name(other)
                ))
            }
        };

        let tags = match object.get("tags") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(items)) => {
                items.iter().map(coerce_json_string).collect::<Vec<String>>()
            }
            Some(other) => {
                return Err(format!(
                    "chart tags must be a list of strings, got {}",
                    json_type_name(other)
                ))
            }
        };

        let chart = Self {
            name,
            description,
            time_sig_num,
            time_sig_den,
            bars,
            subdivisions_per_beat,
            events,
            tempo_bpm,
            book,
            page,
            source,
            source_path,
            tags,
            notes,
            id,
        };
        chart.validate()?;
        Ok(chart)
    }

    /// Build and validate a chart from a JSON string.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let value: Value = serde_json::from_str(text)
            .map_err(|error| format!("failed to parse chart JSON: {error}"))?;
        Self::from_value(&value)
    }
}

/// Return the cue velocity for *event*.
///
/// An explicit `velocity` wins; otherwise accents map to 112, ghosts to 32 and
/// normal strokes to 76, matching the built-in drill generator.
pub fn derive_event_velocity(event: &ChartEvent) -> i32 {
    if let Some(velocity) = event.velocity {
        return velocity;
    }
    if event.accent {
        return VEL_ACCENT;
    }
    if event.ghost {
        return VEL_GHOST;
    }
    VEL_NORMAL
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn base_event() -> ChartEvent {
        ChartEvent {
            bar: 0,
            beat_offset: 0.0,
            target_group: "snare".into(),
            target_pad: "snare_head".into(),
            sticking: "R".into(),
            accent: false,
            ghost: false,
            midi_note: 38,
            velocity: None,
            duration_beats: 0.25,
        }
    }

    fn make_chart() -> Chart {
        Chart {
            name: "Test Chart".into(),
            description: "desc".into(),
            time_sig_num: 4,
            time_sig_den: 4,
            bars: 2,
            subdivisions_per_beat: 4,
            events: vec![
                ChartEvent {
                    accent: true,
                    ..base_event()
                },
                ChartEvent {
                    bar: 0,
                    beat_offset: 1.0,
                    target_group: "kick".into(),
                    target_pad: "kick".into(),
                    sticking: "F".into(),
                    midi_note: 36,
                    ..base_event()
                },
                ChartEvent {
                    bar: 1,
                    beat_offset: 2.5,
                    target_group: "hihat".into(),
                    target_pad: "hihat_closed".into(),
                    midi_note: 42,
                    ..base_event()
                },
            ],
            tempo_bpm: Some(92.5),
            book: "Book".into(),
            page: Some(7),
            source: "ascii".into(),
            source_path: Some("/tmp/x.txt".into()),
            tags: vec!["a".into(), "b".into()],
            notes: "notes".into(),
            id: "test-chart".into(),
        }
    }

    #[test]
    fn chart_defaults_and_validation_metadata() {
        let chart = Chart {
            name: "Empty".into(),
            description: String::new(),
            time_sig_num: 4,
            time_sig_den: 4,
            bars: 1,
            subdivisions_per_beat: 4,
            events: vec![],
            tempo_bpm: None,
            book: String::new(),
            page: None,
            source: String::new(),
            source_path: None,
            tags: vec![],
            notes: String::new(),
            id: String::new(),
        };
        chart.validate().unwrap();
        assert!(chart.events.is_empty());
        assert!(chart.tags.is_empty());
        assert_eq!(chart.id, "");

        for (mut bad, needle) in [
            (
                Chart {
                    bars: 0,
                    ..chart.clone()
                },
                "bars",
            ),
            (
                Chart {
                    time_sig_num: 0,
                    ..chart.clone()
                },
                "time_sig_num",
            ),
            (
                Chart {
                    time_sig_den: 0,
                    ..chart.clone()
                },
                "time_sig_den",
            ),
            (
                Chart {
                    subdivisions_per_beat: 0,
                    ..chart.clone()
                },
                "subdivisions_per_beat",
            ),
            (
                Chart {
                    subdivisions_per_beat: 97,
                    ..chart.clone()
                },
                "subdivisions_per_beat",
            ),
            (
                Chart {
                    page: Some(-1),
                    ..chart.clone()
                },
                "page",
            ),
            (
                Chart {
                    tempo_bpm: Some(0.0),
                    ..chart.clone()
                },
                "tempo_bpm",
            ),
            (
                Chart {
                    tempo_bpm: Some(f64::NAN),
                    ..chart.clone()
                },
                "tempo_bpm",
            ),
            (
                Chart {
                    tempo_bpm: Some(f64::INFINITY),
                    ..chart.clone()
                },
                "tempo_bpm",
            ),
        ] {
            let error = bad.validate().unwrap_err();
            assert!(error.contains(needle), "{error}");
            bad.bars = 1;
        }
    }

    #[test]
    fn chart_event_validation() {
        base_event().validate().unwrap();
        let invalid = [
            (
                ChartEvent {
                    bar: -1,
                    ..base_event()
                },
                "bar",
            ),
            (
                ChartEvent {
                    beat_offset: -0.25,
                    ..base_event()
                },
                "beat_offset",
            ),
            (
                ChartEvent {
                    beat_offset: f64::NAN,
                    ..base_event()
                },
                "beat_offset",
            ),
            (
                ChartEvent {
                    target_group: "".into(),
                    ..base_event()
                },
                "target_group",
            ),
            (
                ChartEvent {
                    target_pad: "  ".into(),
                    ..base_event()
                },
                "target_pad",
            ),
            (
                ChartEvent {
                    sticking: "X".into(),
                    ..base_event()
                },
                "sticking",
            ),
            (
                ChartEvent {
                    velocity: Some(0),
                    ..base_event()
                },
                "velocity",
            ),
            (
                ChartEvent {
                    velocity: Some(128),
                    ..base_event()
                },
                "velocity",
            ),
            (
                ChartEvent {
                    midi_note: -1,
                    ..base_event()
                },
                "midi_note",
            ),
            (
                ChartEvent {
                    midi_note: 128,
                    ..base_event()
                },
                "midi_note",
            ),
        ];
        for (event, needle) in invalid {
            let error = event.validate().unwrap_err();
            assert!(error.contains(needle), "{error}");
        }
    }

    #[test]
    fn chart_rejects_event_out_of_bar_and_out_of_chart() {
        let mut chart = Chart {
            name: "Bad".into(),
            description: String::new(),
            time_sig_num: 4,
            time_sig_den: 4,
            bars: 2,
            subdivisions_per_beat: 4,
            events: vec![ChartEvent {
                bar: 2,
                ..base_event()
            }],
            tempo_bpm: None,
            book: String::new(),
            page: None,
            source: String::new(),
            source_path: None,
            tags: vec![],
            notes: String::new(),
            id: String::new(),
        };
        assert!(chart
            .validate()
            .unwrap_err()
            .contains("bar 2 is out of range"));
        chart.events[0].bar = 0;
        chart.events[0].beat_offset = 4.0;
        assert!(chart.validate().unwrap_err().contains("out of bar range"));
        chart.time_sig_num = 3;
        chart.events[0].beat_offset = 3.0;
        assert!(chart.validate().unwrap_err().contains("out of bar range"));
    }

    #[test]
    fn chart_json_roundtrip_and_shape() {
        let chart = make_chart();
        let payload = chart.to_value().unwrap();
        let object = payload.as_object().unwrap();
        for key in [
            "id",
            "name",
            "description",
            "time_sig_num",
            "time_sig_den",
            "bars",
            "subdivisions_per_beat",
            "events",
            "tempo_bpm",
            "book",
            "page",
            "source",
            "source_path",
            "tags",
            "notes",
        ] {
            assert!(object.contains_key(key), "missing key {key}");
        }
        assert!(payload["events"].is_array());
        assert_eq!(payload["tags"], json!(["a", "b"]));
        assert_eq!(payload["events"][0]["target_group"], "snare");
        let encoded = chart.to_json().unwrap();
        let restored = Chart::from_json(&encoded).unwrap();
        assert_eq!(restored, chart);
        assert_eq!(restored.id, "test-chart");
        assert_eq!(Chart::from_value(&payload).unwrap(), chart);
    }

    #[test]
    fn chart_from_value_minimal_and_invalid() {
        let minimal = Chart::from_value(&json!({"name": "Minimal"})).unwrap();
        assert_eq!(minimal.name, "Minimal");
        assert_eq!(minimal.bars, 1);
        assert_eq!(minimal.subdivisions_per_beat, 4);
        assert!(minimal.events.is_empty());

        assert!(Chart::from_value(&json!({}))
            .unwrap_err()
            .contains("missing required field 'name'"));
        assert!(Chart::from_value(&json!([]))
            .unwrap_err()
            .contains("must be an object"));
        assert!(Chart::from_value(&json!({"name": "Bad", "events": "oops"}))
            .unwrap_err()
            .contains("list of objects"));
        assert!(Chart::from_value(&json!({"name": "Bad", "bars": true})).is_err());
        assert!(Chart::from_value(&json!({"name": "Bad", "time_sig_num": 4.0})).is_err());
    }

    #[test]
    fn chart_event_value_roundtrip() {
        let event = ChartEvent {
            bar: 1,
            beat_offset: 0.25,
            target_group: "snare".into(),
            target_pad: "snare_head".into(),
            sticking: "L".into(),
            accent: false,
            ghost: true,
            midi_note: 38,
            velocity: Some(40),
            duration_beats: 0.25,
        };
        let value = event.to_value().unwrap();
        assert_eq!(ChartEvent::from_value(&value).unwrap(), event);
        assert!(ChartEvent::from_value(&json!({"bar": 0})).is_err());
        assert!(ChartEvent::from_value(&json!({"bar": 0, "beat_offset": 0, "target_group": "snare"})).is_err());
    }

    #[test]
    fn slugify_chart_id_cases() {
        assert_eq!(slugify_chart_id("Rock Beat #1"), "rock-beat-1");
        assert_eq!(slugify_chart_id("  --Hello   World-- "), "hello-world");
        assert_eq!(slugify_chart_id(""), "chart");
        assert_eq!(slugify_chart_id("!!!"), "chart");
        assert_eq!(slugify_chart_id("simple"), "simple");
        let slug = slugify_chart_id(&"word ".repeat(40));
        assert!(slug.len() <= 64);
        assert!(!slug.ends_with('-'));
    }

    #[test]
    fn beats_per_bar_cases() {
        let cases = [
            (4, 4, 4.0),
            (3, 4, 3.0),
            (6, 8, 3.0),
            (5, 4, 5.0),
            (3, 8, 1.5),
            (7, 8, 3.5),
        ];
        for (num, den, expected) in cases {
            assert!((beats_per_bar(num, den) - expected).abs() < 1e-9);
        }
    }

    #[test]
    fn derive_event_velocity_cases() {
        assert_eq!(derive_event_velocity(&base_event()), 76);
        let accent = ChartEvent {
            accent: true,
            ..base_event()
        };
        assert_eq!(derive_event_velocity(&accent), 112);
        let ghost = ChartEvent {
            ghost: true,
            ..base_event()
        };
        assert_eq!(derive_event_velocity(&ghost), 32);
        let both = ChartEvent {
            accent: true,
            ghost: true,
            ..base_event()
        };
        assert_eq!(derive_event_velocity(&both), 112);
        let explicit = ChartEvent {
            accent: true,
            velocity: Some(99),
            ..base_event()
        };
        assert_eq!(derive_event_velocity(&explicit), 99);
    }
}
