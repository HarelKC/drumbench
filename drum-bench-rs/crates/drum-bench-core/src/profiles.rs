//! Kit profile loading and discovery.
//!
//! Profiles describe how a drum module maps MIDI notes to pads. Built-in
//! profiles ship embedded in this crate as YAML.

use crate::models::{KitProfile, PadSpec};
use serde_yaml::Value;
use std::collections::BTreeMap;

const ROLAND_DEFAULT_YAML: &str = include_str!("../profiles/roland_default.yaml");
const YAMAHA_DTX_YAML: &str = include_str!("../profiles/yamaha_dtx.yaml");
const ALESIS_NITRO_YAML: &str = include_str!("../profiles/alesis_nitro.yaml");

fn yaml_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(number) => {
            if number.is_i64() || number.is_u64() {
                "int"
            } else {
                "float"
            }
        }
        Value::String(_) => "str",
        Value::Sequence(_) => "list",
        Value::Mapping(_) => "dict",
        Value::Tagged(_) => "tagged",
    }
}

fn yaml_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => format!("'{text}'"),
        Value::Sequence(_) => "list".to_string(),
        Value::Mapping(_) => "dict".to_string(),
        Value::Tagged(tagged) => format!("{:?}", tagged.value),
    }
}

fn scalar_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Number(number) => Some(number.to_string()),
        Value::Bool(value) => Some(if *value { "true" } else { "false" }.to_string()),
        Value::Null => Some(String::new()),
        _ => None,
    }
}

fn map_get<'a>(map: &'a serde_yaml::Mapping, key: &str) -> Option<&'a Value> {
    map.get(&Value::String(key.to_string()))
}

fn parse_int_field(field: &str, value: &Value) -> Result<i64, String> {
    match value {
        Value::Number(number) => number.as_i64().ok_or_else(|| {
            format!(
                "profile field '{field}' must be an integer, got {}",
                yaml_repr(value)
            )
        }),
        Value::String(text) => text.trim().parse::<i64>().map_err(|_| {
            format!(
                "profile field '{field}' must be an integer, got {}",
                yaml_repr(value)
            )
        }),
        other => Err(format!(
            "profile field '{field}' must be an integer, got {}",
            yaml_type_name(other)
        )),
    }
}

fn parse_optional_int(field: &str, value: Option<&Value>) -> Result<Option<i64>, String> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) if text.trim().is_empty() => Ok(None),
        Some(other) => parse_int_field(field, other).map(Some),
    }
}

fn parse_cc(field: &str, value: &Value) -> Result<i32, String> {
    let parsed = parse_int_field(field, value)?;
    if !(0..=127).contains(&parsed) {
        return Err(format!(
            "profile field '{field}' must be between 0 and 127, got {parsed}"
        ));
    }
    Ok(parsed as i32)
}

fn parse_optional_cc(field: &str, value: Option<&Value>) -> Result<Option<i32>, String> {
    match parse_optional_int(field, value)? {
        None => Ok(None),
        Some(parsed) => {
            if !(0..=127).contains(&parsed) {
                return Err(format!(
                    "profile field '{field}' must be between 0 and 127, got {parsed}"
                ));
            }
            Ok(Some(parsed as i32))
        }
    }
}

fn parse_bool(field: &str, value: Option<&Value>, default: bool) -> Result<bool, String> {
    match value {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(value)) => Ok(*value),
        Some(Value::String(text)) => match text.trim().to_ascii_lowercase().as_str() {
            "true" | "yes" | "on" | "1" => Ok(true),
            "false" | "no" | "off" | "0" => Ok(false),
            _ => Err(format!(
                "profile field '{field}' must be a boolean, got '{text}'"
            )),
        },
        Some(other) => Err(format!(
            "profile field '{field}' must be a boolean, got {}",
            yaml_repr(other)
        )),
    }
}

fn parse_note_key(key: &Value) -> Result<i32, String> {
    let note = match key {
        Value::Bool(value) => {
            return Err(format!(
                "invalid MIDI note key {}: booleans are not notes",
                if *value { "True" } else { "False" }
            ))
        }
        Value::Number(number) => match number.as_i64() {
            Some(note) => note,
            None => {
                return Err(format!(
                    "invalid MIDI note key {}: expected an integer between 0 and 127",
                    yaml_repr(key)
                ))
            }
        },
        Value::String(text) => text.trim().parse::<i64>().map_err(|_| {
            format!(
                "invalid MIDI note key {}: expected an integer between 0 and 127",
                yaml_repr(key)
            )
        })?,
        other => {
            return Err(format!(
                "invalid MIDI note key {}: expected an integer between 0 and 127",
                yaml_repr(other)
            ))
        }
    };
    if !(0..=127).contains(&note) {
        return Err(format!(
            "invalid MIDI note {note}: must be between 0 and 127"
        ));
    }
    Ok(note as i32)
}

fn parse_pad_spec(note: i32, value: &Value) -> Result<PadSpec, String> {
    match value {
        Value::String(text) => {
            let pad = text.trim();
            if pad.is_empty() {
                return Err(format!("note {note}: pad name must not be empty"));
            }
            Ok(PadSpec {
                pad: pad.to_string(),
                group: pad.to_string(),
                zone: "head".to_string(),
                min_velocity: 0,
            })
        }
        Value::Mapping(map) => {
            let pad = map_get(map, "pad")
                .or_else(|| map_get(map, "name"))
                .and_then(scalar_text)
                .unwrap_or_default()
                .trim()
                .to_string();
            if pad.is_empty() {
                return Err(format!("note {note}: mapping is missing required key 'pad'"));
            }

            let group = match map_get(map, "group") {
                Some(Value::Null) | None => pad.clone(),
                Some(value) => {
                    let group = scalar_text(value).unwrap_or_default().trim().to_string();
                    if group.is_empty() {
                        return Err(format!("note {note}: 'group' must not be empty"));
                    }
                    group
                }
            };

            let zone = match map_get(map, "zone") {
                Some(Value::Null) | None => "unknown".to_string(),
                Some(value) => {
                    let zone = scalar_text(value).unwrap_or_default().trim().to_string();
                    if zone.is_empty() {
                        "unknown".to_string()
                    } else {
                        zone
                    }
                }
            };

            let min_velocity = match parse_optional_int(
                &format!("note {note}.min_velocity"),
                map_get(map, "min_velocity"),
            )? {
                None => 0,
                Some(min_velocity) => {
                    if !(0..=127).contains(&min_velocity) {
                        return Err(format!(
                            "note {note}: min_velocity must be between 0 and 127, got {min_velocity}"
                        ));
                    }
                    min_velocity as i32
                }
            };

            Ok(PadSpec {
                pad,
                group,
                zone,
                min_velocity,
            })
        }
        other => Err(format!(
            "note {note}: expected a mapping with 'pad'/'group'/'zone' or a pad name string, got {}",
            yaml_type_name(other)
        )),
    }
}

fn parse_device_match(value: Option<&Value>) -> Result<Vec<String>, String> {
    match value {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![trimmed.to_string()])
            }
        }
        Some(Value::Sequence(items)) => Ok(items
            .iter()
            .filter_map(|item| scalar_text(item))
            .map(|text| text.trim().to_string())
            .filter(|text| !text.is_empty())
            .collect()),
        Some(_) => Err("profile field 'device_match' must be a list of strings".to_string()),
    }
}

/// Parse a YAML profile document into a [`KitProfile`].
///
/// Required fields are `name` and `notes`. Optional fields fall back to the
/// same defaults as the Python implementation.
pub fn parse_profile_yaml(text: &str) -> Result<KitProfile, String> {
    let value: Value =
        serde_yaml::from_str(text).map_err(|error| format!("failed to parse profile: {error}"))?;
    let map = match &value {
        Value::Mapping(map) => map,
        other => {
            return Err(format!(
                "profile must be a mapping, got {}",
                yaml_type_name(other)
            ))
        }
    };

    let name = match map_get(map, "name") {
        None | Some(Value::Null) => String::new(),
        Some(value) => scalar_text(value)
            .ok_or_else(|| "profile field 'name' must be a string".to_string())?
            .trim()
            .to_string(),
    };
    if name.is_empty() {
        return Err("profile is missing required key 'name'".to_string());
    }

    let description = match map_get(map, "description") {
        None | Some(Value::Null) => String::new(),
        Some(value) => scalar_text(value)
            .ok_or_else(|| "profile field 'description' must be a string".to_string())?
            .trim()
            .to_string(),
    };

    let device_match = parse_device_match(map_get(map, "device_match"))?;

    let hihat_cc = match map_get(map, "hihat_cc") {
        Some(value) => parse_cc("hihat_cc", value)?,
        None => 4,
    };
    let hihat_cc_max = match map_get(map, "hihat_cc_max") {
        Some(value) => parse_cc("hihat_cc_max", value)?,
        None => 127,
    };
    let hihat_invert = parse_bool("hihat_invert", map_get(map, "hihat_invert"), false)?;
    let positional_cc = parse_optional_cc("positional_cc", map_get(map, "positional_cc"))?;
    let choke_aftertouch = parse_bool(
        "choke_aftertouch",
        map_get(map, "choke_aftertouch"),
        true,
    )?;

    let notes_value = match map_get(map, "notes") {
        None | Some(Value::Null) => {
            return Err("profile is missing required mapping 'notes'".to_string())
        }
        Some(value) => value,
    };
    let notes_map = match notes_value {
        Value::Mapping(notes_map) => notes_map,
        other => {
            return Err(format!(
                "profile field 'notes' must be a mapping, got {}",
                yaml_type_name(other)
            ))
        }
    };
    if notes_map.is_empty() {
        return Err("profile field 'notes' must not be empty".to_string());
    }

    let mut notes: BTreeMap<i32, PadSpec> = BTreeMap::new();
    for (key, spec) in notes_map {
        let note = parse_note_key(key)?;
        if notes.contains_key(&note) {
            return Err(format!("duplicate MIDI note {note} in profile"));
        }
        notes.insert(note, parse_pad_spec(note, spec)?);
    }

    Ok(KitProfile {
        name,
        description,
        device_match,
        hihat_cc,
        hihat_invert,
        positional_cc,
        choke_aftertouch,
        notes,
        hihat_cc_max,
    })
}

/// Return the names of all built-in profiles.
pub fn list_builtin_profiles() -> &'static [&'static str] {
    &["alesis_nitro", "roland_default", "yamaha_dtx"]
}

/// Load one of the built-in profiles by name.
pub fn load_builtin_profile(name: &str) -> Result<KitProfile, String> {
    let requested = name.trim();
    if requested.is_empty() {
        return Err("profile name must not be empty".to_string());
    }
    match requested {
        "roland_default" => parse_profile_yaml(ROLAND_DEFAULT_YAML),
        "yamaha_dtx" => parse_profile_yaml(YAMAHA_DTX_YAML),
        "alesis_nitro" => parse_profile_yaml(ALESIS_NITRO_YAML),
        _ => Err(format!(
            "profile '{requested}' not found. Available profiles: {}",
            list_builtin_profiles().join(", ")
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BUILTINS: [&str; 3] = ["roland_default", "alesis_nitro", "yamaha_dtx"];

    #[test]
    fn loads_all_builtin_profiles() {
        for name in BUILTINS {
            let profile = load_builtin_profile(name).unwrap();
            assert_eq!(profile.name, name);
            assert!(!profile.notes.is_empty());
            assert!(!profile.device_match.is_empty());
            assert_eq!(
                profile.notes.get(&36),
                Some(&PadSpec {
                    pad: "kick".into(),
                    group: "kick".into(),
                    zone: "head".into(),
                    min_velocity: 0,
                })
            );
            assert_eq!(profile.hihat_cc, 4);
        }
        assert_eq!(
            list_builtin_profiles(),
            &["alesis_nitro", "roland_default", "yamaha_dtx"]
        );
    }

    #[test]
    fn roland_default_details() {
        let profile = load_builtin_profile("roland_default").unwrap();
        assert!(profile.device_match.contains(&"TD-27".to_string()));
        assert!(!profile.hihat_invert);
        assert_eq!(profile.positional_cc, Some(16));
        assert!(profile.choke_aftertouch);
        assert_eq!(profile.hihat_cc_max, 90);

        let snare = profile.lookup_note(38);
        assert_eq!(snare.pad, "snare_head");
        assert_eq!(snare.group, "snare");
        assert_eq!(snare.zone, "head");
        let hihat = profile.lookup_note(42);
        assert_eq!(hihat.pad, "hihat_closed_bow");
        assert_eq!(hihat.group, "hihat");
        assert_eq!(hihat.zone, "closed_bow");
        assert_eq!(profile.lookup_note(44).pad, "hihat_pedal");
        assert_eq!(profile.lookup_note(53).pad, "ride_bell");
        assert_eq!(profile.lookup_note(59).zone, "edge");
        assert_eq!(profile.lookup_note(46).pad, "hihat_open_bow");
        assert_eq!(profile.lookup_note(26).zone, "open_edge");
        assert_eq!(profile.lookup_note(22).zone, "closed_edge");

        let unknown = profile.lookup_note(99);
        assert_eq!(unknown.pad, "note_99");
        assert_eq!(unknown.group, "unmapped");
        assert_eq!(unknown.zone, "unknown");
        assert!(!profile.notes.contains_key(&99));

        assert_eq!(profile.normalize_hihat_cc(0), 0);
        assert_eq!(profile.normalize_hihat_cc(64), 64);
        assert_eq!(profile.normalize_hihat_cc(127), 127);
        assert_eq!(profile.normalize_hihat_cc(-5), 0);
        assert_eq!(profile.normalize_hihat_cc(200), 127);
    }

    #[test]
    fn yamaha_and_alesis_notes() {
        let yamaha = load_builtin_profile("yamaha_dtx").unwrap();
        assert_eq!(yamaha.lookup_note(36).pad, "kick");
        assert_eq!(yamaha.lookup_note(38).pad, "snare_head");
        assert_eq!(yamaha.lookup_note(40).pad, "snare_rim");
        assert_eq!(yamaha.lookup_note(48).group, "tom1");
        assert_eq!(yamaha.lookup_note(47).group, "tom2");
        assert_eq!(yamaha.lookup_note(45).group, "tom3");
        assert_eq!(yamaha.lookup_note(53).zone, "bell");
        assert_eq!(yamaha.lookup_note(59).zone, "edge");
        assert_eq!(yamaha.hihat_cc_max, 127);

        let alesis = load_builtin_profile("alesis_nitro").unwrap();
        assert_eq!(alesis.lookup_note(38).pad, "snare_head");
        assert_eq!(alesis.lookup_note(40).pad, "snare_rim");
        assert_eq!(alesis.lookup_note(48).group, "tom1");
        assert_eq!(alesis.lookup_note(45).group, "tom2");
        assert_eq!(alesis.lookup_note(43).group, "tom3");
        assert_eq!(alesis.lookup_note(57).group, "crash2");
        assert_eq!(alesis.positional_cc, None);
        assert!(!alesis.choke_aftertouch);
    }

    #[test]
    fn custom_yaml_defaults_and_string_pad_specs() {
        let profile = parse_profile_yaml(
            "name: custom_kit\nnotes:\n  36: kick\n  38:\n    name: snare_head\n    min_velocity: '12'\n",
        )
        .unwrap();
        assert_eq!(profile.description, "");
        assert_eq!(profile.hihat_cc, 4);
        assert_eq!(profile.hihat_cc_max, 127);
        assert!(!profile.hihat_invert);
        assert!(profile.choke_aftertouch);
        assert_eq!(profile.positional_cc, None);
        let kick = profile.lookup_note(36);
        assert_eq!(kick.pad, "kick");
        assert_eq!(kick.group, "kick");
        assert_eq!(kick.zone, "head");
        assert_eq!(kick.min_velocity, 0);
        let snare = profile.lookup_note(38);
        assert_eq!(snare.pad, "snare_head");
        assert_eq!(snare.group, "snare_head");
        assert_eq!(snare.zone, "unknown");
        assert_eq!(snare.min_velocity, 12);
        assert_eq!(snare.accepts(), 12);
    }

    #[test]
    fn hihat_cc_inversion() {
        let profile = parse_profile_yaml(
            "name: inverted\nhihat_cc: 4\nhihat_invert: true\nnotes:\n  36: {pad: kick, group: kick, zone: head}\n",
        )
        .unwrap();
        assert!(profile.hihat_invert);
        assert_eq!(profile.normalize_hihat_cc(0), 127);
        assert_eq!(profile.normalize_hihat_cc(127), 0);
        assert_eq!(profile.normalize_hihat_cc(64), 63);
        assert_eq!(profile.normalize_hihat_cc(-10), 127);
        assert_eq!(profile.normalize_hihat_cc(200), 0);
    }

    #[test]
    fn invalid_yaml_and_profile_fields_error_clearly() {
        let cases = [
            ("name: broken\nnotes: [unclosed\n", "failed to parse"),
            ("- one\n- two\n", "mapping"),
            ("notes:\n  36: {pad: kick}\n", "name"),
            ("name: no_notes\n", "notes"),
            ("name: empty_notes\nnotes: {}\n", "notes"),
            ("name: bad_notes\nnotes:\n  - kick\n", "mapping"),
            (
                "name: bad_key\nnotes:\n  abc: {pad: kick}\n",
                "MIDI note",
            ),
            (
                "name: bad_range\nnotes:\n  200: {pad: kick}\n",
                "between 0 and 127",
            ),
            (
                "name: bad_spec\nnotes:\n  36: {group: kick}\n",
                "pad",
            ),
            ("name: bad_type\nnotes:\n  36: 42\n", "mapping"),
            (
                "name: bad_cc\nhihat_cc: loud\nnotes:\n  36: {pad: kick}\n",
                "integer",
            ),
            (
                "name: bad_cc_max\nhihat_cc_max: 200\nnotes:\n  36: {pad: kick}\n",
                "between 0 and 127",
            ),
            (
                "name: bad_positional\npositional_cc: -1\nnotes:\n  36: {pad: kick}\n",
                "between 0 and 127",
            ),
            (
                "name: bad_bool\nhihat_invert: maybe\nnotes:\n  36: {pad: kick}\n",
                "boolean",
            ),
            (
                "name: bad_devices\ndevice_match: 5\nnotes:\n  36: {pad: kick}\n",
                "device_match",
            ),
            (
                "name: bad_min_vel\nnotes:\n  36: {pad: kick, min_velocity: 128}\n",
                "min_velocity",
            ),
        ];
        for (text, expected) in cases {
            let error = parse_profile_yaml(text).unwrap_err();
            assert!(
                error.contains(expected),
                "expected {expected:?} in error for input {text:?}, got {error:?}"
            );
        }
        assert!(load_builtin_profile("does_not_exist")
            .unwrap_err()
            .contains("not found"));
    }
}
