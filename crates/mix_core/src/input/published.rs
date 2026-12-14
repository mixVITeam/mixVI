//! macOS port: the default layout as data, `tools/macos/input-layout.json`,
//! which mixLauncher's Keys page reads so that it need not copy the tables. It
//! is generated from them here, and only here, so it is test code: the test
//! below fails when the file is behind, and says how to write it.

use std::path::Path;

use super::{DRIVING, KEY_NAMES, Layer, NAMED, ON_FOOT, PadInput, SINGLES, virtual_keys};

/// The file's shape: bumped when a field changes, not when a row does.
const VERSION: u32 = 1;

/// What the default row of `key` does in `layer`, in the words of
/// `docs/plans/keyboard-mouse.md`.
fn action(layer: Layer, key: &str) -> Option<&'static str> {
    Some(match (layer, key) {
        (Layer::OnFoot, "W") => "Walk forward",
        (Layer::OnFoot, "S") => "Walk back",
        (Layer::OnFoot, "A") => "Strafe left",
        (Layer::OnFoot, "D") => "Strafe right",
        (Layer::OnFoot, "MouseRight") => "Aim",
        (Layer::OnFoot, "MouseLeft") => "Fire or punch",
        (Layer::OnFoot, "Shift") => "Sprint",
        (Layer::OnFoot, "Space") => "Jump or climb",
        (Layer::OnFoot, "R") => "Reload or melee",
        (Layer::OnFoot, "F") => "Enter or leave a vehicle",
        (Layer::OnFoot, "E") => "Interact",
        (Layer::OnFoot, "Q") => "Take cover",
        (Layer::OnFoot, "Tab") => "Weapon wheel",
        (Layer::OnFoot, "Ctrl") => "Crouch or stealth",
        (Layer::OnFoot, "C") => "Look behind",
        (Layer::OnFoot, "V" | "M") => "Camera",
        (Layer::OnFoot, "Up" | "T") => "Phone",
        (Layer::OnFoot, "Down" | "Z" | "Alt") => "D-pad down",
        (Layer::OnFoot, "Left" | "G") => "D-pad left",
        (Layer::OnFoot, "Right") => "D-pad right",
        (Layer::OnFoot, "Esc" | "P") => "Pause and map",
        (Layer::OnFoot, "Enter") => "Confirm in menus",
        (Layer::OnFoot, "Backspace") => "Back in menus",
        (Layer::Driving, "W") => "Throttle",
        (Layer::Driving, "S") => "Brake or reverse",
        (Layer::Driving, "A") => "Steer left",
        (Layer::Driving, "D") => "Steer right",
        (Layer::Driving, "Space") => "Handbrake",
        (Layer::Driving, "Shift") => "Lean or pitch forward",
        (Layer::Driving, "Ctrl") => "Lean or pitch back",
        (Layer::Driving, "MouseLeft" | "MouseRight") => "Drive-by aim and fire",
        (Layer::Driving, "E") => "Horn",
        (Layer::Driving, "Q") => "Radio",
        (Layer::Driving, "H") => "Headlights",
        (Layer::Driving, "X") => "A button",
        (Layer::Driving, "Tab") => "Switch weapon",
        _ => return None,
    })
}

/// `text` as a JSON string. The names and actions are plain ASCII.
fn quoted(text: &str) -> String {
    assert!(text.chars().all(|c| c == ' ' || c.is_ascii_graphic()));
    format!("\"{}\"", text.replace('\\', "\\\\").replace('"', "\\\""))
}

/// The name `[input.keys]` gives `input` by.
fn input_name(input: PadInput) -> &'static str {
    NAMED
        .iter()
        .find(|&&(_, known)| known == input)
        .map(|&(name, _)| name)
        .unwrap_or_else(|| panic!("{input:?} has no name"))
}

/// One layer's rows as a JSON array, one row a line.
fn rows_json(layer: Layer, table: &[(&str, PadInput)]) -> String {
    let rows: Vec<String> = table
        .iter()
        .map(|&(key, input)| {
            let action = action(layer, key).unwrap_or_else(|| panic!("{key} has no action"));
            format!(
                "      {{ \"key\": {}, \"input\": {}, \"action\": {} }}",
                quoted(key),
                quoted(input_name(input)),
                quoted(action)
            )
        })
        .collect();
    format!("[\n{}\n    ]", rows.join(",\n"))
}

/// `names` as a JSON array, one a line.
fn list_json<'a>(names: impl Iterator<Item = &'a str>) -> String {
    let names: Vec<String> = names.map(|name| format!("    {}", quoted(name))).collect();
    format!("[\n{}\n  ]", names.join(",\n"))
}

/// The key names `[input.keys]` takes, their other spellings aside.
fn key_names() -> impl Iterator<Item = &'static str> {
    let singles = (0..SINGLES.len()).map(|at| &SINGLES[at..=at]);
    singles.chain(KEY_NAMES.iter().map(|&(name, ..)| name))
}

fn layout_json() -> String {
    format!(
        "{{\n  \"version\": {VERSION},\n  \"layers\": {{\n    \"on_foot\": {},\n    \
         \"driving\": {}\n  }},\n  \"keys\": {},\n  \"pad_inputs\": {}\n}}\n",
        rows_json(Layer::OnFoot, &ON_FOOT),
        rows_json(Layer::Driving, &DRIVING),
        list_json(key_names()),
        list_json(NAMED.iter().map(|&(name, _)| name)),
    )
}

#[test]
fn input_layout_json_is_up_to_date() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/macos/input-layout.json");
    let built = layout_json();
    if std::env::var_os("MIX_WRITE_INPUT_LAYOUT").is_some() {
        std::fs::write(&path, &built).unwrap();
    }
    let checked_in = std::fs::read_to_string(&path).unwrap_or_default();
    assert!(
        checked_in == built,
        "tools/macos/input-layout.json is behind mix_core::input. Write it with \
         `MIX_WRITE_INPUT_LAYOUT=1 cargo test -p mix_core input_layout` and commit it."
    );
}

/// Each name the file lists is one `[input.keys]` reads, and the rows use
/// only listed names.
#[test]
fn the_published_names_are_the_ones_input_keys_reads() {
    let keys: Vec<&str> = key_names().collect();
    for &key in &keys {
        assert!(virtual_keys(key).is_some(), "{key}");
    }
    for &(key, input) in ON_FOOT.iter().chain(&DRIVING) {
        assert!(keys.contains(&key), "{key}");
        assert_eq!(PadInput::from_name(input_name(input)), Some(input));
    }
}
