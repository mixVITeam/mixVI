//! macOS port: the `[input]` layout's pad, and what the button prompts say
//! (`docs/plans/keyboard-mouse.md`, "The layout"; `docs/plans/key-prompts.md`).
//!
//! The keyboard and the mouse drive the one pad the title reads, so a key
//! stands for a pad input: `W` is the left stick on foot and the right trigger
//! in a car. The tables here are that mapping, under the names the keys have
//! ([`KEY_NAMES`]), and the fold in
//! `mix_hle`'s `gameinput_keys` reads these same tables, so what a key
//! sends and what its picture says cannot drift apart.
//!
//! Three things the prompt redraw needs and cannot ask the runtime for: the
//! layer in force, the device the prompts belong to, and the rows with
//! `[input.keys]` over the tables. `gameinput` writes them where it already
//! knows them (the flip, the last device to send a real input, and the
//! hand-over of `[input]`), one atomic each and the rows once, so a redraw on
//! the loading thread reads them without a lock and `mix_game` needs no
//! `mix_hle`.
//!
//! No host calls here: the tables and the labels are plain data, tested on the
//! host beside them.

use std::sync::OnceLock;
#[cfg(windows)]
use std::sync::atomic::AtomicU32;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::config::Layout;

/// `tools/macos/input-layout.json`, generated from the tables below.
#[cfg(test)]
mod published;

// The pad's buttons, by the bit `gameinput` reports them with: the title maps
// each bit to one of its own pad buttons.
pub const MENU: u32 = 0x1;
pub const VIEW: u32 = 0x2;
pub const A: u32 = 0x4;
pub const B: u32 = 0x8;
pub const X: u32 = 0x10;
pub const Y: u32 = 0x20;
pub const UP: u32 = 0x40;
pub const DOWN: u32 = 0x80;
pub const LEFT: u32 = 0x100;
pub const RIGHT: u32 = 0x200;
pub const LEFT_SHOULDER: u32 = 0x400;
pub const RIGHT_SHOULDER: u32 = 0x800;
pub const LEFT_STICK: u32 = 0x1000;
pub const RIGHT_STICK: u32 = 0x2000;

/// A pad axis the layout can push, and which way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    LeftX,
    LeftY,
    RightX,
    RightY,
}

/// A pad input the layout sends: one of the pad's buttons, a trigger held
/// down, or a stick pushed to an edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadInput {
    Button(u32),
    Trigger { left: bool },
    Axis { axis: Axis, direction: i8 },
}

/// A button of the pad.
#[must_use]
pub const fn button(bit: u32) -> PadInput {
    PadInput::Button(bit)
}

/// A trigger held down.
#[must_use]
pub const fn trigger(left: bool) -> PadInput {
    PadInput::Trigger { left }
}

/// A stick pushed to an edge.
#[must_use]
pub const fn stick(axis: Axis, direction: i8) -> PadInput {
    PadInput::Axis { axis, direction }
}

/// Every pad input, by the name `[input.keys]` uses.
pub const NAMED: [(&str, PadInput); 24] = [
    ("Menu", button(MENU)),
    ("View", button(VIEW)),
    ("A", button(A)),
    ("B", button(B)),
    ("X", button(X)),
    ("Y", button(Y)),
    ("Up", button(UP)),
    ("Down", button(DOWN)),
    ("Left", button(LEFT)),
    ("Right", button(RIGHT)),
    ("LeftShoulder", button(LEFT_SHOULDER)),
    ("RightShoulder", button(RIGHT_SHOULDER)),
    ("LeftStick", button(LEFT_STICK)),
    ("RightStick", button(RIGHT_STICK)),
    ("LeftTrigger", trigger(true)),
    ("RightTrigger", trigger(false)),
    ("LeftStickUp", stick(Axis::LeftY, 1)),
    ("LeftStickDown", stick(Axis::LeftY, -1)),
    ("LeftStickLeft", stick(Axis::LeftX, -1)),
    ("LeftStickRight", stick(Axis::LeftX, 1)),
    ("RightStickUp", stick(Axis::RightY, 1)),
    ("RightStickDown", stick(Axis::RightY, -1)),
    ("RightStickLeft", stick(Axis::RightX, -1)),
    ("RightStickRight", stick(Axis::RightX, 1)),
];

impl PadInput {
    /// The input `name` stands for, as `[input.keys]` spells it.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        let name = name.trim();
        NAMED
            .iter()
            .find(|(named, _)| named.eq_ignore_ascii_case(name))
            .map(|&(_, input)| input)
    }
}

/// Which layer of the layout is in force.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Layer {
    /// Out of a car: the base table.
    #[default]
    OnFoot,
    /// In a car: the base table with the driving rows over it.
    Driving,
}

impl Layer {
    /// What the window title and the log line call it.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::OnFoot => "On foot",
            Self::Driving => "Driving",
        }
    }
}

/// The device the button prompts belong to: the one that last sent a real
/// input. Keys before anything is touched, since the layout defaults to `pc`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Device {
    /// The keyboard and the mouse: prompts show keys.
    #[default]
    Keys,
    /// A real pad: prompts are the title's own pictures.
    Pad,
}

/// Every name `[input.keys]`, `[input] resync` and `enter_or_leave`, and
/// `MIX_KEYS` can give a key: the name, the virtual keys it stands for and
/// what a key cap says for it. A single letter or digit is a name too
/// ([`virtual_keys`]). A modifier without a side is both of its keys, since
/// that is how devices report one. Punctuation is named for the key that
/// sits there on a US keyboard.
pub const KEY_NAMES: &[(&str, &[u8], &str)] = &[
    ("Space", &[0x20], "Space"),
    ("Shift", &[0xA0, 0xA1], "Shift"),
    ("LeftShift", &[0xA0], "LShift"),
    ("RightShift", &[0xA1], "RShift"),
    ("Ctrl", &[0xA2, 0xA3], "Ctrl"),
    ("LeftCtrl", &[0xA2], "LCtrl"),
    ("RightCtrl", &[0xA3], "RCtrl"),
    ("Alt", &[0xA4, 0xA5], "Alt"),
    ("LeftAlt", &[0xA4], "LAlt"),
    ("RightAlt", &[0xA5], "RAlt"),
    ("Tab", &[0x09], "Tab"),
    ("Esc", &[0x1B], "Esc"),
    ("Enter", &[0x0D], "Enter"),
    ("Backspace", &[0x08], "Backspace"),
    ("CapsLock", &[0x14], "Caps"),
    ("Up", &[0x26], "Up"),
    ("Down", &[0x28], "Down"),
    ("Left", &[0x25], "Left"),
    ("Right", &[0x27], "Right"),
    ("Home", &[0x24], "Home"),
    ("End", &[0x23], "End"),
    ("PageUp", &[0x21], "PgUp"),
    ("PageDown", &[0x22], "PgDn"),
    ("Insert", &[0x2D], "Ins"),
    ("Delete", &[0x2E], "Del"),
    // The layout's default resync key.
    ("Backquote", &[0xC0], "`"),
    ("Minus", &[0xBD], "-"),
    ("Equals", &[0xBB], "="),
    ("LeftBracket", &[0xDB], "["),
    ("RightBracket", &[0xDD], "]"),
    ("Backslash", &[0xDC], "\\"),
    ("Semicolon", &[0xBA], ";"),
    ("Apostrophe", &[0xDE], "'"),
    ("Comma", &[0xBC], ","),
    ("Period", &[0xBE], "."),
    ("Slash", &[0xBF], "/"),
    ("F1", &[0x70], "F1"),
    ("F2", &[0x71], "F2"),
    ("F3", &[0x72], "F3"),
    ("F4", &[0x73], "F4"),
    ("F5", &[0x74], "F5"),
    ("F6", &[0x75], "F6"),
    ("F7", &[0x76], "F7"),
    ("F8", &[0x77], "F8"),
    ("F9", &[0x78], "F9"),
    ("F10", &[0x79], "F10"),
    ("F11", &[0x7A], "F11"),
    ("F12", &[0x7B], "F12"),
    ("Num0", &[0x60], "Num0"),
    ("Num1", &[0x61], "Num1"),
    ("Num2", &[0x62], "Num2"),
    ("Num3", &[0x63], "Num3"),
    ("Num4", &[0x64], "Num4"),
    ("Num5", &[0x65], "Num5"),
    ("Num6", &[0x66], "Num6"),
    ("Num7", &[0x67], "Num7"),
    ("Num8", &[0x68], "Num8"),
    ("Num9", &[0x69], "Num9"),
    ("NumMultiply", &[0x6A], "Num*"),
    ("NumAdd", &[0x6B], "Num+"),
    ("NumSubtract", &[0x6D], "Num-"),
    ("NumDecimal", &[0x6E], "Num."),
    ("NumDivide", &[0x6F], "Num/"),
    ("MouseLeft", &[0x01], "LMB"),
    ("MouseRight", &[0x02], "RMB"),
    ("MouseMiddle", &[0x04], "MMB"),
    ("Mouse4", &[0x05], "M4"),
    ("Mouse5", &[0x06], "M5"),
];

/// Other spellings of a name in [`KEY_NAMES`].
const KEY_ALIASES: &[(&str, &str)] = &[
    ("Control", "Ctrl"),
    ("Escape", "Esc"),
    ("Return", "Enter"),
    ("Back", "Backspace"),
    ("Quote", "Backquote"),
    ("`", "Backquote"),
    ("Mouse1", "MouseLeft"),
    ("Mouse2", "MouseRight"),
    ("Mouse3", "MouseMiddle"),
];

/// The names that are one character: a letter or a digit, in either case.
const SINGLES: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";

/// The row of [`KEY_NAMES`] `name` spells, by any spelling.
fn key_name(name: &str) -> Option<&'static (&'static str, &'static [u8], &'static str)> {
    let name = KEY_ALIASES
        .iter()
        .find(|(alias, _)| *alias == name)
        .map_or(name, |&(_, of)| of);
    KEY_NAMES.iter().find(|(named, ..)| *named == name)
}

/// The letter or digit `name` is, as [`SINGLES`] has it.
fn single(name: &str) -> Option<&'static str> {
    let &[byte] = name.as_bytes() else {
        return None;
    };
    let upper = byte.to_ascii_uppercase();
    let at = SINGLES.bytes().position(|known| known == upper)?;
    SINGLES.get(at..=at)
}

/// The virtual keys a key's name stands for, or `None` for no key.
#[must_use]
pub fn virtual_keys(name: &str) -> Option<Vec<u8>> {
    let name = name.trim();
    match single(name) {
        // A letter's and a digit's virtual key is its ASCII code.
        Some(one) => Some(one.as_bytes().to_vec()),
        None => key_name(name).map(|&(_, keys, _)| keys.to_vec()),
    }
}

/// On foot: the base table (`docs/plans/keyboard-mouse.md`, "The layout").
pub const ON_FOOT: [(&str, PadInput); 29] = [
    ("W", stick(Axis::LeftY, 1)),
    ("S", stick(Axis::LeftY, -1)),
    ("A", stick(Axis::LeftX, -1)),
    ("D", stick(Axis::LeftX, 1)),
    ("MouseRight", trigger(true)),
    ("MouseLeft", trigger(false)),
    ("Shift", button(A)),
    ("Space", button(X)),
    ("R", button(B)),
    ("F", button(Y)),
    ("E", button(RIGHT)),
    ("Q", button(RIGHT_SHOULDER)),
    ("Tab", button(LEFT_SHOULDER)),
    ("Ctrl", button(LEFT_STICK)),
    ("C", button(RIGHT_STICK)),
    ("V", button(VIEW)),
    ("Up", button(UP)),
    ("Down", button(DOWN)),
    ("Left", button(LEFT)),
    ("Right", button(RIGHT)),
    ("Esc", button(MENU)),
    ("P", button(MENU)),
    ("Enter", button(A)),
    ("Backspace", button(B)),
    ("M", button(VIEW)),
    ("Z", button(DOWN)),
    ("Alt", button(DOWN)),
    ("G", button(LEFT)),
    ("T", button(UP)),
];

/// Driving: the rows that clash, by name; every other row stays as on foot.
pub const DRIVING: [(&str, PadInput); 14] = [
    ("W", trigger(false)),
    ("S", trigger(true)),
    ("A", stick(Axis::LeftX, -1)),
    ("D", stick(Axis::LeftX, 1)),
    ("Space", button(RIGHT_SHOULDER)),
    ("Shift", stick(Axis::LeftY, 1)),
    ("Ctrl", stick(Axis::LeftY, -1)),
    ("MouseLeft", button(LEFT_SHOULDER)),
    ("MouseRight", button(LEFT_SHOULDER)),
    ("E", button(LEFT_STICK)),
    ("Q", button(LEFT)),
    ("H", button(RIGHT)),
    ("X", button(A)),
    ("Tab", button(X)),
];

/// Every row of `layer`, in the order the fold reads them: on foot the base
/// table; driving the same rows with the driving ones over them, and a row
/// only the driving table has last.
#[must_use]
pub fn rows(layer: Layer) -> Vec<(&'static str, PadInput)> {
    let mut rows = ON_FOOT.to_vec();
    if layer == Layer::Driving {
        for &(name, input) in &DRIVING {
            match rows.iter_mut().find(|(row, _)| *row == name) {
                Some(row) => row.1 = input,
                None => rows.push((name, input)),
            }
        }
    }
    rows
}

/// The pad inputs the mouse sends in the `pc` layout besides its buttons: its
/// motion turns the right stick, and no key does.
const MOUSE_TURNS: [PadInput; 4] = [
    stick(Axis::RightY, 1),
    stick(Axis::RightX, -1),
    stick(Axis::RightY, -1),
    stick(Axis::RightX, 1),
];

/// What a key cap says for the row `name`: a mouse button as `LMB`, a letter
/// or a digit as itself, any other key as [`KEY_NAMES`] has it. `None` for a
/// name that is no key, so that icon keeps the title's own picture.
#[must_use]
pub fn cap_name(name: &str) -> Option<&'static str> {
    let name = name.trim();
    single(name).or_else(|| key_name(name).map(|&(_, _, cap)| cap))
}

/// The key caps `layer` has in the `pc` layout, one per pad input: the first
/// row of the layer that names an input wins, as the fold sends both, and the
/// mouse sits on the right stick, which no key turns. The rows are those
/// `gameinput` published, `[input.keys]` and all (`set_cap_rows`). Empty when
/// the prompts belong to a pad, which keeps its own pictures, and in the
/// `console` layout, whose keys are not these.
#[must_use]
pub fn labels(device: Device, layer: Layer) -> Vec<(PadInput, &'static str)> {
    labels_in(layout(), device, layer)
}

/// What the cap of `input` says in `layer`, or `None` where the layer has no
/// key for it or the prompts belong to a pad: that icon keeps its picture.
#[must_use]
pub fn label(device: Device, layer: Layer, input: PadInput) -> Option<&'static str> {
    label_in(layout(), device, layer, input)
}

fn labels_in(layout: Layout, device: Device, layer: Layer) -> Vec<(PadInput, &'static str)> {
    if device == Device::Pad || layout == Layout::Console {
        return Vec::new();
    }
    match CAP_ROWS.get() {
        Some(published) => {
            let rows = &published[usize::from(layer == Layer::Driving)];
            caps(rows.iter().map(|(name, input)| (name.as_str(), *input)))
        }
        None => caps(rows(layer)),
    }
}

/// The cap each pad input of `rows` (key name and input) gets: the first row
/// that names it, and `Mouse` on the right stick where none does.
#[must_use]
pub fn caps<'a>(
    rows: impl IntoIterator<Item = (&'a str, PadInput)>,
) -> Vec<(PadInput, &'static str)> {
    let mut found: Vec<(PadInput, &'static str)> = Vec::new();
    for (name, input) in rows {
        let Some(cap) = cap_name(name) else {
            continue;
        };
        if !found.iter().any(|&(seen, _)| seen == input) {
            found.push((input, cap));
        }
    }
    for input in MOUSE_TURNS {
        if !found.iter().any(|&(seen, _)| seen == input) {
            found.push((input, "Mouse"));
        }
    }
    found
}

fn label_in(layout: Layout, device: Device, layer: Layer, input: PadInput) -> Option<&'static str> {
    labels_in(layout, device, layer)
        .into_iter()
        .find(|&(seen, _)| seen == input)
        .map(|(_, cap)| cap)
}

/// One switch shared by GameInput and the native Metal window's Controls menu.
#[cfg(windows)]
#[repr(C)]
pub struct InputToggle {
    /// GameInput publishes 0 for unavailable, 1 for off, or 2 for on.
    pub state: AtomicU32,
    /// The menu flips this bit. GameInput clears it when it handles the toggle.
    pub toggle: AtomicU32,
}

#[cfg(windows)]
#[repr(C)]
pub struct GameInputControls {
    pub mouse: InputToggle,
    pub keyboard: InputToggle,
    pub driving: InputToggle,
}

/// The bridge borrows these switches for the life of the game window.
#[cfg(windows)]
pub fn game_input_controls() -> Option<&'static GameInputControls> {
    static CONTROLS: OnceLock<Option<GameInputControls>> = OnceLock::new();
    CONTROLS
        .get_or_init(|| {
            let enabled = |name| std::env::var(name).is_ok_and(|value| value == "1");
            let all = enabled("MIX_CONTROL_HOTKEYS");
            (all || enabled("MIX_MOUSE_CAPTURE_TOGGLE")).then(|| GameInputControls {
                mouse: InputToggle {
                    state: AtomicU32::new(0),
                    toggle: AtomicU32::new(0),
                },
                keyboard: InputToggle {
                    state: AtomicU32::new(if all { 2 } else { 0 }),
                    toggle: AtomicU32::new(0),
                },
                driving: InputToggle {
                    state: AtomicU32::new(0),
                    toggle: AtomicU32::new(0),
                },
            })
        })
        .as_ref()
}

/// The layout in force, written by `gameinput` from `[input] layout`.
static LAYOUT: AtomicU8 = AtomicU8::new(0);
/// The layer in force, written by `gameinput` where it flips.
static LAYER: AtomicU8 = AtomicU8::new(0);
/// The device the prompts belong to, written by `gameinput` where it sees one.
static DEVICE: AtomicU8 = AtomicU8::new(0);

/// The layout in force: `pc` unless `gameinput` was handed the `console` one.
#[must_use]
pub fn layout() -> Layout {
    match LAYOUT.load(Ordering::Relaxed) {
        1 => Layout::Console,
        _ => Layout::Pc,
    }
}

/// The layer in force, for a redraw that cannot take `gameinput`'s lock.
#[must_use]
pub fn layer() -> Layer {
    match LAYER.load(Ordering::Relaxed) {
        1 => Layer::Driving,
        _ => Layer::OnFoot,
    }
}

/// The device the prompts belong to.
#[must_use]
pub fn device() -> Device {
    match DEVICE.load(Ordering::Relaxed) {
        1 => Device::Pad,
        _ => Device::Keys,
    }
}

/// `MIX_INPUT_SIGNAL_PROBE=1`: the search for a real vehicle signal, so
/// one run can say whether the title itself says "in a car" (`notes` on the
/// layer). Off by default, and a line a second at most from each source, so a
/// long run stays readable.
#[derive(Debug, Default)]
pub struct SignalProbe {
    /// `None` until the environment was read.
    on: Option<bool>,
    /// The last line (µs), by source; `None` until one has gone.
    last: [Option<u64>; 2],
}

/// Where a probe line comes from: a line a second each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeSource {
    /// The levels the title sets on the pad's motors.
    Rumble = 0,
    /// A movie the title asks its store for.
    Request = 1,
}

impl SignalProbe {
    /// A probe that has not read the switch yet.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            on: None,
            last: [None; 2],
        }
    }

    /// Whether the switch is on; its first line says what it does.
    pub fn on(&mut self) -> bool {
        *self.on.get_or_insert_with(|| {
            let on = std::env::var("MIX_INPUT_SIGNAL_PROBE")
                .is_ok_and(|v| !matches!(v.trim(), "" | "0" | "off"));
            if on {
                tracing::info!(
                    "input signal probe: the title's rumble and the movie store's requests, a line a second each (MIX_INPUT_SIGNAL_PROBE)"
                );
            }
            on
        })
    }

    /// Whether a line from `source` at `now` (µs) is due: one a second.
    pub fn due(&mut self, source: ProbeSource, now: u64) -> bool {
        if !self.on() {
            return false;
        }
        let last = &mut self.last[source as usize];
        let due = last.is_none_or(|last| now.saturating_sub(last) >= 1_000_000);
        if due {
            *last = Some(now);
        }
        due
    }
}

/// Records the layout in force.
pub fn set_layout(layout: Layout) {
    LAYOUT.store(u8::from(layout == Layout::Console), Ordering::Relaxed);
}

/// The rows the caps read, on foot and driving: those `gameinput` reads keys
/// by, with `[input.keys]` over the tables. Unset, the tables themselves.
static CAP_ROWS: OnceLock<[Vec<(String, PadInput)>; 2]> = OnceLock::new();

/// Records each layer's rows (key name and pad input) as the fold reads them,
/// in the order a cap takes them: the first that names an input says the key.
/// The first call holds, as the `[input]` section is handed over once.
pub fn set_cap_rows(on_foot: Vec<(String, PadInput)>, driving: Vec<(String, PadInput)>) {
    let _ = CAP_ROWS.set([on_foot, driving]);
}

/// Records the layer in force.
pub fn set_layer(layer: Layer) {
    LAYER.store(u8::from(layer == Layer::Driving), Ordering::Relaxed);
}

/// Records the device the prompts belong to.
pub fn set_device(device: Device) {
    DEVICE.store(u8::from(device == Device::Pad), Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::{
        A, DRIVING, LEFT_SHOULDER, LEFT_STICK, MENU, ON_FOOT, RIGHT, RIGHT_SHOULDER, UP, VIEW, X,
        button, stick, trigger,
    };
    use super::{
        Device, KEY_ALIASES, KEY_NAMES, Layer, PadInput, ProbeSource, SignalProbe, cap_name,
        device, label, labels, layer, rows, set_device, set_layer, virtual_keys,
    };

    #[test]
    fn every_row_of_both_layers_has_a_cap_and_the_cap_is_ascii() {
        for layer in [Layer::OnFoot, Layer::Driving] {
            for (name, _) in rows(layer) {
                let cap = cap_name(name).unwrap_or_else(|| panic!("{name}"));
                assert!(!cap.is_empty() && cap.is_ascii(), "{name} -> {cap}");
                // A cap is what the key is, in words: never the layout's own
                // spelling of a mouse button.
                assert!(!cap.starts_with("Mouse"), "{name} -> {cap}");
            }
        }
    }

    #[test]
    fn every_input_of_both_layers_has_a_label() {
        for (which, table) in [
            (Layer::OnFoot, &ON_FOOT[..]),
            (Layer::Driving, &DRIVING[..]),
        ] {
            for &(name, input) in table {
                assert!(
                    label(Device::Keys, which, input).is_some(),
                    "{which:?} {name} {input:?}"
                );
            }
        }
    }

    /// The plan's clash, from the on-foot side: `W S` are the left stick, the
    /// mouse buttons the triggers, and where two rows send one button the
    /// first of the table wins (`Shift` before `Enter` for A).
    #[test]
    fn on_foot_the_sticks_and_triggers_are_the_keys_that_send_them() {
        let on_foot = |input| label(Device::Keys, Layer::OnFoot, input);
        assert_eq!(on_foot(stick(super::Axis::LeftY, 1)), Some("W"));
        assert_eq!(on_foot(stick(super::Axis::LeftY, -1)), Some("S"));
        assert_eq!(on_foot(stick(super::Axis::LeftX, -1)), Some("A"));
        assert_eq!(on_foot(stick(super::Axis::LeftX, 1)), Some("D"));
        assert_eq!(on_foot(trigger(true)), Some("RMB"));
        assert_eq!(on_foot(trigger(false)), Some("LMB"));
        assert_eq!(on_foot(button(A)), Some("Shift"));
        assert_eq!(on_foot(button(super::B)), Some("R"));
        assert_eq!(on_foot(button(X)), Some("Space"));
        assert_eq!(on_foot(button(super::Y)), Some("F"));
        assert_eq!(on_foot(button(MENU)), Some("Esc"));
        assert_eq!(on_foot(button(VIEW)), Some("V"));
        assert_eq!(on_foot(button(LEFT_SHOULDER)), Some("Tab"));
        assert_eq!(on_foot(button(RIGHT_SHOULDER)), Some("Q"));
        assert_eq!(on_foot(button(LEFT_STICK)), Some("Ctrl"));
        assert_eq!(on_foot(button(super::RIGHT_STICK)), Some("C"));
        // The interact key comes before the arrow that sends the same.
        assert_eq!(on_foot(button(RIGHT)), Some("E"));
        assert_eq!(on_foot(button(super::LEFT)), Some("Left"));
        assert_eq!(on_foot(button(UP)), Some("Up"));
    }

    /// The other side of the clash: in a car `W S` are the triggers, the
    /// mouse buttons the left shoulder, and `Shift Ctrl` the left stick's up
    /// and down. Rows the driving table leaves alone keep the on-foot key.
    #[test]
    fn driving_labels_the_same_inputs_with_the_driving_rows() {
        let driving = |input| label(Device::Keys, Layer::Driving, input);
        assert_eq!(driving(trigger(false)), Some("W"));
        assert_eq!(driving(trigger(true)), Some("S"));
        // Both mouse buttons are the left shoulder in a car, and the table's
        // first of them, the right button, is what the cap says.
        assert_eq!(driving(button(LEFT_SHOULDER)), Some("RMB"));
        assert_eq!(
            labels(Device::Keys, Layer::Driving)
                .into_iter()
                .filter(|&(input, _)| input == button(LEFT_SHOULDER))
                .count(),
            1
        );
        assert_eq!(driving(button(RIGHT_SHOULDER)), Some("Space"));
        assert_eq!(driving(stick(super::Axis::LeftY, 1)), Some("Shift"));
        assert_eq!(driving(stick(super::Axis::LeftY, -1)), Some("Ctrl"));
        assert_eq!(driving(button(LEFT_STICK)), Some("E"));
        // `Q` took the d-pad's left in a car; its right has both `H` and the
        // arrow, and the first of the table wins.
        assert_eq!(driving(button(super::LEFT)), Some("Q"));
        assert_eq!(driving(button(RIGHT)), Some("Right"));
        // `Shift` left the A button, so the cap says the key that still sends it.
        assert_eq!(driving(button(A)), Some("Enter"));
        // Rows the driving table leaves alone stay as they are on foot.
        assert_eq!(driving(button(MENU)), Some("Esc"));
        assert_eq!(driving(button(super::B)), Some("R"));
        assert_eq!(driving(stick(super::Axis::LeftX, -1)), Some("A"));
        assert_eq!(driving(stick(super::Axis::LeftX, 1)), Some("D"));
        assert_eq!(driving(button(super::DOWN)), Some("Down"));
        assert_eq!(driving(button(super::RIGHT_STICK)), Some("C"));
    }

    #[test]
    fn a_layer_that_has_no_key_for_an_input_leaves_its_picture_alone() {
        // A button no row sends; and in the console layout, whose keys (I J K
        // L on the right stick) are not the pc layer's at all.
        assert_eq!(label(Device::Keys, Layer::OnFoot, button(0x4000)), None);
        assert_eq!(
            super::labels_in(crate::config::Layout::Console, Device::Keys, Layer::OnFoot),
            []
        );
        assert_eq!(
            super::label_in(
                crate::config::Layout::Console,
                Device::Keys,
                Layer::OnFoot,
                button(A)
            ),
            None
        );
    }

    /// No key turns the right stick: the mouse does, so its caps say `Mouse` in
    /// both layers, and the pad's own stick icons stop saying anything.
    #[test]
    fn the_mouse_turns_the_right_stick() {
        for layer in [Layer::OnFoot, Layer::Driving] {
            for input in [
                stick(super::Axis::RightY, 1),
                stick(super::Axis::RightY, -1),
                stick(super::Axis::RightX, -1),
                stick(super::Axis::RightX, 1),
            ] {
                assert_eq!(
                    super::label_in(crate::config::Layout::Pc, Device::Keys, layer, input),
                    Some("Mouse"),
                    "{layer:?} {input:?}"
                );
            }
            // The click is a key, so it says that key.
            assert_eq!(
                super::label_in(
                    crate::config::Layout::Pc,
                    Device::Keys,
                    layer,
                    button(super::RIGHT_STICK)
                ),
                Some("C")
            );
        }
    }

    #[test]
    fn a_pad_keeps_the_titles_own_pictures() {
        for layer in [Layer::OnFoot, Layer::Driving] {
            assert_eq!(labels(Device::Pad, layer), []);
            assert_eq!(label(Device::Pad, layer, button(A)), None);
        }
        assert!(!labels(Device::Keys, Layer::OnFoot).is_empty());
    }

    #[test]
    fn the_driving_rows_replace_the_on_foot_ones_by_name() {
        let driving = rows(Layer::Driving);
        let on_foot = rows(Layer::OnFoot);

        // Same rows in the same order, plus the driving-only keys (`H`, `X`).
        assert_eq!(driving.len(), on_foot.len() + 2);
        let names: Vec<&str> = driving.iter().map(|&(name, _)| name).collect();
        assert_eq!(
            names[..on_foot.len()],
            *on_foot.iter().map(|&(n, _)| n).collect::<Vec<_>>()
        );
        assert_eq!(&names[on_foot.len()..], &["H", "X"]);
        // Every key is named once.
        let mut sorted = names.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), names.len());
        // And the row keeps its place, with the driving input.
        let w = on_foot.iter().position(|&(name, _)| name == "W").unwrap();
        assert_eq!(driving[w], ("W", trigger(false)));
    }

    /// The names added for the keys `[input.keys]` could not say: each is one
    /// Windows virtual key, and the modifiers without a side still are both.
    #[test]
    fn every_key_name_stands_for_its_windows_virtual_keys() {
        for (name, keys) in [
            ("F1", vec![0x70]),
            ("F2", vec![0x71]),
            ("F3", vec![0x72]),
            ("F4", vec![0x73]),
            ("F5", vec![0x74]),
            ("F6", vec![0x75]),
            ("F7", vec![0x76]),
            ("F8", vec![0x77]),
            ("F9", vec![0x78]),
            ("F10", vec![0x79]),
            ("F11", vec![0x7A]),
            ("F12", vec![0x7B]),
            ("Num0", vec![0x60]),
            ("Num1", vec![0x61]),
            ("Num2", vec![0x62]),
            ("Num3", vec![0x63]),
            ("Num4", vec![0x64]),
            ("Num5", vec![0x65]),
            ("Num6", vec![0x66]),
            ("Num7", vec![0x67]),
            ("Num8", vec![0x68]),
            ("Num9", vec![0x69]),
            ("NumMultiply", vec![0x6A]),
            ("NumAdd", vec![0x6B]),
            ("NumSubtract", vec![0x6D]),
            ("NumDecimal", vec![0x6E]),
            ("NumDivide", vec![0x6F]),
            ("Minus", vec![0xBD]),
            ("Equals", vec![0xBB]),
            ("LeftBracket", vec![0xDB]),
            ("RightBracket", vec![0xDD]),
            ("Backslash", vec![0xDC]),
            ("Semicolon", vec![0xBA]),
            ("Apostrophe", vec![0xDE]),
            ("Comma", vec![0xBC]),
            ("Period", vec![0xBE]),
            ("Slash", vec![0xBF]),
            ("CapsLock", vec![0x14]),
            ("Home", vec![0x24]),
            ("End", vec![0x23]),
            ("PageUp", vec![0x21]),
            ("PageDown", vec![0x22]),
            ("Insert", vec![0x2D]),
            ("Delete", vec![0x2E]),
            ("LeftShift", vec![0xA0]),
            ("RightShift", vec![0xA1]),
            ("LeftCtrl", vec![0xA2]),
            ("RightCtrl", vec![0xA3]),
            ("LeftAlt", vec![0xA4]),
            ("RightAlt", vec![0xA5]),
            // What the names that were there before stand for has not moved.
            ("Shift", vec![0xA0, 0xA1]),
            ("Ctrl", vec![0xA2, 0xA3]),
            ("Alt", vec![0xA4, 0xA5]),
            ("Control", vec![0xA2, 0xA3]),
            ("Escape", vec![0x1B]),
            ("Return", vec![0x0D]),
            ("Back", vec![0x08]),
            ("`", vec![0xC0]),
            ("Quote", vec![0xC0]),
            ("Mouse1", vec![0x01]),
            ("MouseRight", vec![0x02]),
            ("Mouse5", vec![0x06]),
            ("w", vec![b'W']),
            ("7", vec![b'7']),
            (" Space ", vec![0x20]),
        ] {
            assert_eq!(virtual_keys(name), Some(keys), "{name}");
        }
        for name in ["", "F13", "Num10", "Shift+W", "space", "None", "Menu"] {
            assert_eq!(virtual_keys(name), None, "{name:?}");
        }
    }

    /// A key has one name of its own, which a cap can say: no name is listed
    /// twice, no two names stand for the same keys, and each name, and each
    /// other spelling of one, has a cap.
    #[test]
    fn every_key_name_is_listed_once_and_has_a_cap() {
        for (at, &(name, keys, cap)) in KEY_NAMES.iter().enumerate() {
            for &(other, other_keys, _) in &KEY_NAMES[at + 1..] {
                assert_ne!(name, other);
                assert_ne!(keys, other_keys, "{name} and {other}");
            }
            assert!(!cap.is_empty() && cap.is_ascii(), "{name} -> {cap}");
            assert_eq!(cap_name(name), Some(cap));
        }
        for &(alias, of) in KEY_ALIASES {
            assert_eq!(virtual_keys(alias), virtual_keys(of), "{alias}");
            assert_eq!(cap_name(alias), cap_name(of), "{alias}");
            assert!(cap_name(of).is_some(), "{of}");
        }
        assert_eq!(cap_name("RightShift"), Some("RShift"));
        assert_eq!(cap_name("Minus"), Some("-"));
        assert_eq!(cap_name("7"), Some("7"));
    }

    #[test]
    fn a_cap_says_the_first_row_that_names_the_input() {
        let found = super::caps([
            ("Thumb", button(A)),
            ("CapsLock", button(A)),
            ("Shift", button(A)),
        ]);
        assert_eq!(found.first(), Some(&(button(A), "Caps")));
        // Then the mouse's four ways of the right stick, and no more for A.
        assert_eq!(found.len(), 5);
    }

    #[test]
    fn a_name_no_cap_says_has_no_label() {
        assert_eq!(cap_name(""), None);
        assert_eq!(cap_name("Thumb"), None);
        assert_eq!(cap_name("WheelUp"), None);
        assert_eq!(cap_name("W"), Some("W"));
        assert_eq!(cap_name("Q"), Some("Q"));
        assert_eq!(cap_name("MouseLeft"), Some("LMB"));
        assert_eq!(cap_name("Esc"), Some("Esc"));
        assert_eq!(cap_name("Backspace"), Some("Backspace"));
    }

    #[test]
    fn the_layer_and_the_device_are_one_atomic_each() {
        set_layer(Layer::OnFoot);
        set_device(Device::Keys);
        assert_eq!((layer(), device()), (Layer::OnFoot, Device::Keys));

        set_layer(Layer::Driving);
        set_device(Device::Pad);
        assert_eq!((layer(), device()), (Layer::Driving, Device::Pad));

        set_device(Device::Keys);
        assert_eq!(device(), Device::Keys);
        set_layer(Layer::OnFoot);
        assert_eq!(layer(), Layer::OnFoot);
    }

    /// The probe logs at most one line a second per source, and only when its
    /// switch is on (`MIX_INPUT_SIGNAL_PROBE`).
    #[test]
    fn the_signal_probe_logs_a_line_a_second_per_source() {
        let mut probe = SignalProbe {
            on: Some(true),
            ..SignalProbe::new()
        };
        // The first line of each source goes at once, then one a second.
        assert!(probe.due(ProbeSource::Rumble, 0));
        assert!(!probe.due(ProbeSource::Rumble, 999_999));
        assert!(probe.due(ProbeSource::Rumble, 1_000_000));
        assert!(!probe.due(ProbeSource::Rumble, 1_500_000));
        // One source does not hold the other back.
        assert!(probe.due(ProbeSource::Request, 1_500_000));
        // Off unless the switch is on: the environment here does not set it.
        let mut off = SignalProbe::new();
        assert!(!off.on());
        assert!(!off.due(ProbeSource::Rumble, 10_000_000));
    }

    #[test]
    fn a_table_only_sends_inputs_the_configuration_can_name() {
        for &(name, input) in ON_FOOT.iter().chain(&DRIVING) {
            assert!(
                super::NAMED.iter().any(|&(_, known)| known == input),
                "{name} {input:?}"
            );
            assert!(cap_name(name).is_some(), "{name}");
        }
        // `[input.keys]` names pad inputs, not keys.
        assert_eq!(
            PadInput::from_name("LeftStickUp"),
            Some(stick(super::Axis::LeftY, 1))
        );
        assert_eq!(PadInput::from_name("W"), None);
    }

    #[test]
    fn gta_v_pc_default_keybinds_are_present_and_preserve_primary_caps() {
        let on_foot = rows(Layer::OnFoot);
        for &(name, input) in &[
            ("M", button(VIEW)),
            ("Z", button(super::DOWN)),
            ("Alt", button(super::DOWN)),
            ("G", button(super::LEFT)),
            ("T", button(UP)),
        ] {
            assert!(
                on_foot.contains(&(name, input)),
                "missing on-foot binding {name} -> {input:?}"
            );
        }

        let driving = rows(Layer::Driving);
        assert!(driving.contains(&("X", button(A))));
        assert!(driving.contains(&("Tab", button(X))));
        // In Driving mode, Space becomes Handbrake (RB) so Tab takes X (weapon switch).
        assert_eq!(label(Device::Keys, Layer::Driving, button(X)), Some("Tab"));
        // Primary on-foot prompt caps stay intact.
        assert_eq!(label(Device::Keys, Layer::OnFoot, button(VIEW)), Some("V"));
        assert_eq!(label(Device::Keys, Layer::OnFoot, button(UP)), Some("Up"));
        assert_eq!(
            label(Device::Keys, Layer::OnFoot, button(super::LEFT)),
            Some("Left")
        );
    }
}
