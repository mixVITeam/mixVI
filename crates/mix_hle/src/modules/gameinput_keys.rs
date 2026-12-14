//! macOS port: the `[input]` layout (`docs/plans/keyboard-mouse.md`). Keys and
//! mouse buttons fold into the pad inputs the title already reads, so the
//! title's own action tables do the work and nothing here needs PC support
//! from it. A child of `gameinput`, like `gameinput_menu.rs`: the host feeds
//! it, the rule here is plain Rust.
//!
//! Two layers over one pad: **on foot** (the base) and **driving**, which
//! replaces only the rows that clash. The tables, the key names, the pad's
//! bits and the layers are `mix_core`'s (`mix_core::input`), so the key caps the
//! prompts draw read the same rows this fold sends. A car's throttle and brake are the
//! triggers on a GTA-style pad, not the left stick, so `W` has to send the
//! left stick on foot and the right trigger in a car, so the layer has to be
//! right. `` ` `` flips it, and `[input] enter_or_leave` adds a key that flips
//! it on release for anyone who wants one. The layer shows in the window title
//! and in one log line.
//!
//! Pad buttons follow the GTA console layout; keys follow the consensus of six
//! PC titles in the genre (`~/MIXVI-runs/kbm/layout-research.md`). The title's
//! own bindings are packed in an archive we cannot read, so every row can be
//! moved with one line of `[input.keys]` and the manual checks confirm them.

use std::cmp::Reverse;
use std::collections::BTreeMap;

use mix_core::config::{Input, Layout as Configured};
use mix_core::input::{Axis, DRIVING, KEY_NAMES, Layer, ON_FOOT, PadInput};
use mix_core::input::{button, set_cap_rows, stick, trigger};

/// The virtual keys a row's name stands for (`mix_core::input::KEY_NAMES`):
/// both Shift keys, for one, since that is how devices report a modifier.
pub(super) use mix_core::input::virtual_keys;

use super::PadState;
use super::{A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, RIGHT};
use super::{RIGHT_SHOULDER, RIGHT_STICK, UP, VIEW, X, Y};

/// `` ` ``, the key under Esc: flips the layer and sends nothing.
pub(super) const RESYNC: u8 = 0xC0;
/// The five mouse buttons' virtual keys: left, right, middle, 4 and 5.
pub(super) const BUTTONS: [u8; 5] = [0x01, 0x02, 0x04, 0x05, 0x06];
/// The left button: the one a click takes the pointer back with.
pub(super) const LEFT_BUTTON: u8 = BUTTONS[0];

/// Sends one of the layout's inputs on `pad`; two keys on one input do not add
/// up past full deflection.
fn apply(input: PadInput, pad: &mut PadState) {
    match input {
        PadInput::Button(bit) => pad.buttons |= bit,
        PadInput::Trigger { left: true } => pad.left_trigger = 1.0,
        PadInput::Trigger { left: false } => pad.right_trigger = 1.0,
        PadInput::Axis { axis, direction } => {
            let sent = f32::from(direction);
            let axis = match axis {
                Axis::LeftX => &mut pad.left_x,
                Axis::LeftY => &mut pad.left_y,
                Axis::RightX => &mut pad.right_x,
                Axis::RightY => &mut pad.right_y,
            };
            *axis = (*axis + sent).clamp(-1.0, 1.0);
        }
    }
}

/// One line of the layout: the keys that send `input`.
#[derive(Clone, Debug, PartialEq)]
struct Row {
    /// The name `[input.keys]` moves the row by.
    name: String,
    keys: Vec<u8>,
    input: PadInput,
    /// A line of `[input.keys]` bound it, so a cap says its key first.
    bound: bool,
}

impl Row {
    /// Takes `keys` from the row. A row for both sides of a modifier that is
    /// left with one is that side's, and its name (so its cap) says which.
    fn release(&mut self, keys: &[u8]) {
        let held = self.keys.len();
        self.keys.retain(|key| !keys.contains(key));
        if self.keys.len() < held
            && let Some(&(name, ..)) = KEY_NAMES.iter().find(|(_, own, _)| *own == self.keys)
        {
            name.clone_into(&mut self.name);
        }
    }
}

/// `console`: the keys keyboard play had before keyboard and mouse support,
/// row for row.
const CONSOLE: [(&str, PadInput); 24] = [
    ("Esc", button(MENU)),
    ("Tab", button(VIEW)),
    ("Enter", button(A)),
    ("Backspace", button(B)),
    ("X", button(X)),
    ("Y", button(Y)),
    ("Up", button(UP)),
    ("Down", button(DOWN)),
    ("Left", button(LEFT)),
    ("Right", button(RIGHT)),
    ("Q", button(LEFT_SHOULDER)),
    ("E", button(RIGHT_SHOULDER)),
    ("F", button(LEFT_STICK)),
    ("H", button(RIGHT_STICK)),
    ("W", stick(Axis::LeftY, 1)),
    ("S", stick(Axis::LeftY, -1)),
    ("A", stick(Axis::LeftX, -1)),
    ("D", stick(Axis::LeftX, 1)),
    ("I", stick(Axis::RightY, 1)),
    ("K", stick(Axis::RightY, -1)),
    ("J", stick(Axis::RightX, -1)),
    ("L", stick(Axis::RightX, 1)),
    ("Z", trigger(true)),
    ("C", trigger(false)),
];

/// The rows of a table, with each name turned into its virtual keys.
fn rows(table: &[(&str, PadInput)]) -> Vec<Row> {
    table
        .iter()
        .map(|&(name, input)| Row {
            name: name.to_owned(),
            keys: virtual_keys(name).unwrap_or_default(),
            input,
            bound: false,
        })
        .collect()
}

/// Takes `keys` from every row but the one at `but`, and drops the rows left
/// with no key.
fn release(rows: &mut Vec<Row>, keys: &[u8], but: Option<usize>) {
    for (index, row) in rows.iter_mut().enumerate() {
        if Some(index) != but {
            row.release(keys);
        }
    }
    rows.retain(|row| !row.keys.is_empty());
}

/// One `[input.keys]` line: the key it names, and what that key is to send, if
/// anything.
struct Line {
    driving: bool,
    name: String,
    keys: Vec<u8>,
    /// `None` for `"None"`: the key sends nothing.
    input: Option<PadInput>,
}

/// Puts `row` among `rows`: the row of that name is replaced, else the row
/// whose keys are the same — `[input.keys]` names a key, and an alias in
/// `virtual_keys` (`"Escape"` for `"Esc"`) moves that row rather than adding a
/// second one for the same key — else it is added. Its keys then leave every
/// other row, so that `"LeftShift"` takes the left key from the row for both
/// and no key sends two rows' inputs. A row that says what the table already
/// does changes nothing, its caps included.
fn set(rows: &mut Vec<Row>, row: Row) {
    let as_before = |key: &u8| {
        rows.iter()
            .any(|r| r.input == row.input && r.keys.contains(key))
    };
    if row.keys.iter().all(as_before) {
        return;
    }
    let found = rows
        .iter()
        .position(|r| r.name.eq_ignore_ascii_case(&row.name))
        .or_else(|| rows.iter().position(|r| r.keys == row.keys));
    let taken = row.keys.clone();
    let at = match found {
        Some(index) => {
            rows[index] = row;
            index
        }
        None => {
            rows.push(row);
            rows.len() - 1
        }
    };
    release(rows, &taken, Some(at));
}

/// The `[input]` layout: the two layers' tables, and whether the layer flips.
#[derive(Debug)]
pub(super) struct Layout {
    on_foot: Vec<Row>,
    driving: Vec<Row>,
    /// `pc`: two layers, and the mouse turning the right stick.
    pc: bool,
}

impl Layout {
    /// The layout `input` names, with its `[input.keys]` rows over it.
    pub(super) fn new(input: &Input) -> Layout {
        Layout::read(input, true)
    }

    /// [`Layout::new`], saying what it left out only with `log`.
    fn read(input: &Input, log: bool) -> Layout {
        let mut layout = match input.layout {
            Configured::Pc => {
                let on_foot = rows(&ON_FOOT);
                Layout {
                    driving: driving_table(&on_foot),
                    on_foot,
                    pc: true,
                }
            }
            Configured::Console => Layout {
                on_foot: rows(&CONSOLE),
                driving: Vec::new(),
                pc: false,
            },
        };
        layout.overridden(&input.keys, log);
        layout
    }

    /// The rows of `layer` as the prompts' caps read them: a cap says one key
    /// for each input, so the rows `[input.keys]` bound come first.
    fn cap_rows(&self, layer: Layer) -> Vec<(String, PadInput)> {
        let mut rows = self.table(layer).to_vec();
        rows.sort_by_key(|row| !row.bound);
        rows.into_iter().map(|row| (row.name, row.input)).collect()
    }

    /// `pc`: two layers, and the mouse on the right stick.
    pub(super) fn pc(&self) -> bool {
        self.pc
    }

    /// The pad `held` (virtual keys) sends in `layer`.
    pub(super) fn fold(&self, layer: Layer, held: &[u8]) -> PadState {
        // The console layout has one layer: a flip must not empty the pad.
        let layer = if self.pc { layer } else { Layer::OnFoot };
        let mut pad = PadState::default();
        for row in self.table(layer) {
            if row.keys.iter().any(|key| held.contains(key)) {
                apply(row.input, &mut pad);
            }
        }
        pad
    }

    fn table(&self, layer: Layer) -> &[Row] {
        match layer {
            Layer::OnFoot => &self.on_foot,
            Layer::Driving => &self.driving,
        }
    }

    /// `[input.keys]`: one line per key, `drive.` for the driving layer. The
    /// lines for both layers come first and the `drive.` ones over them, and
    /// among each the lines for both sides of a modifier before those for one,
    /// so that the narrower line has the last word. `"None"` frees a key: in
    /// both layers unless a `drive.` line binds it, or with `drive.` only in a
    /// car, where it does not fall back to its on-foot row.
    fn overridden(&mut self, keys: &BTreeMap<String, String>, log: bool) {
        let mut lines = Vec::new();
        for (name, input) in keys {
            let (name, driving) = match name.trim().strip_prefix("drive.") {
                Some(key) => (key.trim(), true),
                None => (name.trim(), false),
            };
            let input = if input.trim().eq_ignore_ascii_case("None") {
                None
            } else if let Some(input) = PadInput::from_name(input) {
                Some(input)
            } else {
                if log {
                    tracing::warn!(
                        key = name,
                        value = input,
                        "input.keys: no pad input by that name; the row stays as it is"
                    );
                }
                continue;
            };
            let Some(keys) = virtual_keys(name) else {
                if log {
                    tracing::warn!(
                        key = name,
                        "input.keys: no key by that name; the row stays as it is"
                    );
                }
                continue;
            };
            if driving && !self.pc {
                if log {
                    tracing::warn!(
                        key = name,
                        "input.keys: the console layout has one layer; 'drive.' is left out"
                    );
                }
                continue;
            }
            lines.push(Line {
                driving,
                name: name.to_owned(),
                keys,
                input,
            });
        }
        // Among lines of one width, the ones that free a key go first.
        lines.sort_by_key(|line| (line.driving, Reverse(line.keys.len()), line.input.is_some()));
        // A driving row holds its key in a car whatever a line says on foot,
        // until a line frees the key.
        let mut held: Vec<u8> = driving_rows()
            .into_iter()
            .flat_map(|row| row.keys)
            .collect();
        for line in lines {
            let Some(input) = line.input else {
                if !line.driving {
                    release(&mut self.on_foot, &line.keys, None);
                    held.retain(|key| !line.keys.contains(key));
                }
                release(&mut self.driving, &line.keys, None);
                continue;
            };
            let row = Row {
                name: line.name,
                keys: line.keys,
                input,
                bound: true,
            };
            if line.driving {
                set(&mut self.driving, row);
                continue;
            }
            if self.pc {
                let mut car = row.clone();
                car.release(&held);
                if !car.keys.is_empty() {
                    set(&mut self.driving, car);
                }
            }
            set(&mut self.on_foot, row);
        }
    }
}

/// The driving table: the on-foot rows with the driving rows over them.
fn driving_table(on_foot: &[Row]) -> Vec<Row> {
    let mut rows = on_foot.to_vec();
    for row in driving_rows() {
        set(&mut rows, row);
    }
    rows
}

fn driving_rows() -> Vec<Row> {
    DRIVING
        .iter()
        .map(|&(name, input)| Row {
            name: name.to_owned(),
            keys: virtual_keys(name).unwrap_or_default(),
            input,
            bound: false,
        })
        .collect()
}

/// Hands the prompts (`mix_core::input`) the rows the fold reads, so that the
/// cap of a key `[input.keys]` moved says the new key.
pub(super) fn publish_caps(input: &Input) {
    let layout = Layout::read(input, false);
    set_cap_rows(
        layout.cap_rows(Layer::OnFoot),
        layout.cap_rows(Layer::Driving),
    );
}

/// The scripted keys (`MIX_KEYS`) as a pad. Their names are the console
/// table's, whatever `[input]` says, so a route plays the same in either
/// layout.
#[cfg(any(test, feature = "diagnostics"))]
pub(super) fn console_fold(keys: &[super::KeyState]) -> PadState {
    static CONSOLE_LAYOUT: std::sync::LazyLock<Layout> = std::sync::LazyLock::new(|| Layout {
        on_foot: rows(&CONSOLE),
        driving: Vec::new(),
        pc: false,
    });
    let held: Vec<u8> = keys.iter().map(|k| k.virtual_key).collect();
    CONSOLE_LAYOUT.fold(Layer::OnFoot, &held)
}

/// The two layers and the keys that change them: `[input] resync` on its press
/// (it sends nothing at all), and, when `[input] enter_or_leave` names one, a
/// second key on its release. The release flip is off by default: on foot the
/// key would be `F`, which opens doors and starts interactions far more often
/// than it enters a car, and a wrong layer on foot turns `W` into a trigger
/// press.
#[derive(Debug)]
pub(super) struct Flipper {
    layer: Layer,
    enter: bool,
    resync: bool,
    /// `[input] enter_or_leave`, which flips when it comes up; none by default.
    enter_keys: Vec<u8>,
    /// `[input] resync`, which is in no table.
    resync_keys: Vec<u8>,
}

impl Flipper {
    pub(super) fn new(input: &Input) -> Flipper {
        let enter_keys = match input.enter_or_leave.as_deref() {
            None => Vec::new(),
            Some(key) => virtual_keys(key).unwrap_or_else(|| {
                tracing::warn!(
                    key,
                    "input.enter_or_leave: no key by that name; no key flips on its release"
                );
                Vec::new()
            }),
        };
        let resync_keys = match virtual_keys(&input.resync) {
            Some(keys) => keys,
            None => {
                tracing::warn!(
                    key = input.resync,
                    "input.resync: no key by that name; `` ` `` stays the resync key"
                );
                vec![RESYNC]
            }
        };
        Flipper {
            layer: Layer::OnFoot,
            enter: false,
            resync: false,
            enter_keys,
            resync_keys,
        }
    }

    /// The layer in force.
    pub(super) fn layer(&self) -> Layer {
        self.layer
    }

    /// Discard a press interrupted by disabling keyboard input.
    pub(super) fn clear_pressed(&mut self) {
        self.enter = false;
        self.resync = false;
    }

    /// The keys of one poll: `Some(layer)` when the layer changed.
    pub(super) fn step(&mut self, held: &[u8]) -> Option<Layer> {
        let enter = held.iter().any(|key| self.enter_keys.contains(key));
        let resync = held.iter().any(|key| self.resync_keys.contains(key));
        let changed = (self.enter && !enter) || (resync && !self.resync);
        self.enter = enter;
        self.resync = resync;
        changed.then(|| self.toggle())
    }

    pub(super) fn toggle(&mut self) -> Layer {
        self.layer = match self.layer {
            Layer::OnFoot => Layer::Driving,
            Layer::Driving => Layer::OnFoot,
        };
        self.layer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mix_core::config::Mouse;
    use mix_core::input::{Device, NAMED, caps, label};

    fn layout(layout: Configured) -> Layout {
        Layout::new(&Input {
            layout,
            ..Default::default()
        })
    }

    fn pc() -> Layout {
        layout(Configured::Pc)
    }

    /// Sends `keys` through the layout and gives the pad it reaches.
    fn fold(layout: &Layout, layer: Layer, keys: &[u8]) -> PadState {
        layout.fold(layer, keys)
    }

    /// The console layout has no driving layer, so its keys work whatever
    /// the layer says.
    #[test]
    fn the_console_layout_ignores_the_layer() {
        let console = layout(Configured::Console);
        for key in *b"IJKL" {
            assert_eq!(
                fold(&console, Layer::Driving, &[key]),
                fold(&console, Layer::OnFoot, &[key]),
            );
        }
        assert_ne!(fold(&console, Layer::Driving, b"I"), PadState::default());
    }

    fn axes(pad: PadState) -> (f32, f32, f32, f32) {
        (pad.left_x, pad.left_y, pad.right_x, pad.right_y)
    }

    /// Every row is a key name and a pad input with a name of its own, and no
    /// name is used twice, so `[input.keys]` can move any row of either layer.
    #[test]
    fn every_row_is_a_key_and_a_pad_input_we_can_name() {
        for table in [&ON_FOOT[..], &DRIVING[..], &CONSOLE[..]] {
            let mut seen: Vec<&str> = Vec::new();
            for (name, input) in table {
                assert!(virtual_keys(name).is_some(), "{name} is not a key");
                let named = NAMED
                    .iter()
                    .find(|(_, each)| each == input)
                    .map(|(named, _)| *named);
                assert!(named.is_some(), "{name} sends an input with no name");
                // And that name is the one the config can move it by.
                assert_eq!(PadInput::from_name(named.unwrap()), Some(*input));
                // One row per key name: nothing is shadowed.
                assert!(!seen.contains(name), "{name} is in the table twice");
                seen.push(name);
            }
        }
        // The names themselves are unique ...
        let mut named: Vec<&str> = NAMED.iter().map(|(name, _)| *name).collect();
        let all = named.len();
        named.sort_unstable();
        named.dedup();
        assert_eq!(named.len(), all);
        // ... and the pc tables together send every one of them but the right
        // stick's own edges, which are the mouse's.
        let name_of = |input: &PadInput| -> &'static str {
            NAMED
                .iter()
                .find(|(_, each)| each == input)
                .map(|(name, _)| *name)
                .unwrap()
        };
        let mut sent: Vec<&str> = ON_FOOT
            .iter()
            .chain(DRIVING.iter())
            .map(|(_, input)| name_of(input))
            .collect();
        sent.sort_unstable();
        sent.dedup();
        for (name, _) in NAMED.iter().filter(|(name, _)| !name.starts_with("RightStick")) {
            assert!(sent.contains(name), "{name} is sent by no row");
        }
    }

    #[test]
    fn the_pc_layout_sends_the_plan_tables() {
        let pc = pc();
        // WASD walks and strafes.
        assert_eq!(
            axes(fold(&pc, Layer::OnFoot, b"W")),
            (0.0, 1.0, 0.0, 0.0)
        );
        assert_eq!(
            axes(fold(&pc, Layer::OnFoot, b"A")),
            (-1.0, 0.0, 0.0, 0.0)
        );
        // W and D at once are a full diagonal.
        assert_eq!(
            axes(fold(&pc, Layer::OnFoot, b"WD")),
            (1.0, 1.0, 0.0, 0.0)
        );
        // The mouse buttons are the triggers on foot: right aims, left fires.
        let aim = fold(&pc, Layer::OnFoot, &[0x02]);
        assert_eq!((aim.left_trigger, aim.right_trigger), (1.0, 0.0));
        let fire = fold(&pc, Layer::OnFoot, &[0x01]);
        assert_eq!((fire.left_trigger, fire.right_trigger), (0.0, 1.0));
        // Shift is A, Space X, R B, F Y, E the d-pad's right, Q the right
        // shoulder, Tab the left one, Ctrl the left stick's click, C the right
        // one's, V the View button.
        assert_eq!(fold(&pc, Layer::OnFoot, &[0xA0]).buttons, A);
        assert_eq!(fold(&pc, Layer::OnFoot, &[0xA1]).buttons, A);
        assert_eq!(fold(&pc, Layer::OnFoot, &[0x20]).buttons, X);
        assert_eq!(fold(&pc, Layer::OnFoot, b"R").buttons, B);
        assert_eq!(fold(&pc, Layer::OnFoot, b"F").buttons, Y);
        assert_eq!(fold(&pc, Layer::OnFoot, b"E").buttons, RIGHT);
        assert_eq!(fold(&pc, Layer::OnFoot, b"Q").buttons, RIGHT_SHOULDER);
        assert_eq!(fold(&pc, Layer::OnFoot, &[0x09]).buttons, LEFT_SHOULDER);
        assert_eq!(fold(&pc, Layer::OnFoot, &[0xA2]).buttons, LEFT_STICK);
        assert_eq!(fold(&pc, Layer::OnFoot, b"C").buttons, RIGHT_STICK);
        assert_eq!(fold(&pc, Layer::OnFoot, b"V").buttons, VIEW);
        // The arrows are the d-pad; Enter and Backspace are A and B.
        for (key, button) in [
            (0x26, UP),
            (0x28, DOWN),
            (0x25, LEFT),
            (0x27, RIGHT),
            (0x0D, A),
            (0x08, B),
        ] {
            assert_eq!(fold(&pc, Layer::OnFoot, &[key]).buttons, button);
        }
        // Two keys reach one pad input.
        assert_eq!(fold(&pc, Layer::OnFoot, &[0x1B, b'P']).buttons, MENU);
        assert_eq!(fold(&pc, Layer::OnFoot, &[0x0D, 0xA0]).buttons, A);
    }

    #[test]
    fn the_driving_layer_sends_the_triggers_and_keeps_the_rest() {
        let pc = pc();
        // In a car W is the throttle and the left stick stays centred, so
        // walking forward cannot fire.
        let throttle = fold(&pc, Layer::Driving, b"W");
        assert_eq!(throttle.right_trigger, 1.0);
        assert_eq!(throttle.left_y, 0.0);
        assert_eq!(throttle.left_trigger, 0.0);
        // On foot, the other way round.
        let walk = fold(&pc, Layer::OnFoot, b"W");
        assert_eq!((walk.right_trigger, walk.left_y), (0.0, 1.0));
        let brake = fold(&pc, Layer::Driving, b"S");
        assert_eq!((brake.left_trigger, brake.left_y), (1.0, 0.0));
        // A and D steer; Space is the handbrake; Shift and Ctrl lean.
        assert_eq!(
            axes(fold(&pc, Layer::Driving, b"A")),
            (-1.0, 0.0, 0.0, 0.0)
        );
        assert_eq!(fold(&pc, Layer::Driving, &[0x20]).buttons, RIGHT_SHOULDER);
        assert_eq!(
            axes(fold(&pc, Layer::Driving, &[0xA0])),
            (0.0, 1.0, 0.0, 0.0)
        );
        assert_eq!(
            axes(fold(&pc, Layer::Driving, &[0xA3])),
            (0.0, -1.0, 0.0, 0.0)
        );
        // Both mouse buttons are the shoulder; E the horn is the left
        // stick's click; Q the radio and H the headlights.
        assert_eq!(fold(&pc, Layer::Driving, &[0x01]).buttons, LEFT_SHOULDER);
        assert_eq!(fold(&pc, Layer::Driving, &[0x02]).buttons, LEFT_SHOULDER);
        assert_eq!(fold(&pc, Layer::Driving, b"E").buttons, LEFT_STICK);
        assert_eq!(fold(&pc, Layer::Driving, b"Q").buttons, LEFT);
        assert_eq!(fold(&pc, Layer::Driving, b"H").buttons, RIGHT);
        // Rows the driving layer does not name fall through to on foot.
        assert_eq!(fold(&pc, Layer::Driving, b"R").buttons, B);
        assert_eq!(fold(&pc, Layer::Driving, b"C").buttons, RIGHT_STICK);
        assert_eq!(fold(&pc, Layer::Driving, &[0x1B]).buttons, MENU);
    }

    #[test]
    fn selecting_driving_swaps_both_pedals_and_switching_back_restores_walking() {
        let layout = pc();
        let mut layer = Flipper::new(&Input::default());
        for expected in [Layer::OnFoot, Layer::Driving, Layer::OnFoot] {
            let w = layout.fold(layer.layer(), b"W");
            let s = layout.fold(layer.layer(), b"S");
            assert_eq!(layer.layer(), expected);
            if expected == Layer::Driving {
                assert_eq!(w, PadState { right_trigger: 1.0, ..PadState::default() });
                assert_eq!(s, PadState { left_trigger: 1.0, ..PadState::default() });
            } else {
                assert_eq!(w, PadState { left_y: 1.0, ..PadState::default() });
                assert_eq!(s, PadState { left_y: -1.0, ..PadState::default() });
            }
            layer.toggle();
        }
    }

    /// `[input] enter_or_leave = 'F'`: the release flip the earlier build had,
    /// beside the resync key's press.
    #[test]
    fn a_named_enter_or_leave_key_flips_the_layer_on_its_release() {
        let input = Input {
            enter_or_leave: Some("F".to_owned()),
            ..Default::default()
        };
        let mut flip = Flipper::new(&input);
        assert_eq!(flip.layer(), Layer::OnFoot);
        // Held: not yet.
        assert_eq!(flip.step(b"F"), None);
        assert_eq!(flip.layer(), Layer::OnFoot);
        // Released: driving.
        assert_eq!(flip.step(&[]), Some(Layer::Driving));
        assert_eq!(flip.layer(), Layer::Driving);
        // Held and released again: on foot.
        assert_eq!(flip.step(b"F"), None);
        assert_eq!(flip.step(&[]), Some(Layer::OnFoot));
        // `` ` `` flips on its press, and only once while it is held.
        assert_eq!(flip.step(&[RESYNC]), Some(Layer::Driving));
        assert_eq!(flip.step(&[RESYNC]), None);
        assert_eq!(flip.step(&[]), None);
        assert_eq!(flip.step(&[RESYNC]), Some(Layer::OnFoot));
    }

    /// Out of the box only the resync key flips: `F` opens a door far more
    /// often than it enters a car, and a flip on foot turns `W` into the right
    /// trigger. `[input] enter_or_leave` names a release key for anyone who
    /// wants one, and `[input.keys]` does not move either flip.
    #[test]
    fn only_the_resync_key_flips_the_layer_by_default() {
        let mut flip = Flipper::new(&Input::default());
        // F sends Y and nothing else: no flip, held or released.
        assert_eq!(fold(&pc(), Layer::OnFoot, b"F").buttons, Y);
        assert_eq!(flip.step(b"F"), None);
        assert_eq!(flip.step(&[]), None);
        // The backquote flips, on its press.
        assert_eq!(flip.step(&[RESYNC]), Some(Layer::Driving));
        // Moving the row that sends Y does not move the flip: no key does
        // unless `enter_or_leave` names it.
        let mut keys = BTreeMap::new();
        keys.insert("R".to_owned(), "Y".to_owned());
        let input = Input {
            keys,
            ..Default::default()
        };
        let mut flip = Flipper::new(&input);
        assert_eq!(fold(&Layout::new(&input), Layer::OnFoot, b"R").buttons, Y);
        assert_eq!(flip.step(b"R"), None);
        assert_eq!(flip.step(&[]), None);
        // And both flips move when `[input]` names other keys.
        let input = Input {
            enter_or_leave: Some("R".to_owned()),
            resync: "Z".to_owned(),
            ..Default::default()
        };
        let mut flip = Flipper::new(&input);
        assert_eq!(flip.step(b"R"), None);
        assert_eq!(flip.step(&[]), Some(Layer::Driving));
        assert_eq!(flip.step(b"F"), None);
        assert_eq!(flip.step(&[RESYNC]), None);
        assert_eq!(flip.step(b"Z"), Some(Layer::OnFoot));
        assert_eq!(flip.step(b"Z"), None);
        // A name no key has flips nothing, and the resync stays the backquote.
        let input = Input {
            enter_or_leave: Some("Nonexistent".to_owned()),
            ..Default::default()
        };
        let mut flip = Flipper::new(&input);
        assert_eq!(flip.step(b"F"), None);
        assert_eq!(flip.step(&[]), None);
        assert_eq!(flip.step(&[RESYNC]), Some(Layer::Driving));
    }

    /// The resync key sends nothing at all: it is in no table.
    #[test]
    fn backquote_reaches_no_pad_input() {
        let pc = pc();
        for layer in [Layer::OnFoot, Layer::Driving] {
            assert_eq!(fold(&pc, layer, &[RESYNC]), PadState::default());
        }
    }

    #[test]
    fn the_console_layout_is_todays_keys_row_for_row() {
        let console = layout(Configured::Console);
        // What `FALLBACK_BUTTONS` and `fallback` sent before the layout.
        let keys = [
            (0x1B, MENU, 0.0, 0.0, 0.0),
            (0x09, VIEW, 0.0, 0.0, 0.0),
            (0x0D, A, 0.0, 0.0, 0.0),
            (0x08, B, 0.0, 0.0, 0.0),
            (b'X', X, 0.0, 0.0, 0.0),
            (b'Y', Y, 0.0, 0.0, 0.0),
            (0x26, UP, 0.0, 0.0, 0.0),
            (0x28, DOWN, 0.0, 0.0, 0.0),
            (0x25, LEFT, 0.0, 0.0, 0.0),
            (0x27, RIGHT, 0.0, 0.0, 0.0),
            (b'Q', LEFT_SHOULDER, 0.0, 0.0, 0.0),
            (b'E', RIGHT_SHOULDER, 0.0, 0.0, 0.0),
            (b'F', LEFT_STICK, 0.0, 0.0, 0.0),
            (b'H', RIGHT_STICK, 0.0, 0.0, 0.0),
            (b'W', 0, 0.0, 1.0, 0.0),
            (b'S', 0, 0.0, -1.0, 0.0),
            (b'A', 0, -1.0, 0.0, 0.0),
            (b'D', 0, 1.0, 0.0, 0.0),
            (b'Z', 0, 0.0, 0.0, 1.0),
            (b'C', 0, 0.0, 0.0, -1.0),
        ];
        for (key, buttons, left_x, left_y, trigger) in keys {
            let pad = fold(&console, Layer::OnFoot, &[key]);
            assert_eq!(pad.buttons, buttons, "{key:#x}");
            assert_eq!((pad.left_x, pad.left_y), (left_x, left_y), "{key:#x}");
            let trigger = if trigger > 0.0 {
                (1.0, 0.0)
            } else if trigger < 0.0 {
                (0.0, 1.0)
            } else {
                (0.0, 0.0)
            };
            assert_eq!((pad.left_trigger, pad.right_trigger), trigger, "{key:#x}");
        }
        // I J K L are the right stick, and the mouse is not a device here.
        assert_eq!(
            axes(fold(&console, Layer::OnFoot, b"I")),
            (0.0, 0.0, 0.0, 1.0)
        );
        assert_eq!(
            axes(fold(&console, Layer::OnFoot, b"J")),
            (0.0, 0.0, -1.0, 0.0)
        );
        assert_eq!(
            axes(fold(&console, Layer::OnFoot, b"K")),
            (0.0, 0.0, 0.0, -1.0)
        );
        assert_eq!(
            axes(fold(&console, Layer::OnFoot, b"L")),
            (0.0, 0.0, 1.0, 0.0)
        );
        assert_eq!(fold(&console, Layer::OnFoot, &[0x01]), PadState::default());
    }

    /// The scripted keys keep the console table's names, whatever `[input]`
    /// says, so a `MIX_KEYS` route plays the same in either layout.
    #[test]
    fn the_scripted_keys_use_the_console_table() {
        let key = |virtual_key: u8| super::super::KeyState {
            virtual_key,
            ..Default::default()
        };
        let pad = console_fold(&[key(b'L'), key(0x0D)]);
        assert_eq!((pad.buttons, pad.right_x), (A, 1.0));
    }

    #[test]
    fn a_line_of_input_keys_moves_one_row() {
        let mut keys = BTreeMap::new();
        keys.insert("W".to_owned(), "RightStickUp".to_owned());
        keys.insert("drive.W".to_owned(), "RightStickDown".to_owned());
        keys.insert("I".to_owned(), "LeftTrigger".to_owned());
        let pc = Layout::new(&Input {
            keys,
            ..Default::default()
        });
        assert_eq!(
            axes(fold(&pc, Layer::OnFoot, b"W")),
            (0.0, 0.0, 0.0, 1.0)
        );
        assert_eq!(
            axes(fold(&pc, Layer::Driving, b"W")),
            (0.0, 0.0, 0.0, -1.0)
        );
        // A key the table does not name works too.
        assert_eq!(fold(&pc, Layer::OnFoot, b"I").left_trigger, 1.0);
        // And the driving row of a key stays what it was unless moved.
        let mut keys = BTreeMap::new();
        keys.insert("A".to_owned(), "B".to_owned());
        let pc = Layout::new(&Input {
            keys,
            ..Default::default()
        });
        assert_eq!(fold(&pc, Layer::OnFoot, b"A").buttons, B);
        assert_eq!(
            axes(fold(&pc, Layer::Driving, b"A")),
            (-1.0, 0.0, 0.0, 0.0)
        );
    }

    /// An alias of a key's name moves that row: it does not add a second row
    /// for the same virtual key, which would send both inputs at once.
    #[test]
    fn an_alias_of_a_key_moves_that_row() {
        let mut keys = BTreeMap::new();
        keys.insert("Escape".to_owned(), "A".to_owned());
        keys.insert("Back".to_owned(), "B".to_owned());
        let moved = Layout::new(&Input {
            keys,
            ..Default::default()
        });
        // Esc is A now, and no longer Menu too.
        assert_eq!(fold(&moved, Layer::OnFoot, &[0x1B]).buttons, A);
        assert_eq!(fold(&moved, Layer::Driving, &[0x1B]).buttons, A);
        // Backspace is B either way; `"Back"` did not add a second row.
        assert_eq!(fold(&moved, Layer::OnFoot, &[0x08]).buttons, B);
        // One row per key: neither table grew.
        let plain = pc();
        assert_eq!(moved.on_foot.len(), plain.on_foot.len());
        assert_eq!(moved.driving.len(), plain.driving.len());
    }

    #[test]
    fn a_line_that_names_nothing_known_changes_nothing() {
        let mut keys = BTreeMap::new();
        keys.insert("W".to_owned(), "Throttle".to_owned());
        keys.insert("Nonexistent".to_owned(), "A".to_owned());
        let pc = Layout::new(&Input {
            keys,
            ..Default::default()
        });
        assert_eq!(
            axes(fold(&pc, Layer::OnFoot, b"W")),
            (0.0, 1.0, 0.0, 0.0)
        );
        // The console layout has one layer, so 'drive.' names nothing.
        let mut keys = BTreeMap::new();
        keys.insert("drive.W".to_owned(), "RightTrigger".to_owned());
        let console = Layout::new(&Input {
            layout: Configured::Console,
            keys,
            ..Default::default()
        });
        assert_eq!(
            axes(fold(&console, Layer::OnFoot, b"W")),
            (0.0, 1.0, 0.0, 0.0)
        );
    }

    /// The pc layout with `lines` as its `[input.keys]`.
    fn with_lines(lines: &[(&str, &str)]) -> Layout {
        Layout::new(&Input {
            keys: lines
                .iter()
                .map(|&(key, input)| (key.to_owned(), input.to_owned()))
                .collect(),
            ..Default::default()
        })
    }

    /// Whatever the lines, a key is in one row of each layer, or in none.
    fn assert_one_row_per_key(layout: &Layout) {
        for table in [&layout.on_foot, &layout.driving] {
            let mut keys: Vec<u8> = table.iter().flat_map(|row| row.keys.clone()).collect();
            let all = keys.len();
            keys.sort_unstable();
            keys.dedup();
            assert_eq!(keys.len(), all, "{table:?}");
        }
    }

    #[test]
    fn input_keys_takes_the_new_key_names() {
        let layout = with_lines(&[
            ("F5", "View"),
            ("Num8", "LeftStickUp"),
            ("Comma", "Left"),
            ("PageDown", "Y"),
            ("drive.NumAdd", "RightTrigger"),
        ]);
        assert_eq!(fold(&layout, Layer::OnFoot, &[0x74]).buttons, VIEW);
        assert_eq!(fold(&layout, Layer::OnFoot, &[0x68]).left_y, 1.0);
        assert_eq!(fold(&layout, Layer::OnFoot, &[0xBC]).buttons, LEFT);
        assert_eq!(fold(&layout, Layer::Driving, &[0x22]).buttons, Y);
        assert_eq!(fold(&layout, Layer::Driving, &[0x6B]).right_trigger, 1.0);
        assert_eq!(fold(&layout, Layer::OnFoot, &[0x6B]), PadState::default());
        assert_one_row_per_key(&layout);
        // The resync key takes them too.
        let mut flip = Flipper::new(&Input {
            resync: "F12".to_owned(),
            ..Default::default()
        });
        assert_eq!(flip.step(&[0x7B]), Some(Layer::Driving));
    }

    /// A key named for one side takes only that side from the row for both,
    /// which keeps the other.
    #[test]
    fn one_side_of_a_modifier_can_be_moved_alone() {
        let layout = with_lines(&[("LeftShift", "B")]);
        // On foot: left Shift reloads, right Shift still sprints.
        assert_eq!(fold(&layout, Layer::OnFoot, &[0xA0]).buttons, B);
        assert_eq!(fold(&layout, Layer::OnFoot, &[0xA1]).buttons, A);
        // In a car both still lean: the driving row holds them.
        let lean = fold(&layout, Layer::Driving, &[0xA0]);
        assert_eq!((lean.left_y, lean.buttons), (1.0, 0));
        assert_one_row_per_key(&layout);
        // A `drive.` line takes one side of the car's row.
        let layout = with_lines(&[("drive.LeftShift", "X")]);
        assert_eq!(fold(&layout, Layer::Driving, &[0xA0]).buttons, X);
        assert_eq!(fold(&layout, Layer::Driving, &[0xA0]).left_y, 0.0);
        assert_eq!(fold(&layout, Layer::Driving, &[0xA1]).left_y, 1.0);
        assert_eq!(fold(&layout, Layer::OnFoot, &[0xA0]).buttons, A);
        assert_one_row_per_key(&layout);
    }

    /// With a line for both sides and one for a side, the side's has the last
    /// word, though its name sorts first.
    #[test]
    fn the_line_for_one_side_beats_the_line_for_both() {
        let layout = with_lines(&[("LeftShift", "B"), ("Shift", "X")]);
        assert_eq!(fold(&layout, Layer::OnFoot, &[0xA0]).buttons, B);
        assert_eq!(fold(&layout, Layer::OnFoot, &[0xA1]).buttons, X);
        assert_one_row_per_key(&layout);
        let layout = with_lines(&[("drive.LeftShift", "B"), ("drive.Shift", "X")]);
        assert_eq!(fold(&layout, Layer::Driving, &[0xA0]).buttons, B);
        assert_eq!(fold(&layout, Layer::Driving, &[0xA1]).buttons, X);
        assert_one_row_per_key(&layout);
    }

    /// Another spelling of a key the car holds leaves the car's row, as its
    /// own name does.
    #[test]
    fn another_spelling_leaves_the_cars_row_alone() {
        let layout = with_lines(&[("Control", "X"), ("Mouse1", "A")]);
        assert_eq!(fold(&layout, Layer::OnFoot, &[0xA2]).buttons, X);
        assert_eq!(fold(&layout, Layer::Driving, &[0xA2]).left_y, -1.0);
        assert_eq!(fold(&layout, Layer::OnFoot, &[0x01]).buttons, A);
        assert_eq!(
            fold(&layout, Layer::Driving, &[0x01]).buttons,
            LEFT_SHOULDER
        );
    }

    /// A line for a key the car does not hold works in both layers.
    #[test]
    fn a_key_the_car_does_not_hold_moves_in_both_layers() {
        let layout = with_lines(&[("LeftAlt", "Y")]);
        for layer in [Layer::OnFoot, Layer::Driving] {
            assert_eq!(fold(&layout, layer, &[0xA4]).buttons, Y);
            assert_eq!(fold(&layout, layer, &[0xA5]).buttons, DOWN);
        }
    }

    /// `"None"` frees a key in both layers, unless a `drive.` line binds it in
    /// a car.
    #[test]
    fn none_frees_a_key_in_both_layers() {
        let layout = with_lines(&[("R", "None"), ("W", "None"), ("Escape", "None")]);
        for layer in [Layer::OnFoot, Layer::Driving] {
            for key in [b'R', b'W', 0x1B] {
                assert_eq!(
                    fold(&layout, layer, &[key]),
                    PadState::default(),
                    "{key:#x}"
                );
            }
            // The other keys of the row's input still send it.
            assert_eq!(fold(&layout, layer, b"P").buttons, MENU);
        }
        assert_one_row_per_key(&layout);
        let layout = with_lines(&[("W", "None"), ("drive.W", "RightTrigger")]);
        assert_eq!(fold(&layout, Layer::OnFoot, b"W"), PadState::default());
        assert_eq!(fold(&layout, Layer::Driving, b"W").right_trigger, 1.0);
        assert_eq!(fold(&layout, Layer::OnFoot, b"S").left_y, -1.0);
    }

    /// `drive.<key> = "None"` frees the key in a car only, and it does not fall
    /// back to its on-foot row there.
    #[test]
    fn drive_none_frees_a_key_in_a_car_only() {
        // R has no driving row, so a car reads its on-foot one; W has one.
        let layout = with_lines(&[("drive.R", "None"), ("drive.W", "None")]);
        assert_eq!(fold(&layout, Layer::Driving, b"R"), PadState::default());
        assert_eq!(fold(&layout, Layer::Driving, b"W"), PadState::default());
        assert_eq!(fold(&layout, Layer::OnFoot, b"R").buttons, B);
        assert_eq!(fold(&layout, Layer::OnFoot, b"W").left_y, 1.0);
        // It wins over a line for both layers that binds the key.
        let layout = with_lines(&[("R", "X"), ("drive.R", "None")]);
        assert_eq!(fold(&layout, Layer::OnFoot, b"R").buttons, X);
        assert_eq!(fold(&layout, Layer::Driving, b"R"), PadState::default());
    }

    #[test]
    fn none_can_free_one_side_of_a_modifier() {
        let layout = with_lines(&[("LeftShift", "None")]);
        for layer in [Layer::OnFoot, Layer::Driving] {
            assert_eq!(fold(&layout, layer, &[0xA0]), PadState::default());
        }
        assert_eq!(fold(&layout, Layer::OnFoot, &[0xA1]).buttons, A);
        assert_eq!(fold(&layout, Layer::Driving, &[0xA1]).left_y, 1.0);
        assert_one_row_per_key(&layout);
        // With both Shifts freed the car's lean row is gone, so the new line
        // for one of them works in a car too.
        let layout = with_lines(&[("Shift", "None"), ("LeftShift", "B")]);
        assert_eq!(fold(&layout, Layer::OnFoot, &[0xA0]).buttons, B);
        assert_eq!(fold(&layout, Layer::Driving, &[0xA0]).buttons, B);
        assert_eq!(fold(&layout, Layer::Driving, &[0xA1]), PadState::default());
        assert_one_row_per_key(&layout);
    }

    /// The value is read in any case, and the console layout's rows go too.
    #[test]
    fn none_is_read_in_any_case_and_in_the_console_layout() {
        let layout = with_lines(&[("R", "none")]);
        assert_eq!(fold(&layout, Layer::OnFoot, b"R"), PadState::default());
        let console = Layout::new(&Input {
            layout: Configured::Console,
            keys: [("W".to_owned(), "NONE".to_owned())].into(),
            ..Default::default()
        });
        assert_eq!(fold(&console, Layer::OnFoot, b"W"), PadState::default());
        assert_eq!(fold(&console, Layer::OnFoot, b"S").left_y, -1.0);
    }

    /// The cap of `input` in `layer` of `layout`, as the prompts would say it.
    fn cap(layout: &Layout, layer: Layer, input: PadInput) -> Option<&'static str> {
        let rows = layout.cap_rows(layer);
        caps(rows.iter().map(|(name, input)| (name.as_str(), *input)))
            .into_iter()
            .find(|&(seen, _)| seen == input)
            .map(|(_, cap)| cap)
    }

    /// With no `[input.keys]` the caps' rows are the default tables', row for
    /// row, so nothing the prompts showed changes.
    #[test]
    fn unmoved_rows_reach_the_caps_as_the_tables_have_them() {
        let layout = pc();
        for layer in [Layer::OnFoot, Layer::Driving] {
            let published = layout.cap_rows(layer);
            let published: Vec<(&str, PadInput)> = published
                .iter()
                .map(|(name, input)| (name.as_str(), *input))
                .collect();
            assert_eq!(published, mix_core::input::rows(layer));
        }
    }

    /// A cap says the key `[input.keys]` bound, on foot and in a car, not a
    /// default key that sends the same.
    #[test]
    fn the_caps_say_the_moved_keys() {
        // Sprint moves to CapsLock: its cap, not Enter, which sends A too.
        let layout = with_lines(&[("CapsLock", "A"), ("Shift", "None")]);
        assert_eq!(cap(&layout, Layer::OnFoot, button(A)), Some("Caps"));
        // In a car the throttle moves to the Up arrow; on foot W still walks.
        let layout = with_lines(&[("drive.Up", "RightTrigger"), ("drive.W", "None")]);
        assert_eq!(cap(&layout, Layer::Driving, trigger(false)), Some("Up"));
        assert_eq!(
            cap(&layout, Layer::OnFoot, stick(Axis::LeftY, 1)),
            Some("W")
        );
        // With one side moved, both caps say which side.
        let layout = with_lines(&[("LeftShift", "B")]);
        assert_eq!(cap(&layout, Layer::OnFoot, button(B)), Some("LShift"));
        assert_eq!(cap(&layout, Layer::OnFoot, button(A)), Some("RShift"));
        assert_eq!(
            cap(&layout, Layer::Driving, stick(Axis::LeftY, 1)),
            Some("Shift")
        );
        // A freed key is on no cap; the next key that sends the input is.
        let layout = with_lines(&[("R", "None")]);
        assert_eq!(cap(&layout, Layer::OnFoot, button(B)), Some("Backspace"));
        // A line that says what the table does leaves the caps as they were.
        let layout = with_lines(&[("Enter", "A")]);
        assert_eq!(cap(&layout, Layer::OnFoot, button(A)), Some("Shift"));
    }

    /// `use_input` hands `[input]` to `publish_caps`, and the labels the
    /// prompts draw then say the moved key. The only test that publishes: the
    /// rows are set once a run.
    #[test]
    fn the_prompts_read_the_published_rows() {
        let input = Input {
            keys: [
                ("F5".to_owned(), "A".to_owned()),
                ("Shift".to_owned(), "None".to_owned()),
            ]
            .into(),
            ..Default::default()
        };
        publish_caps(&input);
        for layer in [Layer::OnFoot, Layer::Driving] {
            assert_eq!(label(Device::Keys, layer, button(A)), Some("F5"));
        }
    }

    /// No `[input]` at all: WASD, the mouse, two layers.
    #[test]
    fn the_defaults_are_the_pc_layout() {
        let pc = Layout::new(&Input::default());
        // Two layers: W drives in a car and walks out of one.
        assert_eq!(fold(&pc, Layer::Driving, b"W").right_trigger, 1.0);
        assert_eq!(fold(&pc, Layer::OnFoot, b"W").left_y, 1.0);
        assert_eq!(Input::default().layout, Configured::Pc);
        assert_eq!(Input::default().mouse, Mouse::Raw);
        assert_eq!(
            axes(fold(&pc, Layer::OnFoot, b"W")),
            (0.0, 1.0, 0.0, 0.0)
        );
    }
}
