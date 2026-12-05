//! macOS port: `VICTORY_INPUT_SCRIPT=<file>`, a virtual controller whose state
//! follows a timeline file, so that a benchmark moves the player the same way
//! every run. A child of `gameinput`, so that file keeps its upstream shape;
//! the rules here are plain Rust and the frame count comes from the caller.
//!
//! While the script runs, its pad takes the host pads' place: the four XInput
//! slots read empty (nothing a controller does reaches the title), and the
//! keyboard's stand-in pad is the script's, which the keyboard and
//! `VICTORY_KEYS` press into as usual (`VICTORY_ONE_PAD`'s pad too).
//!
//! ## The file
//!
//! One action a line, `#` starts a comment:
//!
//! ```text
//! clock game
//! 12.0 A press 0.2
//! 20.0 LX 0.0
//! 20.0 LY 1.0 8.0
//! 30.0 RX 0.5 2.0
//! ```
//!
//! - The first column is the time in the chosen clock. The second names a
//!   control: `A B X Y MENU VIEW UP DOWN LEFT RIGHT LB RB LS RS` (buttons; the
//!   four arrows are the d-pad), `LX LY RX RY` (sticks, -1 to 1, up and right
//!   positive) and `LT RT` (triggers, 0 to 1).
//! - A button takes `press` (down for the hold: 0.2 s, or 4 frames under the
//!   frame clock), `down`, `up`, or a number of its own for the press's length:
//!   `12.0 A 0.5`. A `down` lasts until the next `up` for that button.
//! - A stick or a trigger takes its value and, optionally, how long to hold
//!   it: `20.0 LY 1.0 8.0` walks forward for 8 s, then shows what was there
//!   before. Without a length the value stays until the next line for that
//!   control, or the end of the run.
//! - Of the holds running on one control the one that started last shows; when
//!   it ends, a hold still running under it shows again (so a short push
//!   inside a long one works). Buttons that are down add up.
//!
//! The times and lengths of a line are in the clock's unit (seconds, or
//! frames under `clock frame`).
//!
//! ## The clock
//!
//! `clock game` (the default), `clock input` or `clock frame`, before the
//! first action.
//!
//! - `game`: seconds of the title's own timestep, `min(real frame time, its
//!   clamp)` summed over the frames presented; the clamp is
//!   `VICTORY_TIME_STEP_MAX`'s (0.25 s in the MIXVI profile) and 1/15 s
//!   without it, the title's own (`victory-loader`'s `time_step`). A frame's
//!   movement is the speed times that step, so this is the clock a route keeps
//!   its distance under whatever the frame rate: at 4 fps a route of 30 game
//!   seconds takes 30 s, at 2.5 fps 60 s, and the player goes as far both
//!   times. It also waits while no frame is presented, so a loaded scene holds
//!   the route rather than letting it run on (a run that never moves again
//!   keeps the route where it was, which is the sign of the stall).
//! - `input`: seconds after the game's input came up, the clock `VICTORY_KEYS`
//!   counts in, so the two can be written against one another. The same
//!   distance only at the same frame rate: at 4 fps and 8 fps the same route
//!   covers twice as much game time in the second run.
//! - `frame`: one tick per frame presented: the same input in every frame, so
//!   a route of N frames runs in N frames every time. Since the step per frame
//!   is the clamped frame time, the distance is the same only while that step
//!   is, which it is not across frame rates (equal only below the clamp, or
//!   above it for every frame).
//!
//! `game` is what a route should use: it is the only one of the three that
//! both covers the same distance and finishes the same number of game seconds
//! whatever the frame rate.

use super::{
    A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER,
    RIGHT_STICK, UP, VIEW, X, Y,
};

/// The switch; unset, nothing here runs.
pub(super) const SWITCH: &str = "VICTORY_INPUT_SCRIPT";

/// A press holds this long when its line does not say (seconds of the clock).
const HOLD: f64 = 0.2;
/// The same under the frame clock: frames.
const HOLD_FRAMES: f64 = 4.0;

/// What a line's time means.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Clock {
    /// Seconds of the title's own timestep.
    #[default]
    Game,
    /// Seconds since the game's input came up (what `VICTORY_KEYS` counts).
    Input,
    /// Frames presented.
    Frame,
}

impl Clock {
    fn parse(name: &str) -> Option<Clock> {
        Some(match name.to_ascii_lowercase().as_str() {
            "game" => Clock::Game,
            "input" => Clock::Input,
            "frame" | "frames" => Clock::Frame,
            _ => return None,
        })
    }

    /// What the log calls it.
    fn name(self) -> &'static str {
        match self {
            Clock::Game => "game",
            Clock::Input => "input",
            Clock::Frame => "frame",
        }
    }
}

/// The sticks and triggers the script moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Axis {
    LeftX,
    LeftY,
    RightX,
    RightY,
    LeftTrigger,
    RightTrigger,
}

const AXES: usize = 6;

impl Axis {
    fn index(self) -> usize {
        match self {
            Axis::LeftX => 0,
            Axis::LeftY => 1,
            Axis::RightX => 2,
            Axis::RightY => 3,
            Axis::LeftTrigger => 4,
            Axis::RightTrigger => 5,
        }
    }

    fn trigger(self) -> bool {
        matches!(self, Axis::LeftTrigger | Axis::RightTrigger)
    }
}

/// A button (by its bit) or an axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Field {
    Button(u32),
    Axis(Axis),
}

/// The control names of the file.
fn control(name: &str) -> Option<Field> {
    Some(match name.to_ascii_lowercase().as_str() {
        "a" => Field::Button(A),
        "b" => Field::Button(B),
        "x" => Field::Button(X),
        "y" => Field::Button(Y),
        "menu" | "start" => Field::Button(MENU),
        "view" | "back" => Field::Button(VIEW),
        "up" | "dpadup" => Field::Button(UP),
        "down" | "dpaddown" => Field::Button(DOWN),
        "left" | "dpadleft" => Field::Button(LEFT),
        "right" | "dpadright" => Field::Button(RIGHT),
        "lb" | "leftshoulder" => Field::Button(LEFT_SHOULDER),
        "rb" | "rightshoulder" => Field::Button(RIGHT_SHOULDER),
        "ls" | "leftstick" => Field::Button(LEFT_STICK),
        "rs" | "rightstick" => Field::Button(RIGHT_STICK),
        "lx" => Field::Axis(Axis::LeftX),
        "ly" => Field::Axis(Axis::LeftY),
        "rx" => Field::Axis(Axis::RightX),
        "ry" => Field::Axis(Axis::RightY),
        "lt" => Field::Axis(Axis::LeftTrigger),
        "rt" => Field::Axis(Axis::RightTrigger),
        _ => return None,
    })
}

/// What one line does.
#[derive(Clone, Debug, PartialEq)]
enum How {
    /// Down for a hold: the line's own, or the clock's default.
    Press(Option<f64>),
    /// Down until its `up`.
    Down,
    /// Ends the press or the `down` before it.
    Up,
    /// A stick or trigger's value, held for the line's length if it says one.
    Hold(f32, Option<f64>),
}

/// One line of the file before `down`/`up` are joined.
type Entry = (f64, Field, How, String);

/// One action in the timeline: what a control shows from `start` to `end`.
#[derive(Clone, Debug, PartialEq)]
struct Span {
    start: f64,
    /// `INFINITY` while nothing ends it.
    end: f64,
    field: Field,
    value: f32,
    /// The line as written, for the log.
    text: String,
    /// Which span this is: of two that start together, the later one shows.
    order: usize,
}

/// A parsed timeline.
#[derive(Clone, Debug)]
pub(super) struct Script {
    clock: Clock,
    spans: Vec<Span>,
    /// The spans by start, for the log.
    queue: Vec<usize>,
    /// The last moment a span starts or ends.
    longest: f64,
}

/// A length of time or of a hold, in the clock's unit.
fn duration(text: &str) -> Result<f64, String> {
    match text.parse::<f64>() {
        Ok(value) if value.is_finite() && value > 0.0 => Ok(value),
        _ => Err(format!("{text} is not a length of time")),
    }
}

/// A line's words after the control (the value and what follows it).
fn how(words: &[&str], field: Field) -> Result<How, String> {
    let (value, rest) = words.split_first().ok_or("no value")?;
    let unused = |rest: &[&str]| match rest.first() {
        Some(extra) => Err(format!("{extra} after the value")),
        None => Ok(()),
    };
    match field {
        Field::Button(_) => match value.to_ascii_lowercase().as_str() {
            "press" => match rest.split_first() {
                Some((hold, more)) => {
                    unused(more)?;
                    Ok(How::Press(Some(duration(hold)?)))
                }
                None => Ok(How::Press(None)),
            },
            "down" => {
                unused(rest)?;
                Ok(How::Down)
            }
            "up" => {
                unused(rest)?;
                Ok(How::Up)
            }
            _ => match duration(value) {
                Ok(hold) => {
                    unused(rest)?;
                    Ok(How::Press(Some(hold)))
                }
                Err(_) => Err(format!(
                    "{value} is not press, down, up or a length of time"
                )),
            },
        },
        Field::Axis(axis) => {
            let value = match value.parse::<f32>() {
                Ok(value) if value.is_finite() => value,
                _ => return Err(format!("{value} is not a number")),
            };
            let limit = if axis.trigger() {
                (0.0, 1.0)
            } else {
                (-1.0, 1.0)
            };
            if value < limit.0 || value > limit.1 {
                return Err(format!(
                    "{value} is outside {} to {} for this control",
                    limit.0, limit.1
                ));
            }
            match rest.split_first() {
                Some((hold, more)) => {
                    unused(more)?;
                    Ok(How::Hold(value, Some(duration(hold)?)))
                }
                None => Ok(How::Hold(value, None)),
            }
        }
    }
}

/// One line: the clock's name, or an action.
enum Line {
    Clock(Clock),
    Action { at: f64, field: Field, how: How },
}

fn parse_line(text: &str) -> Result<Line, String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let (first, rest) = words.split_first().ok_or("an empty line")?;
    if first.eq_ignore_ascii_case("clock") {
        let (name, rest) = rest.split_first().ok_or("a clock with no name")?;
        let clock = Clock::parse(name)
            .ok_or_else(|| format!("{name} is not a clock (game, input, frame)"))?;
        match rest.first() {
            Some(extra) => Err(format!("{extra} after the clock")),
            None => Ok(Line::Clock(clock)),
        }
    } else {
        let at = match first.parse::<f64>() {
            Ok(at) if at.is_finite() && at >= 0.0 => at,
            _ => return Err(format!("{first} is not a time")),
        };
        let (name, rest) = rest
            .split_first()
            .ok_or("a time with no control after it")?;
        let field = control(name).ok_or_else(|| format!("{name} is not a control"))?;
        Ok(Line::Action {
            at,
            field,
            how: how(rest, field)?,
        })
    }
}

/// Parses a timeline; the error names the line.
pub(super) fn parse(text: &str) -> Result<Script, String> {
    let mut clock = Clock::Game;
    let mut told = false;
    let mut entries: Vec<Entry> = Vec::new();
    for (number, raw) in text.lines().enumerate() {
        let text = raw.split('#').next().unwrap_or_default().trim();
        if text.is_empty() {
            continue;
        }
        match parse_line(text).map_err(|why| format!("line {}: {why}", number + 1))? {
            Line::Clock(which) => {
                if told {
                    return Err(format!("line {}: a second clock", number + 1));
                }
                if !entries.is_empty() {
                    return Err(format!(
                        "line {}: the clock comes before the actions",
                        number + 1
                    ));
                }
                (clock, told) = (which, true);
            }
            Line::Action { at, field, how } => entries.push((at, field, how, text.to_owned())),
        }
    }
    let default_hold = match clock {
        Clock::Frame => HOLD_FRAMES,
        _ => HOLD,
    };
    // Where each `down` ends: at the next `up` for the same control.
    let mut ends: Vec<Option<f64>> = vec![None; entries.len()];
    let mut open: Vec<usize> = Vec::new();
    for (i, (_, field, how, text)) in entries.iter().enumerate() {
        match how {
            How::Down => open.push(i),
            How::Up => {
                let found = open.iter().rposition(|&j| entries[j].1 == *field);
                let position =
                    found.ok_or_else(|| format!("{text}: an up with no down before it"))?;
                ends[open.remove(position)] = Some(entries[i].0);
            }
            How::Press(_) | How::Hold(..) => {}
        }
    }
    let mut spans: Vec<Span> = Vec::with_capacity(entries.len());
    for (i, (at, field, how, text)) in entries.iter().enumerate() {
        let (value, end) = match how {
            // An `up` ends its `down` and is no span of its own.
            How::Up => continue,
            How::Press(hold) => (1.0, Some(at + hold.unwrap_or(default_hold))),
            How::Down => (1.0, ends[i]),
            How::Hold(value, hold) => (*value, hold.map(|hold| at + hold)),
        };
        spans.push(Span {
            start: *at,
            end: end.unwrap_or(f64::INFINITY),
            field: *field,
            value,
            text: text.clone(),
            order: spans.len(),
        });
    }
    let mut queue: Vec<usize> = (0..spans.len()).collect();
    queue.sort_by(|&a, &b| {
        spans[a]
            .start
            .total_cmp(&spans[b].start)
            .then(spans[a].order.cmp(&spans[b].order))
    });
    let longest = spans.iter().fold(0.0_f64, |longest, span| {
        longest.max(if span.end.is_finite() {
            span.end
        } else {
            span.start
        })
    });
    Ok(Script {
        clock,
        spans,
        queue,
        longest,
    })
}

/// What the pad shows at `at` in the clock's unit.
fn state(script: &Script, at: f64) -> PadState {
    let mut pad = PadState::default();
    // Per axis: the start and order of the hold showing, and its value.
    let mut showing = [(f64::NEG_INFINITY, usize::MAX, 0.0f32); AXES];
    for span in &script.spans {
        if at < span.start || at >= span.end {
            continue;
        }
        match span.field {
            Field::Button(bit) => {
                if span.value > 0.5 {
                    pad.buttons |= bit;
                }
            }
            Field::Axis(axis) => {
                let slot = &mut showing[axis.index()];
                // The one that started last shows; of two together, the later.
                if (span.start, span.order) > (slot.0, slot.1) {
                    *slot = (span.start, span.order, span.value);
                }
            }
        }
    }
    let [
        left_x,
        left_y,
        right_x,
        right_y,
        left_trigger,
        right_trigger,
    ] = showing.map(|(_, _, value)| value);
    (pad.left_x, pad.left_y, pad.right_x, pad.right_y) = (left_x, left_y, right_x, right_y);
    (pad.left_trigger, pad.right_trigger) = (left_trigger, right_trigger);
    pad
}

/// The longest step the title's clamped timers take (s): the constant
/// `VICTORY_TIME_STEP_MAX` points them at, or the title's own 1/15 s.
fn clamp() -> f64 {
    victory_loader::time_step::wanted(
        std::env::var(victory_loader::time_step::SWITCH)
            .ok()
            .as_deref(),
    )
    .map_or(1.0 / 15.0, |seconds| {
        f64::from(victory_loader::time_step::step_for(seconds))
    })
}

/// A script being played: the clock, and what has been logged.
#[derive(Debug)]
pub(super) struct Runner {
    /// The file's name, for the log.
    name: String,
    script: Script,
    /// The longest step the title takes, in seconds.
    clamp: f64,
    /// Frames presented when the game clock last moved, and the input seconds
    /// then.
    frames: u64,
    since_frame: f64,
    /// The game clock: the title's steps summed.
    game: f64,
    /// How much of `script.queue` has been logged.
    shown: usize,
    /// The last of the timeline is behind us.
    spent: bool,
}

impl Runner {
    pub(super) fn of(name: String, script: Script, clamp: f64) -> Runner {
        Runner {
            name,
            script,
            clamp,
            frames: 0,
            since_frame: 0.0,
            game: 0.0,
            shown: 0,
            spent: false,
        }
    }

    /// The script `VICTORY_INPUT_SCRIPT` names, or None (with a line saying
    /// why) when it is unset, unreadable or does not parse.
    pub(super) fn from_env() -> Option<Runner> {
        let path = std::env::var(SWITCH).ok()?;
        let path = path.trim();
        if matches!(path, "" | "0" | "off") {
            return None;
        }
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) => {
                tracing::warn!(
                    path,
                    error = %e,
                    "input script: the timeline file could not be read; no script this run (VICTORY_INPUT_SCRIPT)"
                );
                return None;
            }
        };
        let script = match parse(&text) {
            Ok(script) => script,
            Err(why) => {
                tracing::warn!(
                    path,
                    why,
                    "input script: the timeline does not parse; no script this run (VICTORY_INPUT_SCRIPT)"
                );
                return None;
            }
        };
        let name = std::path::Path::new(path).file_name().map_or_else(
            || path.to_owned(),
            |name| name.to_string_lossy().into_owned(),
        );
        let clamp = clamp();
        tracing::info!(
            "input script: {name}, {} actions, clock {} ({}); {:.1} {} s of timeline; the host pads are empty while it runs (VICTORY_INPUT_SCRIPT)",
            script.spans.len(),
            script.clock.name(),
            match script.clock {
                Clock::Game => format!("the title's timestep, capped at {clamp:.3} s"),
                Clock::Input => "seconds after input came up".to_owned(),
                Clock::Frame => "frames presented".to_owned(),
            },
            script.longest,
            script.clock.name(),
        );
        Some(Runner::of(name, script, clamp))
    }

    /// The pad at the moment `input` seconds after the game's input came up
    /// and `frames` frames presented, and what to log. Asked twice at the same
    /// moment it answers the same.
    pub(super) fn step(&mut self, input: f64, frames: u64) -> (PadState, Vec<String>) {
        if frames > self.frames {
            // Each frame that came takes the least of its own real time and
            // the clamp, as the title's timers do.
            let count = (frames - self.frames) as f64;
            let each = ((input - self.since_frame) / count).min(self.clamp);
            self.game += each * count;
            (self.frames, self.since_frame) = (frames, input);
        }
        let at = self.at(input, frames);
        let clock = self.script.clock.name();
        let mut lines = Vec::new();
        while self.shown < self.script.queue.len() {
            let span = &self.script.spans[self.script.queue[self.shown]];
            if span.start > at {
                break;
            }
            let text = span.text.clone();
            lines.push(format!(
                "input script: {}: {text} at {at:.2} {clock} s (frame {frames}, {input:.1} s after input came up)",
                self.name
            ));
            self.shown += 1;
        }
        if !self.spent && at >= self.script.longest {
            self.spent = true;
            lines.push(format!(
                "input script: {}: the timeline is spent at {at:.2} {clock} s (frame {frames}, {input:.1} s after input came up)",
                self.name
            ));
        }
        (state(&self.script, at), lines)
    }

    /// The clock's reading.
    fn at(&self, input: f64, frames: u64) -> f64 {
        match self.script.clock {
            Clock::Input => input,
            Clock::Game => self.game,
            Clock::Frame => frames as f64,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn script(text: &str) -> Script {
        parse(text).expect("the timeline parses")
    }

    /// The pad `text` gives at `at`.
    fn at(text: &str, at: f64) -> PadState {
        state(&script(text), at)
    }

    /// Plays `script` with a frame every `real` seconds, asked every 8 ms as
    /// the input thread asks, until `until` of the clock has passed; gives the
    /// seconds after input came up it took, the frames shown, and the pad at
    /// the last ask.
    fn play(text: &str, clamp: f64, real: f64, until: f64) -> (f64, u64, PadState) {
        let mut runner = Runner::of("test.txt".into(), script(text), clamp);
        let (mut input, mut frames, mut pad) = (0.0, 0, PadState::default());
        while runner.at(input, frames) < until && input < 3600.0 {
            input += 0.008;
            frames = frames.max((input / real).floor() as u64);
            pad = runner.step(input, frames).0;
        }
        (input, frames, pad)
    }

    #[test]
    fn the_documented_lines_parse() {
        let s = script(
            "# a route\n\
             clock game\n\
             12.0 A press 0.2\n\
             20.0 LX 0.0\n\
             20.0 LY 1.0 8.0\n\
             30.0 RX 0.5 2.0   # a comment after a line\n",
        );
        assert_eq!(s.clock, Clock::Game);
        assert_eq!(s.spans.len(), 4);
        // The last hold ends at 32 s; nothing runs past it.
        assert_eq!(s.longest, 32.0);
        assert_eq!(
            s.spans[0],
            Span {
                start: 12.0,
                end: 12.2,
                field: Field::Button(A),
                value: 1.0,
                text: "12.0 A press 0.2".into(),
                order: 0,
            }
        );
        // The clock is `game` unless the file says; the default hold 0.2 s.
        assert_eq!(script("12.0 A press\n").spans[0].end, 12.2);
        assert_eq!(script("12.0 A 0.5\n").spans[0].end, 12.5);
        // Under the frame clock the default hold is frames, not seconds.
        assert_eq!(script("clock frame\n12.0 A press\n").spans[0].end, 16.0);
    }

    #[test]
    fn every_control_has_a_name() {
        for (name, field) in [
            ("A", Field::Button(A)),
            ("b", Field::Button(B)),
            ("X", Field::Button(X)),
            ("y", Field::Button(Y)),
            ("Menu", Field::Button(MENU)),
            ("start", Field::Button(MENU)),
            ("view", Field::Button(VIEW)),
            ("back", Field::Button(VIEW)),
            ("up", Field::Button(UP)),
            ("dpaddown", Field::Button(DOWN)),
            ("left", Field::Button(LEFT)),
            ("dpadright", Field::Button(RIGHT)),
            ("LB", Field::Button(LEFT_SHOULDER)),
            ("rightshoulder", Field::Button(RIGHT_SHOULDER)),
            ("ls", Field::Button(LEFT_STICK)),
            ("rightstick", Field::Button(RIGHT_STICK)),
            ("LX", Field::Axis(Axis::LeftX)),
            ("ly", Field::Axis(Axis::LeftY)),
            ("rx", Field::Axis(Axis::RightX)),
            ("RY", Field::Axis(Axis::RightY)),
            ("lt", Field::Axis(Axis::LeftTrigger)),
            ("rt", Field::Axis(Axis::RightTrigger)),
        ] {
            assert_eq!(control(name), Some(field), "{name}");
        }
        assert_eq!(control("jump"), None);
    }

    #[test]
    fn bad_lines_are_named() {
        for (text, why) in [
            ("12.0 A", "no value"),
            ("1.0 Q press", "Q is not a control"),
            ("x A press", "x is not a time"),
            ("-1.0 A press", "-1.0 is not a time"),
            ("12.0 A press 0", "0 is not a length of time"),
            ("12.0 A down 2", "2 after the value"),
            ("12.0 A up 2", "2 after the value"),
            (
                "12.0 A later",
                "later is not press, down, up or a length of time",
            ),
            ("12.0 LT 1.5", "1.5 is outside 0 to 1 for this control"),
            ("12.0 LY -1.5", "-1.5 is outside -1 to 1 for this control"),
            ("12.0 LY x", "x is not a number"),
            ("clock", "a clock with no name"),
            ("clock fast", "fast is not a clock"),
            ("clock game 1", "1 after the clock"),
        ] {
            let error = parse(text).expect_err(text);
            assert!(error.contains(why), "{text}: {error}");
        }
        // The clock, once, before the actions.
        assert!(
            parse("clock input\nclock frame\n0.0 A press\n")
                .unwrap_err()
                .contains("a second clock")
        );
        assert!(
            parse("0.0 A press\nclock input\n")
                .unwrap_err()
                .contains("the clock comes before the actions")
        );
        // An `up` needs its `down`; a `down` may run to the end of the file.
        assert!(
            parse("3.0 B up\n")
                .unwrap_err()
                .contains("an up with no down before it")
        );
        assert_eq!(script("3.0 B down\n").spans[0].end, f64::INFINITY);
    }

    #[test]
    fn a_press_holds_for_its_hold_only() {
        let s = "12.0 A press 0.2\n";
        assert_eq!(at(s, 11.9).buttons, 0);
        assert_eq!(at(s, 12.0).buttons, A);
        assert_eq!(at(s, 12.19).buttons, A);
        assert_eq!(at(s, 12.2).buttons, 0, "the hold ends at its end");
    }

    #[test]
    fn down_and_up_bracket_a_button() {
        let s = "30.0 B down\n34.0 B up\n";
        assert_eq!(at(s, 29.0).buttons, 0);
        assert_eq!(at(s, 30.0).buttons, B);
        assert_eq!(at(s, 33.9).buttons, B);
        assert_eq!(at(s, 34.0).buttons, 0);
    }

    #[test]
    fn a_hold_returns_to_what_was_running_under_it() {
        // A short push inside a long one: the long one shows again after it,
        // and both ends leave the axis at rest.
        let s = "20.0 LX 0.0\n25.0 LX 1.0 2.0\n";
        assert_eq!(at(s, 19.0).left_x, 0.0, "nothing yet");
        assert_eq!(at(s, 24.9).left_x, 0.0);
        assert_eq!(at(s, 25.0).left_x, 1.0);
        assert_eq!(at(s, 26.9).left_x, 1.0);
        assert_eq!(at(s, 27.0).left_x, 0.0, "the one under it shows again");
        assert_eq!(at(s, 1000.0).left_x, 0.0);
        // Holds that start together: the line later in the file shows.
        let together = "1.0 LY 1.0 5.0\n1.0 LY -1.0 5.0\n";
        assert_eq!(at(together, 2.0).left_y, -1.0);
        // Two controls at once add up, each on its own.
        let both = "1.0 LY 1.0 5.0\n1.0 LX 0.5 5.0\n1.0 A down\n";
        let pad = at(both, 2.0);
        assert_eq!((pad.left_y, pad.left_x, pad.buttons), (1.0, 0.5, A));
        // Triggers are axes too.
        let trigger = "1.0 RT 1.0 2.0\n";
        assert_eq!(at(trigger, 2.5).right_trigger, 1.0);
        assert_eq!(at(trigger, 3.5).right_trigger, 0.0);
    }

    #[test]
    fn the_clock_takes_its_own_times() {
        // Input seconds: the frames do not matter.
        let input = "clock input\n5.0 A press 1.0\n";
        let mut runner = Runner::of("test.txt".into(), script(input), 1.0 / 15.0);
        assert_eq!(runner.step(4.9, 0).0.buttons, 0);
        assert_eq!(runner.step(5.0, 0).0.buttons, A);
        assert_eq!(runner.step(6.0, 1000).0.buttons, 0);
        // Frames: the seconds do not.
        let frames = "clock frame\n10.0 LX 1.0 5.0\n";
        let mut runner = Runner::of("test.txt".into(), script(frames), 1.0 / 15.0);
        assert_eq!(runner.step(0.0, 9).0.left_x, 0.0);
        assert_eq!(runner.step(0.0, 10).0.left_x, 1.0);
        assert_eq!(runner.step(100.0, 14).0.left_x, 1.0);
        assert_eq!(runner.step(100.0, 15).0.left_x, 0.0);
    }

    /// The point of the game clock: the same route covers the same game time,
    /// and so the same distance, at any frame rate (below the clamp), while
    /// the seconds it takes differ by as much as the frame rates do.
    #[test]
    fn the_game_clock_keeps_the_distance_whatever_the_frame_rate() {
        let s = "clock game\n10.0 LY 1.0 2.0\n";
        // 1/15 s a frame is the title's own step (no VICTORY_TIME_STEP_MAX).
        let (fast_input, fast_frames, fast_pad) = play(s, 1.0 / 15.0, 0.1, 11.5);
        let (slow_input, slow_frames, slow_pad) = play(s, 1.0 / 15.0, 0.4, 11.5);
        assert_eq!(fast_pad.left_y, 1.0, "still walking at 11.5 game s");
        assert_eq!(slow_pad.left_y, 1.0);
        assert!(
            fast_frames.abs_diff(slow_frames) <= 1,
            "{fast_frames} and {slow_frames} frames"
        );
        // Four times the frame time, four times the seconds, same game time.
        assert!(
            (slow_input / fast_input - 4.0).abs() < 0.1,
            "{fast_input:.2} s against {slow_input:.2} s"
        );
        // And past the hold both stand still again, again at the same frame.
        let (_, fast_after, fast_pad) = play(s, 1.0 / 15.0, 0.1, 12.5);
        let (_, slow_after, slow_pad) = play(s, 1.0 / 15.0, 0.4, 12.5);
        assert_eq!((fast_pad.left_y, slow_pad.left_y), (0.0, 0.0));
        assert!(fast_after.abs_diff(slow_after) <= 1);
        // With the MIXVI profile's 0.25 s clamp a frame of 0.1 s counts in
        // full, so the route takes fewer frames for the same game time.
        let (_, clamped, _) = play(s, 0.25, 0.1, 11.5);
        assert!(
            clamped < fast_frames * 3 / 4,
            "the 0.25 s clamp took {clamped} frames against {fast_frames}"
        );
    }

    #[test]
    fn lines_say_what_happened() {
        let mut runner = Runner::of(
            "prison-yard.txt".into(),
            script("clock input\n12.0 A press 0.2\n"),
            1.0 / 15.0,
        );
        let (_, lines) = runner.step(12.0, 312);
        assert_eq!(
            lines,
            ["input script: prison-yard.txt: 12.0 A press 0.2 at 12.00 input s (frame 312, 12.0 s after input came up)".to_owned()]
        );
        // Once, then the end of the timeline once.
        assert_eq!(runner.step(12.1, 313).1, Vec::<String>::new());
        assert_eq!(
            runner.step(12.2, 314).1,
            ["input script: prison-yard.txt: the timeline is spent at 12.20 input s (frame 314, 12.2 s after input came up)".to_owned()]
        );
        assert_eq!(runner.step(20.0, 400).1, Vec::<String>::new());
    }

    #[test]
    fn asked_twice_at_one_moment_it_answers_the_same() {
        // The diagnostics build asks twice a poll.
        let mut runner = Runner::of(
            "test.txt".into(),
            script("clock input\n1.0 LY 1.0 2.0\n"),
            1.0 / 15.0,
        );
        let (pad, lines) = runner.step(0.5, 3);
        assert_eq!(runner.step(0.5, 3), (pad, Vec::<String>::new()));
        assert!(lines.is_empty());
        let (pad, lines) = runner.step(1.0, 15);
        assert_eq!(pad.left_y, 1.0);
        assert_eq!(lines.len(), 1, "one line for the hold");
        assert_eq!(runner.step(1.0, 15), (pad, Vec::<String>::new()));
    }

    #[test]
    fn the_game_clock_waits_while_no_frame_comes() {
        // A loaded scene presents nothing: the route holds where it is.
        let mut runner = Runner::of("test.txt".into(), script("1.0 A press 1.0\n"), 1.0 / 15.0);
        // Four frames in the first 0.1 s, each taking its own 25 ms (under the
        // clamp): 0.1 s of game time.
        runner.step(0.1, 4);
        let stood = runner.game;
        assert!((stood - 0.1).abs() < 1e-9, "{stood}");
        let (pad, _) = runner.step(120.0, 4);
        assert_eq!(pad.buttons, 0, "no frame, no game time");
        assert_eq!(runner.game, stood);
        // The next frame takes the clamp, not the 120 s that passed.
        let (pad, _) = runner.step(120.0, 5);
        assert!(
            (runner.game - stood - 1.0 / 15.0).abs() < 1e-9,
            "{}",
            runner.game
        );
        assert_eq!(pad.buttons, 0, "0.17 game s is short of the press");
    }
}
