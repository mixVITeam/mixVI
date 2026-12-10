//! Even present pacing (`MIX_PRESENT_PACE`, off by default). Mac. Plain std,
//! so its rules' tests run everywhere.
//!
//! Frames reach the screen at whatever interval the GPU finished them in: on
//! the 120 Hz display the real-time review measured, one walk presents at 41.7,
//! 50.0 and 58.3 ms, which is 5, 6 and 7 refreshes for a frame. The instant
//! rate is 20 to 27 fps, but the cadence is uneven, and an uneven one reads as
//! judder however high the rate is. Every frame held 6 refreshes is a steady
//! 20 fps, and looks better than 5, 7, 5, 5, 7.
//!
//! `MIX_PRESENT_PACE=<ms>` holds every frame for that long before it may reach
//! the display (`presentDrawable:afterMinimumDuration:`): the presentation time
//! is worked out from the previous frame's actual presentation, so the cadence
//! stays locked to the refresh timeline instead of drifting off it. The hold is
//! a floor and not a delay: a frame that arrives after its pace presents at
//! once, so pacing adds no latency of its own. What turns the floor into a rate
//! is the layer's three-drawable ring, which already back-pressures
//! `nextDrawable`.
//!
//! `MIX_PRESENT_PACE=auto` picks the multiple from the frames themselves: the
//! median present interval of the last second, rounded up to how many of the
//! display's refreshes it takes, is the multiple to hold ([`Picker`]). 120 Hz
//! gives 5 refreshes = 24 fps for 41.7 ms frames, 4 = 30 fps for 33.3 ms. A new
//! choice has to stand for a whole second before it is taken, so a scene that
//! wobbles across a boundary does not flip the cadence every second; the first
//! choice stands at once, so a run does not spend its first second unpaced.
//!
//! The hold asked for is [`SLACK`] of a refresh short of its multiple. A
//! deadline exactly on a refresh boundary is a coin flip between N and N+1
//! refreshes, and that flip is the judder this removes: at 120 Hz, 5 refreshes
//! asked as 41.67 ms lands at 41.7 or 50.0 ms, asked as 40.42 ms it always
//! lands at 41.7.
//!
//! Frame generation (`MIX_METAL_FRAMEGEN`) takes half the pace for each of its
//! pair, so the pair still occupies one pace and the generated frame sits
//! halfway between the real ones rather than pushing the cadence out.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::time::Instant;

/// What `MIX_PRESENT_PACE` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Asked {
    /// Unset, empty, `0` or `off`: present as soon as the drawable is free.
    Off,
    /// A fixed interval, in nanoseconds.
    Fixed(u64),
    /// Hold the multiple of the display's refresh that the frames can hold.
    Auto,
}

/// The shortest and the longest pace a run may ask for, in milliseconds. Past
/// either, the value is a typo rather than a cadence.
const MIN_MS: f64 = 1.0;
const MAX_MS: f64 = 1000.0;
/// The most refreshes one frame may be held for: 8 is 15 fps at 120 Hz, and a
/// run slower than that has stalls to fix, not a cadence to set.
const MAX_REFRESHES: u32 = 8;
/// How much of a refresh a paced present is asked short of its multiple.
const SLACK: f64 = 0.15;
/// The presents `auto` decides on: the last second of them,
const WINDOW_NS: u64 = 1_000_000_000;
/// the most of them kept (so a stall cannot grow the window), and how long one
/// choice has to stand before the picker takes it.
const WINDOW_MAX: usize = 120;
const HOLD_NS: u64 = 1_000_000_000;

/// What the switch says. Read once.
pub(crate) fn asked() -> Asked {
    static ONCE: OnceLock<Asked> = OnceLock::new();
    *ONCE.get_or_init(|| {
        let asked = parse(std::env::var("MIX_PRESENT_PACE").ok().as_deref());
        tracing::info!("{}", start_line(asked));
        asked
    })
}

/// What a run says it is doing when the switch is read.
fn start_line(asked: Asked) -> String {
    match asked {
        Asked::Off => "MIX_PRESENT_PACE: off, frames present as soon as the drawable is free".into(),
        Asked::Fixed(ns) => format!(
            "MIX_PRESENT_PACE={:.2}: every frame is held that long before it may reach the display, so each stays on screen the same number of refreshes",
            ns as f64 / 1e6
        ),
        Asked::Auto => "MIX_PRESENT_PACE=auto: the hold follows the median present interval of the last second, rounded up to a whole number of the display's refreshes".into(),
    }
}

/// [`asked`]'s rule: `auto` for the picker, a number of milliseconds for a
/// fixed pace, anything else for off. A typo says so and paces nothing rather
/// than failing a run or silently picking a cadence.
fn parse(value: Option<&str>) -> Asked {
    let Some(text) = value.map(str::trim) else {
        return Asked::Off;
    };
    if text.is_empty() || text == "0" || text.eq_ignore_ascii_case("off") {
        return Asked::Off;
    }
    if text.eq_ignore_ascii_case("auto") {
        return Asked::Auto;
    }
    match text.parse::<f64>() {
        Ok(ms) if ms.is_finite() && ms > 0.0 => Asked::Fixed((ms.clamp(MIN_MS, MAX_MS) * 1e6) as u64),
        _ => {
            tracing::warn!(
                "MIX_PRESENT_PACE={text}: not a number of milliseconds or `auto`, so nothing is paced"
            );
            Asked::Off
        }
    }
}

/// How many of the display's refreshes a frame of `dt_ns` takes at
/// `refresh_hz`: its ceiling, less [`SLACK`], so a frame measured a hair over a
/// boundary keeps the multiple it was on rather than taking one more.
fn refreshes(dt_ns: u64, refresh_hz: u32) -> u32 {
    let taken = dt_ns as f64 * f64::from(refresh_hz) / 1e9;
    ((taken - SLACK).ceil().max(1.0) as u32).min(MAX_REFRESHES)
}

/// The interval to ask the layer to hold a frame for: `multiple` refreshes of
/// `refresh_hz`, less [`SLACK`] of one.
fn hold_for(multiple: u32, refresh_hz: u32) -> u64 {
    let period_ns = 1e9 / f64::from(refresh_hz);
    ((f64::from(multiple.max(1)) - SLACK).max(0.05) * period_ns) as u64
}

/// A pace the picker settled on, with what it settled on it from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Choice {
    /// The refreshes a frame is held for.
    multiple: u32,
    /// The hold asked of the layer, in nanoseconds.
    hold_ns: u64,
    /// The median present interval it read, in nanoseconds.
    median_ns: u64,
}

/// `auto`'s choice: the refreshes a frame is held for, decided on the last
/// [`WINDOW_NS`] of presents, with [`HOLD_NS`] of hysteresis.
pub(crate) struct Picker {
    /// The multiple in force (0: none chosen yet).
    multiple: u32,
    /// The multiple the window has been asking for, and since when (ns).
    pending: (u32, u64),
    /// (arrival, interval), the last [`WINDOW_NS`] of presents.
    window: Vec<(u64, u64)>,
}

impl Picker {
    fn new() -> Self {
        Self { multiple: 0, pending: (0, 0), window: Vec::new() }
    }

    /// One present interval, arriving at `now_ns`; `Some` when the choice
    /// changed, which is the one line a run logs.
    fn advance(&mut self, now_ns: u64, dt_ns: u64, refresh_hz: u32) -> Option<Choice> {
        self.window.push((now_ns, dt_ns));
        self.window.retain(|(at, _)| now_ns.saturating_sub(*at) <= WINDOW_NS);
        if self.window.len() > WINDOW_MAX {
            let excess = self.window.len() - WINDOW_MAX;
            self.window.drain(..excess);
        }
        let mut recent: Vec<u64> = self.window.iter().map(|(_, dt)| *dt).collect();
        let mid = recent.len() / 2;
        let median_ns = *recent.select_nth_unstable(mid).1;
        let want = refreshes(median_ns, refresh_hz);
        let choice = Choice { multiple: want, hold_ns: hold_for(want, refresh_hz), median_ns };
        if self.multiple == 0 {
            // The first choice stands at once: a second of unpaced presents
            // would otherwise come before the run is ever paced.
            self.multiple = want;
            return Some(choice);
        }
        if want == self.multiple {
            self.pending = (want, 0);
            return None;
        }
        if want != self.pending.0 {
            self.pending = (want, now_ns);
            return None;
        }
        if now_ns.saturating_sub(self.pending.1) < HOLD_NS {
            return None;
        }
        self.multiple = want;
        Some(choice)
    }
}

/// The pace in force on the present path: what the switch asked for, the last
/// present it measured, and `auto`'s picker.
pub(crate) struct Pace {
    asked: Asked,
    last: Option<Instant>,
    picker: Picker,
    /// The hold now sent to the layer, so one line is logged per change.
    hold: u64,
}

/// The pace is off until the switch says otherwise, which is what the present
/// path's `Default` reads.
impl Default for Pace {
    fn default() -> Self {
        Self::new()
    }
}

impl Pace {
    pub(crate) fn new() -> Self {
        Self::with(asked())
    }

    fn with(asked: Asked) -> Self {
        Self { asked, last: None, picker: Picker::new(), hold: 0 }
    }

    /// The hold to ask the layer for at `now`, in nanoseconds, 0 to present at
    /// once. `refresh_hz` is the display's rate, or 0 while it is unknown.
    pub(crate) fn next_hold(&mut self, now: Instant, refresh_hz: u32) -> u64 {
        let dt_ns = self
            .last
            .map(|last| now.saturating_duration_since(last).as_nanos() as u64);
        self.last = Some(now);
        match self.asked {
            Asked::Off => 0,
            // A fixed interval is asked as the whole number of refreshes it
            // names, less the slack, once the display's rate is known: asking
            // for the bare interval is the coin flip between N and N+1. With
            // the rate unknown the interval goes as it was asked.
            Asked::Fixed(ns) if refresh_hz == 0 => {
                self.say_hold(ns, 0, 0, None);
                ns
            }
            Asked::Fixed(ns) => {
                let period_ns = 1e9 / f64::from(refresh_hz);
                let multiple = ((ns as f64 / period_ns).round().max(1.0) as u32).min(MAX_REFRESHES);
                let hold = hold_for(multiple, refresh_hz);
                self.say_hold(hold, multiple, refresh_hz, None);
                hold
            }
            Asked::Auto => {
                // Nothing to pace to yet, and no interval to decide on: the
                // display's rate arrives with the first present's answer.
                let (Some(dt_ns), true) = (dt_ns, refresh_hz > 0) else {
                    return 0;
                };
                match self.picker.advance(elapsed_ns(now), dt_ns, refresh_hz) {
                    Some(choice) => {
                        self.say_hold(choice.hold_ns, choice.multiple, refresh_hz, Some(choice.median_ns));
                        choice.hold_ns
                    }
                    None => self.hold,
                }
            }
        }
    }

    /// One line per change, which is what a run reads to know its cadence.
    fn say_hold(&mut self, hold: u64, multiple: u32, refresh_hz: u32, median_ns: Option<u64>) {
        if hold == self.hold {
            return;
        }
        self.hold = hold;
        let ms = hold as f64 / 1e6;
        let line = match (multiple, median_ns) {
            (0, _) => format!("MIX_PRESENT_PACE: every frame is held for {ms:.2} ms before it may reach the display"),
            (multiple, Some(median_ns)) => format!(
                "MIX_PRESENT_PACE=auto: every frame is held for {multiple} refreshes of {refresh_hz} Hz ({ms:.2} ms), {:.1} fps, from a {:.1} ms median",
                f64::from(refresh_hz) / f64::from(multiple),
                median_ns as f64 / 1e6
            ),
            (multiple, None) => format!(
                "MIX_PRESENT_PACE: every frame is held for {ms:.2} ms before it may reach the display, {multiple} of {refresh_hz} Hz ({:.1} fps)",
                f64::from(refresh_hz) / f64::from(multiple)
            ),
        };
        tracing::info!("{line}");
    }
}

/// Nanoseconds since the first present, the clock the picker's window counts
/// in.
fn elapsed_ns(now: Instant) -> u64 {
    fn base() -> &'static Instant {
        static BASE: OnceLock<Instant> = OnceLock::new();
        BASE.get_or_init(Instant::now)
    }
    now.saturating_duration_since(*base()).as_nanos() as u64
}

#[cfg(test)]
mod tests {
    use super::{Asked, MAX_REFRESHES, Pace, Picker, SLACK, hold_for, parse, refreshes};
    use std::time::{Duration, Instant};

    /// The 120 Hz display the review measured on.
    const HZ: u32 = 120;

    /// The hold for an interval straight through the picker.
    fn pick(dt_ns: u64) -> (u32, u64) {
        let mut picker = Picker::new();
        let choice = picker.advance(0, dt_ns, HZ).expect("the first choice stands at once");
        (choice.multiple, choice.hold_ns)
    }

    #[test]
    fn the_reviews_cadence_is_5_6_and_7_refreshes() {
        // The presents the review measured on the 120 Hz display.
        assert_eq!(refreshes(41_666_667, HZ), 5);
        assert_eq!(refreshes(50_000_000, HZ), 6);
        assert_eq!(refreshes(58_333_333, HZ), 7);
        // A frame measured a hair over its boundary keeps its multiple: that is
        // the whole point of the slack, since the slack is what makes a paced
        // frame land on its own boundary every time.
        assert_eq!(refreshes(33_400_000, HZ), 4);
        assert_eq!(refreshes(41_800_000, HZ), 5);
        // A frame clearly over it takes one more: 42.5 ms is inside the slack
        // over 5 refreshes, 44.0 ms is not.
        assert_eq!(refreshes(42_500_000, HZ), 5);
        assert_eq!(refreshes(44_000_000, HZ), 6);
    }

    #[test]
    fn the_hold_is_a_slack_short_of_its_multiple() {
        // 5 refreshes of 120 Hz is 41.67 ms; asked as 40.42 ms the deadline
        // sits 1.25 ms inside the 5th refresh, so the layer picks 5 every time
        // instead of landing on the boundary and taking 6 every other frame.
        let hold = hold_for(5, HZ);
        assert_eq!(hold, 40_416_666);
        let period = 1e9 / f64::from(HZ);
        assert!((5.0 - hold as f64 / period - SLACK).abs() < 1e-6);
        // One refresh still only takes one: the slack never asks for zero.
        assert_eq!(hold_for(1, HZ), 7_083_333);
        // 30 fps on the same display.
        assert_eq!(hold_for(4, HZ), 32_083_333);
    }

    #[test]
    fn a_steady_41_7_ms_walk_is_held_for_5_refreshes() {
        assert_eq!(pick(41_700_000), (5, hold_for(5, HZ)));
        // 33.4 ms is a 30 fps walk on this display.
        assert_eq!(pick(33_400_000), (4, hold_for(4, HZ)));
    }

    #[test]
    fn auto_takes_the_median_so_a_hitch_does_not_move_it() {
        // A second of 41.7 ms presents with three 200 ms stalls in it is still
        // a 24 fps walk: the stalls are what to fix, not the cadence.
        let mut picker = Picker::new();
        let mut multiple = 0;
        for i in 0..30u64 {
            let dt = if i % 10 == 9 { 200_000_000 } else { 41_700_000 };
            if let Some(choice) = picker.advance(i * 41_700_000, dt, HZ) {
                multiple = choice.multiple;
            }
        }
        assert_eq!(multiple, 5);
    }

    #[test]
    fn an_uneven_cadence_is_taken_once_and_not_flipped_back() {
        // The review's own cadence: 41.7, 50.0 and 58.3 ms alternating, which
        // the title presents whenever a frame takes 5, 6 or 7 refreshes. Its
        // median is 50.0 ms, so the steady choice is 6 refreshes = 20 fps:
        // taken once, and not flipped back as the window fills and empties.
        let mut picker = Picker::new();
        let mut changes = 0;
        let mut last = 0;
        let mut at = 0u64;
        for i in 0..90u64 {
            let dt = [41_667_000u64, 50_000_000, 58_333_000][i as usize % 3];
            at += dt;
            if let Some(choice) = picker.advance(at, dt, HZ) {
                changes += 1;
                last = choice.multiple;
            }
        }
        assert_eq!(last, 6);
        assert!(changes <= 2, "{changes} changes over 4.5 s");
    }

    #[test]
    fn a_change_needs_a_whole_second_behind_it() {
        // 5 refreshes to start with, then frames that take 7. The change comes
        // a second after the window started asking for 7, not at the first slow
        // frame and not at the moment the median crossed.
        let mut picker = Picker::new();
        let mut at = 0u64;
        for _ in 0..10 {
            at += 41_700_000;
            if let Some(choice) = picker.advance(at, 41_700_000, HZ) {
                assert_eq!(choice.multiple, 5);
            }
        }
        let mut changed_at = None;
        for i in 0..60u64 {
            at += 58_333_000;
            if let Some(choice) = picker.advance(at, 58_333_000, HZ) {
                assert_eq!(choice.multiple, 7, "slower frames are followed");
                changed_at = Some(i);
                break;
            }
        }
        let changed_at = changed_at.expect("slower frames are followed");
        // Delayed well past the first slow frame, and inside two seconds of it.
        assert!((10..40).contains(&changed_at), "changed at {changed_at}");
    }

    #[test]
    fn nothing_is_paced_without_a_display_rate() {
        // The rate arrives with the first present's answer; until then `auto`
        // holds nothing rather than guessing 60 Hz, and once it arrives the
        // hold is on.
        let mut pace = Pace::with(Asked::Auto);
        let now = Instant::now();
        assert_eq!(pace.next_hold(now, 0), 0);
        assert_eq!(pace.next_hold(now + Duration::from_millis(17), 0), 0);
        assert_eq!(pace.next_hold(now + Duration::from_millis(34), 0), 0);
        assert!(pace.next_hold(now + Duration::from_millis(51), HZ) > 0);
    }

    #[test]
    fn off_never_holds_a_frame() {
        let mut pace = Pace::with(Asked::Off);
        let now = Instant::now();
        for i in 0..10 {
            assert_eq!(pace.next_hold(now + Duration::from_millis(i * 42), HZ), 0);
        }
    }

    #[test]
    fn a_fixed_pace_is_read_in_milliseconds() {
        assert_eq!(parse(Some("41.67")), Asked::Fixed(41_670_000));
        assert_eq!(parse(Some("33.33")), Asked::Fixed(33_330_000));
        // Clamped, so a near-zero or a wild number cannot stop presents.
        assert_eq!(parse(Some("0.01")), Asked::Fixed(1_000_000));
        assert_eq!(parse(Some("9000")), Asked::Fixed(1_000_000_000));
    }

    #[test]
    fn a_fixed_pace_is_asked_as_whole_refreshes_too() {
        // 41.67 ms at 120 Hz is 5 refreshes, and it is asked as 40.42 ms so
        // every frame lands on the 5th and not on the boundary.
        let mut pace = Pace::with(Asked::Fixed(41_670_000));
        let now = Instant::now();
        assert_eq!(pace.next_hold(now, HZ), hold_for(5, HZ));
        // With the rate unknown the interval goes as it was asked.
        let mut pace = Pace::with(Asked::Fixed(41_670_000));
        assert_eq!(pace.next_hold(now, 0), 41_670_000);
    }

    #[test]
    fn off_is_off() {
        for value in [None, Some(""), Some("0"), Some("off"), Some("OFF"), Some("  ")] {
            assert_eq!(parse(value), Asked::Off, "{value:?}");
        }
        assert_eq!(parse(Some("Auto")), Asked::Auto);
        assert_eq!(parse(Some(" auto ")), Asked::Auto);
        for value in ["fast", "41,67", "-41.67", "insert", "nan", "inf"] {
            assert_eq!(parse(Some(value)), Asked::Off, "{value:?}");
        }
    }

    #[test]
    fn the_multiple_is_capped_so_a_stall_is_not_a_cadence() {
        // A 100 ms frame is 12 refreshes at 120 Hz; the cap is 8, since past
        // that the run has stalls to fix and holding 8 is not a cadence.
        assert_eq!(refreshes(100_000_000, HZ), MAX_REFRESHES);
        assert_eq!(refreshes(400_000_000, HZ), MAX_REFRESHES);
        assert_eq!(refreshes(1_000, HZ), 1);
    }
}
