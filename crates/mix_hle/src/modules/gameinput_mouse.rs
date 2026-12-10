//! macOS port: the mouse (`docs/plans/keyboard-mouse.md`, "Mouse look").
//! A child of `gameinput`, like `gameinput_keys.rs`: the motion to stick
//! maths and the accumulator are plain Rust with tests beside them, and the
//! host side (raw input, capture, the cursor) is `cfg(windows)`.
//!
//! The turn follows mouse **distance**, not speed: the motion accumulates
//! until the title takes a reading of the stand-in pad, and the stick is that
//! motion. At 2 to 4 fps a frame loses nothing, and a still mouse hands 0, so
//! nothing drifts.

// The host half and its maths are used by the Windows port and its tests.
#![cfg_attr(not(windows), allow(dead_code))]

/// Pixels of motion that are full stick deflection at sensitivity 1.0.
pub(super) const FULL: f32 = 60.0;
/// What `[input]`'s numbers fall back to when the file holds one the maths
/// cannot use: `mix_core::config::Input::default`'s own.
const SENSITIVITY: f32 = 1.0;
const DEADZONE: f32 = 0.15;
/// In the cursor mode, a pointer closer to the window's centre than this is
/// too still to be a move.
const STILL: f32 = 2.0;
/// And one further than this is a recentre answering late, not a move.
const JUMP: f32 = 300.0;

/// The cursor mode's read: the pointer's offset from the window's centre, or
/// `None` when it is too still to be a move or too far to be one. Wine can
/// answer a recentre late, and an answer like that would whip the view round.
pub(super) fn cursor_offset(dx: f32, dy: f32) -> Option<(f32, f32)> {
    let length = dx.hypot(dy);
    (STILL < length && length <= JUMP).then_some((dx, dy))
}

/// A rectangle in screen pixels: left, top, right, bottom. The host's `RECT`
/// as plain numbers, so its geometry is testable without Windows.
pub(super) type Rect = (i32, i32, i32, i32);

/// The middle of `rect`. The window's client area is the rectangle the pointer
/// is kept in and this is the point it is read from and put back to: one rect
/// for both, since the window's own rectangle has the title bar in it and a
/// pointer a title bar off the middle reads as a move on every poll.
pub(super) fn middle((left, top, right, bottom): Rect) -> (i32, i32) {
    (left + (right - left) / 2, top + (bottom - top) / 2)
}

/// What one poll of the cursor mode asks: the move it read, and where to put
/// the pointer back when there is one.
pub(super) type CursorRead = (Option<(f32, f32)>, Option<(i32, i32)>);

/// The cursor mode's read of one poll, from the middle of `rect` where the
/// pointer was put.
pub(super) fn cursor_at(rect: Rect, pointer: (i32, i32)) -> CursorRead {
    let centre = middle(rect);
    let offset = cursor_offset(
        (pointer.0 - centre.0) as f32,
        (pointer.1 - centre.1) as f32,
    );
    (offset, offset.is_some().then_some(centre))
}

/// Whether a poll may keep the pointer clipped: the window has to have the
/// focus, not only the pointer be captured. On the poll that loses the focus
/// the capture is still set (`let_go` runs later in the same poll) and the
/// window in front is another app's.
pub(super) fn may_clip(focused: bool, captured: bool) -> bool {
    focused && captured
}

/// The motion the title has not read yet, and the numbers it becomes a stick
/// with.
#[derive(Clone, Copy, Debug)]
pub(super) struct Look {
    /// Pixels since the title last took a reading: screen axes, `y` down.
    x: f32,
    y: f32,
    sensitivity: f32,
    deadzone: f32,
}

impl Look {
    /// The mouse with `[input]`'s numbers; a dead zone of 1 or more would
    /// turn full deflection into more than full, so it is capped below that.
    /// TOML can hold `nan` and `inf`, and `clamp` passes a NaN straight
    /// through, so a number the maths cannot use is dropped here: one NaN
    /// would make every stick it touches NaN too.
    pub(super) fn new(sensitivity: f32, deadzone: f32) -> Look {
        let (sensitivity, deadzone) = if sensitivity.is_finite() && deadzone.is_finite() {
            (sensitivity, deadzone)
        } else {
            tracing::warn!(
                sensitivity,
                deadzone,
                "mouse: sensitivity and dead zone must be finite numbers; 1.0 and 0.15 stay"
            );
            (SENSITIVITY, DEADZONE)
        };
        Look {
            x: 0.0,
            y: 0.0,
            sensitivity,
            deadzone: deadzone.clamp(0.0, 0.9),
        }
    }

    /// Adds motion in pixels: screen axes, `dy` down.
    pub(super) fn add(&mut self, dx: f32, dy: f32) {
        self.x += dx;
        self.y += dy;
    }

    /// The title took a reading of the stand-in pad: nothing is pending, and
    /// the next stick is the motion after this.
    pub(super) fn clear(&mut self) {
        self.x = 0.0;
        self.y = 0.0;
    }

    /// The right stick: the motion so far, as deflection.
    pub(super) fn stick(&self) -> (f32, f32) {
        stick(self.x, self.y, self.sensitivity, self.deadzone)
    }
}

/// Motion in pixels to a right-stick pair. `sensitivity`/`FULL` per pixel, the
/// pair scaled back together to length 1 at most so a diagonal is no faster
/// than a straight line, `dy` negated (screen down is stick down), and any
/// non-zero pair lifted past `deadzone` so the title's own stick dead zone
/// cannot swallow a slow move.
pub(super) fn stick(dx: f32, dy: f32, sensitivity: f32, deadzone: f32) -> (f32, f32) {
    let sensitivity = sensitivity.max(0.0);
    let x = (dx * sensitivity / FULL).clamp(-1.0, 1.0);
    let y = (-dy * sensitivity / FULL).clamp(-1.0, 1.0);
    lift(radial(x, y), deadzone)
}

/// `x, y` scaled to length 1 when they are longer.
fn radial(x: f32, y: f32) -> (f32, f32) {
    let length = x.hypot(y);
    if length > 1.0 {
        (x / length, y / length)
    } else {
        (x, y)
    }
}

/// A non-zero pair shorter than `deadzone` grown to it, its direction kept.
fn lift((x, y): (f32, f32), deadzone: f32) -> (f32, f32) {
    let length = x.hypot(y);
    if length == 0.0 || length >= deadzone || deadzone <= 0.0 {
        return (x, y);
    }
    let scale = deadzone / length;
    (x * scale, y * scale)
}

/// Captures the pointer: hidden, kept in the window, in the middle.
#[cfg(windows)]
pub(super) fn take() {
    host::take();
}

#[cfg(not(windows))]
pub(super) fn take() {}

/// Frees the pointer and shows it again.
#[cfg(windows)]
pub(super) fn let_go() {
    host::let_go();
}

#[cfg(not(windows))]
pub(super) fn let_go() {}

/// `WM_SETCURSOR`: the pointer is hidden and ours to answer for.
#[cfg(windows)]
pub(super) fn set_cursor() -> bool {
    host::set_cursor()
}

/// `WM_INPUT`: the mouse's motion, kept for the next poll.
#[cfg(windows)]
pub(super) fn raw_input(lparam: isize) {
    host::raw_input(lparam);
}

/// The raw motion since the last call, in pixels.
#[cfg(windows)]
pub(super) fn motion() -> (f32, f32) {
    host::motion()
}

/// The cursor mode's motion since the last call, in pixels.
#[cfg(windows)]
pub(super) fn cursor_motion() -> (f32, f32) {
    host::cursor_motion()
}

/// Keeps the pointer in the window in front: the first capture can happen
/// before the title's window exists, and the window can be made again.
#[cfg(windows)]
pub(super) fn keep_clipped(focused: bool) {
    host::keep_clipped(focused);
}

/// Whether the pointer is captured, which `WM_SETCURSOR` asks on the window's
/// thread and the poll thread reads too.
#[cfg(windows)]
pub(super) fn captured() -> bool {
    host::captured()
}

/// What a poll asks of the pointer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Step {
    #[default]
    Nothing,
    /// Hide the pointer and keep it in the window.
    Take,
    /// Show it again and free it.
    LetGo,
}

/// Whether the pointer is captured, and what frees it or takes it back. Off
/// the focus, or after Esc, the pointer is free and a click takes it back,
/// which is swallowed so it cannot fire.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Pointer {
    /// Hidden and clipped to the window.
    captured: bool,
    /// A click in the window takes it back.
    waiting: bool,
    /// The last poll saw the window's focus.
    focused: bool,
}

impl Pointer {
    /// The mouse turns the view only while it is captured.
    pub(super) fn captured(&self) -> bool {
        self.captured
    }

    /// One poll: the window's focus, a release key (Esc/P/Menu), a click in
    /// the window, and whether a 2D menu screen is active.
    pub(super) fn step(&mut self, focused: bool, esc: bool, click: bool, in_menu: bool) -> Step {
        if !focused {
            let step = self.let_go();
            // A window that had the focus and lost it waits for a click; one
            // that never had it takes the pointer as it comes.
            self.waiting |= self.focused;
            self.focused = false;
            return step;
        }
        self.focused = true;
        if in_menu || esc {
            self.waiting = true;
            return self.let_go();
        }
        if !self.captured && self.waiting && click {
            self.waiting = false;
            return self.take();
        }
        if !self.captured && !self.waiting {
            return self.take();
        }
        Step::Nothing
    }

    fn take(&mut self) -> Step {
        if self.captured {
            return Step::Nothing;
        }
        self.captured = true;
        Step::Take
    }

    fn let_go(&mut self) -> Step {
        if !self.captured {
            return Step::Nothing;
        }
        self.captured = false;
        Step::LetGo
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn length((x, y): (f32, f32)) -> f32 {
        x.hypot(y)
    }

    /// 60 px between two polls is full deflection at 1.0, so 30 px is half.
    #[test]
    fn thirty_pixels_is_half_a_stick() {
        assert_eq!(stick(30.0, 0.0, 1.0, 0.0), (0.5, 0.0));
        assert_eq!(stick(-15.0, 0.0, 1.0, 0.0), (-0.25, 0.0));
        // Sensitivity scales it, and 120 px cannot pass full.
        assert_eq!(stick(30.0, 0.0, 0.5, 0.0), (0.25, 0.0));
        assert_eq!(stick(120.0, 0.0, 1.0, 0.0), (1.0, 0.0));
    }

    /// A diagonal is no faster than a straight line: the pair is scaled back
    /// together.
    #[test]
    fn a_diagonal_is_length_one_at_most() {
        let (x, y) = stick(60.0, 60.0, 1.0, 0.0);
        assert!((x + y).abs() < 1e-6, "{x} {y}: equal and opposite");
        assert!((length((x, y)) - 1.0).abs() < 1e-6);
        // Not a square-per-axis cut: both axes keep their share.
        let (x, y) = stick(120.0, 60.0, 1.0, 0.0);
        assert!((length((x, y)) - 1.0).abs() < 1e-6);
        assert!(x > y);
    }

    #[test]
    fn no_motion_is_a_centred_stick() {
        assert_eq!(stick(0.0, 0.0, 1.0, 0.15), (0.0, 0.0));
        // Even with the dead-zone lift, zero stays zero.
        assert_eq!(stick(0.0, 0.0, 4.0, 0.9), (0.0, 0.0));
    }

    /// Screen down is stick down.
    #[test]
    fn the_mouse_going_down_pushes_the_stick_down() {
        assert_eq!(stick(0.0, 30.0, 1.0, 0.0), (0.0, -0.5));
        assert_eq!(stick(0.0, -30.0, 1.0, 0.0), (0.0, 0.5));
    }

    /// The title ignores small stick deflections; a slow mouse move is lifted
    /// past them, and 0 px is still 0.
    #[test]
    fn the_dead_zone_lift_keeps_a_slow_move_turning() {
        let (x, y) = stick(1.0, 0.0, 1.0, 0.15);
        assert!(x >= 0.15, "{x}");
        assert_eq!(y, 0.0);
        // Its direction is kept, at the dead zone's length.
        let (x, y) = stick(1.0, 1.0, 1.0, 0.15);
        assert!((length((x, y)) - 0.15).abs() < 1e-6);
        assert!(x > 0.0 && y < 0.0);
        assert_eq!(stick(0.0, 0.0, 1.0, 0.15), (0.0, 0.0));
        // A move already past the dead zone is left alone.
        assert_eq!(stick(30.0, 0.0, 1.0, 0.15), (0.5, 0.0));
        // Off: nothing is lifted, and less than 1 px stays small.
        assert_eq!(stick(1.0, 0.0, 1.0, 0.0), (1.0 / FULL, 0.0));
    }

    /// The cursor mode reads the pointer's offset from the window's centre,
    /// drops a recentre that answered 400 px late, and ignores a still one.
    #[test]
    fn the_cursor_mode_drops_a_late_warp_and_a_still_pointer() {
        assert_eq!(cursor_offset(400.0, 0.0), None);
        assert_eq!(cursor_offset(0.0, -400.0), None);
        assert_eq!(cursor_offset(1.0, 1.0), None);
        assert_eq!(cursor_offset(0.0, 0.0), None);
        assert_eq!(cursor_offset(5.0, -3.0), Some((5.0, -3.0)));
        // At the limit it is still a move; just past it, it is a warp.
        assert_eq!(cursor_offset(300.0, 0.0), Some((300.0, 0.0)));
        assert_eq!(cursor_offset(301.0, 0.0), None);
    }

    /// The pointer is taken when the window gets the focus, and kept.
    #[test]
    fn the_pointer_is_taken_when_the_window_gets_the_focus() {
        let mut pointer = Pointer::default();
        assert!(!pointer.captured());
        assert_eq!(pointer.step(true, false, false, false), Step::Take);
        assert!(pointer.captured());
        assert_eq!(pointer.step(true, false, false, false), Step::Nothing);
        assert!(pointer.captured());
    }

    /// Esc frees it for the pause menu's pointer, and the click that takes it
    /// back is the one the caller swallows.
    #[test]
    fn esc_frees_the_pointer_until_a_click_takes_it_back() {
        let mut pointer = Pointer::default();
        assert_eq!(pointer.step(true, false, false, false), Step::Take);
        assert_eq!(pointer.step(true, true, false, false), Step::LetGo);
        assert!(!pointer.captured());
        // Esc held: nothing more.
        assert_eq!(pointer.step(true, true, false, false), Step::Nothing);
        assert_eq!(pointer.step(true, false, false, false), Step::Nothing);
        // Only a click brings it back.
        assert_eq!(pointer.step(true, false, true, false), Step::Take);
        assert!(pointer.captured());
    }

    /// While a 2D pause or settings menu is open, clicking must not recapture
    /// the pointer; leaving the menu waits for a click back in gameplay.
    #[test]
    fn menu_keeps_the_pointer_free_on_clicks() {
        let mut pointer = Pointer::default();
        assert_eq!(pointer.step(true, false, false, false), Step::Take);
        // Entering pause/settings releases the pointer immediately.
        assert_eq!(pointer.step(true, false, false, true), Step::LetGo);
        assert!(!pointer.captured());
        // Clicking inside settings leaves the pointer unlocked.
        assert_eq!(pointer.step(true, false, true, true), Step::Nothing);
        assert!(!pointer.captured());
        // Exiting menu leaves it free until a click in gameplay takes it back.
        assert_eq!(pointer.step(true, false, false, false), Step::Nothing);
        assert_eq!(pointer.step(true, false, true, false), Step::Take);
        assert!(pointer.captured());
    }

    /// Losing the window's focus frees it; coming back alone does not take it
    /// back, so Cmd-Tab leaves the pointer free until a click.
    #[test]
    fn losing_the_focus_frees_the_pointer_until_a_click_takes_it_back() {
        let mut pointer = Pointer::default();
        assert_eq!(pointer.step(true, false, false, false), Step::Take);
        assert_eq!(pointer.step(false, false, false, false), Step::LetGo);
        assert_eq!(pointer.step(true, false, false, false), Step::Nothing);
        assert_eq!(pointer.step(true, false, true, false), Step::Take);
        // A window that never had the focus takes it as it comes.
        let mut fresh = Pointer::default();
        assert_eq!(fresh.step(false, false, false, false), Step::Nothing);
        assert_eq!(fresh.step(true, false, false, false), Step::Take);
    }

    /// The accumulator: motion adds up until the title reads it.
    #[test]
    fn the_accumulator_adds_up_and_a_reading_spends_it() {
        let mut look = Look::new(1.0, 0.15);
        assert_eq!(look.stick(), (0.0, 0.0));
        look.add(30.0, 0.0);
        assert_eq!(look.stick(), (0.5, 0.0));
        // More polls before the reading add to the same motion.
        look.add(15.0, 0.0);
        assert_eq!(look.stick(), (0.75, 0.0));
        assert_eq!(look.stick(), (0.75, 0.0), "asking twice spends nothing");
        look.clear();
        assert_eq!(look.stick(), (0.0, 0.0));
        look.add(0.0, -30.0);
        assert_eq!(look.stick(), (0.0, 0.5), "clear leaves nothing behind");
    }

    /// The pointer is clipped only while the window has the focus: on the poll
    /// that loses it the capture is still set, and the window in front is
    /// another app's, so clipping then pulls the pointer into its rectangle.
    #[test]
    fn a_poll_that_loses_the_focus_does_not_clip_the_pointer() {
        // Held, with the focus: the window it is captured for.
        assert!(may_clip(true, true));
        // The poll that loses the focus: captured still true, focus gone.
        assert!(!may_clip(false, true));
        // Free pointer, or no focus either way: nothing to clip.
        assert!(!may_clip(true, false));
        assert!(!may_clip(false, false));
    }

    /// The cursor mode reads from the middle of the client area, the rectangle
    /// `take` puts the pointer in the middle of. The window's own rectangle has
    /// the title bar in it, and the old centre used that: the pointer sits half
    /// a title bar off the middle and reads as a move on every poll.
    #[test]
    fn the_cursor_mode_reads_from_the_middle_of_the_client_area() {
        // A stand-in with a title bar, as the title's own window style gives
        // it: the client area starts 20 px below the window's top edge.
        let window = (100, 100, 900, 700);
        let client = (100, 120, 900, 700);
        let pointer = middle(client);
        assert_eq!(pointer, (500, 410));
        // Read from the client area's middle: no move, nothing to put back.
        assert_eq!(cursor_at(client, pointer), (None, None));
        // The window's own middle, which is where the old centre pointed.
        assert_eq!(middle(window), (500, 400));
        assert_eq!(
            cursor_at(window, pointer),
            (Some((0.0, 10.0)), Some((500, 400)))
        );
    }

    /// A number `mix.toml` can hold (`nan`, `inf`) and the maths cannot
    /// use: it falls back to the defaults instead of reaching the stick, since
    /// `clamp` passes a NaN through and `lift` then divides by it.
    #[test]
    fn a_number_the_mouse_cannot_use_falls_back_to_the_defaults() {
        let default = mix_core::config::Input::default();
        assert_eq!(
            (SENSITIVITY, DEADZONE),
            (default.mouse_sensitivity, default.mouse_deadzone)
        );
        for (sensitivity, deadzone) in [
            (f32::NAN, 0.15),
            (1.0, f32::NAN),
            (f32::INFINITY, 0.15),
            (1.0, f32::NEG_INFINITY),
        ] {
            let mut look = Look::new(sensitivity, deadzone);
            look.add(30.0, 0.0);
            let stick = look.stick();
            assert!(
                stick.0.is_finite() && stick.1.is_finite(),
                "{sensitivity} {deadzone}: {stick:?}"
            );
            assert_eq!(stick, (0.5, 0.0), "{sensitivity} {deadzone}");
        }
    }
}

/// Raw input, capture and the cursor: the host calls these from the stand-in
/// window's procedure (`lifecycle.rs`) and from the poll thread.
#[cfg(windows)]
mod host {
    use std::sync::atomic::{AtomicBool, AtomicI32, AtomicIsize, Ordering};
    use std::sync::Once;

    use windows_sys::Win32::Foundation::{POINT, RECT};
    use windows_sys::Win32::Graphics::Gdi::ClientToScreen;
    use windows_sys::Win32::UI::Input::{
        GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTDEVICE, RAWINPUTHEADER, RID_INPUT,
        RIM_TYPEMOUSE, RegisterRawInputDevices,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        ClipCursor, GetClientRect, GetCursorPos, GetForegroundWindow, GetWindowThreadProcessId,
        IDC_ARROW, LoadCursorW, SetCursor, SetCursorPos,
    };

    /// The pointer is hidden and clipped, so `WM_SETCURSOR` keeps it that way.
    static CAPTURED: AtomicBool = AtomicBool::new(false);
    /// The window the pointer is clipped to, by handle.
    static CLIPPED: AtomicIsize = AtomicIsize::new(0);
    /// Raw motion since the last poll, in pixels.
    static RAW_X: AtomicI32 = AtomicI32::new(0);
    static RAW_Y: AtomicI32 = AtomicI32::new(0);

    /// Whether the pointer is captured now.
    pub(super) fn captured() -> bool {
        CAPTURED.load(Ordering::SeqCst)
    }

    /// The motion since the last call; raw input only arrives while the
    /// window is in front.
    pub(super) fn motion() -> (f32, f32) {
        let dx = RAW_X.swap(0, Ordering::Relaxed);
        let dy = RAW_Y.swap(0, Ordering::Relaxed);
        (dx as f32, dy as f32)
    }

    /// Asks the host for the mouse's raw input, with no target window: only
    /// the window in front receives it, which is the stand-in.
    pub(super) fn register() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            let mouse = RAWINPUTDEVICE {
                // Generic desktop, mouse.
                usUsagePage: 0x01,
                usUsage: 0x02,
                dwFlags: 0,
                hwndTarget: std::ptr::null_mut(),
            };
            // SAFETY: one device, of its own size.
            let ok = unsafe {
                RegisterRawInputDevices(&mouse, 1, size_of::<RAWINPUTDEVICE>() as u32)
            };
            if ok == 0 {
                tracing::warn!(
                    "mouse: raw input was refused; [input] mouse = 'cursor' reads the pointer instead"
                );
            } else {
                tracing::info!(
                    "mouse: raw input registered; one line when it first reaches us says whether Wine delivers it, and [input] mouse = 'cursor' is the mode to use if none comes"
                );
            }
        });
    }

    /// `WM_INPUT`: the mouse's motion, kept for the next poll.
    pub(super) fn raw_input(lparam: isize) {
        static SEEN: AtomicBool = AtomicBool::new(false);
        let mut raw = RAWINPUT::default();
        let mut size = size_of::<RAWINPUT>() as u32;
        // SAFETY: room for the whole structure, and the header's size for the
        // API to interpret it.
        let got = unsafe {
            GetRawInputData(
                lparam as HRAWINPUT,
                RID_INPUT,
                (&raw mut raw).cast(),
                &mut size,
                size_of::<RAWINPUTHEADER>() as u32,
            )
        };
        if got == 0 || got == u32::MAX || raw.header.dwType != RIM_TYPEMOUSE {
            return;
        }
        if !SEEN.swap(true, Ordering::Relaxed) {
            tracing::info!("mouse: raw input reaches us (WM_INPUT)");
        }
        // SAFETY: `dwType` says the union holds a mouse.
        let mouse = unsafe { raw.data.mouse };
        RAW_X.fetch_add(mouse.lLastX, Ordering::Relaxed);
        RAW_Y.fetch_add(mouse.lLastY, Ordering::Relaxed);
    }

    /// `WM_SETCURSOR`: while captured the pointer stays hidden; true when it
    /// is ours to answer.
    pub(super) fn set_cursor() -> bool {
        if !CAPTURED.load(Ordering::SeqCst) {
            return false;
        }
        // SAFETY: a plain call; a null cursor hides the pointer, and nothing
        // counts, so nothing is left unbalanced when it comes back.
        unsafe { SetCursor(std::ptr::null_mut()) };
        true
    }

    /// Hides the pointer, keeps it in the window and puts it in the middle.
    pub(super) fn take() {
        // In the cursor mode the pointer is what is read, and raw input stays
        // unasked for.
        if !super::super::CURSOR_MODE.load(Ordering::Relaxed) {
            register();
        }
        CAPTURED.store(true, Ordering::SeqCst);
        // SAFETY: a plain call; a null cursor hides the pointer, and nothing
        // counts, so nothing is left unbalanced when it comes back.
        unsafe { SetCursor(std::ptr::null_mut()) };
        // The client area, the rectangle the pointer is kept in, and the middle
        // of it: the same rect the cursor mode reads its offset from.
        clip();
        if let Some((x, y)) = middle() {
            // SAFETY: a plain call, inside the window's own client area.
            unsafe { SetCursorPos(x, y) };
        }
    }

    /// Keeps the pointer in the window in front, once per window: the first
    /// capture can come before the title's window exists.
    pub(super) fn keep_clipped(focused: bool) {
        if super::may_clip(focused, CAPTURED.load(Ordering::SeqCst)) {
            clip();
        }
    }

    /// The client area of the window in front, on the screen: the rectangle the
    /// pointer is kept in, and the one `middle` reads the middle of.
    fn client() -> Option<super::Rect> {
        let window = foreground()?;
        let mut rect = RECT::default();
        // SAFETY: plain calls on a window we are in front of.
        unsafe {
            if GetClientRect(window, &mut rect) == 0 {
                return None;
            }
            let mut top_left = POINT {
                x: rect.left,
                y: rect.top,
            };
            let mut bottom_right = POINT {
                x: rect.right,
                y: rect.bottom,
            };
            if ClientToScreen(window, &mut top_left) == 0
                || ClientToScreen(window, &mut bottom_right) == 0
            {
                return None;
            }
            Some((
                top_left.x.min(bottom_right.x),
                top_left.y.min(bottom_right.y),
                top_left.x.max(bottom_right.x),
                top_left.y.max(bottom_right.y),
            ))
        }
    }

    /// Clips the pointer to the client area of the window in front, once for
    /// each window.
    fn clip() {
        let (Some(window), Some((left, top, right, bottom))) = (foreground(), client()) else {
            return;
        };
        if CLIPPED.swap(window as isize, Ordering::SeqCst) == window as isize {
            return;
        }
        let rect = RECT {
            left,
            top,
            right,
            bottom,
        };
        // SAFETY: a plain call, inside the window's own client area.
        if unsafe { ClipCursor(&rect) } == 0 {
            tracing::warn!("mouse: the pointer was not clipped to the window");
        }
    }

    /// Frees the pointer and shows it again.
    pub(super) fn let_go() {
        CAPTURED.store(false, Ordering::SeqCst);
        CLIPPED.store(0, Ordering::SeqCst);
        // SAFETY: plain calls; a null clip frees the pointer, and the window's
        // class cursor (the arrow) is set again since hiding it set no state.
        unsafe {
            ClipCursor(std::ptr::null());
            SetCursor(LoadCursorW(std::ptr::null_mut(), IDC_ARROW));
        }
    }

    /// The middle of the client area: where `take` puts the pointer and where
    /// the cursor mode reads its offset from, one rect for both.
    fn middle() -> Option<(i32, i32)> {
        Some(super::middle(client()?))
    }

    /// The pointer's place on the screen.
    fn pointer() -> Option<(i32, i32)> {
        let mut point = POINT::default();
        // SAFETY: room for the point.
        if unsafe { GetCursorPos(&mut point) } == 0 {
            return None;
        }
        Some((point.x, point.y))
    }

    /// The cursor mode: the pointer's offset from the middle of the client
    /// area, which is put back there whenever the offset is a move, so the two
    /// do not fight.
    pub(super) fn cursor_motion() -> (f32, f32) {
        let (Some(rect), Some(pointer)) = (client(), pointer()) else {
            return (0.0, 0.0);
        };
        let (motion, recentre) = super::cursor_at(rect, pointer);
        if let Some((x, y)) = recentre {
            // SAFETY: a plain call.
            unsafe { SetCursorPos(x, y) };
        }
        motion.unwrap_or((0.0, 0.0))
    }

    /// The window in front, if it is one of ours.
    fn foreground() -> Option<windows_sys::Win32::Foundation::HWND> {
        // A window that is not ours is not clipped, even on the poll that
        // loses the focus while the pointer is still captured.
        let mut process = 0;
        // SAFETY: plain queries; a null window gives process 0.
        unsafe {
            let window = GetForegroundWindow();
            if window.is_null() {
                return None;
            }
            GetWindowThreadProcessId(window, &mut process);
            (process == GetCurrentProcessId()).then_some(window)
        }
    }

}
