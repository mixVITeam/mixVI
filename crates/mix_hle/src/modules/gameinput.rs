//! `gameinput.dll`: input devices from the host. Gamepads come from XInput
//! (host slots 0-3); while none is connected, the keyboard drives one
//! stand-in gamepad (`gameinput_keys.rs`'s layout). The keyboard is a device
//! of its own too. A poll thread turns host state into readings (a new one per
//! change) and runs device callbacks on connect and disconnect.
#![allow(non_snake_case)]
// Title code calls these through the objects, passing pointers the real API
// would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use super::lock;
use super::xasync::{E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use mix_core::config::{Input as MixInput, Layout as MixLayout};
use mix_core::input::{Device as PromptDevice, Layer, set_device, set_layer};

use crate::{HleExport, HleModule};

// macOS port: input switches of our own (`MIX_INPUT_*`), off by default.
#[path = "gameinput_mac.rs"]
mod mac;
// macOS port: the `[input]` layout: keys and mouse buttons to pad inputs.
#[path = "gameinput_keys.rs"]
mod keys;
// macOS port: the mouse's motion to the right stick, until the title reads it.
#[path = "gameinput_mouse.rs"]
mod mouse;
// macOS port: `MIX_KEYS=menu:<key>`, presses at the start screens by state.
#[cfg(any(windows, test))]
#[path = "gameinput_menu.rs"]
mod menu;
// macOS port: `MIX_INPUT_SCRIPT=<file>`, a virtual pad following a timeline
// (benchmark routes).
#[path = "gameinput_script.rs"]
mod gameinput_script;
// macOS port: `MIX_INPUT_RECORD=<file>`, the pad the title receives written
// as a timeline `MIX_INPUT_SCRIPT` replays (a person's walk, once).
#[path = "gameinput_record.rs"]
mod gameinput_record;

/// A `MIX_KEYS` key: one of the layout's key names (`gameinput_keys.rs`),
/// so a script can press what the layout can send: a letter, a digit,
/// `Enter`, `Esc`, `Tab`, `Back`, `Space`, the arrows.
#[cfg(any(windows, test))]
fn virtual_key(name: &str) -> Option<u8> {
    keys::virtual_keys(name).and_then(|keys| keys.first().copied())
}

/// The documented errors.
pub const DEVICE_DISCONNECTED: HRESULT = 0x838A_0001_u32 as i32;
pub const DEVICE_NOT_FOUND: HRESULT = 0x838A_0002_u32 as i32;
pub const READING_NOT_FOUND: HRESULT = 0x838A_0003_u32 as i32;
pub const REFERENCE_TOO_OLD: HRESULT = 0x838A_0004_u32 as i32;

/// Input kinds (bits) our devices have.
const KEYBOARD_KIND: u32 = 0x10;
const GAMEPAD_KIND: u32 = 0x4_0000;
/// Device status of a connected device: connected, input enabled.
const STATUS_CONNECTED: u32 = 0x3;
const ASYNC_ENUMERATION: u32 = 1;

/// Gamepad buttons; the title maps each bit to one of its pad buttons. The
/// bits are `mix_core`'s, so the layout's rows and the prompts' key caps
/// cannot drift apart.
pub(crate) use mix_core::input::{
    A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, RIGHT, RIGHT_SHOULDER, RIGHT_STICK, UP,
    VIEW, X, Y,
};

/// Devices: host pad slots, the keyboard's stand-in pad, the keyboard.
const PADS: usize = 4;
const FALLBACK: usize = PADS;
const KEYBOARD: usize = PADS + 1;
const DEVICES: usize = PADS + 2;

/// Readings kept per device for next/previous lookups.
const HISTORY: usize = 256;
const POLL: Duration = Duration::from_millis(8);

/// The `[input]` section of `mix.toml`, as `run.rs` hands it over
/// (`use_input`), or its defaults.
static SETTINGS: OnceLock<MixInput> = OnceLock::new();

/// macOS port: `[input] mouse = 'cursor'`: the pointer read instead of raw
/// input, for a Wine that delivers no `WM_INPUT`.
static CURSOR_MODE: AtomicBool = AtomicBool::new(false);

/// macOS port: hands `[input]` to the runtime, before the title runs.
pub fn use_input(input: &MixInput) {
    tracing::info!(
        layout = ?input.layout,
        mouse = ?input.mouse,
        sensitivity = input.mouse_sensitivity,
        deadzone = input.mouse_deadzone,
        keys = input.keys.len(),
        "input: the key layout and the mouse ([input] in mix.toml)"
    );
    CURSOR_MODE.store(
        input.mouse == mix_core::config::Mouse::Cursor,
        Ordering::Relaxed,
    );
    // The prompts' key caps are the pc layout's; the console one keeps the
    // title's own pictures. They read the rows the fold does.
    mix_core::input::set_layout(input.layout);
    keys::publish_caps(input);
    let _ = SETTINGS.set(input.clone());
}

/// The `[input]` section, or its defaults.
fn input() -> MixInput {
    SETTINGS.get().cloned().unwrap_or_default()
}

/// A gamepad reading: triggers 0 to 1, sticks -1 to 1 (up positive).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PadState {
    buttons: u32,
    left_trigger: f32,
    right_trigger: f32,
    left_x: f32,
    left_y: f32,
    right_x: f32,
    right_y: f32,
}

/// The stand-in window's title: the title's own text, then the input layer
/// (`docs/plans/keyboard-mouse.md`: a wrong layer is visible at once).
#[derive(Default)]
#[cfg_attr(not(windows), allow(dead_code))]
struct Title {
    /// The title's own window text, without the layer.
    base: Vec<u16>,
    layer: Option<Layer>,
}

#[cfg_attr(not(windows), allow(dead_code))]
impl Title {
    /// The text the stand-in shows, NUL-terminated.
    fn shown(&self) -> Vec<u16> {
        let mut shown = self.base.clone();
        if let Some(layer) = self.layer {
            if !shown.is_empty() {
                shown.extend(" - ".encode_utf16());
            }
            shown.extend(layer.name().encode_utf16());
        }
        shown.push(0);
        shown
    }
}

/// macOS port: the window title `lifecycle.rs` gives the stand-in.
static TITLE: Mutex<Title> = Mutex::new(Title {
    base: Vec::new(),
    layer: None,
});

/// macOS port: `WM_INPUT` on the stand-in window (`lifecycle.rs`): the mouse's
/// motion since the last poll.
#[cfg(windows)]
pub(crate) fn mouse_input(lparam: isize) {
    mouse::raw_input(lparam);
}

/// macOS port: `WM_SETCURSOR` on the stand-in window: whether the pointer is
/// ours to keep hidden (true: answer 1, no default handling).
#[cfg(windows)]
pub(crate) fn mouse_cursor() -> bool {
    mouse::set_cursor()
}

/// macOS port: the stand-in's title (`lifecycle.rs` shows it).
#[cfg(windows)]
pub(crate) fn window_title() -> Vec<u16> {
    lock(&TITLE).shown()
}

/// macOS port: the title's own window text, as `lifecycle.rs` reads it; the
/// stand-in shows this and the layer.
#[cfg(windows)]
pub(crate) fn set_window_text(text: &[u16]) {
    lock(&TITLE).base = text.iter().copied().take_while(|&c| c != 0).collect();
}

/// macOS port: shows `layer` in the stand-in's title, and logs the flip.
fn show_layer(layer: Layer) {
    tracing::info!(layer = layer.name(), "input layer");
    set_layer(layer);
    let mut title = lock(&TITLE);
    title.layer = Some(layer);
    drop(title);
    #[cfg(windows)]
    crate::modules::lifecycle::retitle();
}

/// The mouse since the last poll: its motion in pixels (screen axes, `dy`
/// down) and the buttons held, as the keys the layout folds.
#[derive(Clone, Debug, Default, PartialEq)]
struct Motion {
    dx: f32,
    dy: f32,
    buttons: Vec<KeyState>,
}

/// A few pixels of mouse movement are a real input, a smaller jitter is not.
const MOVED: f32 = 3.0;

/// The device that last sent a real input. What it decides is which prompts
/// the screen shows: pick up the pad and they are pad buttons again, touch the
/// mouse and they are keys (`docs/plans/keyboard-mouse.md`, "Last used device
/// wins"). This replaces the `when_pad` setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Active {
    /// Nothing has been touched yet.
    #[default]
    Nothing,
    /// The keyboard or the mouse.
    Keys,
    /// A real pad.
    Pad,
}

impl Active {
    /// What phase 2's key pictures are for; `None` before a first input.
    fn name(self) -> Option<&'static str> {
        match self {
            Active::Nothing => None,
            Active::Keys => Some("keyboard and mouse"),
            Active::Pad => Some("pad"),
        }
    }

    /// One poll: whether the keys or the mouse saw a real input, and whether a
    /// pad did. `Some(device)` when the device in use changed.
    fn step(&mut self, keys: bool, pad: bool) -> Option<Active> {
        let used = if keys {
            Active::Keys
        } else if pad {
            Active::Pad
        } else {
            return None;
        };
        if *self == used {
            return None;
        }
        *self = used;
        Some(used)
    }
}

/// Whether `pad` is off rest: a button, a trigger, or a stick past the dead
/// zone a title applies anyway.
fn used(pad: &PadState) -> bool {
    pad.buttons != 0
        || pad.left_trigger > 0.1
        || pad.right_trigger > 0.1
        || [pad.left_x, pad.left_y, pad.right_x, pad.right_y]
            .iter()
            .any(|axis| axis.abs() > 0.1)
}

/// macOS port: the device the screen's prompts belong to, from `last_device`;
/// one line per change is logged beside it.
static LAST_DEVICE: Mutex<Option<&'static str>> = Mutex::new(None);

/// macOS port: the device that last sent a real input, which the prompts
/// belong to: `Some("keyboard and mouse")`, `Some("pad")`, or `None` before
/// the first one. Phase 2 draws key pictures while this says the keys.
pub fn last_device() -> Option<&'static str> {
    *lock(&LAST_DEVICE)
}

/// The virtual keys of `keys`, the form the layout folds.
fn held_keys(keys: &[KeyState]) -> Vec<u8> {
    keys.iter().map(|k| k.virtual_key).collect()
}

/// One key held down: scan code (0xE0xx when extended), character, key.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct KeyState {
    scan_code: u32,
    code_point: u32,
    virtual_key: u8,
    dead_key: bool,
}

const _: () = assert!(size_of::<KeyState>() == 12 && size_of::<PadState>() == 28);

/// Keep gameplay keys quiet while disabled and until held keys are released.
#[derive(Default)]
struct KeyboardGate {
    muted: bool,
    held_on_resume: Vec<u8>,
    #[cfg(windows)]
    toggle_key_down: bool,
}

impl KeyboardGate {
    fn filter(&mut self, toggle: bool, keys: &mut Vec<KeyState>) {
        if toggle {
            self.muted = !self.muted;
            if !self.muted {
                self.held_on_resume = held_keys(keys);
            }
        }
        if self.muted {
            keys.clear();
        } else if !self.held_on_resume.is_empty() {
            self.held_on_resume
                .retain(|blocked| keys.iter().any(|key| key.virtual_key == *blocked));
            keys.retain(|key| !self.held_on_resume.contains(&key.virtual_key));
        }
    }
}

/// Host input, or a fake in tests.
trait Source: Send {
    /// The pad in host slot `slot`, `None` when the slot is empty.
    fn pad(&mut self, slot: usize) -> Option<PadState>;
    /// Keys held down; none while the title's window lacks focus.
    fn keys(&mut self) -> Vec<KeyState>;
    /// Mouse motion since the last call; `None` while the title's window
    /// lacks focus (nothing is pending then).
    fn mouse(&mut self) -> Option<Motion> {
        None
    }
    /// Scripted diagnostic keys (`MIX_KEYS`), independent of focus.
    #[cfg(any(test, feature = "diagnostics"))]
    fn scripted_keys(&mut self) -> Vec<KeyState> {
        Vec::new()
    }
    /// Motor speeds: low frequency (left), high frequency (right).
    fn rumble(&mut self, slot: usize, low: u16, high: u16);
}

/// Combines `extra` (from `MIX_KEYS`) onto `base` (a physical host pad).
/// Only the scripted keys use it — `MIX_INPUT_SCRIPT`'s pad replaces the
/// pad rather than adding to it — so it lives with them.
#[cfg(any(test, feature = "diagnostics"))]
fn merge_pad(base: PadState, extra: PadState) -> PadState {
    PadState {
        buttons: base.buttons | extra.buttons,
        left_trigger: base.left_trigger.max(extra.left_trigger),
        right_trigger: base.right_trigger.max(extra.right_trigger),
        left_x: (base.left_x + extra.left_x).clamp(-1.0, 1.0),
        left_y: (base.left_y + extra.left_y).clamp(-1.0, 1.0),
        right_x: (base.right_x + extra.right_x).clamp(-1.0, 1.0),
        right_y: (base.right_y + extra.right_y).clamp(-1.0, 1.0),
    }
}

/// The keyboard's stand-in pad: the layout's fold of the keys, with the
/// scripted ones (`MIX_KEYS`, always in the console table) over it — or,
/// while an input script runs (`MIX_INPUT_SCRIPT`), that script's pad and
/// nothing of the user's.
fn stand_in(
    layout: &keys::Layout,
    layer: Layer,
    held: &[u8],
    look: (f32, f32),
    scripted: &[KeyState],
    script: Option<PadState>,
) -> PadState {
    // macOS port: while a route runs its pad is the pad, exactly. The keys the
    // user holds, the mouse's look and `MIX_KEYS` are their own input, and
    // a benchmark must not be disturbed by a hand left on the desk.
    if let Some(script) = script {
        return script;
    }
    let mut pad = layout.fold(layer, held);
    // The mouse turns the right stick (`[input] layout = 'pc'`); a key row
    // that sends it too adds to it.
    if layout.pc() {
        pad.right_x = (pad.right_x + look.0).clamp(-1.0, 1.0);
        pad.right_y = (pad.right_y + look.1).clamp(-1.0, 1.0);
    }
    #[cfg(any(test, feature = "diagnostics"))]
    let pad = if scripted.is_empty() {
        pad
    } else {
        merge_pad(pad, keys::console_fold(scripted))
    };
    #[cfg(not(any(test, feature = "diagnostics")))]
    let _ = scripted;
    pad
}

/// Applies `scripted` keys to the first connected host pad, so `MIX_KEYS`
/// works even when an XInput or virtual controller disables `FALLBACK`.
#[cfg(any(test, feature = "diagnostics"))]
fn merge_scripted(pads: &mut [Option<PadState>; PADS], scripted: &[KeyState]) {
    if scripted.is_empty() {
        return;
    }
    let extra = keys::console_fold(scripted);
    if let Some(pad) = pads.iter_mut().flatten().next() {
        *pad = merge_pad(*pad, extra);
    }
}

#[repr(C)]
struct Table<const N: usize>([*const (); N]);
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Table<N> {}

/// The input object; one per hub.
#[repr(C)]
pub struct Object {
    vtable: &'static Table<22>,
    hub: *const Hub,
}

#[repr(C)]
pub struct Device {
    vtable: &'static Table<21>,
    hub: *const Hub,
    index: usize,
    info: DeviceInfo,
}

/// What a device says about itself. The title reads `id` (+0x20); the rest
/// follows the public layout and is zero where we have nothing to say.
#[repr(C)]
#[derive(Default)]
#[allow(dead_code)] // read by title code
struct DeviceInfo {
    size: u32,
    vendor: u16,
    product: u16,
    revision: u16,
    interface: u8,
    collection: u8,
    usage: [u16; 2],
    versions: [u16; 8],
    id: [u8; 32],
    root_id: [u8; 32],
    family: i32,
    capabilities: u32,
    supported_input: u32,
    rumble_motors: u32,
    /// Counts and optional detail pointers.
    rest: [u64; 26],
}

const _: () = assert!(std::mem::offset_of!(DeviceInfo, id) == 0x20);

fn kind(index: usize) -> u32 {
    if index == KEYBOARD {
        KEYBOARD_KIND
    } else {
        GAMEPAD_KIND
    }
}

impl Device {
    fn new(index: usize, one_pad: bool) -> Device {
        let prefix = b"mix";
        let mut id = [0; 32];
        id[..prefix.len()].copy_from_slice(prefix);
        id[31] = index as u8 + 1;
        let info = DeviceInfo {
            size: size_of::<DeviceInfo>() as u32,
            id,
            root_id: id,
            supported_input: kind(index),
            // Low and high frequency.
            // macOS port: the one pad's too (`MIX_ONE_PAD`).
            rumble_motors: if index < PADS || one_pad && index == FALLBACK {
                0x3
            } else {
                0
            },
            ..Default::default()
        };
        Device {
            vtable: &DEVICE,
            hub: std::ptr::null(),
            index,
            info,
        }
    }

    fn hub(&self) -> &'static Hub {
        // SAFETY: set by `Hub::new`; hubs are never freed.
        unsafe { &*self.hub }
    }
}

#[derive(PartialEq)]
enum Value {
    Pad(PadState),
    Keys(Vec<KeyState>),
}

#[repr(C)]
pub struct Reading {
    vtable: &'static Table<25>,
    refs: AtomicU32,
    device: *const Device,
    sequence: u64,
    timestamp: u64,
    value: Value,
}

impl Reading {
    fn kind(&self) -> u32 {
        match self.value {
            Value::Pad(_) => GAMEPAD_KIND,
            Value::Keys(_) => KEYBOARD_KIND,
        }
    }
}

/// A counted reference to a reading.
struct Ref(NonNull<Reading>);

impl Ref {
    fn new(reading: Reading) -> Ref {
        Ref(NonNull::from(Box::leak(Box::new(reading))))
    }

    /// Another reference, for the title.
    fn share(&self) -> *const Reading {
        reading_add_ref(self.0.as_ptr());
        self.0.as_ptr()
    }
}

impl Deref for Ref {
    type Target = Reading;
    fn deref(&self) -> &Reading {
        // SAFETY: we hold a reference, so it is alive.
        unsafe { self.0.as_ref() }
    }
}

impl Drop for Ref {
    fn drop(&mut self) {
        reading_release(self.0.as_ptr());
    }
}

type DeviceCallback = extern "system" fn(u64, *mut c_void, *const Device, u64, u32, u32);

#[derive(Clone, Copy)]
struct Registration {
    token: u64,
    /// One device's address, or 0 for any.
    device: usize,
    kind: u32,
    status: u32,
    context: usize,
    callback: DeviceCallback,
}

impl Registration {
    fn matches(&self, devices: &[Device; DEVICES], index: usize) -> bool {
        kind(index) & self.kind != 0
            && (self.device == 0 || self.device == &devices[index] as *const Device as usize)
    }

    fn event(&self, device: usize, timestamp: u64, current: u32, previous: u32) -> Event {
        Event {
            registration: *self,
            device,
            timestamp,
            current,
            previous,
        }
    }
}

struct Event {
    registration: Registration,
    device: usize,
    timestamp: u64,
    current: u32,
    previous: u32,
}

#[derive(Default)]
struct Slot {
    connected: bool,
    sequence: u64,
    history: VecDeque<Ref>,
}

struct State {
    slots: [Slot; DEVICES],
    /// Host slots that have reported non-rest input on their current connection.
    seen_input: [bool; PADS],
    callbacks: Vec<Registration>,
    /// Asynchronous enumerations, delivered by the next poll.
    pending: Vec<Event>,
    /// Device callbacks running now: token and thread.
    running: Vec<(u64, ThreadId)>,
    /// macOS port: our input switches.
    mac: mac::Mac,
    /// macOS port: `MIX_INPUT_SCRIPT`'s timeline (`gameinput_script.rs`).
    script: Option<gameinput_script::Runner>,
    /// macOS port: `MIX_INPUT_RECORD`'s file (`gameinput_record.rs`).
    record: Option<gameinput_record::Recorder>,
    /// macOS port: the `[input]` layout the keys fold through.
    keys: keys::Layout,
    keyboard_gate: KeyboardGate,
    #[cfg(windows)]
    driving_key_down: bool,
    /// macOS port: the layer, and the keys that change it.
    flip: keys::Flipper,
    /// macOS port: the mouse's motion the title has not read yet.
    look: mouse::Look,
    /// macOS port: whether the pointer is captured, and what frees it.
    pointer: mouse::Pointer,
    #[cfg(windows)]
    capture_frames: mouse::CaptureFrames,
    /// The click that recaptured the pointer, swallowed until it comes up.
    swallow: bool,
    /// macOS port: the device the prompts belong to.
    active: Active,
}

pub struct Hub {
    object: Object,
    devices: [Device; DEVICES],
    /// Apart from the state: XInput can be slow, and the title reads
    /// readings every frame.
    source: Mutex<Box<dyn Source>>,
    /// macOS port: the title sees one pad (`MIX_ONE_PAD`, gameinput_mac.rs).
    one_pad: bool,
    state: Mutex<State>,
    /// A device callback returned.
    returned: Condvar,
}

// SAFETY: the back pointers are set before the hub is shared and never
// change; what changes sits behind the mutex or is atomic.
unsafe impl Send for Hub {}
// SAFETY: as above.
unsafe impl Sync for Hub {}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Microseconds, the clock of every timestamp we hand out.
fn now() -> u64 {
    START.elapsed().as_micros() as u64
}

impl Hub {
    fn new(source: Box<dyn Source>, one_pad: bool) -> &'static Hub {
        let hub = Box::into_raw(Box::new(Hub {
            object: Object {
                vtable: &INPUT,
                hub: std::ptr::null(),
            },
            devices: std::array::from_fn(|index| Device::new(index, one_pad)),
            source: Mutex::new(source),
            one_pad,
            state: Mutex::new({
                let input = input();
                let layout = keys::Layout::new(&input);
                State {
                    slots: Default::default(),
                    seen_input: [false; PADS],
                    callbacks: Vec::new(),
                    pending: Vec::new(),
                    running: Vec::new(),
                    mac: mac::Mac::default(),
                    script: None,
                    record: None,
                    flip: keys::Flipper::new(&input),
                    keys: layout,
                    keyboard_gate: KeyboardGate::default(),
                    #[cfg(windows)]
                    driving_key_down: false,
                    look: mouse::Look::new(input.mouse_sensitivity, input.mouse_deadzone),
                    pointer: mouse::Pointer::default(),
                    #[cfg(windows)]
                    capture_frames: mouse::CaptureFrames::default(),
                    swallow: false,
                    active: Active::default(),
                }
            }),
            returned: Condvar::new(),
        }));
        // SAFETY: just allocated and never freed; nothing else sees it yet.
        unsafe {
            (*hub).object.hub = hub;
            for device in &mut (*hub).devices {
                device.hub = hub;
            }
            &*hub
        }
    }

    /// A hub over the host's input, polled from now on.
    fn start(source: Box<dyn Source>) -> &'static Hub {
        // The pc layout drives one pad from the keyboard, the mouse and any
        // real pad at once, so the title reads one device (`MIX_ONE_PAD`'s
        // route, `gameinput_mac.rs`); the console layout keeps today's
        // enumeration.
        let one_pad = mac::one_pad_from_env();
        let pc = input().layout == MixLayout::Pc;
        if pc && !one_pad {
            tracing::info!(
                "input: one pad, fed by the keyboard, the mouse and any connected pad (the pc layout)"
            );
        }
        let hub = Hub::new(source, pc || one_pad);
        if pc {
            lock(&TITLE).layer = Some(Layer::OnFoot);
            // The title may have its window already.
            #[cfg(windows)]
            crate::modules::lifecycle::retitle();
        }
        hub.state().mac = mac::Mac::from_env();
        // macOS port: the benchmark route, if this run was given one.
        hub.state().script = gameinput_script::Runner::from_env();
        // macOS port: the walk this run records, if it was asked to.
        hub.state().record = gameinput_record::Recorder::from_env();
        hub.poll();
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(POLL);
                hub.poll();
            }
        });
        hub
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// Reads the host once; device callbacks run on the calling thread.
    fn poll(&self) {
        let (pads, keys, scripted, mouse) = {
            let mut source = lock(&self.source);
            let pads: [_; PADS] = std::array::from_fn(|slot| source.pad(slot));
            #[cfg(any(test, feature = "diagnostics"))]
            let scripted = source.scripted_keys();
            #[cfg(not(any(test, feature = "diagnostics")))]
            let scripted: [KeyState; 0] = [];
            // Keys first: the focus edge they track (`MIX_INPUT_REFOCUS`)
            // has to be seen before the mouse's buttons are filtered too.
            let keys = source.keys();
            (pads, keys, scripted, source.mouse())
        };
        let events = self.state().poll(
            &self.devices,
            self.one_pad,
            pads,
            keys,
            mouse,
            &scripted,
        );
        self.deliver(events);
    }

    /// Runs callbacks, never under our lock: they call back into us. One
    /// unregistered since the event was taken does not run, and
    /// `UnregisterCallback` waits for one that runs.
    fn deliver(&self, events: Vec<Event>) {
        let me = std::thread::current().id();
        for e in events {
            let r = e.registration;
            {
                let mut state = self.state();
                if !state.callbacks.iter().any(|c| c.token == r.token) {
                    continue;
                }
                state.running.push((r.token, me));
            }
            (r.callback)(
                r.token,
                r.context as *mut c_void,
                &self.devices[e.device],
                e.timestamp,
                e.current,
                e.previous,
            );
            let mut state = self.state();
            if let Some(i) = state.running.iter().position(|&x| x == (r.token, me)) {
                state.running.swap_remove(i);
            }
            self.returned.notify_all();
        }
    }

    fn index(&self, device: *const Device) -> Option<usize> {
        self.devices.iter().position(|d| std::ptr::eq(d, device))
    }
}

impl State {
    #[cfg(windows)]
    fn control_shortcuts(
        &mut self,
        focused: bool,
        scripted_run: bool,
        keys: &mut Vec<KeyState>,
    ) -> (bool, bool) {
        use std::sync::atomic::Ordering::Relaxed;

        const F8: u8 = 0x77;
        const F9: u8 = 0x78;
        const F10: u8 = 0x79;
        let Some(control) = mix_core::input::game_input_controls() else {
            return (false, false);
        };
        let mouse_available = !scripted_run && self.keys.pc();
        let keyboard_available = control.keyboard.state.load(Relaxed) != 0;
        let driving_available = mouse_available && keyboard_available;
        let mut f8_down = false;
        let mut f9_down = false;
        let mut f10_down = false;
        keys.retain(|key| {
            match key.virtual_key {
                F8 if mouse_available => f8_down = true,
                F9 if keyboard_available => f9_down = true,
                F10 if driving_available => f10_down = true,
                _ => return true,
            }
            false
        });
        let mouse_hotkey = self.pointer.toggle_key_pressed(focused && f8_down);
        if mouse_available && focused {
            let menu = control.mouse.toggle.swap(0, Relaxed) != 0;
            if menu || mouse_hotkey {
                self.pointer.toggle_capture();
                eprintln!("mouse capture: {}", if self.pointer.capture_enabled() { "on" } else { "off" });
            }
        }
        let state = if mouse_available { 1 + u32::from(self.pointer.capture_enabled()) } else { 0 };
        control.mouse.state.store(state, Relaxed);

        let f9_down = focused && f9_down;
        let keyboard_hotkey = f9_down && !self.keyboard_gate.toggle_key_down;
        self.keyboard_gate.toggle_key_down = f9_down;
        let keyboard_menu = keyboard_available && focused && control.keyboard.toggle.swap(0, Relaxed) != 0;
        let f10_down = focused && f10_down;
        let driving_hotkey = f10_down && !self.driving_key_down;
        self.driving_key_down = f10_down;
        let driving_menu = driving_available && focused && control.driving.toggle.swap(0, Relaxed) != 0;
        let driving_toggle = driving_hotkey || driving_menu;
        let driving = (self.flip.layer() == Layer::Driving) ^ driving_toggle;
        let state = if driving_available { 1 + u32::from(driving) } else { 0 };
        control.driving.state.store(state, Relaxed);
        (keyboard_hotkey || keyboard_menu, driving_toggle)
    }

    fn poll(
        &mut self,
        devices: &[Device; DEVICES],
        one_pad: bool,
        pads: [Option<PadState>; PADS],
        mut keys: Vec<KeyState>,
        mouse: Option<Motion>,
        scripted: &[KeyState],
    ) -> Vec<Event> {
        let now = now();
        let mut events = std::mem::take(&mut self.pending);
        // macOS port: `MIX_INPUT_SCRIPT` (gameinput_script.rs): the pad a
        // route's timeline gives, and what it did since the last poll.
        let script = self.script.as_mut().and_then(|script| {
            let (frames, _) = mix_gpu::queue::last_presented();
            let (pad, lines) = script.step(now as f64 / 1_000_000.0, frames);
            for line in &lines {
                tracing::info!("{line}");
            }
            // A route whose last line is behind us is over: its pad is no
            // longer offered, and the user's own input comes back.
            script.running().then_some(pad)
        });
        // A wireless receiver answers for a switched-off pad with an all-zero
        // report; ignore a slot until its current connection reports input.
        let mut pads: [Option<PadState>; PADS] = std::array::from_fn(|slot| {
            let Some(pad) = pads[slot] else {
                self.seen_input[slot] = false;
                return None;
            };
            if pad != PadState::default() {
                self.seen_input[slot] = true;
            }
            self.seen_input[slot].then_some(pad)
        });
        if script.is_some() {
            // While a route runs its pad is the only pad: nothing a controller
            // does reaches the title.
            pads = [None; PADS];
            self.seen_input = [false; PADS];
        }
        self.mac.dead_zones(&mut pads);
        // A pad has sent a real input on this poll.
        let pad_used = pads.iter().flatten().any(used);
        // macOS port: the pointer. Esc / P / controller Menu or a 2D menu
        // frame frees it so settings & pause stay unlocked; losing the
        // window's focus frees it; a click in gameplay takes it back.
        let focused = mouse.is_some();
        let Motion { dx, dy, mut buttons } = mouse.unwrap_or_default();
        let scripted_run = script.is_some();
        #[cfg(windows)]
        let (keyboard_toggle, driving_toggle) = self.control_shortcuts(focused, scripted_run, &mut keys);
        #[cfg(not(windows))]
        let (keyboard_toggle, driving_toggle) = (false, false);
        self.keyboard_gate.filter(keyboard_toggle, &mut keys);
        if keyboard_toggle {
            let muted = self.keyboard_gate.muted;
            #[cfg(windows)]
            if let Some(control) = mix_core::input::game_input_controls() {
                control.keyboard.state.store(
                    if muted { 1 } else { 2 },
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
            eprintln!("game keyboard input: {}", if muted { "off" } else { "on" });
            if muted {
                self.flip.clear_pressed();
                let _ = self.mac.latch(FALLBACK, None, now);
            }
        }
        let scripted = if self.keyboard_gate.muted { &[] } else { scripted };
        let release_key = keys.iter().any(|key| key.virtual_key == 0x1B || key.virtual_key == 0x50)
            || pads.iter().flatten().any(|pad| pad.buttons & MENU != 0);
        let click = buttons.iter().any(|b| b.virtual_key == keys::LEFT_BUTTON);
        let (frames, draws) = mix_gpu::queue::last_presented();
        let keep_free = frames > 0 && draws < 150;
        #[cfg(windows)]
        let keep_free = if mix_core::input::game_input_controls().is_some() {
            !self.capture_frames.ready(frames, draws, now)
        } else {
            keep_free
        };
        // The pointer stays free for the duration of a scripted route.
        // The console layout has no mouse: the pointer stays the window's.
        let step = if scripted_run {
            self.pointer.step(false, false, false, false)
        } else if self.keys.pc() {
            self.pointer.step(focused, release_key, click, keep_free)
        } else {
            mouse::Step::Nothing
        };
        match step {
            mouse::Step::Take => mouse::take(),
            mouse::Step::LetGo => mouse::let_go(),
            mouse::Step::Nothing => {
                #[cfg(windows)]
                mouse::keep_clipped(focused);
            }
        }
        // The click that took the pointer back does not fire, for as long as
        // it is held (a click lasts 50-150 ms, many polls), and while the
        // pointer is free no button reaches the game.
        if click && step == mouse::Step::Take {
            self.swallow = true;
        }
        if !click {
            self.swallow = false;
        }
        if !self.pointer.captured() {
            buttons.clear();
        } else if self.swallow {
            buttons.retain(|b| b.virtual_key != keys::LEFT_BUTTON);
        }
        // The motion since the title's last reading. While the pointer is
        // free nothing is pending, and what a warp left behind is dropped
        // rather than applied later.
        if self.pointer.captured() {
            self.look.add(dx, dy);
        } else {
            self.look.clear();
        }
        let mut held = held_keys(&keys);
        // The mouse's buttons are the layout's; the keyboard's own reading
        // carries none of them.
        held.extend(buttons.iter().map(|button| button.virtual_key));
        // macOS port: with a route running the title reads the route's pad and
        // nothing else, so the keys it could read through the keyboard device
        // are not the user's either — and with none held, no resync flip and
        // no prompt-device switch comes from their hands.
        let (keys, held) = if scripted_run {
            (Vec::new(), Vec::new())
        } else {
            (keys, held)
        };
        // Which device the prompts belong to now, and one line per change.
        let moved = self.pointer.captured() && dx.hypot(dy) >= MOVED;
        if let Some(active) = self.active.step(!held.is_empty() || moved, pad_used) {
            tracing::info!(
                device = active.name().unwrap_or_default(),
                "input prompts belong to this device"
            );
            *lock(&LAST_DEVICE) = active.name();
            set_device(match active {
                Active::Pad => PromptDevice::Pad,
                _ => PromptDevice::Keys,
            });
        }
        // An explicit Driving Controls action and a resync in the same poll
        // still switch the layout only once.
        if self.keys.pc() {
            let layer = self.flip.step(&held).or_else(|| driving_toggle.then(|| self.flip.toggle()));
            if let Some(layer) = layer {
                // A latched driving trigger must not survive into walking.
                let _ = self.mac.latch(FALLBACK, None, now);
                show_layer(layer);
            }
        }
        let keyboard = stand_in(
            &self.keys,
            self.flip.layer(),
            &held,
            self.look.stick(),
            scripted,
            script,
        );
        if one_pad {
            return self.poll_one_pad(devices, pads, keys, keyboard, now, events);
        }
        #[cfg(any(test, feature = "diagnostics"))]
        merge_scripted(&mut pads, scripted);
        #[cfg(not(any(test, feature = "diagnostics")))]
        let _ = (&mut pads, scripted);
        let any_pad = pads.iter().any(Option::is_some);
        let mut host: Option<PadState> = None;
        for (slot, pad) in pads.into_iter().enumerate() {
            let pad = self.mac.latch(slot, pad, now);
            host = host.or(pad);
            self.update(devices, slot, pad.map(Value::Pad), now, &mut events);
        }
        let fallback = (!any_pad).then_some(keyboard);
        let fallback = self.mac.latch(FALLBACK, fallback, now);
        // macOS port: the pad the title reads here is a host pad's, or the
        // keyboard's stand-in while none is connected (`MIX_INPUT_RECORD`).
        self.record(host.or(fallback), now);
        self.update(
            devices,
            FALLBACK,
            fallback.map(Value::Pad),
            now,
            &mut events,
        );
        self.update(devices, KEYBOARD, Some(Value::Keys(keys)), now, &mut events);
        events
    }

    /// macOS port: [`State::poll`] with `MIX_ONE_PAD` (gameinput_mac.rs):
    /// the host slots stay empty and the keyboard's stand-in, always there,
    /// takes the keys, scripted keys and every host pad.
    fn poll_one_pad(
        &mut self,
        devices: &[Device; DEVICES],
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        keyboard: PadState,
        now: u64,
        mut events: Vec<Event>,
    ) -> Vec<Event> {
        for slot in 0..PADS {
            let _ = self.mac.latch(slot, None, now);
            self.update(devices, slot, None, now, &mut events);
        }
        let pad = self
            .mac
            .latch(FALLBACK, Some(mac::one_pad(keyboard, &pads)), now);
        // macOS port: the one pad the title reads is what a recording keeps
        // (`MIX_INPUT_RECORD`).
        self.record(pad, now);
        self.update(devices, FALLBACK, pad.map(Value::Pad), now, &mut events);
        self.update(devices, KEYBOARD, Some(Value::Keys(keys)), now, &mut events);
        events
    }

    /// macOS port: hands the pad the title receives to the recorder
    /// (`MIX_INPUT_RECORD`), in the game seconds the scripts count in.
    fn record(&mut self, pad: Option<PadState>, now: u64) {
        let Some(pad) = pad else { return };
        let Some(record) = self.record.as_mut() else {
            return;
        };
        let (frames, _) = mix_gpu::queue::last_presented();
        record.step(pad, now as f64 / 1_000_000.0, frames);
    }

    /// macOS port: the title took a reading of device `index`. The mouse's
    /// motion is spent: the next stick is the motion after this one, so a
    /// still mouse hands a centred stick.
    fn handed(&mut self, index: usize) {
        if index == FALLBACK {
            self.look.clear();
        }
    }

    /// Records a device's state: a reading when it changed, callbacks when
    /// the device came or went.
    fn update(
        &mut self,
        devices: &[Device; DEVICES],
        index: usize,
        value: Option<Value>,
        now: u64,
        events: &mut Vec<Event>,
    ) {
        let slot = &mut self.slots[index];
        let was = slot.connected;
        slot.connected = value.is_some();
        if let Some(value) = value
            && (!was || slot.history.back().is_none_or(|r| r.value != value))
        {
            slot.sequence += 1;
            if slot.history.len() == HISTORY {
                slot.history.pop_front();
            }
            slot.history.push_back(Ref::new(Reading {
                vtable: &READING,
                refs: AtomicU32::new(1),
                device: &devices[index],
                sequence: slot.sequence,
                timestamp: now,
                value,
            }));
        }
        if was != slot.connected {
            tracing::info!(device = index, connected = !was, "input device");
            let (current, previous) = if was {
                (0, STATUS_CONNECTED)
            } else {
                (STATUS_CONNECTED, 0)
            };
            events.extend(
                self.callbacks
                    .iter()
                    .filter(|r| r.matches(devices, index) && r.status & STATUS_CONNECTED != 0)
                    .map(|r| r.event(index, now, current, previous)),
            );
        }
    }
}

#[cfg(windows)]
fn host() -> Box<dyn Source> {
    Box::new(host::Host::default())
}

#[cfg(not(windows))]
fn host() -> Box<dyn Source> {
    struct Nothing;
    impl Source for Nothing {
        fn pad(&mut self, _: usize) -> Option<PadState> {
            None
        }
        fn keys(&mut self) -> Vec<KeyState> {
            Vec::new()
        }
        fn rumble(&mut self, _: usize, _: u16, _: u16) {}
    }
    Box::new(Nothing)
}

static HUB: LazyLock<&'static Hub> = LazyLock::new(|| Hub::start(host()));

type This = *const Object;
type Out = *mut *const c_void;

/// The DLL's only export (ordinal 1): the input object, static and shared.
pub extern "system" fn GameInputCreate(out: *mut This) -> HRESULT {
    tracing::info!("GameInputCreate");
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { out.write(&HUB.object) };
    S_OK
}

fn hub(this: This) -> &'static Hub {
    // SAFETY: `this` is a hub's object; hubs are never freed.
    unsafe { &*(*this).hub }
}

/// Clears a COM out pointer and returns `hr`.
fn fail(out: Out, hr: HRESULT) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(std::ptr::null()) };
    }
    hr
}

/// Gives the title a reference to `reading`, or fails as with none.
fn hand(out: Out, reading: Option<&Ref>) -> HRESULT {
    match reading {
        _ if out.is_null() => E_INVALIDARG,
        Some(reading) => {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(reading.share().cast()) };
            S_OK
        }
        None => fail(out, READING_NOT_FOUND),
    }
}

extern "system" fn no_interface(_: *const c_void, _iid: *const c_void, out: Out) -> HRESULT {
    tracing::warn!("input QueryInterface not implemented");
    fail(out, E_NOINTERFACE)
}
/// The input object and devices live as long as the process.
extern "system" fn add_ref(_: *const c_void) -> u32 {
    1
}

extern "system" fn timestamp(_: This) -> u64 {
    now()
}

extern "system" fn current_reading(
    this: This,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let mut state = hub.state();
    let newest = |i: usize| {
        state.slots[i]
            .history
            .back()
            .filter(|r| r.kind() & kind != 0)
    };
    let found = if device.is_null() {
        (0..DEVICES)
            .filter(|&i| state.slots[i].connected)
            .filter_map(newest)
            .max_by_key(|r| r.timestamp)
    } else {
        match hub.index(device) {
            None => return fail(out, E_INVALIDARG),
            Some(i) if !state.slots[i].connected => return fail(out, DEVICE_DISCONNECTED),
            Some(i) => newest(i),
        }
    };
    tracing::trace!(
        kind = format_args!("{kind:#x}"),
        device = ?hub.index(device),
        sequence = found.map(|r| r.sequence),
        "current reading"
    );
    let handed = found.and_then(|r| hub.index(r.device));
    let hr = hand(out, found);
    if hr == S_OK
        && let Some(index) = handed
    {
        state.mac.handed(index, now());
        state.handed(index);
    }
    hr
}

/// The reading after (`forward`) or before `reference`: on `device`, or with
/// none given on any device, in time order (ties by device, then sequence).
fn relative(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
    forward: bool,
) -> HRESULT {
    if reference.is_null() {
        return fail(out, E_INVALIDARG);
    }
    let hub = hub(this);
    // SAFETY: a reading we handed out and the title still holds.
    let reference = unsafe { &*reference };
    let Some(index) = hub.index(reference.device) else {
        return fail(out, E_INVALIDARG);
    };
    if !device.is_null() && !std::ptr::eq(device, reference.device) {
        return fail(out, E_INVALIDARG);
    }
    let state = hub.state();
    if state.slots[index]
        .history
        .front()
        .is_none_or(|oldest| reference.sequence < oldest.sequence)
    {
        return fail(out, REFERENCE_TOO_OLD);
    }
    // On one device this order is its sequence order.
    let at = (reference.timestamp, index, reference.sequence);
    let devices = if device.is_null() {
        0..DEVICES
    } else {
        index..index + 1
    };
    let candidates = devices
        .flat_map(|i| {
            let history = &state.slots[i].history;
            history
                .iter()
                .map(move |r| ((r.timestamp, i, r.sequence), r))
        })
        .filter(|(_, r)| r.kind() & kind != 0);
    let found = if forward {
        candidates
            .filter(|(key, _)| *key > at)
            .min_by_key(|(key, _)| *key)
    } else {
        candidates
            .filter(|(key, _)| *key < at)
            .max_by_key(|(key, _)| *key)
    };
    hand(out, found.map(|(_, r)| r))
}
extern "system" fn next_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, true)
}
extern "system" fn previous_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, false)
}
/// The device's reading at `time`, among those still kept.
extern "system" fn temporal_reading(
    this: This,
    time: u64,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let Some(index) = hub.index(device) else {
        return fail(out, E_INVALIDARG);
    };
    let mut state = hub.state();
    let history = &state.slots[index].history;
    let hr = hand(out, history.iter().rev().find(|r| r.timestamp <= time));
    if hr == S_OK {
        state.mac.handed(index, now());
        state.handed(index);
    }
    hr
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn token(out: *mut u64) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)) };
    }
    S_OK
}

// shortcut: reading callbacks never run; the title registers none
// (it polls).
extern "system" fn register_reading(
    _: This,
    _device: *const c_void,
    _kind: u32,
    _threshold: f32,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    tracing::warn!("input reading callbacks are never called");
    token(out)
}

/// Device callbacks run on our poll thread when a device comes or goes.
/// Enumeration reports the devices already there: blocking on the caller's
/// thread before we return (the title registers holding a lock its callback
/// takes again), asynchronous on the next poll.
extern "system" fn register_device(
    this: This,
    device: *const Device,
    kind: u32,
    status: u32,
    enumeration: u32,
    context: *mut c_void,
    callback: Option<DeviceCallback>,
    out: *mut u64,
) -> HRESULT {
    let Some(callback) = callback else {
        return E_INVALIDARG;
    };
    let hub = hub(this);
    let registration = Registration {
        token: NEXT_TOKEN.fetch_add(1, Ordering::Relaxed),
        device: device as usize,
        kind,
        status,
        context: context as usize,
        callback,
    };
    let mut found = Vec::new();
    {
        let mut state = hub.state();
        if enumeration != 0 && status & STATUS_CONNECTED != 0 {
            let now = now();
            found = (0..DEVICES)
                .filter(|&i| state.slots[i].connected && registration.matches(&hub.devices, i))
                .map(|i| registration.event(i, now, STATUS_CONNECTED, 0))
                .collect();
        }
        tracing::info!(
            kind = format_args!("{kind:#x}"),
            enumeration,
            devices = found.len(),
            "input device callback"
        );
        state.callbacks.push(registration);
        if enumeration == ASYNC_ENUMERATION {
            state.pending.append(&mut found);
        }
    }
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(registration.token) };
    }
    hub.deliver(found);
    S_OK
}
/// Guide button and keyboard layout callbacks: neither ever changes here.
extern "system" fn register_other(
    _: This,
    _device: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    token(out)
}

fn forget(this: This, token: u64) {
    let mut state = hub(this).state();
    state.callbacks.retain(|r| r.token != token);
    state.pending.retain(|e| e.registration.token != token);
}
extern "system" fn stop_callback(this: This, token: u64) {
    forget(this, token);
}
/// Stops the callback, then waits up to `timeout` µs for a call of it that
/// is running; false on time-out, or from inside that callback (it cannot
/// wait for itself), as documented. Either way it is never called again.
extern "system" fn unregister_callback(this: This, token: u64, timeout: u64) -> bool {
    forget(this, token);
    let hub = hub(this);
    let me = std::thread::current().id();
    let deadline = Instant::now().checked_add(Duration::from_micros(timeout));
    let mut state = hub.state();
    loop {
        let running = state.running.iter().filter(|r| r.0 == token);
        if running.clone().any(|r| r.1 == me) {
            return false;
        }
        if running.count() == 0 {
            return true;
        }
        state = match deadline {
            None => hub
                .returned
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner),
            Some(deadline) => {
                let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                let waited = hub.returned.wait_timeout(state, left);
                waited.unwrap_or_else(PoisonError::into_inner).0
            }
        };
    }
}

/// Dispatcher and aggregate device: no title of ours asks for them.
extern "system" fn create_dispatcher(_: This, out: Out) -> HRESULT {
    tracing::warn!("input dispatcher not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn create_aggregate(_: This, _kind: u32, out: Out) -> HRESULT {
    tracing::warn!("aggregate input device not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn find_by_id(this: This, id: *const [u8; 32], out: Out) -> HRESULT {
    if id.is_null() || out.is_null() {
        return fail(out, E_INVALIDARG);
    }
    // SAFETY: checked non-null; the title passes a device id.
    let id = unsafe { &*id };
    match hub(this).devices.iter().find(|d| d.info.id == *id) {
        Some(device) => {
            // SAFETY: checked non-null.
            unsafe { out.write((device as *const Device).cast()) };
            S_OK
        }
        None => fail(out, DEVICE_NOT_FOUND),
    }
}
/// Lookup by object, platform handle or platform string: our devices have
/// none of these.
extern "system" fn find_device(_: This, _value: *const c_void, out: Out) -> HRESULT {
    fail(out, DEVICE_NOT_FOUND)
}
extern "system" fn enable_oem_device(
    _: This,
    _vendor: u16,
    _product: u16,
    _interface: u8,
    _collection: u8,
) -> HRESULT {
    S_OK
}
extern "system" fn set_focus_policy(_: This, _policy: u32) {}

static INPUT: Table<22> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    timestamp as *const (),           // 0x18
    current_reading as *const (),     // 0x20
    next_reading as *const (),        // 0x28
    previous_reading as *const (),    // 0x30
    temporal_reading as *const (),    // 0x38
    register_reading as *const (),    // 0x40
    register_device as *const (),     // 0x48
    register_other as *const (),      // 0x50 guide button
    register_other as *const (),      // 0x58 keyboard layout
    stop_callback as *const (),       // 0x60
    unregister_callback as *const (), // 0x68
    create_dispatcher as *const (),   // 0x70
    create_aggregate as *const (),    // 0x78
    find_by_id as *const (),          // 0x80
    find_device as *const (),         // 0x88 by object
    find_device as *const (),         // 0x90 by platform handle
    find_device as *const (),         // 0x98 by platform string
    enable_oem_device as *const (),   // 0xa0
    set_focus_policy as *const (),    // 0xa8
]);

extern "system" fn device_info(this: *const Device) -> *const DeviceInfo {
    // SAFETY: one of our devices.
    unsafe { &(*this).info }
}
extern "system" fn device_status(this: *const Device) -> u32 {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.hub().state().slots[device.index].connected {
        STATUS_CONNECTED
    } else {
        0
    }
}
// shortcut: trigger motors are dropped (XInput has none). The host API that
// drives them without a redistributable is Windows.Gaming.Input (WinRT
// `Gamepad.Vibration`), which needs WinRT bindings this crate lacks outside
// diagnostics builds; the title sends trigger levels in slot 0x50.
extern "system" fn set_rumble(this: *const Device, params: *const [f32; 4]) {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    // macOS port: the one pad is every host pad (`MIX_ONE_PAD`).
    let one_pad = device.hub().one_pad && device.index == FALLBACK;
    if device.index >= PADS && !one_pad {
        return;
    }
    let [low, high, ..] = if params.is_null() {
        [0.0; 4]
    } else {
        // SAFETY: checked non-null; four motor levels.
        unsafe { *params }
    };
    // macOS port: `MIX_INPUT_SIGNAL_PROBE`, the search for a real vehicle
    // signal: the levels the title drives the pad with, and the layer, once a
    // second (gameinput_mac.rs). Nothing changes for the pad itself.
    mac::probe_rumble(low, high, now());
    let speed = |level: f32| (level.clamp(0.0, 1.0) * f32::from(u16::MAX)) as u16;
    // The host pads the one pad takes in (asking the host again here would
    // move the pad watchdog's and watch's counts).
    let hosts = if one_pad {
        device.hub().state().seen_input
    } else {
        [false; PADS]
    };
    let mut source = lock(&device.hub().source);
    if one_pad {
        for slot in (0..PADS).filter(|&slot| hosts[slot]) {
            source.rumble(slot, speed(low), speed(high));
        }
    } else {
        source.rumble(device.index, speed(low), speed(high));
    }
}
extern "system" fn unsupported<const SLOT: usize>(_: *const c_void) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{SLOT:#x}"),
        "input device method not implemented"
    );
    E_NOTIMPL
}

static DEVICE: Table<21> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    device_info as *const (),         // 0x18
    device_status as *const (),       // 0x20
    unsupported::<0x28> as *const (), // battery
    unsupported::<0x30> as *const (), // force feedback
    unsupported::<0x38> as *const (), //
    unsupported::<0x40> as *const (), //
    unsupported::<0x48> as *const (), // haptics
    set_rumble as *const (),          // 0x50
    unsupported::<0x58> as *const (), // input synchronization
    unsupported::<0x60> as *const (), //
    unsupported::<0x68> as *const (), // power off
    unsupported::<0x70> as *const (), // raw device access
    unsupported::<0x78> as *const (), //
    unsupported::<0x80> as *const (), //
    unsupported::<0x88> as *const (), //
    unsupported::<0x90> as *const (), //
    unsupported::<0x98> as *const (), //
    unsupported::<0xa0> as *const (), //
]);

fn reading<'a>(this: *const Reading) -> &'a Reading {
    // SAFETY: a reading we handed out and the title still holds.
    unsafe { &*this }
}
extern "system" fn reading_add_ref(this: *const Reading) -> u32 {
    reading(this).refs.fetch_add(1, Ordering::Relaxed) + 1
}
extern "system" fn reading_release(this: *const Reading) -> u32 {
    let left = reading(this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference is gone; `Ref::new` boxed it.
        drop(unsafe { Box::from_raw(this.cast_mut()) });
    }
    left
}
extern "system" fn input_kind(this: *const Reading) -> u32 {
    reading(this).kind()
}
extern "system" fn sequence_number(this: *const Reading, kind: u32) -> u64 {
    let reading = reading(this);
    if reading.kind() & kind != 0 {
        reading.sequence
    } else {
        0
    }
}
extern "system" fn reading_timestamp(this: *const Reading) -> u64 {
    reading(this).timestamp
}
extern "system" fn reading_device(this: *const Reading, out: *mut *const Device) {
    if !out.is_null() {
        // SAFETY: checked non-null; devices need no reference.
        unsafe { out.write(reading(this).device) };
    }
}
extern "system" fn key_count(this: *const Reading) -> u32 {
    match &reading(this).value {
        Value::Keys(keys) => keys.len() as u32,
        Value::Pad(_) => 0,
    }
}
extern "system" fn key_state(this: *const Reading, count: u32, out: *mut KeyState) -> u32 {
    let Value::Keys(keys) = &reading(this).value else {
        return 0;
    };
    if out.is_null() {
        return 0;
    }
    let n = keys.len().min(count as usize);
    // SAFETY: the title passes room for `count` keys.
    unsafe { std::ptr::copy_nonoverlapping(keys.as_ptr(), out, n) };
    n as u32
}
extern "system" fn gamepad_state(this: *const Reading, out: *mut PadState) -> bool {
    match &reading(this).value {
        Value::Pad(state) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(*state) };
            true
        }
        _ => false,
    }
}
/// Kinds our devices do not have: no count, no state.
extern "system" fn nothing(_: *const c_void) -> usize {
    0
}

static READING: Table<25> = Table([
    no_interface as *const (),      // 0x00
    reading_add_ref as *const (),   // 0x08
    reading_release as *const (),   // 0x10
    input_kind as *const (),        // 0x18
    sequence_number as *const (),   // 0x20
    reading_timestamp as *const (), // 0x28
    reading_device as *const (),    // 0x30
    nothing as *const (),           // 0x38 raw report
    nothing as *const (),           // 0x40 controller axes, buttons, switches
    nothing as *const (),           // 0x48
    nothing as *const (),           // 0x50
    nothing as *const (),           // 0x58
    nothing as *const (),           // 0x60
    nothing as *const (),           // 0x68
    key_count as *const (),         // 0x70
    key_state as *const (),         // 0x78
    nothing as *const (),           // 0x80 mouse
    nothing as *const (),           // 0x88 touch
    nothing as *const (),           // 0x90
    nothing as *const (),           // 0x98 motion
    nothing as *const (),           // 0xa0 arcade stick
    nothing as *const (),           // 0xa8 flight stick
    gamepad_state as *const (),     // 0xb0
    nothing as *const (),           // 0xb8 racing wheel
    nothing as *const (),           // 0xc0 UI navigation
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "gameinput",
        dlls: &["gameinput.dll"],
        // Titles import it by ordinal only.
        exports: vec![HleExport {
            name: "#1",
            address: GameInputCreate as *const () as usize,
        }],
    }
}

/// Host input: XInput pads, the keyboard while our process has focus.
#[cfg(windows)]
mod host {
    use std::time::{Duration, Instant};

    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, MAPVK_VK_TO_VSC_EX, MapVirtualKeyW,
    };
    use windows_sys::Win32::UI::Input::XboxController::{
        XINPUT_GAMEPAD, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK,
        XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT,
        XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_LEFT_THUMB,
        XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_RIGHT_THUMB, XINPUT_GAMEPAD_START,
        XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y, XINPUT_STATE, XINPUT_VIBRATION, XInputGetState,
        XInputSetState,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowThreadProcessId,
    };

    use super::*;

    /// Asking XInput about an empty slot is slow; look again this often.
    const EMPTY_SLOT_RECHECK: Duration = Duration::from_secs(1);

    const BUTTONS: [(u16, u32); 14] = [
        (XINPUT_GAMEPAD_START, MENU),
        (XINPUT_GAMEPAD_BACK, VIEW),
        (XINPUT_GAMEPAD_A, A),
        (XINPUT_GAMEPAD_B, B),
        (XINPUT_GAMEPAD_X, X),
        (XINPUT_GAMEPAD_Y, Y),
        (XINPUT_GAMEPAD_DPAD_UP, UP),
        (XINPUT_GAMEPAD_DPAD_DOWN, DOWN),
        (XINPUT_GAMEPAD_DPAD_LEFT, LEFT),
        (XINPUT_GAMEPAD_DPAD_RIGHT, RIGHT),
        (XINPUT_GAMEPAD_LEFT_SHOULDER, LEFT_SHOULDER),
        (XINPUT_GAMEPAD_RIGHT_SHOULDER, RIGHT_SHOULDER),
        (XINPUT_GAMEPAD_LEFT_THUMB, LEFT_STICK),
        (XINPUT_GAMEPAD_RIGHT_THUMB, RIGHT_STICK),
    ];

    /// Raw values, no dead zone: titles apply their own.
    pub(super) fn convert(pad: &XINPUT_GAMEPAD) -> PadState {
        let stick = |v: i16| (f32::from(v) / 32767.0).max(-1.0);
        PadState {
            buttons: BUTTONS
                .iter()
                .filter(|(host, _)| pad.wButtons & host != 0)
                .fold(0, |all, (_, bit)| all | bit),
            left_trigger: f32::from(pad.bLeftTrigger) / 255.0,
            right_trigger: f32::from(pad.bRightTrigger) / 255.0,
            left_x: stick(pad.sThumbLX),
            left_y: stick(pad.sThumbLY),
            right_x: stick(pad.sThumbRX),
            right_y: stick(pad.sThumbRY),
        }
    }

    #[derive(Default)]
    pub(super) struct Host {
        empty_until: [Option<Instant>; PADS],
        /// macOS port: `MIX_INPUT_REFOCUS`.
        refocus: super::mac::Refocus,
        /// The same filter for the mouse buttons, which the keyboard's list
        /// leaves out (they are below 0x08).
        buttons: super::mac::Refocus,
        /// macOS port: `MIX_INPUT_WATCH`.
        watch: super::mac::Watch,
        /// macOS port: `MIX_PAD_REARM`.
        rearm: super::mac::PadRearm,
    }

    fn key_state(vk: u8) -> KeyState {
        KeyState {
            // SAFETY: plain query.
            scan_code: unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC_EX) },
            virtual_key: vk,
            // shortcut: no characters (code point 0); the title
            // reads scan codes and virtual keys only.
            ..Default::default()
        }
    }

    impl Source for Host {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            // macOS port: `MIX_HOST_PADS=0` leaves every XInput slot empty, so
            // only the keyboard's stand-in pad exists (bench runs: a controller
            // waking over Bluetooth took over from the scripted keys and paused
            // the title, queue89 29 Nov).
            static HOST_PADS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if !*HOST_PADS.get_or_init(|| std::env::var("MIX_HOST_PADS").as_deref() != Ok("0")) {
                return self.rearm.pad(slot, Some(None), now());
            }
            if self.empty_until[slot].is_some_and(|until| Instant::now() < until) {
                self.watch.pad(slot, None, now());
                return self.rearm.pad(slot, Some(None), now());
            }
            // macOS port: XInput is not asked while `MIX_PAD_REARM`
            // re-arms its reads; the slot reports what the watchdog says.
            if !self.rearm.may_ask(now()) {
                return self.rearm.pad(slot, None, now());
            }
            let mut state = XINPUT_STATE::default();
            // SAFETY: room for the state.
            if unsafe { XInputGetState(slot as u32, &mut state) } != 0 {
                self.empty_until[slot] = Some(Instant::now() + EMPTY_SLOT_RECHECK);
                self.watch.pad(slot, None, now());
                return self.rearm.pad(slot, Some(None), now());
            }
            self.empty_until[slot] = None;
            let pad = convert(&state.Gamepad);
            let packet = state.dwPacketNumber;
            self.watch.pad(slot, Some((pad, packet)), now());
            self.rearm.pad(slot, Some(Some((pad, packet))), now())
        }

        fn mouse(&mut self) -> Option<Motion> {
            // Drained every poll: what a free pointer moved is never applied
            // when it is taken back.
            let (dx, dy) = if super::CURSOR_MODE.load(Ordering::Relaxed) {
                // While the pointer is free (the pause menu, or after
                // Cmd-Tab) it is left where it is, or it could not reach a
                // menu item.
                if super::mouse::captured() {
                    super::mouse::cursor_motion()
                } else {
                    (0.0, 0.0)
                }
            } else {
                super::mouse::motion()
            };
            let focused = focused();
            // The five buttons are polled, not messaged, and filtered like the
            // keys: Wine can leave one down that was let go in another app.
            let mut held: Vec<u8> = if focused {
                super::keys::BUTTONS
                    .iter()
                    .copied()
                    // SAFETY: plain queries.
                    .filter(|&button| unsafe { GetAsyncKeyState(i32::from(button)) } < 0)
                    .collect()
            } else {
                Vec::new()
            };
            self.buttons.filter(focused, &mut held);
            if !focused {
                return None;
            }
            Some(Motion {
                dx,
                dy,
                buttons: held.into_iter().map(key_state).collect(),
            })
        }

        fn keys(&mut self) -> Vec<KeyState> {
            // macOS port: scripted keys also in the normal build, so a test
            // run needs nobody at the keyboard (empty unless MIX_KEYS is set).
            let mut down = scripted();
            let focused = focused();
            let mut held = Vec::new();
            if focused {
                // Left/right modifier keys only, as devices report them; no
                // mouse buttons (below 0x08).
                held = (0x08..=0xFE_u8)
                    .filter(|vk| !(0x10..=0x12).contains(vk) && !down.contains(vk))
                    // SAFETY: plain queries.
                    .filter(|&vk| unsafe { GetAsyncKeyState(i32::from(vk)) } < 0)
                    .collect();
            }
            self.refocus.filter(focused, &mut held);
            down.extend(held);
            self.watch.keys(&down, now());
            down.into_iter().map(key_state).collect()
        }

        #[cfg(any(test, feature = "diagnostics"))]
        fn scripted_keys(&mut self) -> Vec<KeyState> {
            #[cfg(feature = "diagnostics")]
            {
                scripted().into_iter().map(key_state).collect()
            }
            #[cfg(not(feature = "diagnostics"))]
            {
                Vec::new()
            }
        }

        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            self.watch.rumble(slot, low, high, now());
            // macOS port: `MIX_PAD_RUMBLE=0` drops it; not while
            // `MIX_PAD_REARM` re-arms XInput.
            if super::mac::rumble_dropped() || !self.rearm.rumble(slot, low, high, now()) {
                return;
            }
            let speeds = XINPUT_VIBRATION {
                wLeftMotorSpeed: low,
                wRightMotorSpeed: high,
            };
            // SAFETY: a valid vibration; an empty slot just fails.
            unsafe { XInputSetState(slot as u32, &speeds) };
        }
    }

    /// Debugging aid: `MIX_KEYS=<seconds>:<key>,...` holds each key for
    /// 0.2 s that long after input starts, with or without focus. A key is a
    /// letter, a digit, or `Enter`, `Esc`, `Tab`, `Back`, `Up`, `Down`,
    /// `Left`, `Right` (the stand-in pad's table maps them to buttons).
    /// In every build, so that unattended runs can get past the title's
    /// prompts; unset, it holds nothing.
    fn scripted() -> Vec<u8> {
        // macOS port: `<seconds>:<key>[:<seconds held>]`; a key is held
        // 0.2 s unless the entry says how long (a stick direction needs
        // seconds at a frame or two per second). `menu:<key>[:<every>
        // [:<draws>]]` presses at the start screens by what the frames show
        // (`menu`), alone or with timed entries.
        type Script = (Instant, Vec<(Duration, u8, Duration)>, Mutex<Vec<super::menu::State>>);
        static SCRIPT: LazyLock<Script> = LazyLock::new(|| {
            let list = std::env::var("MIX_KEYS").unwrap_or_default();
            let mut menus = Vec::new();
            for entry in list.split(',').filter(|e| e.trim().starts_with("menu:")) {
                match super::menu::parse(entry, super::virtual_key) {
                    Some(menu) => menus.push(super::menu::State::new(menu)),
                    None => tracing::warn!(entry, "MIX_KEYS: a menu entry that does not parse; left out"),
                }
            }
            let keys = list.split(',').filter_map(|entry| {
                let (at, key) = entry.split_once(':')?;
                let (key, held) = match key.split_once(':') {
                    Some((key, held)) => (
                        key,
                        Duration::try_from_secs_f64(held.trim().parse().ok()?).ok()?,
                    ),
                    None => (key, Duration::from_millis(200)),
                };
                let vk = super::virtual_key(key)?;
                Some((
                    Duration::try_from_secs_f64(at.trim().parse().ok()?).ok()?,
                    vk,
                    held,
                ))
            });
            (Instant::now(), keys.collect(), Mutex::new(menus))
        });
        let (start, keys, menus) = &*SCRIPT;
        let now = start.elapsed();
        let mut down: Vec<u8> = keys
            .iter()
            .filter(|&&(at, _, held)| (at..at + held).contains(&now))
            .map(|&(_, vk, _)| vk)
            .collect();
        let mut menus = lock(menus);
        if !menus.is_empty() {
            let (frames, draws) = mix_gpu::queue::last_presented();
            let waiting = mix_gpu::pipeline::waiting();
            let sample = super::menu::Sample {
                frames,
                draws,
                waiting,
            };
            for menu in menus.iter_mut() {
                let (held, event) = menu.step(now.as_secs_f64(), sample);
                if let Some(event) = event {
                    tracing::info!("{}", menu.line(&event));
                }
                if held && !down.contains(&menu.menu.key) {
                    down.push(menu.menu.key);
                }
            }
        }
        drop(menus);
        append_replay_file_keys(&mut down);
        down
    }

    struct ReplayFileKeys {
        path: std::path::PathBuf,
        next_read: Instant,
        held: Vec<u8>,
    }

    /// An optional local input file for following a play test from screen captures.
    /// Short expiry lets the title release a key if the test driver stops.
    fn append_replay_file_keys(down: &mut Vec<u8>) {
        static REPLAY: LazyLock<Option<Mutex<ReplayFileKeys>>> = LazyLock::new(|| {
            let path = std::env::var_os("MIX_KEYS_FILE").filter(|value| !value.is_empty())?;
            Some(Mutex::new(ReplayFileKeys {
                path: path.into(),
                next_read: Instant::now(),
                held: Vec::new(),
            }))
        });
        let Some(source) = &*REPLAY else { return };
        let mut source = lock(source);
        let now = Instant::now();
        if now >= source.next_read {
            source.next_read = now + Duration::from_millis(100);
            source.held = read_replay_file_keys(&source.path).unwrap_or_default();
        }
        for &key in &source.held {
            if !down.contains(&key) {
                down.push(key);
            }
        }
    }

    fn read_replay_file_keys(path: &std::path::Path) -> Option<Vec<u8>> {
        use std::io::Read;

        const LIMIT: u64 = 128;
        let file = std::fs::File::open(path).ok()?;
        let metadata = file.metadata().ok()?;
        if !metadata.is_file()
            || metadata.len() > LIMIT
            || metadata.modified().ok()?.elapsed().ok()? > Duration::from_secs(2)
        {
            return None;
        }

        let mut text = String::new();
        file.take(LIMIT).read_to_string(&mut text).ok()?;
        Some(text.split_ascii_whitespace().filter_map(super::virtual_key).collect())
    }

    #[test]
    fn stale_replay_input_releases_held_keys() {
        use std::fs::FileTimes;
        use std::io::Write;
        use std::time::SystemTime;

        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(b"W invalid K").unwrap();
        let fresh = read_replay_file_keys(file.path());
        file.as_file()
            .set_times(FileTimes::new().set_modified(SystemTime::now() - Duration::from_secs(5)))
            .unwrap();
        let stale = read_replay_file_keys(file.path());
        assert_eq!(fresh, Some(vec![b'W', b'K']));
        assert_eq!(stale, None);
    }

    /// The foreground window is one of ours (the title's or our fallback).
    fn focused() -> bool {
        let mut process = 0;
        // SAFETY: plain queries; a null window gives process 0.
        unsafe {
            GetWindowThreadProcessId(GetForegroundWindow(), &mut process);
            process == GetCurrentProcessId()
        }
    }

    #[test]
    fn host_pads_convert_to_console_pads() {
        let pad = XINPUT_GAMEPAD {
            wButtons: XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_START | XINPUT_GAMEPAD_DPAD_LEFT,
            bLeftTrigger: 255,
            sThumbLX: -32768,
            sThumbLY: 32767,
            ..Default::default()
        };
        let state = convert(&pad);
        assert_eq!(state.buttons, A | MENU | LEFT);
        assert_eq!(
            (
                state.left_trigger,
                state.left_x,
                state.left_y,
                state.right_x
            ),
            (1.0, -1.0, 1.0, 0.0)
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::HleResolver;
    use crate::HostPolicy;
    use mix_loader::Provenance;
    use mix_pe::ImportSymbol;

    #[derive(Default)]
    struct FakeHost {
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        scripted: Vec<KeyState>,
        rumble: Vec<(usize, u16, u16)>,
        /// `None` while the window lacks focus.
        mouse: Option<Motion>,
    }

    struct Fake(Arc<Mutex<FakeHost>>);

    impl Source for Fake {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            self.0.lock().unwrap().pads[slot]
        }
        fn keys(&mut self) -> Vec<KeyState> {
            self.0.lock().unwrap().keys.clone()
        }
        fn mouse(&mut self) -> Option<Motion> {
            self.0.lock().unwrap().mouse.clone()
        }
        fn scripted_keys(&mut self) -> Vec<KeyState> {
            self.0.lock().unwrap().scripted.clone()
        }
        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            self.0.lock().unwrap().rumble.push((slot, low, high));
        }
    }

    fn fake() -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        fake_with(false)
    }

    fn fake_with(one_pad: bool) -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        let host = Arc::new(Mutex::new(FakeHost::default()));
        let hub = Hub::new(Box::new(Fake(Arc::clone(&host))), one_pad);
        hub.poll();
        (hub, host)
    }

    /// The mouse with `dx`, `dy` and no buttons held.
    fn motion(dx: f32, dy: f32) -> Motion {
        Motion {
            dx,
            dy,
            buttons: Vec::new(),
        }
    }

    /// The mouse, still, holding `buttons`.
    fn holding(buttons: &[u8]) -> Motion {
        Motion {
            dx: 0.0,
            dy: 0.0,
            buttons: buttons.iter().copied().map(key).collect(),
        }
    }

    #[test]
    fn keyboard_gate_blocks_keys_and_waits_for_held_keys_to_be_released() {
        let mut gate = KeyboardGate::default();
        let forward = key(b'W');
        let left = key(b'A');
        let mut keys = vec![forward];
        gate.filter(true, &mut keys);
        assert!(keys.is_empty());
        keys.push(forward);
        gate.filter(false, &mut keys);
        assert!(keys.is_empty());

        keys.push(forward);
        gate.filter(true, &mut keys);
        assert!(keys.is_empty());
        keys = vec![forward, left];
        gate.filter(false, &mut keys);
        assert_eq!(keys, vec![left]);
        gate.filter(false, &mut keys);
        keys.push(forward);
        gate.filter(false, &mut keys);
        assert_eq!(keys, vec![left, forward]);
    }

    fn key(virtual_key: u8) -> KeyState {
        KeyState {
            scan_code: u32::from(virtual_key) + 0x100,
            virtual_key,
            ..Default::default()
        }
    }

    fn slot<F: Copy, T>(object: *const T, offset: usize) -> F {
        // SAFETY: our objects start with their table, which has the slot.
        let f = unsafe { *(*(object as *const *const *const ())).add(offset / 8) };
        // SAFETY: the caller names the slot's signature.
        unsafe { std::mem::transmute_copy(&f) }
    }

    /// Device callbacks seen: device index, current and previous status.
    type Log = Mutex<Vec<(usize, u32, u32)>>;

    extern "system" fn record(
        _token: u64,
        context: *mut c_void,
        device: *const Device,
        _timestamp: u64,
        current: u32,
        previous: u32,
    ) {
        // SAFETY: the test passes its log and one of the hub's devices.
        let (log, index) = unsafe { (&*(context as *const Log), (*device).index) };
        log.lock().unwrap().push((index, current, previous));
    }

    fn register(hub: &Hub, kind: u32, enumeration: u32, log: &Log) -> u64 {
        type Register = extern "system" fn(
            This,
            *const Device,
            u32,
            u32,
            u32,
            *mut c_void,
            Option<DeviceCallback>,
            *mut u64,
        ) -> HRESULT;
        let mut token = 0;
        let context = log as *const Log as *mut c_void;
        let register = slot::<Register, _>(&hub.object, 0x48);
        let hr = register(
            &hub.object,
            std::ptr::null(),
            kind,
            1,
            enumeration,
            context,
            Some(record),
            &mut token,
        );
        assert_eq!(hr, S_OK);
        assert_ne!(token, 0);
        token
    }

    fn result(hr: HRESULT, out: *const c_void) -> Result<*const Reading, HRESULT> {
        if hr == S_OK {
            Ok(out.cast())
        } else {
            assert!(out.is_null());
            Err(hr)
        }
    }

    fn current(hub: &Hub, kind: u32, device: usize) -> Result<*const Reading, HRESULT> {
        type Current = extern "system" fn(This, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let hr = slot::<Current, _>(&hub.object, 0x20)(
            &hub.object,
            kind,
            &hub.devices[device],
            &mut out,
        );
        result(hr, out)
    }

    fn walk(hub: &Hub, offset: usize, from: *const Reading) -> Result<*const Reading, HRESULT> {
        type Walk = extern "system" fn(This, *const Reading, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let device = reading(from).device;
        let hr =
            slot::<Walk, _>(&hub.object, offset)(&hub.object, from, GAMEPAD_KIND, device, &mut out);
        result(hr, out)
    }

    fn pad(reading: *const Reading) -> PadState {
        let mut state = PadState::default();
        let get =
            slot::<extern "system" fn(*const Reading, *mut PadState) -> bool, _>(reading, 0xb0);
        assert!(get(reading, &mut state));
        state
    }

    fn stamp(reading: *const Reading) -> (u64, u64) {
        let time = slot::<extern "system" fn(*const Reading) -> u64, _>(reading, 0x28);
        let sequence = slot::<extern "system" fn(*const Reading, u32) -> u64, _>(reading, 0x20);
        (time(reading), sequence(reading, GAMEPAD_KIND))
    }

    fn release(reading: *const Reading) {
        slot::<extern "system" fn(*const Reading) -> u32, _>(reading, 0x10)(reading);
    }

    #[test]
    fn ordinal_one_resolves_to_create() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("GameInput.dll", &ImportSymbol::Ordinal(1)),
            Some(Provenance::Hle)
        );
        assert_eq!(r.classify("GameInput.dll", &ImportSymbol::Ordinal(2)), None);
    }

    /// `MIX_ONE_PAD` (from trustno1 e878a2dd1): a host pad switched on
    /// feeds the stand-in beside the keyboard and the scripted keys, takes
    /// its rumble, and no device comes or goes.
    #[test]
    fn a_host_pad_feeds_the_one_pad_which_never_goes() {
        let (hub, host) = fake_with(true);
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);
        let one = |hub: &Hub| match &hub.state().slots[FALLBACK].history.back().unwrap().value {
            Value::Pad(p) => *p,
            Value::Keys(_) => unreachable!(),
        };
        host.lock().unwrap().keys = vec![key(b'D')];
        hub.poll();
        assert_eq!(one(hub).left_x, 1.0);
        host.lock().unwrap().pads[2] = Some(PadState {
            buttons: A,
            left_y: -0.5,
            ..Default::default()
        });
        host.lock().unwrap().scripted = vec![key(b'X')];
        hub.poll();
        let p = one(hub);
        assert_eq!((p.buttons, p.left_x, p.left_y), (A | X, 1.0, -0.5));
        assert!(!hub.state().slots[2].connected);
        assert_eq!(hub.devices[FALLBACK].info.rumble_motors, 0x3);
        let device: *const Device = &hub.devices[FALLBACK];
        set_rumble(device, &[1.0, 0.0, 0.0, 0.0]);
        assert_eq!(host.lock().unwrap().rumble, [(2, u16::MAX, 0)]);
        // And off again.
        {
            let mut h = host.lock().unwrap();
            h.pads[2] = None;
            h.keys.clear();
            h.scripted.clear();
        }
        hub.poll();
        assert_eq!(one(hub), PadState::default());
        assert_eq!(log.lock().unwrap().len(), 1);
        set_rumble(device, &[1.0, 0.0, 0.0, 0.0]);
        assert_eq!(host.lock().unwrap().rumble.len(), 1);
    }

    /// `MIX_INPUT_SCRIPT`: while a route runs, its pad is the only pad.
    /// `MIX_INPUT_RECORD` keeps the pad the title reads: the one pad of the
    /// `pc` layout, with the host pad merged into the keyboard's stand-in, and
    /// the keyboard's own keys, in the seconds the scripts count in.
    #[test]
    fn the_recorder_keeps_the_pad_the_title_reads() {
        let (hub, host) = fake_with(true);
        let path = std::env::temp_dir().join(format!(
            "mixvi-record-{}-{:?}.txt",
            std::process::id(),
            std::thread::current().id()
        ));
        let file = path.to_str().expect("a UTF-8 temp path").to_owned();
        hub.state().record = Some(gameinput_record::Recorder::of(&file).expect("a recorder"));
        host.lock().unwrap().pads[0] = Some(PadState {
            buttons: B,
            left_y: 1.0,
            ..Default::default()
        });
        hub.poll();
        // The keyboard presses into the same pad, as `MIX_KEYS` does.
        host.lock().unwrap().keys = vec![key(0x0D)];
        hub.poll();
        // Close the file before reading it.
        let _ = hub.state().record.take();
        let text = std::fs::read_to_string(&path).expect("the recording");
        let _ = std::fs::remove_file(&path);
        assert!(text.starts_with("# Recorded by MIX_INPUT_RECORD"), "{text}");
        assert!(text.contains("clock game"), "{text}");
        assert!(text.contains(" B down"), "{text}");
        assert!(text.contains(" LY 1.00"), "{text}");
        assert!(text.contains(" A down"), "{text}");
    }

    #[test]
    fn the_input_script_takes_the_host_pads_place() {
        let (hub, host) = fake_with(true);
        host.lock().unwrap().pads[0] = Some(PadState {
            buttons: B,
            left_x: 1.0,
            ..Default::default()
        });
        hub.poll();
        let held = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!((pad(held).buttons, pad(held).left_x), (B, 1.0));
        release(held);

        // A route: forward on the left stick from its first frame, no buttons
        // (the frame clock is the one a test can drive: no frames presented).
        let route = gameinput_script::parse("clock frame\n0.0 LY 1.0 600.0\n").expect("parses");
        hub.state().script =
            Some(gameinput_script::Runner::of("test.txt".into(), route, 1.0 / 15.0));
        hub.poll();
        let routed = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        let state = pad(routed);
        // The host pad's button and its sideways stick are gone.
        assert_eq!((state.buttons, state.left_x, state.left_y), (0, 0.0, 1.0));
        assert_eq!(current(hub, GAMEPAD_KIND, 0), Err(DEVICE_DISCONNECTED));
        release(routed);

        // The keyboard does not: while the route runs the title reads the
        // route's pad and nothing the user holds.
        host.lock().unwrap().keys = vec![key(0x0D)];
        hub.poll();
        let quiet = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!((pad(quiet).buttons, pad(quiet).left_y), (0, 1.0));
        release(quiet);
    }

    /// `MIX_INPUT_SCRIPT`: while a route runs the title's own input is not
    /// the user's. The keys they hold and the mouse's look are ignored, so a
    /// hand left on the desk cannot disturb a benchmark.
    #[test]
    fn a_route_ignores_the_keys_and_the_mouse_the_user_holds() {
        let (hub, host) = fake_with(true);
        // The window has the focus, so the mouse would drive the view (30 px
        // is half deflection at 1.0) if it were read.
        host.lock().unwrap().mouse = Some(motion(30.0, 0.0));
        let route = gameinput_script::parse("clock frame\n0.0 LY 1.0 600.0\n").expect("parses");
        hub.state().script =
            Some(gameinput_script::Runner::of("test.txt".into(), route, 1.0 / 15.0));
        // Enter sends A through the pc layout's table.
        host.lock().unwrap().keys = vec![key(0x0D)];
        hub.poll();
        let routed = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        let state = pad(routed);
        // The route's pad, exactly: no A from the keyboard, no look on the
        // right stick.
        assert_eq!(
            (state.buttons, state.left_y, state.right_x, state.right_y),
            (0, 1.0, 0.0, 0.0),
            "the route's pad is the pad"
        );
        release(routed);
    }

    /// The other side of it: once the route's last line is behind us the keys
    /// are the title's again.
    #[test]
    fn the_keys_come_back_when_the_route_is_spent() {
        let (hub, host) = fake_with(true);
        let route = gameinput_script::parse("clock frame\n0.0 LY 1.0 1.0\n").expect("parses");
        let mut runner = gameinput_script::Runner::of("test.txt".into(), route, 1.0 / 15.0);
        // Played past its last frame through the runner itself: the poll's
        // frame count does not move on the host, so the clock cannot get there
        // by polling.
        let _ = runner.step(0.0, 2);
        hub.state().script = Some(runner);
        host.lock().unwrap().keys = vec![key(0x0D)];
        hub.poll();
        let back = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!((pad(back).buttons, pad(back).left_y), (A, 0.0));
        release(back);
    }

    /// While a route runs the pointer is not captured, so the window does not
    /// clip it and the Mac stays usable. Clipping asks `may_clip(focused,
    /// captured)`, so a pointer that is not captured is never clipped.
    #[test]
    fn a_route_frees_the_pointer_and_a_click_takes_it_back_after() {
        let (hub, host) = fake_with(true);
        // The window has the focus, which is when the pc layout takes it.
        host.lock().unwrap().mouse = Some(motion(0.0, 0.0));
        let route = gameinput_script::parse("clock frame\n0.0 LY 1.0 600.0\n").expect("parses");
        hub.state().script =
            Some(gameinput_script::Runner::of("test.txt".into(), route, 1.0 / 15.0));
        hub.poll();
        assert!(!hub.state().pointer.captured(), "the pointer stays the user's");
        hub.poll();
        assert!(!hub.state().pointer.captured(), "still the user's");
        // The route over, the next click takes it back as it always did.
        hub.state().script = None;
        host.lock().unwrap().mouse = Some(holding(&[keys::LEFT_BUTTON]));
        hub.poll();
        assert!(hub.state().pointer.captured(), "a click takes it back");
    }

    /// Off (the default), the stand-in has no motors and its rumble goes
    /// nowhere.
    #[test]
    fn without_one_pad_the_stand_in_has_no_rumble() {
        let (hub, host) = fake();
        assert_eq!(hub.devices[FALLBACK].info.rumble_motors, 0);
        host.lock().unwrap().pads[1] = Some(PadState {
            buttons: A,
            ..Default::default()
        });
        hub.poll();
        set_rumble(&hub.devices[FALLBACK], &[1.0, 0.0, 0.0, 0.0]);
        assert!(host.lock().unwrap().rumble.is_empty());
    }

    #[test]
    fn pads_connect_report_and_disconnect() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        // Blocking enumeration ran before registration returned: with no
        // host pad the keyboard's stand-in is the only one.
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        host.lock().unwrap().pads[1] = Some(PadState {
            buttons: A,
            left_x: 0.5,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[1..],
            [(1, STATUS_CONNECTED, 0), (FALLBACK, 0, STATUS_CONNECTED)]
        );

        let first = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(first).buttons, A);
        assert_eq!(pad(first).left_x, 0.5);
        // No change, no new reading.
        hub.poll();
        let again = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(again, first);
        release(again);

        std::thread::sleep(Duration::from_millis(2));
        host.lock().unwrap().pads[1].as_mut().unwrap().buttons = B;
        hub.poll();
        let second = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(second).buttons, B);
        let (t1, s1) = stamp(first);
        let (t2, s2) = stamp(second);
        assert!(t2 > t1 && s2 == s1 + 1);
        assert!(t2 <= now());

        // The title's edge check: previous of current, and back again.
        assert_eq!(walk(hub, 0x30, second), Ok(first));
        assert_eq!(walk(hub, 0x28, first), Ok(second));
        assert_eq!(walk(hub, 0x28, second), Err(READING_NOT_FOUND));
        assert_eq!(walk(hub, 0x30, first), Err(READING_NOT_FOUND));
        for r in [first, first, second, second] {
            release(r);
        }

        host.lock().unwrap().pads[1] = None;
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[3..],
            [(1, 0, STATUS_CONNECTED), (FALLBACK, STATUS_CONNECTED, 0)]
        );
        assert_eq!(current(hub, GAMEPAD_KIND, 1), Err(DEVICE_DISCONNECTED));
        // The stand-in is back, at rest.
        let rest = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(rest), PadState::default());
        release(rest);
    }

    #[test]
    fn with_no_device_readings_are_walked_across_devices_in_time_order() {
        type Walk = extern "system" fn(This, *const Reading, u32, *const Device, Out) -> HRESULT;
        let any = |hub: &Hub, offset, from, kind| {
            let mut out = std::ptr::null();
            let walk = slot::<Walk, _>(&hub.object, offset);
            result(
                walk(&hub.object, from, kind, std::ptr::null(), &mut out),
                out,
            )
        };
        let both = GAMEPAD_KIND | KEYBOARD_KIND;
        let tick = || std::thread::sleep(Duration::from_millis(2));
        let (hub, host) = fake();
        // The first poll: the stand-in pad and the keyboard, at one time.
        let stand_in = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        let no_keys = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        tick();
        host.lock().unwrap().pads[1] = Some(PadState {
            buttons: A,
            ..Default::default()
        });
        hub.poll();
        let pad_a = current(hub, GAMEPAD_KIND, 1).unwrap();
        tick();
        host.lock().unwrap().keys = vec![key(b'W')];
        hub.poll();
        let w = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        tick();
        host.lock().unwrap().pads[1].as_mut().unwrap().buttons = B;
        hub.poll();
        let pad_b = current(hub, GAMEPAD_KIND, 1).unwrap();

        let order = [stand_in, no_keys, pad_a, w, pad_b];
        for pair in order.windows(2) {
            assert_eq!(any(hub, 0x28, pair[0], both), Ok(pair[1]));
            assert_eq!(any(hub, 0x30, pair[1], both), Ok(pair[0]));
        }
        assert_eq!(any(hub, 0x30, stand_in, both), Err(READING_NOT_FOUND));
        assert_eq!(any(hub, 0x28, pad_b, both), Err(READING_NOT_FOUND));
        // Only gamepads: the keyboard's readings are skipped.
        assert_eq!(any(hub, 0x28, stand_in, GAMEPAD_KIND), Ok(pad_a));
        assert_eq!(any(hub, 0x28, pad_a, GAMEPAD_KIND), Ok(pad_b));
        assert_eq!(any(hub, 0x30, pad_a, GAMEPAD_KIND), Ok(stand_in));
        // Naming the device keeps the walk on it.
        assert_eq!(walk(hub, 0x30, pad_a), Err(READING_NOT_FOUND));
        for r in order {
            release(r);
        }
    }

    /// The mouse's motion turns the right stick, stays there until the title
    /// reads it (a slow frame loses nothing), and the reading spends it (a
    /// still mouse hands a centred stick).
    #[test]
    fn the_mouse_turns_the_right_stick_until_the_title_reads_it() {
        let (hub, host) = fake();
        host.lock().unwrap().mouse = Some(motion(30.0, 0.0));
        hub.poll();
        // No new motion: what the title has not read may not be lost.
        host.lock().unwrap().mouse = Some(Motion::default());
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(r).right_x, 0.5);
        release(r);
        // The reading spent it.
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!((pad(r).right_x, pad(r).right_y), (0.0, 0.0));
        release(r);
        // A diagonal is no faster than a straight move, and screen down is
        // stick down.
        host.lock().unwrap().mouse = Some(motion(120.0, 120.0));
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        let (x, y) = (pad(r).right_x, pad(r).right_y);
        assert!(x.hypot(y) <= 1.0 + 1e-6, "{x} {y}");
        assert!(x > 0.0 && y < 0.0, "down is down: {x} {y}");
        release(r);
    }

    /// The mouse's buttons reach the pad through the layout's rows, and never
    /// the keyboard's own reading.
    #[test]
    fn the_mouse_buttons_reach_the_pad_but_not_the_keyboard() {
        let (hub, host) = fake();
        host.lock().unwrap().mouse = Some(holding(&[keys::BUTTONS[1]]));
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(r).left_trigger, 1.0, "the right button aims");
        release(r);
        let r = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        let count = slot::<extern "system" fn(*const Reading) -> u32, _>(r, 0x70);
        assert_eq!(count(r), 0, "a button is no key of the keyboard's");
        release(r);
        // The left button fires.
        host.lock().unwrap().mouse = Some(holding(&[keys::LEFT_BUTTON]));
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(r).right_trigger, 1.0, "the left button fires");
        release(r);
    }

    /// Esc frees the pointer for the pause menu, and the click that takes it
    /// back does not fire.
    #[test]
    fn a_click_takes_the_pointer_back_without_firing() {
        let (hub, host) = fake();
        host.lock().unwrap().mouse = Some(Motion::default());
        hub.poll();
        // Esc: the menu, and the pointer free.
        host.lock().unwrap().keys = vec![key(0x1B)];
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(r).buttons, MENU, "Esc is the pause menu");
        release(r);
        // A click takes it back, and is swallowed.
        host.lock().unwrap().keys.clear();
        host.lock().unwrap().mouse = Some(holding(&[keys::LEFT_BUTTON]));
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(r), PadState::default(), "the recapturing click is swallowed");
        release(r);
        // Still held on the next polls (a click lasts 50-150 ms), it stays
        // swallowed.
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(r).right_trigger, 0.0, "the recapturing click is swallowed until it comes up");
        release(r);
        // Let go, then a new click fires.
        host.lock().unwrap().mouse = Some(Motion::default());
        hub.poll();
        host.lock().unwrap().mouse = Some(holding(&[keys::LEFT_BUTTON]));
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(r).right_trigger, 1.0, "the next click fires");
        release(r);
    }

    /// Off the focus: no motion, no buttons, and what was pending is dropped.
    #[test]
    fn without_the_focus_the_mouse_moves_nothing() {
        let (hub, host) = fake();
        host.lock().unwrap().mouse = Some(motion(30.0, 0.0));
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(r).right_x, 0.5);
        release(r);
        // Cmd-Tab away: what was pending goes with the focus, buttons too.
        host.lock().unwrap().mouse = Some(holding(&[keys::LEFT_BUTTON]));
        hub.poll();
        host.lock().unwrap().mouse = Some(motion(12.0, 0.0));
        hub.poll();
        host.lock().unwrap().mouse = None;
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(r), PadState::default());
        release(r);
        // Back, with no motion since: still centred.
        host.lock().unwrap().mouse = Some(Motion::default());
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(r).right_x, 0.0);
        release(r);
    }

    /// The prompts belong to the device that last sent a real input.
    #[test]
    fn the_last_used_device_follows_the_input() {
        let mut active = Active::default();
        assert_eq!(active.step(false, false), None, "nothing touched yet");
        assert_eq!(active.name(), None);
        assert_eq!(active.step(true, false), Some(Active::Keys));
        assert_eq!(active.step(true, true), None, "already the keys");
        assert_eq!(active.step(false, true), Some(Active::Pad));
        assert_eq!(active.step(false, true), None);
        // A key and a pad at once: the keys, as a mouse move and a pad are.
        assert_eq!(active.step(true, true), Some(Active::Keys));
        assert_eq!(Active::Keys.name(), Some("keyboard and mouse"));
        assert_eq!(Active::Pad.name(), Some("pad"));
    }

    /// A pad takes the prompts from the keys on its first input and gives them
    /// back on theirs; a still stick and a still mouse change nothing.
    #[test]
    fn a_pad_and_the_keys_hand_the_prompts_back_and_forth() {
        let (hub, host) = fake();
        host.lock().unwrap().keys = vec![key(b'W')];
        hub.poll();
        assert_eq!(hub.state().active, Active::Keys);
        host.lock().unwrap().keys.clear();
        host.lock().unwrap().pads[0] = Some(PadState {
            buttons: A,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(hub.state().active, Active::Pad);
        // A stick that does not leave the dead zone is no input.
        host.lock().unwrap().pads[0] = Some(PadState {
            left_x: 0.05,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(hub.state().active, Active::Pad);
        // The mouse's motion is.
        host.lock().unwrap().pads[0] = None;
        host.lock().unwrap().mouse = Some(Motion {
            dx: 5.0,
            dy: 0.0,
            buttons: Vec::new(),
        });
        hub.poll();
        assert_eq!(hub.state().active, Active::Keys);
        // And the mouse's buttons are too, after a pad has taken the prompts.
        host.lock().unwrap().pads[0] = Some(PadState {
            buttons: A,
            ..Default::default()
        });
        host.lock().unwrap().mouse = Some(Motion::default());
        hub.poll();
        assert_eq!(hub.state().active, Active::Pad);
        host.lock().unwrap().mouse = Some(holding(&[keys::LEFT_BUTTON]));
        hub.poll();
        assert_eq!(hub.state().active, Active::Keys);
    }

    /// The stand-in's title carries the input layer beside the title's own
    /// text, so a wrong layer is visible at once.
    #[test]
    fn the_window_title_carries_the_input_layer() {
        let base: Vec<u16> = "Example title".encode_utf16().collect();
        let mut title = Title {
            base: base.clone(),
            layer: None,
        };
        assert_eq!(title.shown(), [base.clone(), vec![0]].concat());
        title.layer = Some(Layer::Driving);
        assert_eq!(
            title.shown(),
            [base, " - Driving".encode_utf16().collect(), vec![0]].concat()
        );
        // A window with no title of its own shows the layer alone.
        let bare = Title {
            base: Vec::new(),
            layer: Some(Layer::OnFoot),
        };
        assert_eq!(bare.shown(), "On foot\0".encode_utf16().collect::<Vec<_>>());
    }

    #[test]
    fn keys_feed_the_keyboard_and_the_stand_in_pad() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, KEYBOARD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(KEYBOARD, STATUS_CONNECTED, 0)]);

        // The keyboard's own reading keeps every key, the layout's or not.
        let keys = vec![key(b'W'), key(0x0D), key(b'R'), key(b'I')];
        host.lock().unwrap().keys = keys.clone();
        hub.poll();
        let r = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        let count = slot::<extern "system" fn(*const Reading) -> u32, _>(r, 0x70);
        let state =
            slot::<extern "system" fn(*const Reading, u32, *mut KeyState) -> u32, _>(r, 0x78);
        assert_eq!(count(r), 4);
        let mut got = [KeyState::default(); 8];
        assert_eq!(state(r, 8, got.as_mut_ptr()), 4);
        assert_eq!(got[..4], keys[..]);
        release(r);

        // The stand-in pad is the pc layout's: W walks, Enter is A, R is B,
        // and I (the console layout's right stick up) sends nothing.
        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(
            pad(r),
            PadState {
                buttons: A | B,
                left_y: 1.0,
                ..Default::default()
            }
        );
        release(r);
        // A keyboard reading is no gamepad reading.
        assert_eq!(current(hub, GAMEPAD_KIND, KEYBOARD), Err(READING_NOT_FOUND));
    }

    #[test]
    fn async_enumeration_waits_for_the_poll_and_unregistering_stops_callbacks() {
        let (hub, host) = fake();
        let log = Log::default();
        let token = register(hub, GAMEPAD_KIND, ASYNC_ENUMERATION, &log);
        assert!(log.lock().unwrap().is_empty());
        hub.poll();
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
        assert!(unregister(&hub.object, token, 5000));
        host.lock().unwrap().pads[0] = Some(PadState {
            buttons: A,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(log.lock().unwrap().len(), 1);
    }

    #[test]
    fn unregistering_waits_for_a_running_callback() {
        use std::sync::atomic::AtomicBool;
        static INSIDE: AtomicBool = AtomicBool::new(false);
        static LEAVE: AtomicBool = AtomicBool::new(false);
        static FROM_INSIDE: AtomicU32 = AtomicU32::new(0);
        extern "system" fn slow(
            token: u64,
            context: *mut c_void,
            _: *const Device,
            _: u64,
            _: u32,
            _: u32,
        ) {
            // From inside its own callback, unregistering fails at once.
            let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(context, 0x68);
            if !unregister(context.cast(), token, 0) {
                FROM_INSIDE.fetch_add(1, Ordering::SeqCst);
            }
            INSIDE.store(true, Ordering::SeqCst);
            while !LEAVE.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let (hub, host) = fake();
        type Register = extern "system" fn(
            This,
            *const Device,
            u32,
            u32,
            u32,
            *mut c_void,
            Option<DeviceCallback>,
            *mut u64,
        ) -> HRESULT;
        let register = slot::<Register, _>(&hub.object, 0x48);
        let mut token = 0;
        let context = (&raw const hub.object).cast_mut().cast();
        assert_eq!(
            register(
                &hub.object,
                std::ptr::null(),
                GAMEPAD_KIND,
                1,
                0,
                context,
                Some(slow),
                &mut token
            ),
            S_OK
        );
        host.lock().unwrap().pads[1] = Some(PadState {
            buttons: A,
            ..Default::default()
        });
        let poller = std::thread::spawn(|| hub.poll());
        while !INSIDE.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
        assert!(
            !unregister(&hub.object, token, 5000),
            "times out while it runs"
        );
        let leave = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(50));
            LEAVE.store(true, Ordering::SeqCst);
        });
        let start = Instant::now();
        assert!(unregister(&hub.object, token, u64::MAX), "waits for it");
        assert!(start.elapsed() >= Duration::from_millis(40));
        assert_eq!(FROM_INSIDE.load(Ordering::SeqCst), 1);
        poller.join().unwrap();
        leave.join().unwrap();
    }

    #[test]
    fn devices_are_found_by_id_and_rumble_reaches_the_host() {
        let (hub, host) = fake();
        host.lock().unwrap().pads[2] = Some(PadState::default());
        hub.poll();
        let device = &hub.devices[2] as *const Device;
        let info = slot::<extern "system" fn(*const Device) -> *const u8, _>(device, 0x18);
        // SAFETY: the info has the id at +0x20.
        let id = unsafe { *(info(device).add(0x20) as *const [u8; 32]) };
        assert_ne!(id, [0; 32]);

        type Find = extern "system" fn(This, *const [u8; 32], Out) -> HRESULT;
        let find = slot::<Find, _>(&hub.object, 0x80);
        let mut out = std::ptr::null();
        assert_eq!(find(&hub.object, &id, &mut out), S_OK);
        assert_eq!(out, device.cast());
        assert_eq!(find(&hub.object, &[1; 32], &mut out), DEVICE_NOT_FOUND);
        assert!(out.is_null());

        type Rumble = extern "system" fn(*const Device, *const [f32; 4]);
        let rumble = slot::<Rumble, _>(device, 0x50);
        rumble(device, &[0.5, 1.0, 1.0, 1.0]);
        rumble(&hub.devices[FALLBACK], &[1.0; 4]);
        rumble(device, std::ptr::null());
        assert_eq!(host.lock().unwrap().rumble, [(2, 32767, 65535), (2, 0, 0)]);
    }

    #[test]
    fn scripted_keys_merge_into_connected_host_pad() {
        let (hub, host) = fake();
        let physical = PadState {
            buttons: B,
            left_x: -0.5,
            ..Default::default()
        };
        {
            let mut h = host.lock().unwrap();
            h.pads[1] = Some(physical);
            h.scripted = vec![key(0x0D), key(b'W'), key(b'C')];
        }
        hub.poll();

        assert_eq!(
            current(hub, GAMEPAD_KIND, FALLBACK),
            Err(DEVICE_DISCONNECTED)
        );
        let r = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(
            pad(r),
            PadState {
                buttons: B | A,
                left_x: -0.5,
                left_y: 1.0,
                right_trigger: 1.0,
                ..Default::default()
            }
        );
        release(r);

        host.lock().unwrap().scripted.clear();
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(r), physical);
        release(r);
    }

    #[test]
    fn latch_shows_a_tap_between_readings_once_and_held_buttons_while_held() {
        let (hub, host) = fake();
        let set = |buttons| {
            host.lock().unwrap().pads[1] = Some(PadState {
                buttons,
                left_x: 0.1,
                ..Default::default()
            })
        };
        let read = || {
            let r = current(hub, GAMEPAD_KIND, 1).unwrap();
            let buttons = pad(r).buttons;
            release(r);
            buttons
        };
        let tap = || {
            set(A);
            hub.poll();
            set(0);
            hub.poll();
        };
        set(0);
        hub.poll();
        // Off (the default): the title never sees a tap between two readings.
        tap();
        assert_eq!(read(), 0);

        hub.state().mac = mac::latch_for_tests(0);
        hub.poll();
        assert_eq!(read(), 0);
        tap();
        assert_eq!(read(), A, "the tap");
        hub.poll();
        assert_eq!(read(), 0, "once");
        hub.poll();
        assert_eq!(read(), 0);

        // Held across readings: down in each, up in the first after release.
        set(B);
        for _ in 0..3 {
            hub.poll();
            assert_eq!(read(), B);
        }
        set(0);
        hub.poll();
        assert_eq!(read(), 0);
    }

    #[test]
    fn switched_off_receiver_does_not_hide_the_keyboard_stand_in() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        // A receiver answering with an all-zero state while its pad is off
        // stays disconnected and leaves the keyboard stand-in active.
        host.lock().unwrap().pads[0] = Some(PadState::default());
        hub.poll();
        assert_eq!(log.lock().unwrap().len(), 1);
        assert_eq!(current(hub, GAMEPAD_KIND, 0), Err(DEVICE_DISCONNECTED));

        host.lock().unwrap().keys = vec![key(0x0D), key(b'W')];
        hub.poll();
        let stand_in = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(
            pad(stand_in),
            PadState {
                buttons: A,
                left_y: 1.0,
                ..Default::default()
            }
        );
        release(stand_in);

        // Scripted diagnostic keys drive the stand-in without latching the
        // idle receiver slot as an active physical controller.
        {
            let mut h = host.lock().unwrap();
            h.keys.clear();
            h.scripted = vec![key(b'X')];
        }
        hub.poll();
        assert_eq!(current(hub, GAMEPAD_KIND, 0), Err(DEVICE_DISCONNECTED));
        let scripted_r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(scripted_r).buttons, X);
        release(scripted_r);

        host.lock().unwrap().scripted.clear();
        hub.poll();
        let rest = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(rest), PadState::default());
        release(rest);

        // Turning the pad on and pressing a button connects slot 0, drops the
        // stand-in, and preserves that first press as the current reading.
        host.lock().unwrap().pads[0] = Some(PadState {
            buttons: B,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[1..],
            [(0, STATUS_CONNECTED, 0), (FALLBACK, 0, STATUS_CONNECTED)]
        );
        assert_eq!(
            current(hub, GAMEPAD_KIND, FALLBACK),
            Err(DEVICE_DISCONNECTED)
        );
        let first = current(hub, GAMEPAD_KIND, 0).unwrap();
        assert_eq!(pad(first).buttons, B);
        release(first);

        // Releasing the button back to rest keeps slot 0 connected.
        host.lock().unwrap().pads[0] = Some(PadState::default());
        hub.poll();
        let idle = current(hub, GAMEPAD_KIND, 0).unwrap();
        assert_eq!(pad(idle), PadState::default());
        release(idle);

        // Unplugging clears `seen_input` so a later neutral receiver on the
        // same slot does not take the stand-in away again.
        host.lock().unwrap().pads[0] = None;
        hub.poll();
        assert_eq!(current(hub, GAMEPAD_KIND, 0), Err(DEVICE_DISCONNECTED));

        {
            let mut h = host.lock().unwrap();
            h.pads[0] = Some(PadState::default());
            h.keys = vec![key(0x0D)];
        }
        hub.poll();
        assert_eq!(current(hub, GAMEPAD_KIND, 0), Err(DEVICE_DISCONNECTED));
        let back = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(back).buttons, A);
        release(back);
    }
}
