# Keyboard and mouse

Every control playable on a keyboard and mouse, PC style: WASD to move, the
mouse to look, mouse buttons to aim and fire. This is a plan. No implementation
is in it, and nothing here was run against the game.

## Scope

In: the mouse as a look device and two mouse buttons as pad inputs; a PC key
layout over the stand-in pad; mouse capture and release; an `[input]` section of
`mix.toml` for the layout and sensitivity.

Out: anything that needs the title's own PC input support, or a pointer drawn by
the title. See "Out of scope".

## What the code shows today

- The title reads input only through our `gameinput.dll`
  (`crates/mix_hle/src/modules/gameinput.rs`, one export). Pads come from
  XInput slots 0-3. While no pad is connected the keyboard drives one stand-in
  pad (`FALLBACK_BUTTONS`, `fallback`), and the keyboard is also handed out as
  a device of its own.
- There is no mouse anywhere: no mouse device is enumerated, a reading's mouse
  accessor (vtable 0x80, `GetMouseState`) is `nothing`, and no cursor function
  is called in the tree.
- Keys are polled, not messaged: `GetAsyncKeyState` over virtual keys 0x08 to
  0xFE (mouse buttons deliberately left out) on an 8 ms thread, and only while
  the foreground window belongs to our process (`focused()`).
- The focused window is ours. A title's window is made message-only and a
  stand-in of ours is shown in its place, on a thread that reads its messages
  and nothing else (`lifecycle.rs`, `stand_in_proc`, `pump`). So we own a window
  procedure and a message loop to hang mouse messages, capture and raw input on.
- Would the title use a keyboard or mouse device of its own if we offered one?
  The code cannot say: our keyboard device is created and given key readings,
  but nothing shows the title acting on them, while what gets the title past its
  screens is the pad reading (`MIX_KEYS` presses drive the pad). The mouse
  reading would return nothing today even if the title asked. One log line
  settles it (`MIX_INPUT_KINDS`, below).
- Open question while reading: `KEYBOARD_KIND` is 0x10. In GameInput's published
  enum the keyboard is 0x04 and 0x10 is touch; the pad kind 0x40000 matches it.
  If 0x10 is wrong, no title can see our keyboard device, which would explain
  why the pad has always been the thing that works. The same log line answers
  this too. Neither answer changes the route below.

Route: keep the pad reading as the seam. The layout maps keys and the mouse onto
pad inputs, and the title's own action tables do the rest. Building native
keyboard and mouse support would need the title to have PC action bindings,
which a console build does not have to have.

## Files

- `crates/mix_hle/src/modules/gameinput_keys.rs` (new): the layout table, its
  parse, and the keys plus mouse buttons to pad-input fold. Pure, tests beside
  it. A child of `gameinput`, like `gameinput_menu.rs` and `gameinput_script.rs`,
  so the upstream shape of `gameinput.rs` survives.
- `crates/mix_hle/src/modules/gameinput_mouse.rs` (new): the motion to stick
  maths, pure; and, under `cfg(windows)`, capture, raw input and cursor calls.
- `crates/mix_hle/src/modules/gameinput.rs`: `Source` gains `mouse`,
  `fallback` becomes the layout's fold, the accumulator resets on hand-out, and
  the `MIX_INPUT_KINDS` line.
- `crates/mix_hle/Cargo.toml`: feature `Win32_UI_Input` for
  `RegisterRawInputDevices` and `GetRawInputData` (the rest is already in use
  under `Win32_UI_WindowsAndMessaging`).
- `crates/mix_hle/src/modules/lifecycle.rs`: the stand-in's procedure answers
  `WM_INPUT` and `WM_SETCURSOR` and passes them to `gameinput`.
- `crates/mix_core/src/config.rs`, `apps/mix/src/run.rs`,
  `mix.example.toml`: the `[input]` section and the setter that hands it to
  the runtime.
- `docs/macos.md`: the Controls table gains the mouse and the new keys, the
  switch table gains the new row.

## Seams

1. `Source` (`pad`, `keys`, `mouse`, `rumble`) is the one place the host is read,
   and the tests already have a fake for it.
2. `fallback` / `stand_in` is where keys become a pad: the layout replaces the
   fixed table and the right stick is the mouse's.
3. `Mac::handed` is already the hand-out edge (called from `GetCurrentReading`
   and `GetTemporalReading`). The motion accumulator clears there.
4. `focused()` drives capture: on, then release and drop pending motion when the
   foreground window is someone else's.
5. `lifecycle`'s stand-in procedure is the only window procedure of ours, so
   `WM_INPUT`, `WM_SETCURSOR` and `ClipCursor` hang on it.
6. `Config` and the `use_*` setters in `run.rs` are how the file reaches the
   runtime, as `fidelityfx::use_host_dir` and `d3d12x::use_shader_cache` do.

## The layout

Two layers over one pad: **on foot** (the base) and **driving**, which replaces
only the rows that clash. The title reads only a pad, and on a GTA-style pad the
car's throttle and brake are the triggers, not the left stick. So `W` has to
send the left stick on foot and the right trigger in a car, and nothing in the
title tells us which one we are in (`~/MIXVI-runs/kbm/game-controls.md` §3).

Keys follow the consensus of six PC titles in the genre (GTA V, RDR2, Watch
Dogs 2, Cyberpunk 2077, Mafia DE, Sleeping Dogs; `layout-research.md`). Pad
buttons follow the GTA V console layout. The title's own bindings are packed in
an archive we cannot read, so every row is one line of `[input]` and the manual
check confirms or moves it.

On foot:

| Key or button | Pad input | Action (GTA console convention) |
|---|---|---|
| W A S D | left stick | walk, strafe |
| mouse | right stick | look, aim |
| right mouse button | left trigger | aim |
| left mouse button | right trigger | fire, punch |
| Shift | A | sprint |
| Space | X | jump, climb |
| R | B | reload, melee |
| F | Y | enter or leave a vehicle (no longer flips the layer: see Switching) |
| E | d-pad right | interact (context prompts) |
| Q | right shoulder | cover |
| Tab (held) | left shoulder | weapon wheel |
| Ctrl | left stick click | crouch, stealth |
| C | right stick click | look behind |
| V | View | camera |
| Up arrow | d-pad up | phone |
| Down, Left arrows | d-pad down, left | |
| Esc, P | Menu | pause, map (pointer released on Esc) |
| Enter, Backspace, arrows | A, B, d-pad | menus |
| M, T | View, d-pad up | camera (as V), phone (as Up) |
| Z, Alt, G | d-pad down, down, left | as the Down and Left arrows |

Driving (only these rows change; the rest stay as on foot):

| Key or button | Pad input | Action |
|---|---|---|
| W | right trigger | throttle |
| S | left trigger | brake, reverse |
| A D | left stick X | steer |
| Space | right shoulder | handbrake |
| Shift, Ctrl | left stick up, down | lean on a bike, pitch in the air |
| left and right mouse buttons | left shoulder | drive-by aim and fire |
| E | left stick click | horn |
| Q | d-pad left | radio |
| H | d-pad right | headlights |
| X | A | the A button, which Shift gives up to leaning |
| Tab | X | switch weapon |

Switching:

- `` ` `` (the key under Esc) flips the layer without sending anything, to resync.
- `F` no longer flips (changed 2026-12-09, after the hand test): it sends Y and
  nothing else. A release flip on `F` drifted out of step exactly as the
  research warned — `F` at a house door flipped the layer to `Driving`, so `W`
  became the trigger and walking stopped, and a wrong layer in a car made the
  left mouse button accelerate. Doors are far more common than cars.
  `[input] enter_or_leave = 'F'` brings the release flip back.
- The layer shows in the window title (`On foot` or `Driving`) and in one log
  line per flip, so a wrong layer is visible at once.
- Later, if one interactive run shows the title sets trigger rumble only in a
  car (`game-controls.md` §3), the layer can follow that signal by itself. Not
  in this plan; `MIX_INPUT_SIGNAL_PROBE=1` logs what the run needs to show
  it (the title's rumble levels and the movie store's requests).

Why not send both the stick and the trigger on `W`: on foot the right trigger
fires, so walking forward would shoot; in a car the stick up leans a bike and
pitches a car in the air.

## Last used device wins

Keyboard and mouse and a real pad both drive the stand-in pad at all times. The
device that last sent a real input (a key, a mouse button, mouse motion past a
few pixels, a pad stick past its dead zone or a pad button) is the active one.
That choice drives one thing: which prompts the screen shows. Pick up the pad and
the prompts are pad buttons again; touch the mouse and they are keys. This is
how PC ports of console titles behave, and it replaces the `when_pad` setting.

## Prompts in keys (phase 2, research first)

The title draws its prompts ("press Y to enter") with pad button pictures, and a
console build has no keyboard set. While keyboard and mouse is the active device,
each pad button picture is replaced by the key the current layer maps to it: Y
shows `F`; the right trigger shows the left mouse button on foot and `W` in a car.

How it is drawn decides how it is replaced, so a worker reads that first, with no
game run:

1. the title may already carry several picture sets (the executable names Xbox,
   PlayStation and Nintendo labels) and pick one by the pad it is told it has. If
   that choice is ours to make, the switch is choosing the set, and the key
   pictures go in that set's place;
2. if the pictures are textures, our texture path knows them by content hash at
   upload, and swaps in key pictures we draw ourselves (a key outline and its
   label), per layer, when the active device changes;
3. if they are font glyphs in the UI's font, the same swap is done on the glyph
   texture.

Phase 2 gets its own short plan once the reading says which of the three it is.
Nothing from the game's files goes into git: the key pictures are drawn by us.

## Mouse look

- Read: raw input first. Register with `RegisterRawInputDevices` and a null
  target, so only our foreground window receives; the stand-in's procedure takes
  `WM_INPUT`, `GetRawInputData` gives `RAWMOUSE`'s `lLastX` and `lLastY`, and the
  motion is added to two atomics that the poll thread reads.
- Fallback `mouse = 'cursor'`: `GetCursorPos`, delta from the window centre,
  `SetCursorPos` back to the centre. A late warp answering is dropped by a
  per-poll limit (300 px), and the warp happens only when the pointer is more
  than a few pixels off centre, so the two do not fight.
- Buttons: `GetAsyncKeyState` for the five button keys while captured, appended
  to the key list the layout sees and never to the keyboard device's reading.
- Motion to stick: accumulate the motion since the title last took a reading of
  the stand-in pad. Per axis, stick = clamp(accumulated x sensitivity / 60), then
  scale the pair radially to length 1 at most so a diagonal is not faster. `dy`
  is negated: screen down is stick down.
- This way the turn follows mouse distance, not mouse speed, and a slow frame
  loses nothing: at 2 to 4 fps the title takes one reading per frame and gets
  every pixel since its last one.
- No drift: the value is recomputed from the motion since the last hand-out, so a
  still mouse hands 0 and the stick is centred. Nothing accumulates over time.
- Curve: linear. The title already applies its own stick acceleration and
  possibly aim assist, and a curve on top compounds both. Add `mouse_curve` only
  if the manual check says aiming is twitchy.
- Dead zone: the title ignores small stick deflections (titles commonly use about
  0.15 to 0.22), which would swallow slow mouse moves. Any non-zero stick value
  is lifted past `mouse_deadzone` (default 0.15, radial), so the slowest mouse
  move still turns the view. The manual check tunes it.
- Capture: hide the pointer for the window (`WM_SETCURSOR` returns 1 after
  `SetCursor(null)`, not `ShowCursor`, so no counter is left unbalanced), clip it
  to the window (`ClipCursor` on the foreground window's client rect). Cmd-Tab
  loses the foreground window: release the clip, restore the pointer, drop
  pending motion.
- Esc: hand the pad's Menu and release the capture, so the pointer is free while
  the pause menu is up and the menu stays arrow and Enter driven. A left click in
  the window after that recaptures, and that click is swallowed so it cannot
  fire.
- Wine: one log line on the first `WM_INPUT` after a capture says whether raw
  input reaches us here. If it never comes, `mouse = 'cursor'` is the mode to
  use. `ClipCursor`, `SetCursorPos` and hiding the pointer are all things Wine's
  macOS driver carries.

## Configuration

```toml
[input]
# 'pc' is the table above. 'console' is today's keys: I J K L, no mouse.
layout = 'pc'
# 'cursor' recentres the pointer instead of reading raw input.
mouse = 'raw'
# 1.0 is full stick deflection from 60 px of motion between two polls.
mouse_sensitivity = 1.0
# Lifts any non-zero mouse deflection past the title's own stick dead zone.
mouse_deadzone = 0.15
# One line per key, e.g. "W" = "LeftStickUp"; "drive.W" = "RightTrigger".
# [input.keys]
```

- Parsed in `mix_core` (its `deny_unknown_fields` extended), handed to the
  runtime from `run.rs`. `MIX_MOUSE_SENSITIVITY` overrides the file for
  tuning; the layout has no env var, so it cannot be mistyped at a console.
- On by default (`layout = 'pc'`), accepted 2026-12-07: today's keys are I J K L
  and no mouse, which nobody plays with. `'console'` brings them back.
- With a real pad, both drive one pad through `mac::merged` and `one_pad`; the
  last used device is tracked beside it for the prompts.

### The key names

`[input.keys]`, `resync` and `enter_or_leave` take these names (`mix_core::input::KEY_NAMES`):

- letters and digits (`W`, `7`);
- `Space`, `Tab`, `Esc`, `Enter`, `Backspace`, `CapsLock`, `Up`, `Down`, `Left`, `Right`, `Backquote`;
- `Shift`, `Ctrl` and `Alt`, which are both sides, and `LeftShift`, `RightShift`, `LeftCtrl`, `RightCtrl`, `LeftAlt`, `RightAlt`, which are one;
- `Home`, `End`, `PageUp`, `PageDown`, `Insert`, `Delete`;
- `Minus`, `Equals`, `LeftBracket`, `RightBracket`, `Backslash`, `Semicolon`, `Apostrophe`, `Comma`, `Period`, `Slash`, for the keys in those places on a US keyboard;
- `F1` to `F12`;
- `Num0` to `Num9`, `NumMultiply`, `NumAdd`, `NumSubtract`, `NumDecimal`, `NumDivide`;
- `MouseLeft`, `MouseRight`, `MouseMiddle`, `Mouse4`, `Mouse5`.

`Control`, `Escape`, `Return`, `Back`, `Mouse1` to `Mouse3` and `` ` `` are other spellings.

A line with no `drive.` moves its key in both layers, except where the driving table holds that key: the car keeps its row. A line for one side takes that key out of the row for both, which keeps the other side, and where a file has a line for both and one for a side, the side's wins.

On a Mac, going by Wine's macOS driver: Command arrives as `Alt` and Option as no key at all; the delete key is `Backspace`, and `Delete` is fn with it; F6 to F10 are the control hotkeys while `MIX_CONTROL_HOTKEYS=1` (the mixVI profile sets it), so a row on them does nothing; the F keys need fn unless macOS is set to use them as standard keys; and `CapsLock` arrives as a press and a release at once, so it cannot be held.

### Freeing a key

`"None"` frees a key instead of binding it. `"R" = "None"` takes `R` out of both layers, on foot and in a car, unless a `drive.R` line binds it there. `"drive.W" = "None"` takes `W` out of the car only, where it does not fall back to its on-foot row. Other keys that send the same input still do, so `"Escape" = "None"` leaves `P` as Menu, and `"LeftShift" = "None"` frees the left key alone.

To move a row, give the new key the input and give the old key `"None"`. A key the driving table holds needs a `drive.` line of its own if the car is to keep it: `"W" = "None"` alone takes the throttle off `W` as well.

### The key caps

The key caps in the button prompts read the same rows as the fold, so a moved key shows on its cap. Where several keys send one input, the cap says the one a line bound, and else the first in the table.

### The layout as data

`tools/macos/input-layout.json` holds the default layout for mixLauncher's Keys page: a `version` (the file's shape, not its rows); `layers.on_foot` and `layers.driving`, each row a `key`, the pad `input` it sends and an `action` name; the `keys` that `[input.keys]` takes (other spellings aside); and the `pad_inputs` a line can give them. `driving` lists the rows a car changes, and a key it does not name works as on foot. The `console` layout is not in it. It is generated from `mix_core::input`, and a test fails when the file is behind: `MIX_WRITE_INPUT_LAYOUT=1 cargo test -p mix_core input_layout` writes it.

## Verification

Host tests, `cargo test --workspace` on the Mac, no game and no Wine:

- the default layout names every pad input once, and every key in it names a pad
  input; `'console'` reproduces today's table row for row;
- the fold: right mouse button reaches the left trigger, left the right trigger,
  Shift reaches A, two keys reach one pad input;
- the layers: on foot W is stick up and no trigger; driving W is the right
  trigger and no stick; `` ` `` flips without a pad input and `F` flips nothing
  unless `[input] enter_or_leave` names it,
  rows the driving layer does not name fall through to on foot;
- the dead zone lift: 1 px of motion gives at least 0.15, 0 px gives 0;
- motion to stick: 30 px in one poll at 1.0 is 0.5; both axes give length 1 after
  the radial clamp; no motion gives 0; the `dy` sign; the accumulator survives
  picks and clears on hand-out; the cursor mode drops a 400 px jump;
- focus off: no motion, no buttons, pending motion dropped;
- `[input]`: defaults hold, an unknown key still fails, `MIX_MOUSE_SENSITIVITY`
  overrides the file.

Manual checks, in game, normal launch, no pad connected (the user does these;
this plan ran nothing):

1. the camera turns with the mouse; 10 s of a still mouse leaves it still, and
   the `MIX_INPUT_WATCH=1` line shows the right stick back at 0.00;
2. right button aims, left fires, R reloads; walking, sprint held, Space jumps;
3. Esc opens the pause menu with the pointer free; arrows and Enter move it; a
   click in the window recaptures without firing;
4. Cmd-Tab away and back: pointer visible, nothing stuck, motion from before the
   switch not applied after it; recapture on click;
5. F enters a car and the window title says `Driving`; W, S, A and D drive,
   Space is the handbrake, E the horn, the mouse buttons shoot from the window;
   F again leaves and says `On foot`; a refused entry is fixed with `` ` ``;
6. a real pad connected: the pad and the keyboard both work; the last one used
   decides the prompts;
7. sensitivity: a known sweep turns a known angle, so 1.0 is either kept or one
   number is written into the file.

## Out of scope

- a mouse device in GameInput (`GetMouseState`, a mouse reading, the kind
  question above): nothing shows the title reading it, so it is a second and
  unproven route;
- a pointer in the title's own menus, which draws no cursor;
- per-title profiles, rebinding in game, gyro, touch;
- aim assist and the title's stick acceleration, which will treat the mouse as a
  stick and cannot be turned off from here.

## Risks

- Wine may not deliver `WM_INPUT` for a mouse. The cursor mode is the fallback,
  but warps can answer late (the 300 px rule drops those) and the pointer can
  reach a screen edge if the clip fails.
- The title caps how fast the stick turns the view in one frame. At 2 to 4 fps
  that cap is reached by a modest sweep, so sensitivity tuned at 30 fps turns
  less at 5 fps. The accumulator keeps motion, not rate.
- Aim assist acts on mouse aim, because the title sees a stick.
- A tap the title samples once a frame can still be missed; `MIX_INPUT_LATCH`
  already handles that and stays as it is.
- Mouse buttons read with `GetAsyncKeyState` have the same Wine focus problem
  `MIX_INPUT_REFOCUS` fixes for keys: a button let go in another app can stay
  down. The same filter has to cover the buttons.

## What changes, why, what could go wrong

What changes: a layout module turns keys and two mouse buttons into the pad
inputs the title already understands, a mouse module turns motion into right-stick
deflection and owns the capture, the window procedure gains two messages, and
`[input]` carries the layout and the sensitivity.

Why: the pad reading is the only input route the title is known to act on, and it
is already fed by the keyboard. A layout over it needs no title-side support and
no Wine change. Motion as stick deflection, cleared when the title takes a
reading, keeps aim direct and loses nothing at the frame rates this port runs at.

What could go wrong: Wine's raw input may not arrive (cursor mode then, with its
edge and warp limits); the title's per-frame stick cap and aim assist will blunt
fast aim, which no setting here can undo; and the default flip is a real
behaviour change for anyone playing with the keyboard today, which is why it
comes last, behind a measured manual run.
