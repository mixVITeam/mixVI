# One upscale instead of two: MetalFX temporal

This is a plan. No implementation is in it. Nothing here was run against the
game: `~/MIXVI-runs/tools/HOLD` stands, so every number comes from code, from
the MetalFX headers of the SDK on this Mac, from a 60-line Objective-C query of
the GPU (no project build), or from logs of runs that already happened.

The question it answers: can the picture go from the title's render size to
1920x1080 in one temporal pass, instead of the title's own upscale followed by
MetalFX spatial? And is `MIX_UPSCALER=7` (FSR) a cheaper way to find out?

## What the picture goes through today

Measured on the night-18 run (`~/MIXVI-runs/n18-last/game.log`, ANSI stripped),
`--console series-s`, M5 Pro, macOS 27.3:

| stage | where | sizes |
| --- | --- | --- |
| 3D scene | the title | 1066x600 (render scale 0.833334 for a 1280x720 output) |
| the title's own upscaler, type 6 | the title | 1066x600 -> 1280x720 |
| MetalFX spatial | the bridge | 1280x720 -> 1920x1080 (the drawable) |
| interface plane | the bridge, after both | 3840x2160 sampled into 1920x1080 |

The log lines: `resolution: render scale 0.833334 asked: 1066x600 render ...`,
`upscaler       patched at +0x7e93f0 and +0x5400190: on Series S the title's
choice returns type 6, its own upscaler, not FSR 4`,
`presented planes: ... planes=2 found=2 shown=0 resources=[[(1280, 720, 28)],
[(3840, 2160, 28)]]`, `mix_metal: MetalFX spatial completed frame 1
(1280x720 -> 1920x1080)`.

So the softness has two sources, not one: the title's own 1.2x upscale, then a
spatial 1.5x. Neither carries history. A temporal scaler does both steps in one
pass with motion vectors, if it can be given them.

### How the spatial path is wired (this is the shape the temporal path copies)

- `tools/macos/metal-bridge.sh` is one Objective-C translation unit, built at run
  time (`-weak_framework MetalFX`). Every `MIX_METALFX*` variable is read
  there and nowhere else: `grep METALFX crates/` finds nothing.
- `tools/macos/play-main-mac.sh:194-197` sets the defaults: `MIX_METALFX=spatial`,
  `MIX_METALFX_OUTPUT=1920x1080`, `MIX_METALFX_TRACE=1`.
- Rust side: DXGI `Present` (`crates/mix_gpu/src/queue.rs:944-949`) picks the
  shown plane (largest by area, `MIX_PRESENT_PLANE`) and the other plane as
  the interface overlay when `MIX_PRESENT_COMPOSITE=1`
  (`crates/mix_gpu/src/composite.rs:16`), then
  `metal::queue::present` -> `Metal::present` (`crates/mix_gpu/src/metal/mod.rs:794`)
  -> `bridge.call(Call::Present, ...)`.
- Bridge: `present()` (`metal-bridge.sh:2153`). The scaler block starts at 2214.
  The scaler reads `a->texture` (the plane Rust handed in), writes a private
  BGRA8 texture of the drawable's size (`mfx_private_texture`, 1133), on its own
  command buffer; then `present_src = out` and the present render pass draws it
  into the drawable and draws `a->overlay` (the interface) on top, at 1920x1080.
  **The interface is composited after the upscale, never before it.** That is
  already right for a temporal scaler and does not change.

## Scope

One switch value, `MIX_METALFX=temporal`. Off by default. `spatial`, `1` and
unset keep today's behaviour exactly.

With it on:

1. The title runs its own FidelityFX upscaler (type 7) instead of brandishing
   type 6, because that is the only path in which the title itself hands over
   colour, depth, motion vectors, exposure, jitter, motion-vector scale and a
   reset flag.
2. The host serves that dispatch with `MTLFXTemporalScaler` on the GPU instead of
   AMD's DLL: 1066x600 colour in, 1920x1080 out, into the bridge's own private
   texture (not the title's output resource, which nothing here reads).
3. The title's own upscale pass does not run (it is the dispatch we serve), and
   the bridge's spatial pass does not run (its condition, `metal-bridge.sh:2214`,
   also needs a size difference that the temporal output no longer has).
4. The bridge's present shows the temporal output 1:1 and draws the interface
   over it, as now.

Before any of that is written: **one gate run**. `--set MIX_UPSCALER=7
--set MIX_UPSCALER_PATCH=0` with the FidelityFX module logging every
`ffxCreateContext` and `ffxDispatch` description, no MetalFX temporal code yet.
It answers, in five minutes, whether the title's FSR path exists on this Mac at
all. Everything below is conditional on it.

## Files

| file | what changes |
| --- | --- |
| `crates/mix_hle/src/modules/fidelityfx.rs` | the module also joins the registry when `MIX_METALFX=temporal` (`serving()` -> `serving() \|\| temporal()`); `ffxCreateContext` answers the title without an AMD DLL; `ffxDispatch` reads the seven resources and the 18 words of `rest`, and hands them to the bridge |
| `crates/mix_gpu/src/external.rs` | one public seam for the HLE: a title resource -> its Metal texture handle, and the encode call that goes with it |
| `crates/mix_gpu/src/metal/bridge.rs` | a `Call::MetalFxTemporal` (index 22) with its argument struct; `ABI` 27 -> 28 |
| `crates/mix_gpu/src/metal/mod.rs` | the caller of that call, behind the switch |
| `tools/macos/metal-bridge.sh` | the temporal scaler: descriptor, one pass per frame, the 1080p private output the present path already knows how to show (`mfx_output` is that texture today), a log line, the `__wine_unix_call_funcs` entry |
| `tools/macos/play-main-mac.sh` | `MIX_METALFX=temporal` arm: keep `MIX_OUTPUT=1280x720`, `MIX_UI_SIZE=1280x720`, `MIX_RENDER_SCALE=0.833334`; add `MIX_UPSCALER=7`, `MIX_UPSCALER_PATCH=0` |
| `docs/macos.md` | the switch table rows: `MIX_METALFX` gains `temporal`; `MIX_UPSCALER=7` stops saying "not yet tested on a Mac" and says what was seen |
| `crates/mix_loader/src/resolution.rs`, `upscaler_patch.rs` | comments only: what the type-7 path now leads to |

## Seams

**Chosen: the title's FidelityFX dispatch.** `crates/mix_hle/src/modules/fidelityfx.rs`
already serves `amd_fidelityfx_loader_xbox.dll` and already parses the whole
dispatch description: seven resources in the order colour, depth, motion vectors,
exposure, reactive mask, transparency mask, output (`DispatchUpscale`, lines
86-107, 0x1b0 bytes, asserted), then `rest: [u32; 18]` — jitter, motion-vector
scale, render size, upscale size, sharpening, frame time, pre-exposure, reset,
camera — which today passes through to AMD's DLL untouched.

That is exactly `MTLFXTemporalScaler`'s input list. Nothing has to be hunted for,
nothing has to be captured, and the encode happens where the title wanted its
upscale to happen, so ordering is the title's own. The scaffolding that exists
for the AMD route (`mix_gpu::external::host_texture`, `record`) is not used
by the MetalFX route; the new seam is the Metal handle behind the same resource.

Where the interface is concerned the seam is already right: the overlay is a
separate plane composited at the end (`metal-bridge.sh:2309`), so the upscale
never sees it.

**Fallback: capture at the title's own upscale draw.** Stay on type 6 and take
the colour, depth and motion vectors out of the draw that does the upscale —
`PS_TAA2_SpatialUpscale` / `...WithDithering`, logged by
`MIX_RENDER_SIZE_LOG=1` in `~/MIXVI-runs/ui330-a-default/game.log:451-453`
as `an upscaler program`. The tooling to find them exists: the TAA resolve is
already a known program (`TAA_RESOLVE`, `crates/mix_gpu/src/pipeline/metal.rs:129`),
and `MIX_METAL_TRACE_TAA_GUIDES=1` already captures "the temporal
anti-aliasing resolve's motion and depth guides, constants" (docs/macos.md:514);
`crates/mix_gpu/src/list/metal_probe.rs:1153` names the resolve's colour at
table binding 1:160 and its guides at 1:32/40/72/80/88/104. The costs: the
colour there is post-TAA, so the jitter is 0 and MetalFX accumulates on top of a
resolve that already accumulated (double temporal, ghosting risk); and the
textures have to stay alive from mid-frame to present, which is the part
`present_ahead` makes delicate. More code, worse input, no ordering gain.

**Also worth one run, no new code: `MIX_UPSCALER=7` with a PC build of
`amd_fidelityfx_upscaler_dx12.dll`.** The module loads it, remaps the console
backend to the host device, maps the seven resources to host textures, and
records the real dispatch into the title's list. The upscaler that DLL holds is
temporal, so it would make a working reference picture to judge MetalFX against,
on identical inputs. What it is not is a cheaper way to get there: it is the same
untested path as above plus a whole AMD compute library running through
mix's D3D12-on-Metal. No run in `~/MIXVI-runs` has ever had
`MIX_FIDELITYFX_DIR` set — every log of this DLL says `no FidelityFX folder
(MIX_FIDELITYFX_DIR): a title's own FidelityFX DLLs run` — so FSR on this Mac
is untested, not known-good.

## What the platform allows (measured, not assumed)

A 60-line Objective-C query, run on this Mac, created scalers for our exact sizes:

| colour format | depth | 1066x600 -> 1920x1080 |
| --- | --- | --- |
| bgra8Unorm | depth32Float | scaler created |
| rgba16Float | depth32Float | scaler created |
| rg11b10Float | depth32Float | scaler created |
| rgba8Unorm | depth32Float | scaler created |
| rgba16Float | depth32Float + stencil8 | scaler created |
| rgba16Float | r32Float | scaler created |

The last row is what the helper's arm sends. An IOSurface cannot back a depth or
stencil texture at all ("cannot create compressed, depth, or stencil
textures"), so the title's `depth32Float_stencil8` is converted to `r32Float` by
a kernel and crosses as one; MetalFX accepts `r32Float` as a temporal scaler's
`depthTextureFormat`, so no conversion into a depth format is needed in the
helper. That query took 844 ms for its first scaler (the one-time MetalFX
compile) and 12-13 ms for each after it.

`supportsDevice` for temporal: 1. The device's content scale range is 1.0 to 3.0;
ours is 1.8. The scaler asks for `shaderRead` on colour, depth and motion, and
`shaderRead|shaderWrite|renderTarget` on its output, which the bridge's private
textures already are. Creating the first scaler cost 2.1 s (a one-time MetalFX
pipeline compile); each one after it, 21-29 ms. So the scaler must be created
once, at init, and not on the frame it is first needed.

The SDK's requirements, from `MTLFXTemporalScaler.h` (macOS 27 SDK on this Mac):
descriptor wants the four formats and both size pairs; the scaler wants
`colorTexture`, `depthTexture`, `motionTexture`, a **private** `outputTexture`,
optional `exposureTexture` (1x1 `R16Float`) or `autoExposureEnabled`,
`reactiveMaskTexture` in 0..1, `preExposure`, `jitterOffsetX/Y` in pixels,
`motionVectorScaleX/Y`, `reset`, `depthReversed` (whether 0 is the farthest
depth), and a `fence` for untracked resources — which the spatial path already
uses.

The motion-vector convention is where this will be won or lost. MetalFX: a value
multiplied by `motionVectorScaleX/Y` gives an offset in pixels of the *colour*
texture, pointing backwards (an object that moved down and right by 10 pixels has
`(-10,-10)` there). FSR: a value in UV space, scaled by the dispatch's
motion-vector scale. So the conversion is one multiply — `mvScaleX = fsrScaleX *
renderWidth`, and the same for Y — plus a decision about sign that only a run
settles.

## Verification

Not a picture that "looks sharper". Three kinds of evidence, all from commands
this repo already has:

1. **Tests, before the code.** In `mix_hle` (plain Rust, no GPU):
   - the seven dispatch resources map to their roles by index, and a dispatch
     missing one is refused with a line naming which, not run with garbage;
   - `rest`'s 18 words are named once, as constants with a test asserting the
     offsets against AMD's published `FfxUpscaleDispatchDescription` order, so a
     wrong index cannot silently become a jitter of 300;
   - the motion-vector scale conversion: given `fsrScale = (1/960, 1/540)` and a
     1600x900 render, the MetalFX scale is (1.6667, 1.6667), and a jitter of
     `(0.5, -0.5)` passes through as `(0.5, -0.5)`;
   - with `MIX_METALFX=temporal` unset the module stays out of the registry
     and the title's own DLLs run, exactly as `without_the_dll_the_titles_own_runs`
     asserts today.
2. **The bridge is not unit-tested** (it is a heredoc): its check is
   `clang -fsyntax-only` on the extracted Objective-C plus the ABI bump, and the
   Rust-side struct test that pins each argument struct's layout
   (`crates/mix_gpu/src/metal/tests.rs` style) for the new call.
3. **A/B game runs**, `tools/macos/bench/batch.sh` so the lock, the scrub and the
   results row are the harness's and not ours:

   ```
   tools/macos/bench/batch.sh --runs 2 --seconds 300 --window 20:280 \
     --shots 10 --warmup 1 \
     --trial "MIX_METALFX=temporal MIX_UPSCALER=7 MIX_UPSCALER_PATCH=0" \
     -- --console series-s
   ```

   The warm-up is not optional: a new translator build re-translates every
   shader, and the first run after it is 9 minutes of low fps.

   - **GPU ms**: `median_fps`, `frame_p50_ms`, `gpu_ms` and the per-pass numbers
     from the same rows (`python3 tools/macos/bench/summary.py --batch <id>`,
     `~/MIXVI-runs/tools/passstats.py`). Failing grade: any pass above the
     control's spread. Expect the temporal pass to replace two cheaper ones, so
     roughly flat, and say so if it is not.
   - **Sharpness**: shots at the same game seconds in both arms, then
     `shotstats.py --compare <control> <trial>`. Look at `std` (luma spread: a
     sharper frame is larger on the same view) and at flat crops; and read the
     paired shots by eye once — `shotstats` cannot tell sharpening from ringing.
   - **Ghosting**: the shots are 10 s apart, which is too far to see smear. Add
     the second, decisive arm: the same camera, held still for 30 s
     (`MIX_INPUT_SCRIPT` at rest), then two shots 1 s apart while the
     camera turns. Ghosting shows as the previous frame's edges left behind in
     the turn; the spatial arm cannot produce it, so the comparison is one-way:
     any trailing edge that moves with the old picture is a fail.
   - **The control must be the same build.** Run the spatial arm from the same
     commit with `--set MIX_METALFX=spatial`.
4. **The night run's confirmation line.** One line per frame, once per 5 s, from
   the bridge: `mix_metal: MetalFX temporal frame N (1066x600 -> 1920x1080,
   jitter x,y, reset)`. If that line is absent, or says reset every frame, the
   run did not test what this plan is about.

## Out of scope

- Render scale. The render size stays whatever `MIX_RENDER_SCALE` says; this
  plan does not make rendering cheaper, only the upscale better.
- The interface. It is drawn at 1920x1080 after the upscale, as now, and stays
  exactly as soft or sharp as it is.
- Metal 4 (`MTL4FXTemporalScaler`) and the denoised temporal scaler.
- Frame generation.
- Any change to the spatial path, which stays the default.
- AMD's DLL. It stays optional and unused on this route.

## Risks

In the order they would bite:

1. **The title's FSR path may not come up on this Mac at all.** It has never run
   here. `MIX_UPSCALER_PATCH` exists precisely because on Series S the
   FidelityFX path once put nothing on screen (VIctory-macOS #172), and
   `resolution.rs:45-48` records that at 0.5 scale FidelityFX's jitter phase
   count came back 0 and the title divided by it. The gate run answers this
   before anything is written. If it fails, the plan falls back to the seam above
   with its worse input, and the honest conclusion is "not this way".
2. **The jitter is unknown until seen.** If the title's type-7 path hands over
   jitter (0,0) every frame it has already accumulated temporally, and MetalFX
   would accumulate a second time: soft, and prone to ghosting. If it hands over
   a moving subpixel offset, the input is the raw jittered colour, which is what
   MetalFX wants. One log line decides which; the plan's expected gain assumes
   the second.
3. **Motion vectors in another space.** Wrong scale is a blur that still looks
   like a picture; wrong sign is worse — history sampled from the mirror image of
   the motion — and it looks like tearing that follows objects. Both are visible
   in the held-camera turn test; the fix is one multiply or one negation.
4. **Depth.** `depthReversed` has to match the title's convention, and a depth
   texture that arrives as D32S8 keeps its stencil in the second plane; MetalFX
   wants a depth-only texture. The probe above says both `depth32Float` and
   `depth32Float_stencil8` can host a scaler, so this may cost nothing; if it
   does, it costs one copy at 1066x600.
5. **HDR and exposure.** If the title's colour is pre-multiplied by an exposure
   value, `preExposure` has to carry it, or the picture's brightness will drift
   as history blends. The dispatch's `rest` carries pre-exposure, which is why
   this route is the right one; passing it is a line of code, forgetting it is a
   noticeable picture.
6. **A skipped pass that something else reads.** The title's own upscale writes
   its 1280x720 output, and on this route we never fill it in. The interface is a
   separate plane and does not read it, but a frame statistic might, and a black
   reading there can move auto-exposure. Watch the frame's exposure/ambient lines
   in the trial arm against the control; if they move, the fallback seam (which
   keeps the title's output intact) is the answer.
7. **Cost.** A temporal scaler at 1920x1080 is more GPU work than a spatial one
   at the same output. On an M5 Pro at 30 fps there is room, but the measurement
   is the measurement; if it costs more than the frame budget allows, the honest
   end state is "sharper, one frame slower".

## What changes, why, and what could go wrong

Two upscale stages with no memory between them are replaced by one with memory.
The title keeps rendering 1066x600; the picture that reaches the drawable is a
1920x1080 temporal reconstruction, and the interface is drawn over it afterwards
exactly as now. The reason to go through the title's own FidelityFX dispatch
rather than to capture textures ourselves is that the title already computes
everything the scaler needs and hands it to whoever serves that dispatch — so the
work is to answer that call with MetalFX instead of AMD's DLL, not to find
motion vectors in a draw.

What could go wrong, in one sentence each: the title's FSR path may not come up
on this Mac (nothing else matters then, and one gate run says so in five
minutes); the jitter may be zero because the title already resolved temporally
(sharper than nothing, but not what was asked for); the motion-vector scale or
sign may be wrong (a blur, or tearing that follows objects); the depth convention
may be backwards (history rejected everywhere, which reads as a very sharp, very
noisy picture); a skipped pass may be read by a frame statistic (exposure drift).
Every one of these is visible in a single 300-second A/B, and none of them is
visible in the code alone — which is why the gate run comes first.
