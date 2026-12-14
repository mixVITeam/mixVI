# What's new in mixVI

These notes describe measured changes to mixVI. See the [reproduction guide](docs/reproduce-mixvi.md) for the current setup and how to repeat a measurement.

This repository has source code only. It contains nothing from the game. Bring your own copy of the game and build the code yourself.

## Keys and key prompts (14 December 2026)

`[input.keys]` in `mix.toml` can name function keys, the number pad, punctuation, the Home to Delete block and one side of Shift, Ctrl or Alt. A line for one side takes that key from the row for both, and `"None"` frees a key. The key caps in the button prompts show the keys you bind, and `tools/macos/input-layout.json` publishes the default layout for mixLauncher. [Key names](docs/plans/keyboard-mouse.md#the-key-names)

## Open water with the reflection resolve (14 December 2026)

On Macs under 24 GB the launcher no longer leaves out the reflection resolve. Without it the open sea was not drawn in the mission after the boat cutscene, only the water along the coasts. On an M1 Pro with 16 GB, keeping the resolve brought the sea back at no measurable cost in frame rate. [Measurements](docs/reproduce-mixvi.md#open-water-needs-the-reflection-resolve)

## Ready texture queue reuse (12 December 2026)

The opt-in queue keeps undrained work in place and rescans when a newly completed change supersedes an earlier one. Both visible replays reached the prison cell. Transition staging fell by 933 MiB and the cell frame intervals improved, while the longest stall over the full replay grew. [Measurements](docs/reproduce-mixvi.md#reuse-the-ready-texture-upload-queue)

## Strict Metal archive validation (12 December 2026)

The standard native Metal profile on the base M4 running macOS 26 or later uses the Metal 4 vertex and mesh archive writers and prepares the packed graphics records. The launcher checks the writer's counters before opening the title and can recheck the same cache once when the first pass omits its report. A launch with the new defaults prepared 28,163 of 28,164 records in 27.8 seconds with zero failed writes, skips or drops. The preparation window keeps the unresolved record on cache reuse. [Archive validation](docs/reproduce-mixvi.md#metal-4-pipeline-preparation)

## Same-asset texture handoffs (12 December 2026)

The opt-in Metal path keeps a read-only view while the same file-backed texture uploads under a new handle. The native fixture verified that an unrelated asset or changed channel mapping clears the view, and that the new texture replaces the retained view once ready. The arrest diagnostic kept the character visible in the sampled dialogue, while p95 present time rose in the trial. [Verification](docs/reproduce-mixvi.md#same-asset-texture-handoffs-in-the-arrest)

## Streamed texture descriptor refresh (12 December 2026)

The opt-in runtime marks retained texture views in batches, preserving the current image until the next descriptor sync. The native fixture verified both the retained view and its replacement. Visible replays improved opening and arrest pacing, with a longer stall at the prison transition. [Measurements](docs/reproduce-mixvi.md#streamed-texture-descriptor-refresh)

## Clamp scratch for indirect compute (12 December 2026)

The opt-in bridge path skips clamp scratch for dispatches that already read their arguments directly from title memory. Native Metal readback passed in both modes. The visible arrest replay recorded 8 MiB less median pooled scratch and a 6.6 ms longer p95 present interval. [Measurements](docs/reproduce-mixvi.md#unused-clamp-scratch-for-indirect-compute)

## Metal compute arguments (12 December 2026)

Direct and indirect compute dispatches share the same cache of bound arguments. A native Metal fixture reproduced stale arguments after both uncounted and clamped indirect dispatches and passed with the fix. [Verification](docs/reproduce-mixvi.md#compute-arguments-after-an-indirect-dispatch)

## Streamed mip preservation (12 December 2026)

The opt-in staging fix preserves earlier mip data when a finer read arrives before the previous upload is complete. A native Metal readback verified that both coarse levels retain their pixels after the finer level arrives. [Verification](docs/reproduce-mixvi.md#finer-reads-during-a-pending-upload)

## Metal buffer residency checks (12 December 2026)

The opt-in residency scan checks descriptor slots for buffers eligible for eviction. In 25 paired sweeps during a visible replay, the scan protected every buffer the full scan protected and cut median scan time from 55.6 to 26.6 ms. Gameplay performance still needs a comparison with one scan per run. [Measurements](docs/reproduce-mixvi.md#candidate-only-buffer-residency-scan)

## Physical-page waits (12 December 2026)

The DirectStorage physical-page path validates the whole request before consuming any pending GPU waits. The opt-in concurrent wait fix leaves a valid wait visible to other callers until GPU completion. All 26 XMem tests passed with the switch off and on in Wine 11 under Rosetta 2. [Validation](docs/reproduce-mixvi.md#physical-page-waits)

## Metal compile activity in the HUD (11 December 2026)

The in-game Metal HUD shows when shader conversion or pipeline compilation is active. It briefly shows recent activity when a compile finishes between frames. The bar leaves the existing frame-time graph in place. [HUD settings](docs/macos.md#optional-switches-for-slow-storage-low-memory-and-speed)

## Controller button prompts (11 December 2026)

The launcher uses the game's button pictures for a selected controller profile or a connected controller in Auto-detect. Changing prompts reuses the prepared Metal caches. A Bluetooth DualSense sent buttons and both sticks in a visible world-save launch on the base M4 after applying the device-specific Wine setting. [Controller setup](docs/macos.md#game-controllers)

## Metal staging delays (11 December 2026)

The streaming report now measures buffer acquisition and texture detiling independently. Seventeen of 19 staging peaks of at least 10 ms used a single fresh Metal buffer during the visible opening-to-prison replay. The longest acquisition took 26.53 ms. [Replay and measurements](docs/reproduce-mixvi.md#metal-staging-acquisitions-in-the-opening-and-prison)

## macbox-gdk comparison and combined replay (11 December 2026)

The native Metal clock now initializes once, and dirty-row tracking computes the same column range without a per-column scan. Three further changes remain opt-in after a combined opening-to-bank replay showed black faces in one opening capture, long frame gaps and persistent teller overexposure. [Source comparison and verification](docs/reproduce-mixvi.md#srt54558-macbox-gdk-combined-replay)

## Texture detiling worker scheduling (11 December 2026)

The scheduling trial shortened the longest present gap from 293 to 236 ms during the arrest. Later in the opening it increased the longest gap from 161 to 596 ms. The draft was dropped after the comparison. [Replay and measurements](docs/reproduce-mixvi.md#texture-detiling-worker-scheduling)

## Decoded cache verification (11 December 2026)

The opt-in DirectStorage checksum checks the same cached bytes faster and adds separate read and verification timings. In a visible Wine 11 opening comparison, verification averaged 301 → 79 µs per hit. Both runs logged zero cache validation and Metal command errors. [Results](docs/reproduce-mixvi.md#decoded-cache-checksum)

The 12 December follow-up with frame generation enabled repeated the lower checksum cost. The prison entry ran faster in the trial, and the cell was slower. The checksum remains opt-in. [Follow-up replay](docs/reproduce-mixvi.md#decoded-cache-checksum)

## Whole texture reads through the bank (11 December 2026)

Both visible Wine 11 runs reached the teller with 1080p spatial MetalFX and frame generation off. The whole-read trial rendered faster in the prison cell and slower at the teller. It remains opt-in. Bank highlights still clipped and peak system swap reached about 8 GiB in both runs. [Replay and conditions](docs/reproduce-mixvi.md#whole-texture-reads-through-the-bank)

## Optical-flow frame generation safeguards (11 December 2026)

Frame generation uses the current rendered image when the flow for that same frame pair fails the motion checks. Below about 15 rendered FPS, it skips interpolation and primes fresh history when the cadence recovers. The opt-in generator keeps spatial MetalFX at 1080p. [Opening comparison and verification](docs/reproduce-mixvi.md#optical-flow-motion-check)

The opt-in source motion guard kept the exposed background sharp in a Metal test and preserved valid interpolation. The arrest close-ups in the visible replay were below the interpolation threshold. [Moving-edge test and replay](docs/reproduce-mixvi.md#optical-flow-motion-check)

## Strict Metal archive retry (11 December 2026)

An opt-in launcher check retries a cold pipeline build once when Metal rejects an archive with a missing mesh stage. It reuses the rebuilt shader cache and requires zero archive write failures and matching coverage on the retry. A manual recovery on the base M4 validated 28,163 of 28,164 records and then launched the title. [Archive retry and verification](docs/reproduce-mixvi.md#metal-archive-serialization)

## GPU profiling and fault reporting (11 December 2026)

The benchmark ranks sampled GPU programs within matching capture windows and counts Metal failures after the final frame summary. Ray-tracing resolve was the largest named cost in the profiled opening and prison. A box-intersection trial matched the reference results, with timings within the control spread. The profiled route ended before the teller. [GPU measurements](docs/reproduce-mixvi.md#gpu-time-per-pipeline)

## Shared texture staging through the bank (11 December 2026)

The Wine 11 replay with shared staging reached the teller at 1080p spatial MetalFX with zero logged Metal command errors through the checkpoint. It skipped immediate staging snapshot copies and improved prison-cell FPS in this pair. The prison transition still stalled, swap stayed high and the bank highlights clipped. The switch remains opt-in. [Replay and measurements](docs/reproduce-mixvi.md#wine-11-repeat-through-the-prison)

## Opening skin textures and DirectStorage disk headroom (11 December 2026)

An opt-in upload priority restored the affected character's skin in the same arrest shot in three Wine 11 replays. Rendered FPS remained around 11–12. The latest priority run exited after a GPU restart, and the control run recovered from two GPU restarts and reached the prison. The benchmark can now record individual present intervals. The DirectStorage disk reserve can keep serving cached reads while it stops new cache writes. [Opening and prison comparison](docs/reproduce-mixvi.md#opening-character-pipeline-readiness) · [DirectStorage store](docs/reproduce-mixvi.md#larps-code-patches-and-the-directstorage-store)

## Wine 12 trial (11 December 2026)

The opt-in Wine 12.0-rc1 build restores the Unix-call export and adds a window adapter for the native Metal bridge. On a base M4, it presented the opening at 1080p with MetalFX and measured 12.00 rendered FPS against 12.11 on CrossOver Wine 11.0. Both runs reproduced the black skin shading in the same arrest shot. [Wine 12 setup and verification](docs/reproduce-mixvi.md#try-wine-12-under-rosetta-2)

## Sparse residency checks (11 December 2026)

The opt-in descriptor lookup avoids walking an entire historical index for a small eviction candidate set. In the M4 fixture, lookup fell from about 5.4 ms to 0.08 ms while keeping the same 128 live buffers resident. [Residency measurements](docs/reproduce-mixvi.md#batched-idle-wrap-descriptor-checks)

## Game Mode startup measurements (11 December 2026)

The launcher can validate shaders and pipelines before opening the Game Mode app and install the built Windows runtime outside the checkout. A visible M4 run reached the opening close-ups with Wine and MIXVI’s compiled runtime installed in the per-user cache. [Bounded opening test](docs/reproduce-mixvi.md#repeat-a-bounded-opening-test)

## DirectStorage file lifetime (11 December 2026)

The opt-in worker handles now close when the title releases the archive. Each worker still opens its own handle and falls back to the shared handle if the private open fails. [DirectStorage comparison](docs/reproduce-mixvi.md#directstorage-worker-handles)

## Opening pipeline priorities on external drives (11 December 2026)

The launcher restores learned pipeline priorities on exFAT drives during preparation and receipt reuse. An earlier opening replay with those priorities eliminated eight missed head, skin, and eye pipelines. Launcher tests passed on APFS and exFAT. The latest opening scene still needs a visible replay. [Opening comparison](docs/reproduce-mixvi.md#opening-character-pipeline-readiness)

## Packed vertex-fetch pipelines (11 December 2026)

The opt-in preparation found the saved vertex fetch layout and built both single-sample graphics records through native Metal. Strict preparation resolved 28,163 of 28,164 records and wrote both new pipelines to the archive. The remaining compute record uses a wave halt. [Preparation and verification](docs/reproduce-mixvi.md#prepare-packed-vertex-fetch-records)

## Packed FP16 color exports (11 December 2026)

The Metal translator can opt in to unpacking FP16 color for known targets. A native Metal draw verified channel order and rounding under Rosetta 2. The option covers the pixel export used by the packed vertex-fetch pipelines. [Pipeline coverage](docs/reproduce-mixvi.md#shadow-rasterizer-coverage)

## Metal buffer residency checks (11 December 2026)

The freed-memory sweep checks the original wrap identity before releasing a buffer. Idle eviction also checks each candidate's read and write bindings together when named residency protection is enabled. Native Metal tests protected the same live bindings with less CPU work. [Residency comparison](docs/reproduce-mixvi.md#batched-idle-wrap-descriptor-checks)

## Metal descriptor rebinding (11 December 2026)

Descriptor slots queued by a late Metal release now retry on the next heap sync, even if the replacement backing arrived earlier. The native Metal regression covers that order of events. The missing opening faces still need a visible replay. [Opening comparison](docs/reproduce-mixvi.md#opening-character-pipeline-readiness)

## Ray-tracing page boundaries (11 December 2026)

An opt-in shader change selects the correct page before reading the end of a box32 node. Native Metal readback matched the CPU reference for both pointer widths, and GPU dispatch times stayed within the fixture's spread. The rebuilt shader cache passed strict pipeline preparation with the Metal 4 mesh archive option enabled. [Boundary test and preparation](docs/reproduce-mixvi.md#ray-intersection-branches-on-native-metal)

## Title shader hashes in preparation (11 December 2026)

The opt-in Metal preparation matched 63 more saved opening pipeline keys, including 21 that had missed a draw deadline. Both key-only trials selected the same containers. Strict preparation resolved 28,161 of 28,164 records with zero archive write failures. [Preparation comparison](docs/reproduce-mixvi.md#match-prepared-pipelines-to-title-shader-hashes)

## Game Mode startup diagnostics (11 December 2026)

The wrapper returns the preparation or Wine exit status and retains startup messages in the run’s local log directory. The Game Mode app checks that it can open the preparation script and reports when it is waiting for file access. The desktop smoke test covers normal exit, unreadable scripts, preparation failure and signal termination. [Opening test](docs/reproduce-mixvi.md#repeat-a-bounded-opening-test)

## Metal 4 pipeline preparation (11 December 2026)

An opt-in prebuild on macOS 26 saved 3,732 title pipelines through the Metal 4 compiler on its first warm pass. The game continues to use the existing Metal archive reader. The final strict prebuild resolved all 28,161 queued states with zero failed archive writes, and the launcher reused the receipt. Native tests verified archive reuse and GPU readback. [Preparation results](docs/reproduce-mixvi.md#metal-4-pipeline-preparation)

A separate mesh option compiled 4,906 title mesh pipelines during a matched cache test. The initial pass reached its deadline, and the warm continuation finished strict preparation with zero failed archive writes. The launcher reused the receipt. The mesh option remains off by default because of the longer initial build. [Mesh comparison](docs/reproduce-mixvi.md#mesh-archive-comparison)

## MetalFX startup rollback (11 December 2026)

The upstream rollback removes the experimental MetalFX frame-generation path and its launcher controls. The standard profile still selects spatial MetalFX at 1920×1080. The rollback was applied to the native bridge, the launcher and the game host. Gameplay verification is pending.

## Metal archive write verification (11 December 2026)

The loading screen reports failed archive writes alongside the number of resolved pipelines. The native tests reproduced serialization failures involving vertex export names and color write state. The title-cache comparisons showed that the experimental archive layouts still lost entries and the naming trial prepared too slowly. Opening-scene verification is pending. [Archive verification](docs/reproduce-mixvi.md#metal-archive-serialization)

## Compute pipelines from the shader pack (11 December 2026)

The standard mixVI launch profile prepares three additional compute pipelines from the shader pack. The base M4 resolved 28,161 of 28,164 records with this setting. [Pipeline coverage](docs/reproduce-mixvi.md#shadow-rasterizer-coverage)

## Opening character pipelines (11 December 2026)

The mixVI launcher now restores saved pipeline priorities during preparation. The base M4 replay with saved priorities logged no missed draw deadlines for head, skin, or eye pipelines, down from eight without the list. Both faces were visible in the arrest close-up. [Opening comparison](docs/reproduce-mixvi.md#opening-character-pipeline-readiness)

## Pipeline archive preparation and crash reporting (11 December 2026)

The launcher prioritizes recently written Metal archive shards during preparation. A mixed-cache comparison cut pipeline preparation from 148 to 90 seconds. Gameplay uses number order after the newest-first run had a longer stall. Benchmarks now report unhandled Windows exceptions even when the launcher returns zero. [Startup measurements](docs/reproduce-mixvi.md#pipeline-archive-order-after-a-rebuild)

## Idle-wrap residency sweeps (11 December 2026)

An opt-in snapshot batches descriptor checks for large idle-wrap evictions. In one paired bank replay, the longest eviction fell from 312 to 68 ms and median rendered FPS rose from 5.72 to 12.05. The peak Metal allocation rose by 125 MiB, and the teller highlights remained clipped. [Measurements and reproduction](docs/reproduce-mixvi.md#batched-idle-wrap-descriptor-checks)

## Separate Metal compute queue comparison (11 December 2026)

The draft compute queue overlapped GPU work by about 5–6 ms per frame. Median rendered FPS fell in the opening, diner and bank, and the prison corridor darkened. The standard queue remains the gameplay path. Both runs reused a prepared cache covering 28,161 of 28,164 pack records and completed without Metal command errors. [Comparison and remaining coverage](docs/reproduce-mixvi.md#separate-metal-compute-queue-comparison)

## Clean setup and documentation (10 December 2026)

`setup.sh` builds the native Metal and thread QoS bridges, then checks Mix under the rebuilt CrossOver Wine. The [reproduction guide](docs/reproduce-mixvi.md) covers bridge-dependent fixtures, cold prewarm and the standard launch profile. See [Credits](CREDITS.md) for upstream ports.

The launcher validates the shader cache and Metal archive before opening the title. It now searches the title executable for embedded shaders alongside the shader archive and resolves 27,177 pipeline records. The Windows tests under Wine also passed for disk-backed shader caching and the native Metal retry of a late texture. [Rebuild results](docs/reproduce-mixvi.md#clean-rebuild-of-10-december-2026)

The follow-up prebuild recovered five shadow rasterizer states and five depth-stencil states, resolving 969 more records on the base M4. The original composite and standard prepared cache also restored the character's hair and shoulder in the visible prison replay. [Pipeline coverage](docs/reproduce-mixvi.md#shadow-rasterizer-coverage) · [Prison replay](docs/reproduce-mixvi.md#prison-character-check-after-shader-preparation)

The texture streamer now frees staging bytes for uploads it skips permanently and keeps the data for any work deferred to the next frame. The five-second report separates CPU staging for loaded and streamed handles. The nine native Metal streaming tests passed under Wine. [Texture staging verification](docs/reproduce-mixvi.md#check-texture-staging-memory)

Offline Metal preparation waits when the archive write queue fills. Two visible runs reused preparation receipts after each cache resolved 28,161 queued records and reported zero skipped archive additions. The mip extent trial reduced texture replacements and CPU staging, while the prison replay had longer gaps and slightly lower FPS. [Visible comparison](docs/reproduce-mixvi.md#streamed-mip-extent-comparison)

The next visible replay rebuilt the five updated lighting shaders and reached the bank teller. Readbacks showed dark faces in the dayroom lighting output and high HDR values at the bank before the final composite. [Lighting replay](docs/reproduce-mixvi.md#lighting-replay-after-the-five-shader-updates)

The default profile now uses four of those updates. It retained the brighter prison cell and measured 14.35 and 14.31 median FPS across two runs, up from 7.39 with all five. The fifth shader remains available through `MIX_HALVES_SHADER_BIN_LDS=1`. [Shader comparison](docs/reproduce-mixvi.md#prison-and-bank-replay-with-four-lighting-updates)

The preparation window now reports full pipeline pack coverage. Benchmarks stop at the first fatal Metal command error, and test runs can request encoder details to help trace a fault. An opt-in texture-queue change reduced repeated queue work and shortened prison frame intervals in one replay. The diner and the bank transition had longer stalls. [Preparation and fault reporting](docs/reproduce-mixvi.md#metal-command-encoder-failures) · [Texture queue comparison](docs/reproduce-mixvi.md#texture-queue-comparison-through-the-bank)

## The exception load (7 December 2026)

A profile counted 14.0 M exceptions in 20 threads over 220 s, about 64,000 a second, and could not say what they were. `MIX_EXCEPTION_COUNT=<seconds>` now counts them by code, faulting address and thread, and the answer is one instruction: `clzero`, which the title's six cache-line clear loops run and Rosetta does not have, so each pass is an illegal-instruction exception emulated in the handler. 8.6 M in 300 s in one run, 99% of every exception the process took, in whatever threads were clearing memory. Those loops were already translated to ordinary stores at load, behind a switch; that translation is now on by default (`MIX_NATIVE_CLEAR_LOOPS=0` turns it off), and the same 300 s run takes 0.64 M exceptions instead of 8.6 M: 16.9 to 27.2 fps median, 13.0 to 22.3 low5, with the GPU time unchanged at about 31 ms a frame. [Every Mac problem and fix](docs/macos.md#switches-and-what-they-do)

What was left of them was two more instructions Rosetta does not have. SSE4a's `insertq`, which the title runs at 19 sites in its worker threads, is translated to SSE2 at load and is now on by default (`MIX_NATIVE_SSE4A=0`): the same 300 s run goes from 2,615 exceptions a second to 596, from 0.64 M to 0.14 M, and `insertq` takes none. Those last 596 are `monitorx`/`mwaitx`, the arm and the wait of the two loops that wait on a shared word: their three bytes become a no-op and a `pause` in place, each in the same three bytes, and the last exception the title takes goes with them (`MIX_NATIVE_WAITS=0` leaves them to the handler). [Every Mac problem and fix](docs/macos.md#switches-and-what-they-do)

## mixVI on M4 (6 December 2026)

mixVI now runs on larp's code for texture streaming and streamed memory, with larp's shader fixes. These pieces are on by default: the streamed-texture system, the stream pager, the per-program code patches, lane pairs for the six tiled cascade-shadow programs, the rain height-range fix and the DirectStorage store. The whole build, its shaders and its Metal pipelines were made again from scratch. [Reproduction and measurements](docs/reproduce-mixvi.md#larps-lane-pairs-for-tiled-shadows)

On the opening route, peak Metal allocation fell from 12,002 to 6,595 MiB and swap stayed flat at 544 MiB. The app used 10.1 to 11.3 GB where it had used 14.3 GB, and the longest frame gap fell from 900 to 548 ms. Characters' hair showed in every capture, including the car-stealing scene where it used to vanish. Two fixes to the ported texture system brought it back: a handle's texture stays in place until a newer one replaces it, and a slot whose texture is not there yet is made again when it arrives.

One more fix is behind a switch and off until it is measured: `MIX_LARP_MIPS_IN_PLACE=1` keeps a streamed texture's Metal texture across changes and fills the levels in place as they arrive, where every change used to make a new texture and copy the levels it kept. Allocating it at the whole mip chain cost 8,733 MiB of handle texture against 1,591 and ended the run; `MIX_LARP_MIPS_CHAIN_CAP=0` allocates the levels a change brings and keeps the rest of the fix, and the counters now count `remakes` and `hand_outs` beside `textures_made`.

Still open: the phone scene was not on either test route, so the phone screen is not confirmed. larp's pager can still hang: a bank-route run stopped at about +175 s and the game's watchdog ended it. larp's 13 lighting programs stay off by default, because an earlier build with them lit dark rooms but lost hair and the phone screen. [Lights and shadows](docs/reproduce-mixvi.md#larps-lights-and-shadows)

## Thread quality of service, off by default

mixVI now sets no thread placement, priority or class at all; on Apple silicon there is no hard affinity to set one with, and the title's console masks change nothing. `MIX_THREAD_QOS=1` asks macOS for a class instead: the title's threads and the threads that make a frame `USER_INTERACTIVE`, so they stay on the performance cores, and shader and pipeline compiling and the background writers `UTILITY`, so they give those cores back while they work. Measured under contention on an M5 Pro, `UTILITY` threads ran 2.5 to 4.7 times slower than `USER_INTERACTIVE` ones: the class does move a thread to the efficiency cores. What it does for a frame is not yet measured in a game run. [Thread quality of service](docs/macos.md#thread-quality-of-service-mix_thread_qos-off)
