# Reproduce mixVI on Apple Silicon

Use mixVI's `main` branch and record `git rev-parse HEAD` with each measurement. This profile runs the x86-64 title and CrossOver Wine under Rosetta 2 and submits graphics through mixVI's Metal bridge. The title uses a 1280×720 output and UI setting, a 1066×600 internal scene, and 1920×1080 spatial MetalFX. The profile keeps the original ray settings.

## Set up once

1. Use Apple Silicon with macOS 15 or newer, [Homebrew](https://brew.sh), Xcode command-line tools and Rosetta 2. Allow at least 15 GiB for the first build, plus space for local shader caches and swap. The game takes separate space outside the checkout.
2. Download Apple's Game Porting Toolkit from [Apple Developer](https://developer.apple.com/download/all/?q=game%20porting%20toolkit). Leave the DMG in Downloads or set `GPTK_DMG` to its path. If you already extracted the toolkit, set `GPTK_REDIST_LIB` to its `redist/lib` directory. Record the toolkit version in your report.
3. Copy the clone URL from the repository's Code menu. In a native Terminal session, build Wine, the Windows runtime and both halves of the native Metal bridge and thread QoS library.

   ```sh
   repo_url="PASTE_REPO_CLONE_URL_HERE"
   git clone --branch main "$repo_url" mixVI
   cd mixVI
   ./setup.sh
   file target/wine-cx/lib/wine/x86_64-unix/wine target/metal/x86_64-unix/mix_metal.so \
     target/metal/x86_64-windows/mix_metal.dll \
     target/metal/x86_64-unix/mix_thread.so target/metal/x86_64-windows/mix_thread.dll
   ```

   Expect x86-64 binaries for Wine and both libraries. The standard launcher builds the runtime and validates both files of its Metal bridge before shader preparation. It rebuilds a missing or out-of-date bridge under the same lock used by setup. Run setup again when a change requires rebuilding Wine or the thread QoS library.
4. Use your own matching Series S title files. Keep the original archive layout. The commands below expect `game_scarlett_master.exe` and `shaders.rpf` in that directory. Substitute your actual absolute path.

## Verify the native Metal build

From the checkout used for setup, run the Metal GPU fixtures with the built bridge and converter. These fixtures use synthetic inputs and can run without title files.

```sh
export WINEDLLPATH="$PWD/target/metal"
export MIX_METAL_DLL="Z:$(printf '%s' "$PWD/target/metal/x86_64-windows/mix_metal.dll" | tr / '\\')"
export MIX_GPU=metal
tools/macos/test-wine.sh -p mix_gpu --lib metal:: -- --test-threads=1 --nocapture
```

Check the output for `SKIPPED` lines. A fixture that reports `no Metal bridge` did not exercise the GPU. The Wine runner locates the converter in the local toolkit installed by setup.

## Run the standard profile

Run these commands from the repo root in a fresh shell. Older exported `MIX_*` values take precedence over launcher defaults.

```sh
game_dir="/path/to/your/title"
export MIX_GAME_DIR="Z:$game_dir"
export MIX_MIXVI_PROFILE=1
export MIX_DIAGNOSTICS=1
export MIX_METAL_HUD=1

tools/macos/mix.sh config

mkdir -p "$HOME/Library/Logs/mixVI"
run_log="$HOME/Library/Logs/mixVI/opening-$(date +%Y%m%d-%H%M%S).log"
tools/macos/play-main-mac.sh "$game_dir/game_scarlett_master.exe" \
  --console series-s 2>&1 | tee "$run_log"
```

The first launch of each mixVI build and profile opens a preparation window and uses available shader and native Metal archive entries. The terminal prints the preparation log path and totals. Use the same executable, bridge, converter, profile and Wine prefix to reuse the completed preparation on later launches. The normal launcher uses `target/wineprefix-play` and keeps preparation receipts under `~/Library/Caches/mixVI/Radicle/prewarm` by default.

Playback paths, capture timing, log settings and Git labels share a receipt when the preparation inputs match. On the base M4, the first preparation took 45 seconds for 28,146 queued pipelines. A second launch check with a different profile folder, input recording and capture destination validated the receipt in under a second.

Offline preparation writes into archive shards 32–99 by default. Gameplay reads both sets of shards and writes its new pipelines into 0–31 by default. A full rebuild waits for archive writes when its queue fills. Ordinary preparation uses the non-blocking queue. Set `MIX_METAL_PREBUILD_ARCHIVE=1` to wait for archive writes while reusing existing translations. The `prebuild archive queue` line reports hits, misses, waits, and additions skipped when the queue was saturated.

A warm M4 test with the gameplay write range found 100 readable shards. It resolved all 27,177 queued records in 30.8 seconds, with 15,749 archive hits and 11,428 misses. The write queue skipped 11,045 additions when saturated. The resolved count includes pipelines compiled during preparation. Use the archive counters to measure reuse across launches.

When `MIX_SHADER_CACHE_DIR` selects a custom shader cache, preparation and gameplay share the sibling `pipelines` directory. Preparation reads its `early-pipelines.txt` and takes matching pack records first. A base M4 preparation check loaded 3,280 prior keys from the selected cache. The preceding build had loaded zero during preparation, then found 3,279 from the same cache in gameplay. The 27,177 reconstructable pack records contained 26,935 distinct keys. In the prison recovery replay, 154 of 164 keys that were still compiling after the draw's wait budget had no exact match in the pack listing. Of those, 134 used a shader combination the pack listed with a different pipeline key.

In the launcher's Caches page, **Prepare shaders** runs the same validation as **Play** and leaves the title closed. On the command line, pass `--prepare` before the title executable to do the same thing. A failed preparation leaves the title closed and reports the count of pipelines that resolved.

Preparation waits for archive writes when the queue fills. If the bridge reports any skipped or dropped archive entries, the launcher leaves the title closed and reports the archive counters.

For a cold test, set `MIX_PREWARM_REBUILD=1` so the launcher attempts every distinct shader in the pack and resolves the queued pipelines into a fresh native Metal archive. Set `MIX_PREWARM_BUILD_ROOT` to an absolute path outside the repository to place new cache builds on a volume with room for the generated files.

Set `MIX_PREWARM_SEED_EARLY=1` to give a new cache the priorities learned in a previously prepared cache of the same executable, shader pack and console profile. The launcher keeps the history alongside Metal preparation receipts. It copies only pipeline keys when the target has no early list. The shader translation and Metal archive are still prepared separately.

The first visible launch of the rebuilt cache loaded zero early priorities and logged 1,698 distinct draw-time pipeline waits through frame 1,661. After restoring 3,414 priorities from the same title and route, the next launch logged two through that frame. That replay used the optional packed compute preparation and reached the prison cell with the character's hair and shoulders visible. The +180 to +240 game-second window still measured 12.85 rendered FPS median and 144.4 ms median p95 present time.

If preparation stops with fewer resolved pipelines than it queued, retain the first `unresolved native Metal record` lines and the final counts. To test whether the refusals recur, set `MIX_METAL_PREBUILD_RETRY=1` and relaunch with the same graphics settings. Failed records get one serial retry after the parallel pass. The launcher still requires every queued record to resolve before starting the game. A warm M4 prebuild with the switch enabled resolved all 27,146 queued records on the first pass. The M5 Pro report in issue #38 needs a repeat with this setting.

The opening visual trial used `MIX_METAL_CULL_ON_REFUSAL=1` for early texture-cache cleanup and `MIX_METAL_PPPC_SCALAR_ORIGINS=1` for four tiled sun-shadow shaders. Both are opt-in. Record the settings and compare them against the normal renderer on the same scene.

The game opens in macOS fullscreen through Launch Services. Check the Metal HUD for Game Mode and leave the game in the foreground for measurements. If the app stops before printing a runtime log, check for a macOS file-access dialog for mixVI. For a deliberately windowed comparison, set `MIX_GAME_MODE=0` for every run in that comparison and record it. For manual controller testing, set `MIX_KEYS=` to disable scheduled Enter presses and leave `MIX_HOST_PADS` at its profile default.

The approximate opening reference is the diner dialogue and phone close-up, the prison title, then the first controllable cell view facing the window. Start from the same story state and compare the same shot when a transition loads at a different wall-clock time.

### Texture cache size

On Macs with at least 20 GB and under 32 GB of unified memory, `tools/macos/play-main-mac.sh` uses a 6,144 MiB texture-copy cache, a 1,024 KiB low-detail floor and gives speculative full-resolution copies 75% of the cache (the 29 fps build's settings; it replaced the `MIX_METAL_LARGE_TEXTURE_CACHE` opt-in). Smaller Macs keep 25%. Explicit `MIX_METAL_TEXTURE_CACHE_MB`, `MIX_METAL_TEXTURE_LOW_KB` and `MIX_METAL_TEXTURE_FULL_PCT` values take precedence.

### Optional upgrade of low-detail copies

Set `MIX_METAL_UPGRADE_UNSEEN=1` to let low-detail texture copies be made whole while the cache has room, including those no draw was seen to sample. It is off by default and changes nothing unless set. It only uses room the cache already allows, so it is most useful with the larger cache above.

## The 29 fps defaults

`tools/macos/play-main-mac.sh` starts the profile below, but **it is no longer the build that
measured 29.4-29.9 fps**. That figure (**29.4-29.9 fps median, 24 low, 5th percentile**, opening
route: diner, cell, dorm, corridors, office, store; 600 s, M5 Pro with 24 GB, 2026-12-07, with
`MIX_MIXVI_PROFILE=1` as in "Run the standard profile", ray tracing fully on) belongs to the profile
as it stood before #119. #119 added six values to the same script, measured by its contributor on a
10-core M4 with 16 GB and not re-measured here: `MIX_METAL_EARLY_COMMIT_SEGS=8` (code default 4),
`MIX_METAL_EARLY_COMMIT_US=1200` (code default 800), and `MIX_METAL_EMISSIVE_LAYER_SOURCES=1`,
`MIX_METAL_WORLD_MATERIAL_SOURCES=1`, `MIX_METAL_DECAL_DEFERRED_SOURCES=1` and
`MIX_METAL_SHADOW_PACK=1` (all off in the code when unset). #122 added `MIX_METAL_SHADOW_REFS=1` and
`MIX_METAL_NO_APP_NAP=1`; #124 then moved three of the six and added four more on the same
contributor's hardware, none of them re-measured here: `MIX_METAL_EARLY_COMMIT_SEGS=16` and
`MIX_METAL_EARLY_COMMIT_US=3000`, `MIX_METAL_WORLD_MATERIAL_SOURCES` gone in favour of
`MIX_METAL_WORLD_DEFERRED_SOURCES=1`, a `MIX_METAL_DECAL_DEFERRED_SOURCES=1` that now takes effect,
and `MIX_GHOST_FIX`, on by default since #124, plus `MIX_AMBIENT_FLOOR=0.28` and
`MIX_AMBIENT_REFLECT_FLOOR=0.25` outside the Metal branch, for every backend. So a run of this
script is not a like-for-like rerun of the 29 fps profile: compare the two arms before quoting
either number.

The title caps itself at 30 fps. Build the thread QoS library once
(`sh tools/macos/thread-qos.sh target/metal tools/macos/gnullvm-cc.sh`) or `MIX_THREAD_QOS` does
nothing. The 6 GB texture cache is only the default on Macs with 20 GB or more. Measure with
`python3 tools/macos/bench/logparse.py <game.log> --window 60:560 --json`.

What it still gets wrong (a visual review against the console video): characters' hair is thin or
missing, faces get black masks and some scenes smear (both from the ray-traced lighting: local-light
shadow rays and the screen probes' ray activation), and some rooms overexpose.
`MIX_BVH_BUILDER=0 MIX_RAY_SKIP=resolve,activate,shadow` removes the masks and smears and holds
30 fps, but rooms lose their bounce light and reflections.

The hair indoors also went silver, which was not the masks: the title lights the hair, the fog, the
glass and the particles from a ray-traced alpha light volume, and the launcher clears that volume
(`MIX_ALPHA_LIGHT=0`, [the macOS switch table](macos.md)) only when the BVH builder is off, because
only then does every ray of it miss and take the sky probe. The profile runs the builder, so it keeps
the volume, and the hair came out silver in a game run on the opening route; setting
`MIX_ALPHA_LIGHT=0` by hand instead took the silver off, with the frame rate difference between the
two arms inside that route's run-to-run spread.

## Headless runs, screenshots and the benchmark

`MIX_HEADLESS=1` presents the frame into an offscreen target under the native Metal backend: nothing is on the screen, the run takes no focus and Game Mode is forced off. The drawable size, the MetalFX target and the number of frames the GPU may hold (three, as a layer's three drawables) are unchanged, so the frame pacing of a headless run is the one a windowed run gets: over the same 300 s bound and window on this Mac, 19.76 fps headless against 19.65 windowed, `p50 33.3 ms` each in the 30 fps scenes. It is off by default; `MIX_GAME_MODE` keeps its own default otherwise. The screenshots and the benchmark require nothing of it, and a windowed comparison is `MIX_HEADLESS=0`.

The window still exists, and it must stay *shown*: the title ends its own process (`ExitProcess(0)` with no runtime log line, so the launcher looks like it exited 0) at the frame where it leaves its splash and makes a new swapchain, if its window is ordered out or at zero alpha. Headless therefore keeps the window opaque and moves it off every display, with the app an accessory that ignores the mouse, so nothing shows and nothing can be clicked. If a run stops within a minute at about frame 863, that is the window, not the title.

`MIX_SHOTS=<folder>` with `MIX_SHOT_TIMES=60,120` writes the final presented image (after MetalFX, with the UI plane over it) as a PNG, that many seconds **after the first presented frame** in the log, not after the launch, so a slow load does not move the shot. Each time is taken once, on the first present at or after it, and each shot logs its frame number and path.

`MIX_SHOT_GAME=300,600` instead writes the shot that many **game** seconds in: the title's own timestep, `min(real frame time, MIX_TIME_STEP_MAX)` summed over the presents, which is the clock an input script's `clock game` counts in. Two runs then reach the same point of the route whatever their frame rate and whatever the loading took, where wall seconds drift apart (the route waits out a load, the wall clock does not: two runs of one route were 5 to 10 game seconds apart by 485 s). Their files are named `game-<game s>-frame-<n>.png` against the wall clock's `shot-<wall s>-frame-<n>.png`, and both carry the title's frame number. `tools/macos/bench/run.sh --shots-at 300,600` is the same list through the runner.

```sh
tools/macos/bench/run.sh --seconds 600 --window 60:590 --shots 30 \
  -- "$game_dir"/game_scarlett_master.exe --console series-s
```

One bounded run, one row. The runner holds `~/Library/Caches/mix-macos/game.lock` with `/usr/bin/lockf`, so only one game runs on the Mac and a queued run waits instead of failing. It drops every inherited `MIX_*` except `MIX_GAME_DIR`, `MIX_CONFIG`, `MIX_METAL_BRIDGE_DIR`, `MIX_MSC_LIB`, `WINEPREFIX`, `WINE` (add more with `--keep`), sets the measured profile, and writes the commit, the dirty flag, every live switch, the chip, macOS, Wine, the Toolkit version and the cache sizes into the head of the run's log. Swap and memory pressure are sampled every 10 s. The row goes to `~/mixVI-reports/results.tsv` and the log, samples and screenshots to `~/mixVI-runs/<run>/`: nothing lands in the checkout.

The frame numbers come from the lines the log already prints, measured inside `--window`: `metal frame summary` for the passes in each five-second window and `metal present intervals` for their percentiles. `median_fps` is the median of the windows' median interval, `low5_fps` the median of their 95th percentiles, `low1_fps` the worst interval of the window; a field the run never printed is `-`.

To compare the same part of a recorded route across replays, pass the two game seconds captured with `--shots-at` to the parser.

```sh
python3 tools/macos/bench/logparse.py "$run/game.log" --game-window 180:240 --json
```

The parser looks up the two capture frames and uses only complete present reports between them. It reports median FPS, median GPU busy and encode time, frame-time percentiles as described above, and the longest gap. It stops with an error if either capture is missing. Peak Metal allocation and GPU error counts still cover the whole run.

For a comparison, let the batch define the floor:

```sh
tools/macos/bench/batch.sh --runs 3 --seconds 600 --shots 30 --trial "MIX_METAL_WRAP_BUDGET_MB=12288" \
  -- "$game_dir"/game_scarlett_master.exe --console series-s
```

It runs control, trial, control, trial ... and prints each arm's median together with the spread of the control runs, which changes nothing and therefore measures the noise of that batch on that Mac. A difference smaller than that spread is reported as `no proven difference`. Reprint a batch with `python3 tools/macos/bench/summary.py --batch <run id prefix>`, and check the parser and the row with `tools/macos/bench/tests/test-report.sh`.

### A/B: two runs of one route, the same moments

Run the same scripted route twice with `MIX_INPUT_SCRIPT` and `--shots-at`, then put the two shot folders side by side:

```sh
route="/absolute/path/to/route.txt"
MIX_INPUT_SCRIPT="Z:$route" \
  tools/macos/bench/run.sh --seconds 600 --shots-at 60,120,300,600 --label ab-a --out runs/ab-a \
  -- "$game_dir"/game_scarlett_master.exe --console series-s
# ... the same for arm B with --label ab-b --out runs/ab-b ...
python3 tools/macos/bench/abdiff.py runs/ab-a/shots runs/ab-b/shots --out runs/ab-a-vs-b
```

`abdiff.py` pairs the shots by game second when both folders have them, and otherwise by the nearest frame number, which is what today's `shot-` folders allow. Per pair it writes `<pair>-side.png` (A left, B right) and `<pair>-diff.png` (the difference, multiplied by `--gain`, 4 by default), and `report.md` lists every pair largest change first with the mean absolute difference of the luma, PSNR and SSIM, so the biggest changes are read first. `--pair wall` pairs equal wall seconds instead, which shows what the clock costs: the same two runs at the same wall second were 214 frames apart by 500 s. Check the tool with `tools/macos/bench/tests/test-abdiff.sh`, which makes known colours and asserts the scores; it needs `ffmpeg` and `ffprobe`.

A route is written by playing it: `MIX_INPUT_RECORD=<file>` records the pad the title receives, after the keyboard and mouse mapping and with every host pad merged in, as a timeline in game seconds that `MIX_INPUT_SCRIPT` reads back. One line per change (`12.40 A down`, `14.05 LY 1.00`); sticks and triggers in steps of 0.05 of their travel, with anything within one step of the centre at rest, so a mouse at rest writes nothing; each batch flushed as it is written. Record with the `pc` layout, and give each arm its own copy of the data folder the walk started from, so both arms load the same saved game. While a route runs the title reads that route's pad and nothing else: the keys you hold, the mouse's look and any controller are ignored, and the window neither captures nor clips the pointer, so the Mac stays usable; the route's last line hands your own input back.

## Repeat a bounded opening test

On a new Wine prefix, go through the title's first-launch screens in a visible window before using an unattended benchmark. The startup key script can reach those screens, and its draw-count heuristic can mistake an animated menu for the world. Confirm the scene in a local capture before reporting gameplay FPS. The benchmark defaults to `MIX_LOG=info` so its parser receives the game clock and frame-timing records. `--set MIX_LOG=...` overrides this for diagnostics.

For an automatic menu entry, launch with `MIX_KEYS=menu:Enter:4`, `MIX_HOST_PADS=0` and `MIX_PAD_REARM=0`. Apply these settings before the first warm launch and keep them for the measured repeat. Begin the timer at `gameinput: GameInputCreate` in the runtime log. Compare +70–103 s in the diner and +125–155 s around the prison cut, and close the test at +165 s. Record the scenes actually reached. End the run at the first Metal out-of-memory error.

The local storage and memory comparisons optionally use these same overrides for both runs of a pair:

```sh
export MIX_DSTORAGE_WORKERS=10
export MIX_METAL_WRAP_IDLE_FRAMES=32
export MIX_METAL_ROOT_SECTION_SPANS=1
export MIX_METAL_TRIM_IDLE_ROOT_SPANS=1
export MIX_METAL_SERIALIZE_SPAN_CREATION=1
export MIX_METAL_LOW_MIP_POOL=1
export MIX_METAL_PPPC_WAVE64=1
export MIX_METAL_PPPC_SCALAR_ORIGINS=0
```

Use the base profile first. Add the overrides before warming both runs only when comparing against a log that uses them. Some local tests also read an SSD mirror or a range cache built from completed reads of the same title. Record the drive and cache state in your results. See the local range-cache recipe if testing that path.

### A/B: the cold reap of span buffers and typed buffer views

The cold reap is on by default (`MIX_METAL_REAP_COLD`), so a pair run is the same route twice with the pass turned off in one arm only. Everything else stays identical, including `MIX_METAL_TRIM_IDLE_ROOT_SPANS`, which the pass now implies; leave it out of both arms.

```sh
# arm A, the control: the reaping this port had before, which freed nothing cold
MIX_METAL_REAP_COLD=0 MIX_METAL_TRACE_PRESENT_MS=155 \
  tools/macos/bench/run.sh --seconds 540 --shots-at 60,180,360,540 --label reap0 --out runs/reap0 \
  -- "$game_dir"/game_scarlett_master.exe --console series-s
# arm B, the trial: the same line without MIX_METAL_REAP_COLD
```

Read three things in each arm. `metal retired cold span buffers` (`retired`, `mib`, and `roots` for the root-view share) and `metal retired cold typed views` (`views`) say the pass ran; the control prints neither. The frame line's `own_buffers_mib`, `owned_spans_mib` and `shadows_mib`, and the system's swap, should be flat over 540 s in arm B where arm A climbs. `MIX_METAL_TRACE_REAP_MS=25` names any sweep the pass made slow (`metal slow reaping phase`, phases `idle span retirement` and `cold typed views`), which is the number to watch before recommending it beyond a trial. Compare the shots with `abdiff.py` before drawing a conclusion about the picture: a memory change that passes every test has still drawn wrong pictures in this game.

### Reproduce the 16 GB memory failure

Start with the restored profile on the same title build, using ordinary prewarm and a warm pipeline archive. Keep the same story state, input settings and graphics settings in both runs. The recorded memory comparison used windowed mode, `MIX_KEYS=menu:Enter:4`, `MIX_METAL_TRACE_PRESENT_MS=155`, and the profile defaults for host controllers. For the trial, add only `MIX_METAL_TRIM_IDLE_ROOT_SPANS=1`. Watch for `metal retired cold span buffers` and the first `kIOGPUCommandBufferCallbackErrorOutOfMemory`. Stop at that first error and record the preceding frame summary. The launcher may still report zero `gpu_errors` in that summary because the Metal error arrives asynchronously.

On the 16 GB M4, the restored reference reached the prison window. The root-trim trial reclaimed 264 buffers during its run, including 261 root-only buffers, and still hit the first Metal out-of-memory error around +127 s. Its last complete sample showed 11,840 MiB of Metal allocation. The longest present gap after +70 s was 1,411 ms. Treat that run as a reproduced failure. Compare memory and frame pacing through the same prison shot before extending a candidate to the bank flashback route.

For the headroom comparison, keep `MIX_METAL_TRIM_IDLE_ROOT_SPANS=1` in both runs. On this M4, add `MIX_METAL_WRAP_BUDGET_MB=11100` to the trial only. This requests earlier residency cleanup while keeping the draw settings fixed. Confirm `working_set_mib=12124` and `budget_mib=11100` in the launch log before comparing this configuration. The trial completed 205 s with no Metal command errors and a peak Metal allocation of 11,128 MiB. It reached 7.11 FPS over +126–152 s, and its longest gap after +70 s was 1,519 ms. The cell wall and bunk appeared by +200 s. The clothing still showed triangular gaps. Initial system swap was about 474 MiB, compared with 1,656 MiB in the root-trim failure. Repeat with comparable starting conditions and check the bank sequence before recommending this target for normal play.

To compare physical-section reuse, start from the standard profile and use the following overrides in both 250-second runs. Set `MIX_METAL_ROOT_SECTION_SPANS=0` for the control and `MIX_METAL_ROOT_SECTION_SPANS=1` for the trial. Use the launch command above with a separate log for each run.

```sh
export MIX_GAME_MODE=0 MIX_HOST_PADS=0 MIX_PAD_REARM=0
export MIX_METAL_TRIM_IDLE_ROOT_SPANS=1 MIX_METAL_WRAP_BUDGET_MB=11100
export MIX_METAL_TRACE_PRESENT_MS=155 MIX_METAL_TRACE_REAP_MS=25
export MIX_METAL_TRACE_SPAN_CREATIONS=1
export MIX_KEYS='menu:Enter:4,174:K:2,181:L:4,188:S:5,195:D:3,201:Enter,207:W:5,218:A:3,224:W:5'
```

The scripted input attempts to move Lucia once the cell becomes controllable. At low frame rates the earlier inputs can arrive during the cutscene. Use the last captured shot to confirm which scene the run reached.

In one M4 pair, both runs completed 250 s with zero Metal command errors. The trial reached the guard opening the cell door at +248 s while the control still faced the window. The bank flashback remains unverified. Peak sampled Metal allocation changed from 11,670 to 11,543 MiB, the longest post-opening gap from 884 to 954 ms, and diner FPS from 6.76 to 5.93. The +155–187 s window improved from 8.18 to 9.86 FPS. Starting system swap differed by 692 MiB. Keep physical-section reuse opt-in and recheck the same shots before drawing a performance conclusion.

Keep the live runtime log on the internal SSD while collecting frame timings, as in the launch command above. The fullscreen launcher also creates its native logs on the internal drive. A 250-second replay with section reuse off and the live log moved to the SSD reached the guard, recorded zero Metal command errors, and measured a 756 ms maximum post-opening gap and 11.28 FPS over +156–186 s. Peak sampled Metal allocation was 11,871 MiB. Continue to report the actual swap and story state for each comparison.

For an isolated descriptor comparison, keep section reuse off in both runs and set `MIX_METAL_BUFFER_METADATA_ONCE=1` for the trial. Continue using the same warm caches, internal log storage and 250-second input sequence. This opt-in decodes buffer address words and stride together. Both M4 runs reached the cell with zero Metal command errors. The trial peaked at 11,530 MiB of sampled Metal allocation, with a 730 ms longest gameplay gap and 11.62 FPS over +155–186 s. Retain the standard profile for the first baseline. The trial had higher peak swap and still needs bank verification.

### Check deferred texture uploads

The Metal regression `oversized_single_mip_refusals_do_not_starve_later_deferred_slots` fills most of a small test cache, refuses 40 large single-mip speculative copies, and checks that the smaller textures later in the descriptor heap still load. Run it under Wine with the native Metal bridge enabled. It also checks that later passes cool down repeated refusals of the same large textures.

### Check texture staging memory

Export the settings under [Verify the native Metal build](#verify-the-native-metal-build), then run `sh tools/macos/test-wine.sh -p mix_gpu --lib larp_textures -- --nocapture`. Check that the output has no `SKIPPED` lines. The staging regression covers both a skipped change and a change deferred by the upload budget. The skipped change releases its bytes. The deferred change returns to the queue with its bytes available for upload.

For a visible replay, compare the `larp mips (5 s)` lines after the same scene loads. When `waiting=0` and `drain_partial=0`, check `staging_mib`, `staging_loaded_mib` and `staging_streamed_mib`. The loaded field counts CPU copies retained for those texture handles. The streamed field counts CPU staging on other handles and can rise while uploads arrive. Before the fix, one bank replay reached 603 MiB of staging with the queue empty. The contributor's 16 GB M4 verification reported 133–138 MiB total staging and no measured streamed staging across 72 five-second samples.

An update with missing staging now exits before allocating a replacement texture. The streamer keeps the current texture in that case. The native Metal regression fixture checks first uploads and replacements in both streaming modes.

Use game captures to confirm the scene before comparing frame rates or memory. A saved-game prompt that sits at 30 FPS can look like a successful run in frame timing alone. If the test save cannot load, start a new game using a separate test profile and match that profile and route across both arms.

An independent visible replay on the 16 GB M4 used the merged fix, a fresh test save, and 1080p spatial MetalFX. It reached the prison dayroom and recorded zero Metal command errors. Across 86 samples with neither queued nor partial uploads, CPU staging peaked at 173 MiB and streamed staging stayed at 0 MiB. From the cell to the dayroom, median FPS was 11.48, the median of the five-second p95 frame intervals was 131.0 ms, and the longest gap was 480.2 ms. Peak sampled Metal allocation in that interval was 8,344 MiB. Over the replay, process RSS peaked at 3,900 MiB and system swap rose from 2,184 MiB to a peak of 4,318 MiB. The fresh save changed the opening timing, so the replay ended in the dayroom and supplies no matched bank result.

Set `MIX_LARP_KEEP_COMPLETE_TEXTURES=1` to try the upload-failure guard. When a replacement upload loses a piece, the guard keeps the previously displayed texture and retires the incomplete replacement after the GPU is finished with it. The switch is off by default. The `a_replacement_with_missing_texture_bytes_keeps_the_displayed_mip` fixture uses deliberately truncated texture data and checks that the coarse texture survives. Use `MIX_LOG=info,mix_gpu::metal::larp_textures=debug` to log when the guard acts during play.

The follow-up adjusted the recorded movement timings for a fresh test profile. It reached the bank teller at the 1,160-second bound with 1080p spatial MetalFX and zero Metal command errors. Between +860 and +1,000 game seconds, median rendered FPS was 8.31, the median of five-second p95 present intervals was 226.4 ms, and the longest gap was 1,141.2 ms. Peak sampled Metal allocation in that interval was 8,784 MiB. Across the full replay, peak process RSS was 4,525 MiB and peak system swap was 4,183 MiB. Streamed staging again measured 0 MiB in all 140 samples with no queued or partial uploads.

The prison cell and corridor captures still show gaps in the ponytail and uniform. The affected cell capture had 106 MiB evicted and no nearby pipeline skips. The bank counter and hood highlights still clipped. These captures establish the remaining visual failures with the upload-failure guard enabled.

With `MIX_METAL_KEEP_NAMED_RESIDENT=1`, each residency scan now reads a descriptor chunk once and the span budget looks up protected buffers in that snapshot. The native Metal descriptor fixture verifies that an active slot protects its backing and that clearing the slot removes this protection. Set `MIX_METAL_TRACE_REAP_MS=3` to time the `named descriptor spans` and `named descriptor buffers` scans in a visible comparison.

For the mip allocation comparison, use `MIX_LARP_MATCH_MIP_EXTENT=1` in the trial and keep the native launcher's in-place streaming and mip allocation settings in both arms. Compare matching cell and corridor captures, along with `textures_made`, `remakes`, `levels_in_place`, Metal allocation and the longest present intervals. Use the same settings for texture uploads and residency in both arms.

With the native bridge configured, run `sh tools/macos/test-wine.sh -p mix_gpu --lib a_reduced_mip_allocation_keeps_its_texels_when_reused_or_grown -- --nocapture`. The fixture reads back all visible mips after filling an existing allocation and after making a larger one. It checks that the fresh levels carry their new texels and that the coarser levels keep theirs.

#### Streamed mip extent comparison

Both visible runs used `92b27727` on the base M4 with 16 GB, 1080p spatial MetalFX, `MIX_LARP_KEEP_COMPLETE_TEXTURES=1`, and the same script and isolated starting profile. Set `MIX_LARP_MATCH_MIP_EXTENT=0` for the control and `1` for the trial. Each arm ended at the 780-second bound. Pass `--set MIX_PREWARM=1` to the benchmark to prepare each arm with the full environment before timing it, then verify that the timed launch reused the receipt. With `MIX_PREBUILD_PACK_COMPUTE=1`, both preparation passes resolved 28,161 of 28,164 pack records with zero archive queue skips and zero rescue drops.

The frame timings cover +475 to +605 game seconds from the cell to the corridor. Memory peaks and texture counts cover each full run. The p95 row is the median of the five-second windows' p95 present intervals.

| Measurement | Control | Match mip extent |
| --- | ---: | ---: |
| Median rendered FPS | 14.18 | 13.68 |
| Present interval p95 | 83.1 ms | 91.4 ms |
| Longest present gap | 168.8 ms | 285.8 ms |
| Median GPU busy time | 70.2 ms | 72.5 ms |
| Median CPU encode time | 11.1 ms | 11.8 ms |
| Peak Metal allocation | 8,328 MiB | 8,652 MiB |
| Peak process RSS | 4,556 MiB | 5,215 MiB |
| System swap, start to peak | 1,967 to 3,829 MiB | 2,280 to 4,022 MiB |
| Peak CPU texture staging | 2,858 MiB | 2,063 MiB |
| Texture replacements | 12,235 | 4,150 |
| Metal command errors | 0 | 0 |

Both runs showed the prison character's face, uniform and hair and reached the dayroom. The diner was overexposed in both captures. The dayroom views differed in character position and brightness, so the captures cannot establish a lighting improvement. The trial reduced staging and replacements in this pair. The longer present gaps and higher Metal and RSS peaks keep it opt-in. The comparison ended before the bank flashback.

#### Lighting replay after the five shader updates

Build `768ad3fd` reused 25,899 translations and translated the five updated shaders. It resolved all 28,161 queued pipelines in 81.9 seconds, with zero archive queue skips or rescue drops. The visible run reused that preparation receipt and rendered at 1080p with spatial MetalFX. The title reached the bank teller and finished at the 1,180-second bound with zero Metal command errors.

| Route by game clock | Median FPS | Present interval p95 | Longest gap | Median GPU busy time |
| --- | ---: | ---: | ---: | ---: |
| Prison cell to corridor, +475 to +605 s | 7.39 | 219.2 ms | 869.4 ms | 137.1 ms |
| Prison office to bank, +860 to +1,000 s | 11.04 | 135.6 ms | 536.4 ms | 90.8 ms |

Whole-run peaks were 8,665 MiB of sampled Metal allocation, 4,657 MiB of process RSS and 4,414 MiB of system swap. Swap started at 2,186 MiB. Sampled peak CPU texture staging was 3,369 MiB. This build includes other runtime and bridge changes, and the replay enabled targeted readbacks. Compare these numbers with a repeat on the same build before assigning the FPS change to an individual fix.

Use `MIX_METAL_PROBE_FRAME=request:2`, `MIX_METAL_TRACE_LIGHTING_SURFACES=1`, `MIX_METAL_TRACE_LIGHT_RESOLVE=1` and local probe directories to capture lighting inputs. Request one frame near +655 game seconds in the dayroom and another near +960 seconds at the bank. Keep readbacks outside Git.

In the dayroom capture, a dark face had nonzero base color in the material input. Its corresponding lighting output had near-zero RGB before compositing or MetalFX. At the bank, bright areas were already high in the HDR lighting output. In the subsequent composite, 2.5% of sampled pixels had at least one RGB channel at its maximum. These captures locate both symptoms before upscaling. They leave the contributing light inputs and shaders to be isolated.

A follow-up used the same runtime and bridge, the same controls and profile, and the original seven hashes in `MIX_HALVES_WHOLE_WAVE_LDS`. Both arms began with the same archive and shader seeds and reused validated receipts. The follow-up ended at the 720-second bound with zero Metal command errors. The original list reached 13.22 median FPS from +475 to +605 game seconds, with a 90.2 ms present interval p95, a 286.2 ms longest gap and 75.4 ms median GPU busy time. The capture at +475 shows darker shadowed bunk and uniform details than the updated list. Dayroom faces still go dark with both lists. The normal profile retains the updated shaders while the individual changes are measured.

### Extended prison replay

Keep the internal log, the 11,100 MiB soft residency target and root trimming from the 250-second comparison. For the recorded run, enable `MIX_METAL_BUFFER_METADATA_ONCE=1` and leave section reuse off. Append `,247:W:6,262:W:6,279:W:6,298:W:6,321:W:6,347:W:6` to its `MIX_KEYS` sequence. End at +650 s or the first Metal out-of-memory error. Record the furthest scene reached.

This run reached prison gate A106 with zero Metal command errors, 11,941 MiB peak sampled Metal allocation, and a 1,113 ms longest post-opening gap. It averaged 7.28 FPS through the dayroom interval and 10.34 FPS at the gate. The fixed sequence ended in the prison. A bank comparison needs additional movement and confirmation of the flashback scene.

### Reproduce the flashback failure

Use the extended profile and route above. For turns and short movement holds during the replay, set `MIX_KEYS_FILE` to a dedicated Wine-visible local text file before launching. For example, set `keys_file="$HOME/Library/Logs/mixVI/replay.keys"` and export `MIX_KEYS_FILE="Z:$keys_file"`. From a second terminal, write space-separated keys to that file. `W A S D` move, `I J K L` turn the camera, and `Enter` is the stand-in pad's A button. Each write lasts up to two seconds. Write again to extend a hold, or clear the file to release the keys.

For shared manual play, launch with `MIX_HOST_PADS=1`, `MIX_ONE_PAD=1`, and empty `MIX_KEYS` and `MIX_INPUT_SCRIPT` values. The keyboard, connected controllers, and input file feed the same in-game pad. The input file can start empty. Changing its path reuses the prepared shader and pipeline caches.

Follow the guard from the cell through the dayroom. Give the guard room to pass at A106 and follow through the open gate. At A107, turn into the open side door on the left and let the prison office conversation run. Confirm the outdoor flashback on screen. Continue toward the teller only while the Metal log is free of out-of-memory errors.

With the same Series S profile and an 11,100 MiB soft residency target, the M4 replay reached the outdoor flashback and stopped at its first Metal out-of-memory error around +578 s. The last complete sample reported 12,320 MiB of sampled device allocation against a 12,124 MiB recommended working set and 0.62 FPS. Its longest gameplay gap was 3,271 ms.

A repeat with a 10,600 MiB soft target reached the teller's aim tutorial before its first Metal out-of-memory error. Hold `Z` for the stand-in pad's left trigger and use `J` or `L` in short pulses to turn while aiming. The trial reached the second aim prompt, then fell to 0.68 FPS and sampled 13,139 MiB of Metal allocation. The soft target remains a test override. Record how far the replay advances before comparing the two memory peaks.

#### Recorded 16 GB M4 route

On 10 December, a 930-second replay of `76be3c41` reached the teller, completed the interaction and returned to the prison office. It used the normal residency profile, a copied local save, the prelaunch shader and pipeline gate, and span diagnostics. It recorded zero Metal command errors. Peak sampled Metal allocation was 8,515 MiB, peak process RSS was 4,663 MiB, and system swap went from 3,000 to 4,025 MiB at peak.

From +600 to +755 seconds after input initialization, the bank segment averaged 9.33 FPS with a median of 10.27 FPS and a longest present gap of 947.6 ms. The bank interior and teller interaction were visible. The character's hood and clothing and parts of the counter were severely overexposed. A diner capture also showed a character's face nearly black.

Keep the input recording local and replay it with `MIX_INPUT_SCRIPT="Z:$route"` from another copy of the same starting profile. The benchmark header records the route's content hash. Compare the teller and exposure at matching captured positions before promoting any performance switch.

The visible `56cae13d` replay reproduced the bank overexposure and stayed at the teller through the 850-second capture. In the +600 to +755 second input window it measured 11.72 FPS median, 148.1 ms p95 frame time, and a 603.9 ms longest present gap. Peak Metal allocation was 8,222 MiB and peak system swap was 4,055 MiB. The benchmark recorded zero Metal command errors. Compare the lighting at the bank entrance and teller separately from completion of the interaction.

A later visible replay disabled title sharpening in a copied profile. In the bank entrance capture, the left wall sample rose from 11 to 149 on the 8-bit luma scale, and the central ceiling tube's sampled edge widened from 2.5 to 3.2 pixels. Lighting and animation differed between the replays. A flat ceiling patch measured 1.57 and 1.59 of 255 high-frequency luma RMS. The bank probe measured that patch at 0.00020 RMS after temporal AA and 0.00284 after the color composite, in their respective stored luma scales.

#### Live view-heap residency comparison

Two 890-second visible replays of `5f4ffc89` used the same input route, profile seed, prepared cache and 1080p spatial MetalFX. Only the trial set `MIX_METAL_KEEP_NAMED_RESIDENT=1`. The frame statistics use complete reports between the +605 and +750 game-second captures. Memory peaks cover the whole run.

| Measurement | Default | Keep named backings |
| --- | ---: | ---: |
| Median rendered FPS | 10.40 | 10.34 |
| Median p95 present interval | 138.9 ms | 211.8 ms |
| Longest present gap | 546.6 ms | 1,656.3 ms |
| Median GPU busy time per frame | 100.2 ms | 90.2 ms |
| Median CPU encode time per frame | 17.0 ms | 49.1 ms |
| Peak Metal allocation | 8,459 MiB | 8,641 MiB |
| Peak evicted Metal memory | 797 MiB | 392 MiB |
| Peak sampled process RSS | 4,331 MiB | 4,770 MiB |
| System swap, start to peak | 2,250 to 4,155 MiB | 2,357 to 4,461 MiB |
| Metal command errors | 0 | 0 |

Both prison captures at +210 game seconds show the full ponytail and shoulders. At the bank entrance in the +605 capture, some counter surfaces are dark in the trial and lit in the control. At +685 the counter is visible in both captures, and the hood and counter highlights still overexpose. The guard engaged at the flashback and recorded 220,859 cumulative candidate protections, including repeated protections of the same backing. The trial also overlapped background compilation shortly before the bank. One run per setting leaves normal variability unmeasured. Keep the guard opt-in.

#### Prison character check after shader preparation

Use `tools/macos/play-main-mac.sh` with the standard prepared cache, the recorded route and a copy of the starting profile. Keep the title's sharpening enabled and the native MetalFX output at 1080p. Compare the character's hair, neck and shoulder in the prison cell around +210 seconds after input initialization. For pipeline readiness, compare the log's `title pipelines to start early` and `still compiling after wait budget` lines over the same section of both runs.

A trial that omitted the composite's final color dither started with zero keys from earlier play and showed distorted hair and shoulder geometry at 2.3 FPS in the +210-second capture. The repeat restored the original composite and started with 2,332 keys from the trial. The hair and shoulder rendered at the same checkpoint, and the capture showed 12.1 FPS. They remained visible at the cell doorway in the +275-second capture at 14.2 FPS. The shader and cache history both changed, so the comparison leaves the cause of the bad draw open. The normal launch uses the original composite and the standard prepared cache.

### Compact read-only buffer views

Keep both runs at the 11,100 MiB soft target and enable `MIX_METAL_COMPACT_BUFFER_SRVS=1` in the trial. The switch reduces padding in large spanning raw and structured read-only views while preserving the declared descriptor range. The native Metal fixture wrote across the original mappings, checked the bytes in title memory, and verified span reuse and recreation after an unmap. The first compact allocation logged during play covered a 2,621,440-byte request in a 2,883,584-byte buffer. The original mapping covered 8,388,608 bytes.

Thirteen native memory fixtures passed with the switch enabled. The existing `a_physical_section_is_one_small_buffer_of_its_own` fixture failed with either switch setting because it expects a 4 MiB physical section and the current build uses 32 MiB.

Replay `vimac-rebuilt-memory-bank-compact-srv-motion-20261205-035635` averaged 10.51 FPS in the diner and 8.92 FPS at the prison cut. The guard's torso was visible at the A107 doorway, where the earlier adaptive replay had gaps during the same sequence at another camera angle. The trial sampled 12,242 MiB at peak and stopped at its first Metal out-of-memory error near +580 s at the bank entrance. The longest gameplay gap was 2,389 ms. Keep the change opt-in and match the scene position before comparing memory or visual quality.

A follow-up with the same settings and `MIX_METAL_LOW_MIP_POOL=1` finished 800 seconds at prison gate A106 with zero Metal command errors. It peaked at 11,748 MiB and had a 985 ms longest gameplay gap. Diner and prison-cut FPS were 5.11 and 6.90, with missing body parts visible at the prison gate. Keep the separate low-mip heaps disabled for the repeat. This run ended before the flashback, so its peak describes the opening and prison route only.

### GPU wired-memory limit and the flashback

Each bank replay with the default macOS GPU limit stopped at its first Metal out-of-memory error as the outdoor flashback loaded. At the failure, the bridge logged `device 12.0 GiB allocated of 11.8 GiB working set`. Under `MIX_METAL_TRACE_SPAN_CREATIONS=1`, 99% or more of owned Metal span bytes lie over pages whose wraps are still named (`owned_span_named_wrap_mib`). Metal counts those pages twice, about 1.1–1.9 GiB on this route. Only about 85 MiB of spans come from runs crossing a 32 MiB physical section (`section_boundary_only_span_mib`), so larger sections do not remove them.

The same 800-second replay was repeated with only the GPU limit raised, using `sudo sysctl iogpu.wired_limit_mb=13824`. The setting resets at reboot, and `sudo sysctl iogpu.wired_limit_mb=0` restores the default. Both runs used the 11,100 MiB soft target, compact buffer SRVs, single-pass buffer metadata and warm caches:

| M4, 16 GB | Default limit | 13,824 MiB limit |
| --- | ---: | ---: |
| First Metal OOM | +424 s, flashback entry | none in 800 s |
| Peak sampled Metal allocation | 12,284 MiB | 13,223 MiB |
| Longest gap after +70 s | 2,194 ms | 988 ms |
| Gaps of at least 999 ms | 4 | 0 |
| System swap, start to peak | 2,050 to 3,993 MiB | 1,880 to 3,314 MiB |
| Late prison FPS | 12.38 | 12.88 |
| Flashback FPS | 5.27 before the OOM | 5.62 while loading, 10.52 after |

The raised-limit run passed the prison office and reached a later boat flashback. The HUD reported about 15.5 GB of app memory. Faces in the office still showed stepped banding at the edges and overexposure. The default-limit failure remains open until span memory stops being counted twice. Use the raised limit only for comparison runs, and record it.

### Sparse title arena trial

An opt-in trial put one sparse Metal buffer behind each direct title reservation. It mapped the buffer's 64 KiB pages onto placement-heap sections as the title mapped them, so runs across sections needed no second no-copy buffer. Native fixtures passed with the switch on: a GPU write across two sections landed in both, typed views resolved to a section, unmapping released the pages, and the descriptor, list, memory and alias suites matched the results with the switch off. In the game, the title's two 16 GiB reservations exceed Metal's buffer limit and were split into 4 GiB arenas. With the arenas in the residency set, the first submissions failed with `residency set 43.1 GiB in 296 allocations`, because the set charges a sparse buffer its whole virtual length. Without them, shader reads through GPU addresses returned zeros and the opening showed only particles and lights. The trial was removed. The patch is kept locally. Sparse buffers cannot remove the double count on this route.

### GPU time per pipeline

Instruments does not attach its Metal layer to the x86-64 Wine process under Rosetta 2, so `tools/macos/profile/` records no title GPU work on this host. Set `MIX_METAL_PASS_TIMING=1` and `MIX_METAL_PROFILE_LABELS=1`. Every five seconds, the bridge prints `pass time/frame` and the top pipelines by GPU time. The `metal pipeline identity` lines map compute ids to shader hashes. In the opening replay, the totals were 48 ms per frame in the diner and 63–66 ms in the prison, matching `gpu_ms`. The costliest compute shader, `6d7fe7745ab9c6d8`, took up to 6.9 ms per frame. The 15 costliest pipelines covered only about 25 ms, so GPU time is spread over many passes. The opening averaged about 1,700 dispatches and 554 compute memory barriers per frame.

### Ray intersection branches on native Metal

Set `MIX_BVH_BRANCH_TYPES=1` to translate a ray intersection so each lane runs only the triangle or box calculation for its node type. Instance and procedural nodes take the existing miss result. The switch is off by default and uses separate shader cache keys.

With the native bridge configured, run `sh tools/macos/test-wine.sh -p mix_gpu --lib bvh_node_type_branches_match_the_cpu_reference_on_metal -- --nocapture`. Both translations matched the CPU reference bit for bit on 512 synthetic rays, covering all eight node types, both pointer widths, root descriptors and pointers read from root constants.

Prepare the caches separately for each arm. Compare the same visible route with `MIX_METAL_PASS_TIMING=1`, `MIX_METAL_PROFILE_LABELS=1` and `MIX_GPU_PASS_STATS=1` in both arms. Record the time attributed to `CS_RaytracingResolve`, overall frame pacing and matching lighting captures. The gameplay comparison is pending.

### Deferred compute barrier trial

A bridge-only trial emitted each compute barrier just before the next dispatch in the same encoder. It dropped barriers that an encoder closed first, because the encoder's fence already orders the following work. The Metal and list fixtures had the same results with the trial on and off. Two 250-second opening replays used the raised GPU limit and per-pass timing, starting from a fresh save:

| Opening, M4 | Control | Deferred barriers |
| --- | ---: | ---: |
| Compute barriers per frame | 555.6 | 514.6 |
| FPS +73–103 s | 13.56 | 14.04 |
| FPS +128–153 s | 13.35 | 13.44 |
| FPS +158–189 s | 10.31 | 10.12 |
| FPS +194–249 s | 13.22 | 13.23 |
| Longest gap after +70 s | 468 ms | 541 ms |
| Peak sampled Metal allocation | 11,188 MiB | 11,261 MiB |

Both runs recorded zero GPU errors and no out-of-memory error. The trial removed about 7% of barriers without a measurable change in FPS or GPU time, so it was not kept. Frame time is set by 50–75 ms of GPU shader work spread across many passes.

### larp's code patches and the DirectStorage store

Two pieces of larp (a GPL-3.0 Windows fork of VIctory, GIMZZY build) run on the Mac. The standard launcher turns both on when it can.

**Code patches** (`MIX_CODE_PATCHES=<file>`). larp swaps stretches of single programs' console code before translation, for wave64 code with no exact form on 32-lane waves. Examples are the water tile list's slot election, which drew black blocks in the water reflection, the waterline transmission programs, tiled local lights, the character cut-out shaders and the GPU heap defrag scan. The table holds the title's instruction words, so it never enters the repository. Write it once from your copy of the larp source:

```sh
python3 -I tools/macos/larp-code-patches.py <larp source folder> ~/Library/Caches/mixVI/larp/code-patches.txt
```

`play-main-mac.sh` passes the file when it exists. The translation cache keys on the table, so the first launch after a new table translates every shader again (about 5 minutes on M4). The prewarm log's `code patches N applied:` line names the programs that matched.

**DirectStorage store** (`MIX_DSTORAGE_STORE=<Windows path of a folder>`). Every finished read from a file is kept in the folder, in `data.bin` and `index.bin`. The same request later is served from the internal SSD instead of the game's archive on the external drive. `MIX_DSTORAGE_STORE_GB` caps it: 16 GB by default, and 32 GB from `play-main-mac.sh` when the disk has 40 GB free. The store stops adding entries at the cap, and a store found 95% full at a start begins again empty (there is no eviction of single entries). A replayed bank route with a 32 GB cap kept the 16.4 GB store, grew it to 20.6 GB and served 94% of requests from it. `MIX_DSTORAGE_STORE_KINDS=bcpack` keeps only BCPack requests, as larp does. `play-main-mac.sh` uses `~/Library/Caches/mixVI/dstorage-store` when that folder exists or the disk has 24 GB free. Set `MIX_DSTORAGE_STORE=` to turn it off. A `dstorage store (10 s)` line reports what it served and stored.

Measured on the 16 GB M4 bank route (420 s, Series S profile, raised wired limit):

| Bank route, M4 | Merged main | Patches + store, first run | Patches + store, warm store |
| --- | ---: | ---: | ---: |
| Requests served from the store | – | 62% (filling an empty store) | 96% (447,133) |
| Read stage, busy s per s | 8.47 | 7–8 (misses only) | 0.25 |
| FPS by window | 11.9 / 7.1 / 9.9 / 13.3 / 13.4 / 4.3 | 13.7 / 11.2 / 12.2 / 16.9 / 14.2 / 13.0 | 11.6 / 9.0 / 10.6 / 11.1 / 12.9 / 11.9 |
| Longest gap after +70 s | 688 ms | 497 ms | 774 ms |
| Peak sampled Metal allocation | 11,630 MiB | 11,866 MiB | 12,266 MiB |
| Peak swap | 2,335 MiB | 2,332 MiB | 2,284 MiB |

All three runs recorded zero GPU errors and no out-of-memory error. 19 of the 24 code patches applied on the route, and the same 195 programs were refused as without them. FPS stays GPU-bound and varies by run. The store removes the read bottleneck, and the first store run reached the prison scenes earlier on the timed route. One route fills about 14 GB of store.

### Shader converter without bounds checks or coherent views

`play-main-mac.sh` sets `MIX_METAL_IR_NO_BOUNDS=1` and `MIX_METAL_IR_NOT_COHERENT=1` (`tools/macos/metal-bridge.sh`). The converted libraries then skip resource bounds checks and globally coherent views, and they get a cache folder of their own. Set either to `0` to compare.

| Opening, 16 GB M4, 250 s | Default converter | Both options |
| --- | ---: | ---: |
| GPU ms per frame, +70–103 / +125–160 / +160–250 s | 47.8 / 68.2 / 62.4 | 48.9 / 69.9 / 50.8 |
| Frames | 3,608 | 3,862 |
| Longest gap after +70 s | 900 ms | 501 ms |
| Peak sampled Metal allocation | 12,002 MiB | 11,634 MiB |
| Peak swap | 2,249 MiB | 1,785 MiB |

An earlier pair measured 54.4 / 70.6 / 60.3 against 51.7 / 69.1 / 53.3 ms. With the options as defaults, the 420 s bank route drew 7,125 frames, against about 6,150 in the runs before. It recorded no GPU errors or out-of-memory error, a longest gap of 609 ms, a 11,459 MiB peak and a 1,647 MiB swap peak. Characters' broken clothing shows with and without the options.

### larp's streamed-texture system

`play-main-mac.sh` turns larp's streamed-texture system on whenever the table below exists (`MIX_LARP_MIPS=0` turns it off). It replaces the title's mip-streaming functions with larp's (`apps/mix/src/larp_mips_hooks.rs`, from larp's `apps/larp/src/mips.rs`). The title then hands out a handle where it kept a range of its memory for a texture's streamed levels. Each change of a handle's levels becomes a Metal texture of ours (`crates/mix_gpu/src/metal/larp_textures.rs`): new levels are detiled and uploaded at the next texture refresh, and kept levels are copied on the GPU from the texture shown before. larp's replacement of the stream pager is not ported, so the title keeps its own pager for other streamed memory.

The table of the replaced functions holds the title's own instructions, so it stays out of the repository. Write it once and build with it:

```sh
python3 -I tools/macos/larp-mips-table.py <larp source folder> ~/Library/Caches/mixVI/larp/mips-table.rs
export MIX_LARP_MIPS_TABLE=$HOME/Library/Caches/mixVI/larp/mips-table.rs   # at build time
MIX_LARP_MIPS=1 tools/macos/play-main-mac.sh <game executable>
```

`MIX_LARP_MIPS=verify` only compares the 25 functions and call sites with the executable. A `larp mips (5 s)` line reports handles, textures made and memory.

Bank route, 16 GB M4, 420 s, after the fixes below:

| | Main | `MIX_LARP_MIPS=1` |
| --- | ---: | ---: |
| FPS by window | 13.9–17.2 | 9.9–17.0 |
| Longest gap after +70 s | 609 ms | 538 ms |
| Peak sampled Metal allocation | 11,459 MiB | 11,709 MiB |
| Peak swap | 1,647 MiB | 2,548 MiB |
| mixVI texture copies / larp textures | 1,707 / 0 MiB | 37 / 1,711 MiB |
| Title sections mapped | 8,883 MiB | 9,656 MiB |

Neither run recorded GPU errors or an out-of-memory error. About 57,000 handles were handed out and 251,000 textures made. In the captures, characters' clothing showed no torn patches in the scenes reached. Texture memory moved from mixVI's copies to larp's textures, and the title's own memory did not shrink: that saving needs larp's stream pager too. Three earlier runs found and fixed out-of-memory failures: a texture per completed change in one refresh, a staging chunk per texture (26 GB for a burst of 8,700 loaded textures), and per-handle CPU staging kept for the handle's life (8.4 GB). It is on by default whenever the table is present.

### larp's stream pager

With larp's streamed-texture system on, `play-main-mac.sh` also replaces the title's streaming pager with larp's allocator (`crates/mix_gpu/src/larp_pager.rs`, `apps/mix/src/larp_pager_hooks.rs`) whenever its table exists. On the console the pager maps the whole stream pool, 63,632 pages or 3,977 MiB as a Series S, under its windows at the graphics init, so mixVI backed all of it with Metal heaps. larp's allocator publishes one arena of plain title memory as both windows instead. It commits pages only where it hands memory out, and texture levels take none of it because they live under handles. Each commit is wrapped for the GPU. A block given back has its wraps removed without a wait, and its pages are freed once the GPU work queued before that has finished. A hand-out of such pages takes them as they are. DirectStorage keeps the destinations of requests in flight, so a block a read still writes is not handed out again. Write the table once:

```sh
python3 -I tools/macos/larp-pager-table.py <larp source folder> ~/Library/Caches/mixVI/larp/pager-table.rs
```

Bank route, 16 GB M4, 420 s, with the texture system:

| | Main | larp pager + textures |
| --- | ---: | ---: |
| Peak sampled Metal allocation | 11,459 MiB | 8,374 MiB |
| Title sections mapped | 8,883 MiB | 1,908 MiB |
| Swap, start to peak | 876 to 1,647 MiB | 881 to 1,690 MiB |
| FPS by window | 13.9–17.2 | 9.8–15.7 |
| Longest gap after +70 s | 609 ms | 810 ms |

Neither run recorded GPU errors, an out-of-memory error or a hang, and the characters rendered whole. The first working run peaked at 7,152 MiB with a 976 MiB swap peak, but it unwrapped given-back pages with a wait for the GPU under the title's pager lock. A later run hung there until the title's watchdog ended it (+197 s). Keeping the pages committed instead let reused blocks show their old owner's bytes, so characters' meshes broke into shards. The deferred release above fixes both. One pager run showed a "COULDN'T AUTOSAVE" screen after reaching the beach. Later runs did not reach that point, so it is not settled whether main does the same there.

### larp's lights and shadows

larp marks 20 of the title's lighting and shadow programs whose console waves must be computed whole on a host of 32-lane waves (larp's `by_hash` `WHOLE`). One wave there is a tile or a probe, and each half-wave on its own computes half-tile results. Adding larp's 13 wave-wide and console-branches programs to `MIX_HALVES_WHOLE_WAVE_LDS` (not a default: see below), mixVI's list of programs whose whole-wave walk orders the wave's group memory. They are hair shadow masks, irradiance-cache shading and its secondary pass, world-space cluster lights, tiled local lights, the deferred sky-probe fallback, the particle light atlas, projected decal resolve, density readback gathering, shader-bin offsets, diffusion gathering and opaque tiling. larp's six lane-pairs programs, the tiled cascade-shadow passes, have their own form (next section).

Bank route, 16 GB M4, 420 s, with larp's texture system and pager:

| | Without the 13 | With them |
| --- | ---: | ---: |
| FPS by window | 14.3 / 11.5 / 13.3 / 15.7 / 11.9 / 9.8 | 13.8 / 11.1 / 13.5 / 18.1 / 12.7 / 8.7 |
| Peak sampled Metal allocation | 8,374 MiB | 8,202 MiB |
| Peak swap | 1,690 MiB | 1,433 MiB |
| Longest gap after +70 s | 810 ms | 720 ms |

In the same scenes, the couch room and the diner were lit where they had been dark: the room's indirect light and the diner's interior behind the waitress. Neither run recorded GPU errors or an out-of-memory error.

Watching the run live, the phone screen did not light up and characters' hair did not appear. So the 13 are off by default again while the programs that break hair and the phone are found. `CS_GenerateShadowMasks_HairOnly` (`0a5ecfee6b79e13b`) and the projected decal and light-atlas programs are the first suspects. To try the list, add the 13 hashes after the default ones in `MIX_HALVES_WHOLE_WAVE_LDS`.

### larp's lane pairs for tiled shadows

larp translates the six tiled cascade-shadow programs (`CS_ShadowRenderTiledCascades*` and `CS_ShadowRenderTiledMiscAlphaPPPC`, larp's `Rule::LanePairs`) as the console runs them, with every host thread carrying two console lanes. Each console wave is one 8 x 8 tile whose depth range and votes are wave-wide. Split into two 32-lane waves, each half gets its own. Paired, one 32-lane host wave holds the whole console wave, so nothing crosses between host waves. mixVI now has the same form: the structurizer keeps each branch on a lane mask as the wave's one decision (`structure::structure_wide`), the lowering lowers the program for 64-lane waves with those branches as wave votes, and larp's pass (`emit/bitcode/pairs.rs`) rewrites the module for 32-lane waves (`Shader::pair_lanes`). It is on by default for those six programs (`crates/mix_gpu/src/mac_switches.rs`). `MIX_LARP_LANE_PAIRS=0` turns it off. A program the pairing refuses keeps its other forms. `mix translate --cache` prints a `lane pairs` line naming each of the six as paired or refused, when the translation is fresh.

Fresh build, every cache made again (shaders, pipelines, textures), opening route from the arrest, 16 GB M4, 250 s, with larp's texture system, pager, rain fix and lane pairs, against the same route on main before them:

| | Main (before) | Fresh build with larp |
| --- | ---: | ---: |
| Peak sampled Metal allocation | 12,002 MiB | 6,595 MiB |
| Swap, start to peak | 736 to 2,249 MiB | 544 to 544 MiB |
| Peak process memory (RSS) | 7.2 GB | 3.5 GB |
| App memory in the overlay | 14.3 GB | 10.1 to 11.3 GB |
| FPS by window | 9.6 / 7.6 / 15.2 / 13.4 | 14.4 / 11.2 / 12.8 / 15.3 |
| Longest gap after +70 s | 900 ms | 548 ms |

All six programs paired, 25,694 programs translated (the 195 refused are containers without a program, as before) and 27,146 native Metal pipeline states resolved. Neither run recorded GPU errors, an out-of-memory error or a hang on this route. Characters' hair was present in every capture, from the car-stealing scene to the couch room. The phone scene was not on this route, so the phone screen is not confirmed yet.

The same build carries three fixes to the ported texture system. A slot whose handle has no texture yet is made again when the texture arrives. A released handle's texture stays in its slots until the title writes them again, as larp lets it linger: hair was gone for a moment at each hand-over before. Handle textures that the GPU draws into, such as the phone's screen, are made targets instead of being refused. And larp's pager calls off texture copy-backs into pages it gives back before freeing them, against one cause of the hang at +290 s seen earlier.

The pager can still hang. The same fresh build on the bank route, which also started at the arrest, ran cleanly to about +175 s (peak Metal 6,597 MiB, swap flat at 544 MiB, longest gap 289 ms) and then stopped making progress: DirectStorage served nothing more, and the title's watchdog ended it about 30 seconds later with its write to address 0. This intermittent hang with larp's pager is the main open problem.

### larp's rain height range

In rain the title draws a top-down depth map around the camera and turns it into the world heights that the fog march and the weathering read. The build reads the height range from the rain phase when the render thread records it, and by then the next tick may have written the next frame's range, so the ground fog jumps for a frame whenever the range changes. larp copies the range at the phase's prepare, where the view is copied, and points the build's two reads at the copy (`apps/mix/src/larp_rain_hooks.rs`). Its table holds the title's code, so write it once outside the checkout; `play-main-mac.sh` builds it in whenever it exists, and `MIX_LARP_RAIN=0` leaves the title's reads:

```sh
python3 -I tools/macos/larp-rain-table.py <larp source folder> ~/Library/Caches/mixVI/larp/rain-table.rs
```

The game prints `larp rain      on` at the start when the hooks are placed.

### Thread quality of service

`MIX_THREAD_QOS=1` asks macOS for a QoS class per thread (see [macOS notes](macos.md#thread-quality-of-service-mix_thread_qos-off)). Build the library once, then run the standard profile as usual:

```sh
sh tools/macos/thread-qos.sh target/metal tools/macos/gnullvm-cc.sh
```

The game prints `thread qos     on: ...` at the start. If the library is missing it prints `off`, or one `thread qos: ... did not load` warning, and nothing changes. **Not yet measured in a game run here; this is what such a run has to show.**

Two arms, three runs each, same route and settings, from the same warm cache, alternating: `MIX_THREAD_QOS=0` and `MIX_THREAD_QOS=1`.

- Frames: the median and the 5th-percentile frame time over the same elapsed window, from the `frame` field of the Metal frame summary, as [above](#check-and-report-the-result). A change under about 3 % is noise on this port.
- Where the threads actually ran, which the frame times alone cannot show:
  - `ps -M <pid> -o pid,tid,pri,state` twice a second during the run: a thread's `pri` follows its class, and the count of threads at each value shows whether the title's threads ask for the same class in both arms.
  - Cluster residency: `sudo powermetrics --samplers cpu_power -i 1000 -n 30`, reported as the P-cluster and E-cluster idle percentages. With the switch on and the shader translators at `UTILITY`, the E cluster should be busier while the P cluster's idle stays as low; on this Mac powermetrics needs a password.
  - The class a thread ended up with is only visible from inside the process. A run where the title set a thread's priority before the class was asked for logs one `thread qos: ... was refused` line naming the class, which is the `EPERM` in the Mac notes showing up.

The switch is expected to help most when the performance cores are contended (a world load, a first pass through an area, compiling while drawing) and to be invisible in a steady frame where nothing is compiling.

### Restart from the opening

The title autosaves during replays, so a later launch resumes mid-story. Move your own save folder, `drive_c/users/crossover/AppData/Local/mix/data/<title id>/saves` in the play prefix, aside once under a new name. Before each later opening comparison, remove only the `saves` folder the previous test run created.

## Check and report the result

- Record the commit from `git rev-parse HEAD` and whether the source contains local edits. Include the Mac chip, unified memory, macOS build, Toolkit version, title build, game drive, cache warm state and any launcher overrides.
- Check separately for `native Metal backend enabled`, the 1066×600 scene request with the render-scale patch applied, and `MetalFX spatial enabled` with a 1920×1080 output. The MetalFX HUD reports the size of the texture passed to MetalFX. It can show 1280×720 while the title uses 1066×600 scene buffers. Compare the shader cache directory between prewarm and play. Report the shader hits and misses plus the number of pipelines resolved and skipped. A previous M4 warmup resolved all 27,146 queued pipelines from 28,164 records. The remaining 1,018 records were skipped. Counts can change with the source and title.
- Count frames over the same elapsed-time window using the `frame` field of `metal frame summary`. To record long gaps, set `MIX_METAL_TRACE_PRESENT_MS=155` for both runs. Report the longest present interval, peak `device_mib`, GPU error count and separately sampled process RSS and system swap. `sysctl vm.swapusage` measures system swap. Keep the log on the same type of storage for both runs.
- Compare the phone, faces, clothing, cell wall and bunk, window exposure, and ceiling lighting at equivalent shots. The opening has reached the cell on M4, with intermittent missing assets and uneven lighting. The bank flashback can still exhaust Metal memory on the 16 GB machine. See the test history for individual runs.
- Share sanitized settings and numeric results. Keep game files, shader and archive caches, dumps, screenshots, local saves, full logs, and artwork outside Git.

## Upstream comparisons

- VODKA's detiling and decode work are relevant to texture delivery. MIXVI already parallelizes row-band detiling before Metal upload. Measure the DirectStorage inflate stage before trialling VODKA's libdeflate path. [Detiling changes](https://github.com/skuza-oss/vodka/commit/bcda79bda6e29e756bcb60dd17c4a03e30eb623a) · [Decoder changes](https://github.com/skuza-oss/vodka/commit/682324b983cb97ff99b9f62ac58497bcca8785d3)
- VODKA's refusal backoff targets repeated streamed-memory allocation failures. The visible and earlier bank routes had zero budget or room refusals in 136 samples each from +70 to +755 seconds. The visible run spent a median of 0.39 ms per frame in page commits and decommits, with a 5.80 ms peak before the transition. A page-retention experiment should account for the additional committed memory and compare both that transition and system swap. [Refusal backoff](https://github.com/skuza-oss/vodka/commit/bcda79bda6e29e756bcb60dd17c4a03e30eb623a) · [Arena retention](https://github.com/skuza-oss/vodka/commit/682324b983cb97ff99b9f62ac58497bcca8785d3)
- macbox-gdk and WinMac both tested separate Metal archive shards for compute, vertex rendering, mesh rendering, and geometry emulation. Compare binary hits by pipeline kind after a fresh process opens the prepared archive. Count late draws in the same gameplay window. [macbox-gdk archive PR](https://github.com/srt54558/macbox-gdk/pull/82) · [WinMac archive PR](https://github.com/sahib453/WinMac/pull/2)
- macbox-gdk's GPU detiler has a bit-for-bit check for textures spread across 64 KiB wraps. In the visible M4 bank run, three consecutive samples showed 7.4–15.0 ms waiting for texture uploads and 0.08–0.72 ms in CPU detiling. Compare the upload planning, staging, and larp timings separately before attributing the wait to the detiler. [GPU detiling PR](https://github.com/srt54558/macbox-gdk/pull/86)
- macbox-gdk's lazy-wrap release fix addresses stale allocations after a whole reservation is freed. MIXVI already walks the whole reservation in its default split-wrap configuration. Reproduce a leftover wrap or rising Metal allocation before changing the residency layout. [Upstream release fix](https://github.com/srt54558/macbox-gdk/commit/87f470d834cde4136cdea0a246186107c0f4c4e6)
- WinMac's batched shadow refresh is a candidate when profiling shows repeated CPU reads of typed-view shadows. MIXVI already excludes the Apple 9 converter flag associated with flat colours. Its ambient estimate checks for invalid lighting history and compiles with fast math disabled. [Typed shadow batching](https://github.com/sahib453/WinMac/commit/03ecabaf0751d4d46c307fa0b0192bfb870473a0) · [Apple 9 lighting fix](https://github.com/sahib453/WinMac/commit/e9291b1e23a7e026e31721eb0598d41475c24aac)
- WinMac and macbox-gdk clear padding from the keys for inline placed views to stop duplicate shapes from growing the process heap. MIXVI carries the same code behind `MIX_VIEW_SHAPE_PADDING`. Compare `0` and `1` with `MIX_VIEW_INLINE=all`, identical saves and inputs, and validated caches before both launches. Record `placed_shapes` from `metal frame summary` alongside process RSS, system swap, frame time, present gaps and matching scene captures. [WinMac shape fix](https://github.com/sahib453/WinMac/commit/e405bf250e) · [macbox-gdk memory changes](https://github.com/srt54558/macbox-gdk/commit/8747af9d8a)

## Clean rebuild of 10 December 2026

Apple M4 with 16 GB, macOS 26.7.3, Game Porting Toolkit 4.0 beta 3. Wine, the x86-64 Mix runtime, both bridges and the native launcher built from source. The workspace suite reported 1,841 passed and 32 ignored. The Metal filter reported 176 passing entries, including three fixtures skipped under the default switches. Separate runs exercised those three fixtures with their required switches.

A cold pass translated 25,694 containers with zero cache hits and reported 195 refusals. The initial cold archive run stopped after 1,513 of 27,146 queued pipelines had resolved. A separate launch used the freshly translated shaders with the previous local archive. The runtime reported a 1066×600 scene and confirmed spatial MetalFX at 1920×1080.

With the previous archive, the visible test reached the opening dialogue with subtitles over a black scene. Fourteen five-second samples ran at 1.7 median FPS and spent a median 2,451 ms per window waiting on pipelines. The log reported 1,691 distinct unavailable pipeline keys. We closed that run and resumed the cold compile in its own cache.

The resumed pass resolved all 27,146 queued Metal pipelines. The pack contains 28,164 records. The prebuilder skipped 1,018 it could not reconstruct from its inputs, mostly rasteriser states. The launcher then completed a second full validation pass in 29.5 seconds, saved a receipt covering 77 archive shards, and reused that receipt before opening the title.

A later native scan matched depth-stencil states for 13 more records and blend states for three more, using the pack's original state hashes. The next prelaunch pass resolved all 27,162 queued Metal pipelines in 29.9 seconds. It reused 25,889 cached shader containers and skipped 1,002 pipeline records. The 851 graphics records with missing rasteriser states share five unresolved state hashes.

The launcher now passes the title executable along with the shader archive. Three program IDs found only in the executable supplied the shaders for 15 more pipeline records. That prebuild resolved 27,177 pipelines. It skipped 851 records with unnamed rasterizer states, 126 with unnamed depth-stencil states, eight with missing shader containers, and two with unsupported shader stages. Changing the title executable invalidates the preparation receipt so the new build's embedded shaders are checked before launch.

### Shadow rasterizer coverage

A visible prison replay supplied the depth-bias clamp and slope combinations for the five unnamed rasterizer states. The prebuilder tries those scaled combinations and accepts a candidate only when its complete compact state hashes to the pack's requested state. On the base M4, prelaunch preparation resolved all 28,028 queued records in 31.6 seconds. The 136 skipped records comprised 126 unnamed depth-stencil states, eight missing shaders and two unsupported shader stages. The archive logged 12,675 hits, 15,353 misses and 14,155 additions skipped while the write queue was full.

The next pass tried depth flags on the candidates decoded from the pack's register images, accepting only exact state hashes. It recovered five depth-stencil states and resolved 118 more records. Of the 28,164 pack records, 18 remain skipped. Eight have unnamed depth-stencil states, eight have missing shader containers, and two use unsupported stages.

A follow-up checked stencil masks and face operations that can survive in the stored state after the hardware ignores them. It named the depth-stencil state for seven more records. Preparation resolved five of those and found unnamed blend states for the other two. The M4 resolved all 28,151 queued records in 40.3 seconds. The 13 skipped records comprised one unnamed depth-stencil state, two unnamed blend states, eight missing shader containers and two unsupported stages.

The next preparation resolved all 28,158 queued pipelines in 106.8 seconds. Matching the compact state hashes recovered both disabled blend states and the last stencil state. The recovered stencil pipeline's key matches a pipeline exercised in the visible prison replay. The executable already contained the shaders for four other graphics records. Reading their uncompressed FSSM entries in XDAT recovered those records using the same native translator as the compressed entries.

The separate fresh shader pass translated 25,709 containers and retained 195 refusals, the same refusal count as the earlier clean rebuild. The final pipeline validation used those freshly translated shaders with the existing content-keyed Metal archives. The six unresolved records comprise four compute programs without matching input containers and two graphics pipelines with vertex-fetch helpers whose vertex and pixel containers are also missing from the indexed inputs.

Set `MIX_PREBUILD_PACK_COMPUTE=1` to prepare three more compute pipelines from the pack's own native instructions, register state and FSPX metadata. The Metal archive test recorded three hits and zero misses when the same programs were supplied in different DXBC containers. The switch requires no additional shader files. The fourth compute program uses a wave halt, which MIXVI leaves unresolved. The two graphics pipelines still need their vertex and pixel containers.

The validated launch rendered the opening arrest scene with faces, hair, clothes, street lighting and subtitles visible in a local capture. Ten five-second windows from +65 to +115 seconds after input initialization ran at 13.5 median FPS (10.3–22.3 FPS), with a median 0.25 ms of pipeline waits per window and 6,786 MiB peak Metal allocation. The logs reported 42 distinct unavailable keys after that sample. The runs reached the opening at different wall times.

The same launch reached the playable prison corridor with character hair, clothing, bars and lighting visible. In the ten five-second windows following that capture, performance ranged from 10.2 to 14.4 FPS with 68.4–75.2 ms of GPU time per frame. Pipeline waits and Metal command errors stayed at zero throughout those windows. Sustained 20–30 FPS and texture consistency along the rest of the route remain to be verified.

### Instrumented opening and prison replay

For a repeatable run, copy your existing local settings and saves into an isolated `MIX_DATA_DIR` for each arm. The fresh profiles in this test stopped at the first-launch legal screens. Their readings were excluded from gameplay comparisons. The copied profile reached the opening dialogue, diner and prison cell in a 400-second run, with the normal shader and pipeline preparation gate enabled.

From +70 to +290 seconds after input initialization, the run averaged 11.94 FPS with a median of 12.80 FPS. The median of the five-second windows' 95th-percentile present intervals was 94.3 ms, and the longest gap was 919.1 ms. Peak sampled Metal allocation was 7,725 MiB. The process RSS peaked at 3,395 MiB, system swap rose from 1,980 to 3,526 MiB, and the log recorded zero Metal command errors.

With per-program timings on, reflection resolve was the most expensive named program family in much of the opening. Its estimated GPU time peaked at 17.75 ms per frame. The DirectStorage workers averaged 36.04 ms per file read and 0.80 ms per inflate request. These figures point to testing read concurrency before adopting a new decompressor. Native Metal telemetry counted up to 183,148 retained placed-view shapes with padding normalization off. The paired run compares the shape count, memory use, frame pacing and scene captures with normalization on.

The bridge now counts each submission once under the lock used by the `stats/frame` reporter. Earlier bridge logs counted several command totals twice, including command buffers, dispatches and barriers. Compare GPU times and present intervals directly across those builds. Use the corrected bridge for command-count comparisons.

### Placed-view metadata on the 16 GB M4

The paired replay used `8f0ca113`, identical isolated profile copies, the same timed controls, and the default inline buffer-copy optimization. Both arms passed prewarm and ended at the 435-second bound. The frame-rate window starts at +145 seconds after input initialization to exclude an offline shader scan that overlapped the earlier control segment.

| Measurement | Padding kept | Padding cleared |
| --- | ---: | ---: |
| Peak retained placed-view shapes | 292,980 | 27,146 |
| Median FPS, +145–350 s | 16.43 | 15.64 |
| Average FPS, +145–350 s | 16.03 | 15.33 |
| Longest present gap, +145–350 s | 261.4 ms | 267.4 ms |
| Peak sampled Metal allocation | 8,013 MiB | 8,021 MiB |
| Peak sampled process RSS | 3,712 MiB | 4,202 MiB |
| System swap, start to peak | 1,812 to 4,133 MiB | 2,180 to 3,345 MiB |
| Metal command errors | 0 | 0 |

Both arms reached the prison cell with the character's hair and clothing visible. The camera angles and dialogue timing differed, so the captures establish scene coverage. Clearing padding reduced the retained shape count by about 91%. The observed process RSS and Metal allocation were higher in that arm. Leave `MIX_VIEW_SHAPE_PADDING=1` as an opt-in pending a longer matched route.

### Narrow indirect clamp barriers

On the base M4, two 335-second runs of `76be3c41` used the same isolated profile copies, input timings, graphics settings, and prelaunch gate. The trial used `MIX_METAL_NARROW_CLAMP_BARRIER=1`. The following measurements cover +145–255 seconds after input initialization, except peak Metal allocation and command errors, which cover the full runs.

| Measurement | Full barrier scope | Buffer-only clamp barrier |
| --- | ---: | ---: |
| Average FPS | 15.03 | 16.26 |
| Median FPS | 14.71 | 15.69 |
| Median GPU time per frame | 67.8 ms | 63.0 ms |
| Median CPU encode time per frame | 15.1 ms | 12.4 ms |
| Longest present gap | 418.0 ms | 205.1 ms |
| Peak sampled Metal allocation | 7,982 MiB | 8,115 MiB |
| Metal command errors | 0 | 0 |

Both runs reached the prison cell with the character, clothing, furnishings and window lighting visible. The timed inputs produced different camera positions and the cutscenes advanced at different rates. Leave the trial opt-in until the gain is repeated with matching scene positions and several alternating runs.

The visible repeat on `da3e6ad5` used four 335-second runs in A/B/A/B order, with 1080p spatial MetalFX, the same recorded inputs and separate copies of the same save. The capture frame numbers bound the +180 to +240 game-second window. The table uses only the timing reports wholly inside that window. Memory peaks cover the entire run.

| Measurement | Default A1 | Buffer-only B1 | Default A2 | Buffer-only B2 |
| --- | ---: | ---: | ---: | ---: |
| Median FPS | 13.97 | 12.74 | 13.72 | 14.37 |
| Median p95 present interval | 82.9 ms | 92.5 ms | 81.8 ms | 79.9 ms |
| Longest present gap | 147.2 ms | 245.6 ms | 180.3 ms | 145.6 ms |
| Median GPU busy time per frame | 71.6 ms | 77.8 ms | 71.8 ms | 69.2 ms |
| Median CPU encode time per frame | 15.4 ms | 17.2 ms | 15.9 ms | 15.5 ms |
| Peak Metal allocation | 8,240 MiB | 8,076 MiB | 8,205 MiB | 8,053 MiB |
| Peak system swap | 3,592 MiB | 4,320 MiB | 3,566 MiB | 4,318 MiB |
| Metal command errors | 0 | 0 | 0 | 0 |

The buffer-only trial was slower in the first pair and faster in the second. The regular wall-clock benchmark also showed a 2.5% difference within the controls' 3.5% spread. Keep the default clamp barrier. At the +210-second close-up, B2 showed a shorter ponytail and about 103 MiB reported evicted. The controls showed a full ponytail and zero reported evictions at that checkpoint. Test the existing named-buffer residency guard in its own comparison to isolate that difference.

### Direct dispatch argument barrier

`MIX_METAL_NARROW_DIRECT_BARRIER=1` is a separate opt-in. It scopes the barrier before a single direct indirect compute dispatch to buffers. The dispatch reads its arguments from title memory. Explicit barriers and the counted or multi-record clamp path retain their existing scopes. Keep `MIX_METAL_NARROW_CLAMP_BARRIER=0` when comparing this switch.

The native Metal producer fixture passed with either setting. It writes an argument record on the GPU, then reads it from a direct indirect dispatch in the same encoder. Gameplay performance and scene fidelity still need a paired comparison.
