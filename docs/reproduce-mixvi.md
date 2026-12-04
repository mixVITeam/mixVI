# Reproduce MIXVI on Apple Silicon

Use the private MIXVI repository's `main` branch and the launcher in that checkout. This is the profile used for the M4 Series S tests. It runs the x86-64 game and CrossOver Wine under Rosetta 2 and submits graphics through MIXVI's Metal bridge. The title uses a 1280×720 output and UI setting, a 1066×600 internal scene, and 1920×1080 spatial MetalFX. The profile keeps the original ray settings.

## Set up once

1. Use Apple Silicon with macOS 15 or newer, [Homebrew](https://brew.sh), Xcode command-line tools and Rosetta 2. Allow at least 15 GiB for the first build, plus space for local shader caches and swap. The game takes separate space outside the checkout.
2. Download Apple's Game Porting Toolkit DMG from [Apple Developer](https://developer.apple.com/download/all/?q=game%20porting%20toolkit). Leave it in Downloads, or set `GPTK_DMG` to its absolute path. Record the version for your report. Setup installs the toolkit files that supply the Metal IR Converter and build helper.
3. Copy the clone URL from the private repository's Code menu. In a native Terminal session, build Wine, the Windows runtime and both halves of the native Metal bridge.

   ```sh
   repo_url="PASTE_PRIVATE_REPO_CLONE_URL_HERE"
   git clone --branch main "$repo_url" MIXVI
   cd MIXVI
   ./setup.sh
   sh tools/macos/metal-bridge.sh target/metal tools/macos/gnullvm-cc.sh
   file target/wine-cx/bin/wine target/metal/x86_64-unix/victory_metal.so \
     target/metal/x86_64-windows/victory_metal.dll
   ```

   Expect an x86-64 Wine host, an x86-64 Mach-O Metal library and an x86-64 Windows DLL. Rebuild the bridge after pulling changes to its source. Use the Wine build and bridge from the same checkout for both preparation and play.
4. Use your own matching Series S title files. Keep the original archive layout. The commands below expect `game_scarlett_master.exe` and `shaders.rpf` in that directory. Substitute your actual absolute path.

## Run the standard profile

Run these commands from the repo root in a fresh shell. Older exported `VICTORY_*` values take precedence over launcher defaults.

```sh
game_dir="/Volumes/YourDrive/YourGameFolder"
export VICTORY_GAME_DIR="Z:$game_dir"
export VICTORY_MIXVI_PROFILE=1
export VICTORY_DIAGNOSTICS=1
export VICTORY_METAL_HUD=1

tools/macos/victory.sh config

mkdir -p "$HOME/Library/Logs/MIXVI"
run_log="$HOME/Library/Logs/MIXVI/opening-$(date +%Y%m%d-%H%M%S).log"
tools/macos/play-main-mac.sh "$game_dir/game_scarlett_master.exe" \
  --console series-s 2>&1 | tee "$run_log"
```

The first launch opens a prewarm window and prepares the shader cache and native Metal pipeline archive before play. The terminal prints the preparation log path. A second launch with the same executable, bridge, converter, profile and Wine prefix should report reuse of the prepared caches. After a build or profile change, let the preparation finish again. The normal launcher uses `target/wineprefix-play` and the Metal cache under `~/Library/Caches/MIXVI/Radicle` by default.

The game opens in macOS fullscreen through Launch Services. Check the Metal HUD for Game Mode and leave the game in the foreground for measurements. If the app stops before printing a runtime log, check for a macOS file-access dialog for MIXVI. For a deliberately windowed comparison, set `VICTORY_GAME_MODE=0` for every run in that comparison and record it. For manual controller testing, set `VICTORY_KEYS=` to disable scheduled Enter presses and leave `VICTORY_HOST_PADS` at its profile default.

The approximate opening reference is the diner dialogue and phone close-up, the prison title, then the first controllable cell view facing the window. Start from the same story state and compare the same shot when a transition loads at a different wall-clock time.

### Optional larger texture cache

On Macs with at least 20 GB and under 32 GB of unified memory, set `VICTORY_METAL_LARGE_TEXTURE_CACHE=1` before running `tools/macos/play-main-mac.sh` to use a 5,120 MiB texture-copy cache and give speculative full-resolution copies 75% of that cache. Leave the switch unset for the standard profile. On other memory sizes the switch has no effect. Explicit `VICTORY_METAL_TEXTURE_CACHE_MB` and `VICTORY_METAL_TEXTURE_FULL_PCT` values take precedence.

## Repeat a bounded opening test

For an automatic menu entry, launch with `VICTORY_KEYS=menu:Enter:4`, `VICTORY_HOST_PADS=0` and `VICTORY_PAD_REARM=0`. Apply these settings before the first warm launch and keep them for the measured repeat. Begin the timer at `gameinput: GameInputCreate` in the runtime log. Compare +70–103 s in the diner and +125–155 s around the prison cut, and close the test at +165 s. Record the scenes actually reached. End the run at the first Metal out-of-memory error.

The local storage and memory comparisons optionally use these same overrides for both runs of a pair:

```sh
export VICTORY_DSTORAGE_WORKERS=10
export VICTORY_METAL_WRAP_IDLE_FRAMES=32
export VICTORY_METAL_ROOT_SECTION_SPANS=1
export VICTORY_METAL_TRIM_IDLE_ROOT_SPANS=1
export VICTORY_METAL_SERIALIZE_SPAN_CREATION=1
export VICTORY_METAL_LOW_MIP_POOL=1
export VICTORY_METAL_PPPC_WAVE64=1
export VICTORY_METAL_PPPC_SCALAR_ORIGINS=0
```

Use the base profile first. Add the overrides before warming both runs only when comparing against a log that uses them. Some local tests also read an SSD mirror or a range cache built from completed reads of the same title. Record the drive and cache state in your results. See the [local range-cache recipe](../CONTINUE-WITH-AI.md#ssd-cache-for-observed-archive-reads) if testing that path.

## Check and report the result

- Record the commit from `git rev-parse HEAD` and whether the source contains local edits. Include the Mac chip, unified memory, macOS build, Toolkit version, title build, game drive, cache warm state and any launcher overrides.
- Check separately for `native Metal backend enabled`, the 1066×600 scene request with the render-scale patch applied, and `MetalFX spatial enabled` with a 1920×1080 output. The first MetalFX frame can use a 1280×720 input during startup. Compare the shader cache directory between prewarm and play. Report the shader hits and misses plus the number of pipelines resolved and skipped. A previous M4 warmup resolved all 27,146 queued pipelines from 28,164 records. The remaining 1,018 records were skipped. Counts can change with the source and title.
- Count frames over the same elapsed-time window using the `frame` field of `metal frame summary`. To record long gaps, set `VICTORY_METAL_TRACE_PRESENT_MS=155` for both runs. Report the longest present interval, peak `device_mib`, GPU error count and separately sampled process RSS and system swap. `sysctl vm.swapusage` measures system swap. Keep the log on the same type of storage for both runs.
- Compare the phone, faces, clothing, cell wall and bunk, window exposure, and ceiling lighting at equivalent shots. The opening has reached the cell on M4, with intermittent missing assets and uneven lighting. The bank flashback can still exhaust Metal memory on the 16 GB machine. See the [test history](../CONTINUE-WITH-AI.md) for individual runs.
- Share sanitized settings and numeric results. Keep game files, shader and archive caches, dumps, screenshots, local saves, full logs, and artwork outside Git.
