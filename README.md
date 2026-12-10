# mixVI

mixVI runs the Xbox Series build of the title on Apple Silicon Macs. Its Mix runtime is based on [VIctory](https://github.com/Marvisak/VIctory). The game's x86-64 executable runs under CrossOver Wine and Rosetta 2, and its graphics go straight to Metal through mixVI's bridge, with MetalFX upscaling.

This build replaces large parts of mixVI's own streaming, memory and shader code with code ported from **larp**, a Windows fork of VIctory, in the GIMZZY build of 5 December 2026. larp fixes texture streaming, lighting and shadows on PC. mixVI brings those fixes to the Mac's unified memory.

The checkout contains the runtime source, build scripts and launcher. A fresh setup installs the build dependencies and builds Wine from source. You supply the title files and Apple's Game Porting Toolkit locally.

## Performance on the base M4

The 10 December clean rebuild passed the native Metal tests and rendered the opening arrest scene through MetalFX at 1080p. The opening sample ran at 13.5 median FPS, below the 20–30 FPS target. The prelaunch pass using the shader archive and the title executable resolved 27,177 of 28,164 pipeline records. [Rebuild results](docs/reproduce-mixvi.md#clean-rebuild-of-10-december-2026)

The Metal prebuild resolves 28,158 of 28,164 pipeline records by default and 28,161 with `MIX_PREBUILD_PACK_COMPUTE=1`. All render-state descriptions now resolve, and support for uncompressed native shader metadata recovered four graphics records. The prison replay with the prepared cache restored the character's hair and shoulders at the checkpoint. [Preparation results](docs/reproduce-mixvi.md#shadow-rasterizer-coverage) · [Prison replay](docs/reproduce-mixvi.md#prison-character-check-after-shader-preparation)

The recorded bank replay reached the teller and returned to the prison office with zero Metal command errors. A matched follow-up at the teller ran at 10.4 median FPS with severe overexposure. The residency trial recorded fewer evictions and longer stalls, so it remains opt-in. [Bank residency comparison](docs/reproduce-mixvi.md#live-view-heap-residency-comparison)

The latest visible bank replay reached the teller with zero Metal command errors. It measured 11.04 median FPS from the prison office to the bank. In the prison cell and corridor, the updated shaders showed more detail in shadow and ran at 7.39 median FPS. The same runtime with the original shader list reached 13.22 FPS. Dark dayroom faces and clipped bank highlights are still visible in the native Metal lighting output. [Lighting replay](docs/reproduce-mixvi.md#lighting-replay-after-the-five-shader-updates)

The texture streamer releases CPU-side staging bytes when it skips a change permanently. Uploads deferred by the frame budget keep their bytes for the next drain. The mip extent trial reduced replacement textures and peak CPU staging. Median FPS fell from 14.18 to 13.68 from the prison cell to the corridor, and the longest gap grew from 169 to 286 ms. The switch remains opt-in. [Texture streaming verification](docs/reproduce-mixvi.md#check-texture-staging-memory) · [Visible comparison](docs/reproduce-mixvi.md#streamed-mip-extent-comparison)

An opt-in ray intersection change skips unused calculations and matched every result in the native Metal test. Gameplay verification is pending. [Ray intersection verification](docs/reproduce-mixvi.md#ray-intersection-branches-on-native-metal)

The target is 20–30 rendered FPS with consistent textures and frame pacing on a 16 GB M4. The 7 December opening replay reached 27.2 median FPS and 22.3 low-5% FPS after removing Rosetta's per-instruction exceptions from the hot clear loops. That replay covers the opening only. [Replay notes](WHATS-NEW.md#the-exception-load-7-december-2026)

### Streaming baseline (6 December 2026)

Measured on a 16 GB M4 with a build made from scratch (every shader, pipeline and texture cache rebuilt), over the 250-second opening route from the arrest, against the same route before the larp port:

| | Before | This build |
| --- | ---: | ---: |
| Peak Metal allocation | 12,002 MiB | 6,595 MiB |
| Swap, start to peak | 736 to 2,249 MiB | 544 to 544 MiB |
| App memory | 14.3 GB | 10.1 to 11.3 GB |
| FPS | 7.6 to 15.2 | 11.2 to 15.3 |
| Longest frame gap | 900 ms | 548 ms |

Neither run had a GPU error or an out-of-memory error. Characters' hair rendered in every capture, including the car-stealing scene where it used to vanish.

Open problems:

- **The game can hang with larp's stream pager.** One bank-route run stopped making progress at about +175 s, and the game's own watchdog ended it.
- **The phone screen is not confirmed yet.** Neither test route reached the phone scene with this build.
- **The render limit varies by scene.** This older opening replay reached about 11 to 15 FPS. The later exception fix improved its measured opening route.
- **larp's hardware ray tracing is not ported.** mixVI keeps its own BVH path.
- **larp's 13 lighting programs are off by default.** An earlier build with them lit dark rooms but lost hair and the phone screen. See [the notes](docs/reproduce-mixvi.md#larps-lights-and-shadows).

## What larp brings

Each piece below is on by default. The ones whose tables hold the game's code are built in only when their table exists, as described under "Set up".

| Piece | What it does |
| --- | --- |
| Streamed textures | The game hands out handles in place of memory for its streamed texture levels, and the levels live in Metal textures. |
| Stream pager | larp's allocator replaces the game's stream pager. The 4 GB stream pool is no longer mapped whole, so the game's own mapped memory fell from 8,883 to 1,908 MiB on the bank route. |
| Code patches | Per-program fixes to the game's shader code: the water reflection's tile list, the waterline, tiled local lights, character cut-out shaders and the heap defrag scan. |
| Lane pairs | The six tiled cascade-shadow programs run as the console runs them. Each Mac thread carries two console lanes, so a 32-lane Mac wave holds a whole 64-lane console wave. |
| Rain height range | The rain height map reads the height range its depth was drawn with, so the ground fog no longer jumps for a frame. |
| DirectStorage store | Finished reads are kept on the internal SSD and served from there the next time. |

mixVI's own fixes to the texture system keep a handle's texture in place until a newer one replaces it, which is what brought hair back. They also let the game render into handle textures such as the phone's screen. [docs/reproduce-mixvi.md](docs/reproduce-mixvi.md) has every piece with its measurements.

## Requirements

- An Apple Silicon Mac with 16 GB of memory or more, on macOS 15 or newer.
- [Homebrew](https://brew.sh), the Xcode command-line tools and Rosetta 2.
- Apple's [Game Porting Toolkit](https://developer.apple.com/download/all/?q=game%20porting%20toolkit). Leave the DMG in Downloads or set `GPTK_REDIST_LIB` to the `redist/lib` directory from a local copy of the toolkit. Setup uses its Metal shader converter and build helper.
- About 15 GB for the build, plus room for the shader caches. The game itself is separate.
- Your own copy of the Xbox Series build, version 1.0.2.1, with its archive layout kept as it is.

## Set up

1. Build Wine, the runtime and both halves of the Metal bridge:

   ```sh
   ./setup.sh
   ```

2. To match a measurement that used larp's local tables, generate them from a compatible source tree you have locally. The launcher can also run with its built-in paths when these tables are absent. Keep generated tables at `~/Library/Caches/mixVI/larp/`.

   ```sh
   larp_src="/path/to/gimzzy-larp-src"
   tables="$HOME/Library/Caches/mixVI/larp"
   mkdir -p "$tables"
   python3 -I tools/macos/larp-code-patches.py "$larp_src" "$tables/code-patches.txt"
   python3 -I tools/macos/larp-mips-table.py "$larp_src" "$tables/mips-table.rs"
   python3 -I tools/macos/larp-pager-table.py "$larp_src" "$tables/pager-table.rs"
   python3 -I tools/macos/larp-rain-table.py "$larp_src" "$tables/rain-table.rs"
   ```

   The launcher finds them there and builds them in.

## Play

### macOS Launcher

The repository includes a native SwiftUI launcher (`tools/macos/launcher/`) with presets for Apple Silicon Macs, MetalFX resolution/sharpening sliders, a Controls & Live Controller Tester view, integrated shader prewarm progress, and run history. Build and open it with:

```sh
sh tools/macos/launcher.sh
```

### Command line

Use `MIX_*` for runtime switches, `tools/macos/mix.sh` for the command-line launcher, and `mix.toml` for local configuration. An existing `victory.toml` is read when `mix.toml` is absent.

```sh
game_dir="/Volumes/YourDrive/YourGameFolder"
export MIX_GAME_DIR="Z:$game_dir"
export MIX_MIXVI_PROFILE=1
tools/macos/play-main-mac.sh "$game_dir/game_scarlett_master.exe" --console series-s
```

The standard launcher checks the bundled Metal bridge and rebuilds it when its sources or outputs have changed. The first launch shows shader translation and pipeline build progress. An earlier cold build took about 11 minutes on an M4. Later launches can reuse the prepared caches. When the optional local larp tables are available, the log reports the texture and rain hooks and the applied code patches.

To rebuild every shader and pipeline from scratch, set `MIX_PREWARM_REBUILD=1`. Each larp piece can be turned off for a comparison: `MIX_LARP_MIPS=0`, `MIX_LARP_LANE_PAIRS=0`, `MIX_LARP_RAIN=0`. [docs/macos.md](docs/macos.md) lists every switch.

If the frame rate drops when the game window is hidden or covered, check that the log shows `App Nap held off (on)`: the mixVI profile sets `MIX_METAL_NO_APP_NAP=1`, which applies only to the game process. [App Nap setup and measurements](docs/macos.md#app-nap).

## Documentation

- [docs/reproduce-mixvi.md](docs/reproduce-mixvi.md): set-up, test routes, and every change with its measurements.
- [WHATS-NEW.md](WHATS-NEW.md): the latest changes.
- [docs/macos.md](docs/macos.md): every Mac problem and fix, and every switch.
- [docs/architecture.md](docs/architecture.md): how Mix works.
- [DEVELOPING.md](DEVELOPING.md): how changes are made and measured. AI coding tools start from [AGENTS.md](AGENTS.md).
- [docs/asset-policy.md](docs/asset-policy.md): nothing from the game may be committed.

## Credits and licence

See the [project credits](CREDITS.md) and the [GPL-3.0 licence](LICENSE).
