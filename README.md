# mixVI

mixVI runs the Xbox Series build of the title on Apple Silicon Macs. The game's x86-64 executable runs under CrossOver Wine and Rosetta 2, and its graphics go straight to Metal through mixVI's bridge, with MetalFX upscaling.

This build replaces large parts of mixVI's own streaming, memory and shader code with code ported from the 5 December 2026 GIMZZY build of **larp** for Windows. larp fixes texture streaming, lighting and shadows on PC. mixVI brings those fixes to the Mac's unified memory.

The checkout contains the runtime source and build scripts; the launcher is in [mixVITeam/mixLauncher](https://github.com/mixVITeam/mixLauncher). A fresh setup installs the build dependencies and builds Wine from source. No game files are included; you must supply your own legally obtained copy of the title and Apple's Game Porting Toolkit locally.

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
- Your own legally obtained copy of the Xbox Series build, version 1.0.2.1, with its archive layout kept as it is.

## Set up

1. Build Wine, the runtime and both halves of the Metal bridge:

   ```sh
   ./setup.sh
   ```

2. Select your game executable in the launcher. For the supported Xbox Series 1.0.2.1 build, MIXVI checks the executable hash and generates the larp mip-streaming, pager, and rain tables in `~/Library/Caches/mixVI/larp/`. Existing manual tables take precedence. If you want the optional shader code patches, use **Import from larp source** in Builds or run `tools/macos/larp-code-patches.py` against a compatible local source tree.

## Play

### macOS Launcher

The native SwiftUI launcher, with presets for Apple Silicon Macs, MetalFX resolution/sharpening sliders, a Controls & Live Controller Tester view, integrated shader prewarm progress, and run history, lives in its own repository, [mixVITeam/mixLauncher](https://github.com/mixVITeam/mixLauncher). Clone it next to this checkout, then build and open it with:

```sh
git clone https://github.com/mixVITeam/mixLauncher.git ../mixLauncher
../mixLauncher/launcher.sh
```

It builds into this checkout's `target/` and finds the checkout on its own; set `MIXVI_ROOT` if the two folders are not siblings.

### Command line

Use `MIX_*` for runtime switches, `tools/macos/mix.sh` for the command-line launcher, and `mix.toml` for local configuration.

```sh
game_dir="/Volumes/YourDrive/YourGameFolder"
export MIX_GAME_DIR="Z:$game_dir"
export MIX_MIXVI_PROFILE=1
tools/macos/play-main-mac.sh "$game_dir/game_scarlett_master.exe" --console series-s
```

The standard launcher checks the bundled Metal bridge and rebuilds it when its sources or outputs have changed. The first launch shows shader translation and pipeline build progress. An earlier cold build took about 11 minutes on an M4. Later launches can reuse the prepared caches. When the optional local larp tables are available, the log reports the texture and rain hooks and the applied code patches.

The native Metal launcher removes old CrossOver archive scratch directories before launch, after a prewarm that builds archives, and when the Game Mode app closes. Directories from active Wine sessions and recent writes are kept for a later cleanup. Set `MIX_METAL_PRUNE_SCRATCH=0` to disable cleanup.

To rebuild every shader and pipeline from scratch, set `MIX_PREWARM_REBUILD=1`. Each larp piece can be turned off for a comparison: `MIX_LARP_MIPS=0`, `MIX_LARP_LANE_PAIRS=0`, `MIX_LARP_RAIN=0`. [docs/macos.md](docs/macos.md) lists every switch.

If the frame rate drops when the game window is hidden or covered, check that the log shows `App Nap held off (on)`: the mixVI profile sets `MIX_METAL_NO_APP_NAP=1`, which applies only to the game process. [App Nap setup and measurements](docs/macos.md#app-nap).

The benchmark reports separate timeouts for shader preparation and Wine startup. A runtime installed in the per-user cache reached the opening close-ups on the base M4 after the macOS loader stalled when opening Wine in a Documents checkout. [Opening test and startup logs](docs/reproduce-mixvi.md#repeat-a-bounded-opening-test)

The Wine 12.0-rc1 build is available as a trial for the native Metal profile. It runs the x86-64 title under Rosetta 2 through a separate Wine prefix. [Build and test Wine 12](docs/reproduce-mixvi.md#try-wine-12-under-rosetta-2)

## Documentation

- [Performance on the base M4](docs/performance.md) covers benchmarks, comparisons, and the streaming baseline.
- [docs/reproduce-mixvi.md](docs/reproduce-mixvi.md): set-up, test routes, and every change with its measurements.
- [WHATS-NEW.md](WHATS-NEW.md): the latest changes.
- [docs/macos.md](docs/macos.md): every Mac problem and fix, and every switch.
- [docs/architecture.md](docs/architecture.md): how Mix works.
- [Contributing](CONTRIBUTING.md) covers feature PRs, owner review, and release verification.
- [DEVELOPING.md](DEVELOPING.md): how changes are made and measured. AI coding tools start from [AGENTS.md](AGENTS.md).
- [docs/asset-policy.md](docs/asset-policy.md): nothing from the game may be committed.

## Credits and licence

See the [project credits](CREDITS.md) and the [GPL-3.0 licence](LICENSE).
