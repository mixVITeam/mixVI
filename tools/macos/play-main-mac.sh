#!/bin/sh
# Starts the game with the settings main-mac is measured with (see README.md).
# Usage: tools/macos/play-main-mac.sh <the game's executable> [more mix arguments]
# To prepare and validate without playing: --prepare <game executable> [--console series-s]
# To warm the same settings before a run: --prebuild <shader pack> [--jobs N]
# Set MIX_PREWARM=1 to require a prepared native Metal cache before play.
# Any switch you set yourself before running this wins over the defaults below.
# MIX_SET=<name> loads a preset of them from tools/macos/sets/.
mode=run
while [ "$#" -gt 0 ]; do
  case "$1" in
    --prepare) mode=prepare-metal; shift ;;
    --prebuild) mode=translate; shift ;;
    --log-window) export MIX_LOG_WINDOW=1; shift ;;
    *) break ;;
  esac
done
[ -n "${1:-}" ] || { echo "usage: $0 [--prepare] <game executable> [run options] or $0 --prebuild <shader pack> [translate options]" >&2; exit 2; }
input="$1"; shift
d() { eval "[ -n \"\${$1+x}\" ]" || export "$1=$2"; }
# CrossOver Wine's msync: events and waits through Mach semaphores in the process instead of a round trip to the
# wineserver each. WINEMSYNC=0 turns it off. A wineserver already running without it refuses a process with it:
# quit Wine (wineserver -k) first.
d WINEMSYNC 1

# MIX_SET=<name> loads tools/macos/sets/<name>.txt, one MIX_NAME=value a line.
# Each goes through d ahead of every default below, so a value you export (or
# mixLauncher does) wins and the preset beats the launcher's own
# (docs/macos.md, "Presets").
if [ -n "${MIX_SET:-}" ]; then
  preset="$(dirname "$0")/sets/$MIX_SET.txt"
  # Spelled out: in a UTF-8 locale macOS's sh lets [a-z] match capitals too.
  case "$MIX_SET" in
    *[!abcdefghijklmnopqrstuvwxyz0123456789-]*) preset= ;;
  esac
  if [ ! -f "$preset" ]; then
    echo "play-main-mac.sh: MIX_SET=$MIX_SET: no such preset (names are a-z, 0-9 and -); nothing applied" >&2
  else
    number=0 given=0 kept=0
    while read -r line || [ -n "$line" ]; do
      number=$((number + 1))
      case "$line" in
        '' | '#'*) continue ;;
        MIX_*=*) name="${line%%=*}" ;;
        *) name= ;;
      esac
      # d evals the name, so only these characters may reach it.
      case "${name#MIX_}" in
        '' | *[!ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_]*)
          echo "play-main-mac.sh: preset $MIX_SET: line $number is not MIX_NAME=value; skipped" >&2
          continue ;;
      esac
      if eval "[ -n \"\${$name+x}\" ]"; then kept=$((kept + 1)); else given=$((given + 1)); fi
      d "$name" "${line#*=}"
    done < "$preset"
    summary="$given settings"
    [ "$kept" = 0 ] || summary="$summary, $kept already set"
    echo "play-main-mac.sh: preset $MIX_SET: $summary" >&2
  fi
fi

# MetalWatch v3.7. Keep both benchmark arms on the same Series S setup.
if [ "${MIX_PLAYBOOK:-0}" = 1 ] || [ "${MIX_PLAYBOOK_BENCH:-0}" = 1 ]; then
  d MIX_MIXVI_PROFILE 1
  d MIX_GPU metal
  if [ "$MIX_MIXVI_PROFILE" != 1 ] || [ "$MIX_GPU" != metal ]; then
    echo "MetalWatch requires the mixVI Metal profile" >&2
    exit 2
  fi
fi
if [ "${MIX_PLAYBOOK:-0}" = 1 ]; then
  d MIX_METAL_CLAMP_BUDGET 1
  d MIX_METAL_DEDICATED_WRITES 1
  d MIX_METAL_MINIMAL_USAGE 1
  d MIX_METAL_TIGHT_HEAPS 1
  d MIX_METAL_INDIRECT_BOUNDS 1
  d MIX_MSC_SERIAL 1
  d MIX_METAL_CB_RESIDENCY 1
  d MIX_BVH_BRANCH_TYPES 1
  d MIX_HALVES_ORDER 1
  d MIX_NMT_PAGES 1
  d MIX_PLACED_VIEW_PADDING 1
  d MIX_METAL_IR_NO_BOUNDS 0
  d MIX_METAL_BOUNDS 1
  # The heaps option can lose descriptor updates copied as bytes.
  case ",$(printf '%s' "$MIX_NMT_PAGES" | tr -d '[:space:]')," in
    *,heaps,*) echo "MetalWatch requires descriptor heap tracking" >&2; exit 2 ;;
  esac
fi
if [ "${MIX_PLAYBOOK_BENCH:-0}" = 1 ]; then
  export MIX_METAL_FRAMEGEN=0 MIX_METAL_WAIT_STATS=1
  export MIX_PREWARM_IN_APP=0
  d MIX_RENDER_SCALE 0.666667
fi

# Reproduce the native Series S rendering and residency settings used in the
# bounded mixVI replays. Prebuild and play take the same defaults here.
if [ "${MIX_MIXVI_PROFILE:-0}" = 1 ]; then
  d MIX_GPU metal
  d MIX_METAL_COMPILE_HUD 1
  d MIX_DIAGNOSTICS 1
  d MIX_PREWARM 1
  d MIX_PREWARM_REBUILD 0
  d MIX_PREWARM_SEED_EARLY 1
  d MIX_PREBUILD_PACK_COMPUTE 1
  # The base M4 profile has validated both Metal 4 archive writers and the
  # packed graphics records. Launch only after their writes are confirmed.
  if [ "$MIX_GPU" = metal ] && [ "${MIX_METAL_EXTEND_ARCHIVE-1}" = 1 ] &&
      [ "${MIX_METAL_PREBUILD_ARCHIVE-1}" = 1 ] && [ "${MIX_METAL4_PREBUILD_ARCHIVE-1}" = 1 ] &&
      [ "${MIX_METAL4_PREBUILD_MESH-1}" = 1 ] && [ "${MIX_PREBUILD_PACK_GRAPHICS-1}" = 1 ] &&
      [ "$(sysctl -n machdep.cpu.brand_string 2>/dev/null)" = 'Apple M4' ]; then
    macos_version=$(sw_vers -productVersion)
    if [ "${macos_version%%.*}" -ge 26 ] 2>/dev/null; then
      d MIX_METAL4_PREBUILD_ARCHIVE 1
      d MIX_METAL4_PREBUILD_MESH 1
      d MIX_PREBUILD_PACK_GRAPHICS 1
      d MIX_METAL_STRICT_ARCHIVE_WRITES 1
      d MIX_PREWARM_RETRY_ARCHIVE 1
    fi
  fi
  d MIX_OUTPUT 1280x720
  d MIX_UI_SIZE 1280x720
  d MIX_RENDER_SCALE 0.833334
  d MIX_METAL_SHADOW_LOCKSTEP 0
  d MIX_BVH_BUILDER 1
  d MIX_BVH_MISS 0
  d MIX_AMBIENT 0
  d MIX_ALPHA_LIGHT 1
  d MIX_RAY_SKIP 0
  d MIX_CROSS_PAGE_READS 1
  d MIX_METAL_NAME_BUFFER_RANGES 1
  d MIX_METAL_NAME_BVH_ROOT_PAGES 1
  d MIX_METAL_BVH_ROOT_VIEWS 1
  d MIX_METAL_FIGURE_TEXTURES 1
  d MIX_METAL_BAKE_SOURCES 0
  d MIX_METAL_KEEP_LINEAR_PARENTS 1
  d MIX_METAL_SCALED_MIP_COPIES 1
  d MIX_METAL_FULL_BAKE_COPIES 1
  d MIX_METAL_TEXCACHE 0
  d MIX_METAL_SPARSE_TEXTURE_SUM 1
  d MIX_METAL_ZERO_UNINITIALIZED_MIPS 1
  d MIX_METAL_CLEAR_UNMAPPED_MIPS 1
  d MIX_METAL_REPORTED_TEXTURE_WRITES 1
  d MIX_METAL_WRAP_IDLE_FRAMES 64
  d MIX_METAL_MERGE_TEXTURE_UPLOAD_READS 1
  d MIX_METAL_TRIM_IDLE_SPANS 1
  d MIX_METAL_RECOVER_PAGE_MISSES 1
  d MIX_HOST_PADS 1
  d MIX_ONE_PAD 1
  d MIX_CONTROL_HOTKEYS 1
  d MIX_METAL_STATS 1
  d MIX_METAL_PIPELINE_MISS_LOG 1
fi

# Headless: `MIX_HEADLESS=1` renders into an offscreen target under the
# native Metal backend, so a run needs no window on the screen, takes no
# focus and never enters fullscreen. It implies no Game Mode, which is what
# would otherwise make the window fullscreen and hold the display.
# Screenshots (`MIX_SHOTS=<folder>`, `MIX_SHOT_TIMES=60,120`) work the
# same way with or without it; both are off unless set.
if [ -n "${MIX_HEADLESS:-}" ] && [ "${MIX_HEADLESS}" != 0 ]; then
  export MIX_GAME_MODE=0
  echo "play-main-mac.sh: headless: offscreen present, no window, no Game Mode" >&2
fi

# Native Metal is an explicit backend choice. Load this checkout's Wine stub
# and x86_64 unix library, Apple's converter, and the external mixVI cache;
# otherwise the game falls back to a missing bridge and misses the prebuilt
# MTLBinaryArchive even though the files are present.
if [ "${MIX_GPU:-}" = metal ]; then
  d MIX_METAL_PRUNE_SCRATCH 1
  d MIX_METAL_FPS_OVERLAY 1
  d MIX_DOF_SKIP 0
  # The build measured at 29.4-29.9 fps median on the opening route (M5 Pro,
  # 24 GB, 2026-12-07; docs/reproduce-mixvi.md, "The 29 fps defaults").
  d MIX_LARP_MIPS_LINGER 1
  d MIX_LARP_MIPS_IN_PLACE 1
  d MIX_LARP_MIPS_CHAIN_CAP 0
  d MIX_GPU_RO_SKIP 1
  d MIX_SAMPLE_MASK 1
  d MIX_THREAD_QOS 1
  d MIX_METAL_KEEP_STALE 1
  d MIX_GHOST_FIX 1
  d MIX_METAL_UPLOAD_MB 32
  d MIX_METAL_EARLY_COMMIT 1
  d MIX_METAL_EARLY_COMMIT_SEGS 16
  d MIX_METAL_EARLY_COMMIT_US 3000
  d MIX_HAIR_FIX 1
  d MIX_METAL_STANDIN_FIX 1
  d MIX_METAL_ASYNC_UPLOAD 1
  d MIX_METAL_WAVE32_MASK_JOINS 1
  d MIX_METAL_ORDER_COMPLETION 1
  d MIX_METAL_SUBMIT_RECHECK 1
  d MIX_METAL_CHARACTER_SOURCES 1
  d MIX_METAL_EXTENDED_CHARACTER_SOURCES 1
  d MIX_METAL_ACTIVE_HEAD_TEXTURES 1
  d MIX_METAL_ACTIVE_HEAD_DETAIL 1
  d MIX_METAL_ACTIVE_CLOTHING_TEXTURES 1
  d MIX_METAL_ACTIVE_BODY_TEXTURES 1
  d MIX_METAL_ALPHA_SOURCES 1
  d MIX_METAL_EMISSIVE_LAYER_SOURCES 1
  d MIX_METAL_WORLD_DEFERRED_SOURCES 1
  d MIX_METAL_DECAL_DEFERRED_SOURCES 1
  d MIX_METAL_SHADOW_PACK 1
  d MIX_METAL_SHADOW_REFS 1
  d MIX_METAL_NO_APP_NAP 1
  d MIX_METAL_ARCHIVE_NEWEST_FIRST prepare
  d MIX_METAL_HISTOGRAM_SYNC 1
  script_dir="$(cd "$(dirname "$0")" && pwd)"
  repo_root="$(cd "$script_dir/../.." && pwd)"
  metal_root="${MIX_METAL_BRIDGE_DIR:-$repo_root/target/metal}"
  metal_dll="$metal_root/x86_64-windows/mix_metal.dll"
  metal_so="$metal_root/x86_64-unix/mix_metal.so"
  if [ -z "${MIX_METAL_DLL:-}" ]; then
    if [ -z "${MIX_METAL_BRIDGE_DIR:-}" ]; then
      (cd "$repo_root" && sh tools/macos/metal-bridge.sh "$metal_root" tools/macos/gnullvm-cc.sh --ensure) || {
        echo "play-main-mac.sh: native Metal bridge preparation failed" >&2
        exit 1
      }
    fi
    if [ ! -f "$metal_dll" ] || [ ! -f "$metal_so" ]; then
      echo "play-main-mac.sh: native Metal bridge is missing; build it with: sh tools/macos/metal-bridge.sh target/metal tools/macos/gnullvm-cc.sh" >&2
      exit 1
    fi
    windows_dll="$(printf '%s' "$metal_dll" | sed 's,/,\\,g')"
    export MIX_METAL_DLL="Z:${windows_dll}"
  fi
  # MIX_THREAD_QOS asks for a class through this library; the switch
  # reports itself and does nothing without it, so it is optional.
  qos_dll="$metal_root/x86_64-windows/mix_thread.dll"
  qos_so="$metal_root/x86_64-unix/mix_thread.so"
  if [ -z "${MIX_THREAD_QOS_DLL:-}" ] && [ -f "$qos_dll" ] && [ -f "$qos_so" ]; then
    windows_dll="$(printf '%s' "$qos_dll" | sed 's,/,\\,g')"
    export MIX_THREAD_QOS_DLL="Z:${windows_dll}"
  fi
  export WINEDLLPATH="$metal_root${WINEDLLPATH:+:$WINEDLLPATH}"
  if [ -z "${MIX_MSC_LIB:-}" ]; then
    for wine_root in "$repo_root/target/wine-cx" "$HOME/Library/Caches/mix-macos/target/wine-cx"; do
      converter="$wine_root/lib/external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib"
      if [ -f "$converter" ]; then
        export MIX_MSC_LIB="$converter"
        break
      fi
    done
  fi
  if [ -z "${MIX_MSC_LIB:-}" ] || [ ! -f "$MIX_MSC_LIB" ]; then
    echo "play-main-mac.sh: native Metal needs Apple's libmetalirconverter.dylib; set MIX_MSC_LIB to its path" >&2
    exit 1
  fi
  d MIX_METAL_CACHE "$HOME/Library/Caches/mixVI/Radicle"
  # Finished DirectStorage reads kept on the internal SSD and served from
  # there the next time (from larp; docs/reproduce-mixvi.md): 96% of a
  # replayed route's requests, the read stage 8.47 -> 0.25 busy-s per s
  # (16 GB M4, 6 December). Only with room for it: 24 GB free, or a store
  # already made. MIX_DSTORAGE_STORE= turns it off.
  dstorage_store="$HOME/Library/Caches/mixVI/dstorage-store"
  free_kb="$(df -k "$HOME" 2>/dev/null | awk 'NR == 2 { print $4 }')"
  if [ -d "$dstorage_store" ] || [ "${free_kb:-0}" -ge 25165824 ]; then
    d MIX_DSTORAGE_STORE "Z:$(printf '%s' "$dstorage_store" | sed 's,/,\\,g')"
    # One replayed route fills about 14 GB; with room, 32 GB holds two or
    # more before the store starts over (95% full at a start).
    [ "${free_kb:-0}" -lt 41943040 ] || d MIX_DSTORAGE_STORE_GB 32
  fi
  # larp's code patches, when a table was written from a larp source with
  # tools/macos/larp-code-patches.py (it holds the title's code, so it stays
  # outside the repository).
  code_patches="$HOME/Library/Caches/mixVI/larp/code-patches.txt"
  if [ -f "$code_patches" ]; then
    d MIX_CODE_PATCHES "Z:$(printf '%s' "$code_patches" | sed 's,/,\\,g')"
  fi
  # The shader converter without bounds checks or globally coherent views
  # (tools/macos/metal-bridge.sh): two opening replays on a 16 GB M4 cut
  # GPU time in the late prologue by 12% and 19% with no GPU errors and no
  # visible difference (docs/reproduce-mixvi.md). Their own cache folder.
  d MIX_METAL_IR_NO_BOUNDS 1
  d MIX_METAL_IR_NOT_COHERENT 1
  # Keep manually installed tables and explicit overrides. Fill missing tables
  # from the supported local executable before Cargo reads them.
  larp_dir="$HOME/Library/Caches/mixVI/larp"
  mips_table="${MIX_LARP_MIPS_TABLE-$larp_dir/mips-table.rs}"
  pager_table="${MIX_LARP_PAGER_TABLE-$larp_dir/pager-table.rs}"
  rain_table="${MIX_LARP_RAIN_TABLE-$larp_dir/rain-table.rs}"
  need_tables=0
  if [ "${MIX_LARP_MIPS:-1}" != 0 ] &&
     { { [ "${MIX_LARP_MIPS_TABLE+x}" != x ] && [ ! -f "$mips_table" ]; } ||
       { [ -n "$mips_table" ] && [ "${MIX_LARP_PAGER_TABLE+x}" != x ] && [ ! -f "$pager_table" ]; }; }; then
    need_tables=1
  fi
  if [ "${MIX_LARP_RAIN:-1}" != 0 ] && [ "${MIX_LARP_RAIN_TABLE+x}" != x ] && [ ! -f "$rain_table" ]; then
    need_tables=1
  fi
  if [ "$mode" != translate ] && [ -f "$input" ] && [ "$need_tables" = 1 ]; then
    generated="$larp_dir/generated-series-1.0.2.1"
    if python3 -I "$(dirname "$0")/larp-tables-from-game.py" "$input" "$generated"; then
      if [ "${MIX_LARP_MIPS:-1}" != 0 ]; then
        [ "${MIX_LARP_MIPS_TABLE+x}" = x ] || [ -f "$mips_table" ] || mips_table="$generated/mips-table.rs"
        [ "${MIX_LARP_PAGER_TABLE+x}" = x ] || [ -f "$pager_table" ] || pager_table="$generated/pager-table.rs"
      fi
      if [ "${MIX_LARP_RAIN:-1}" != 0 ]; then
        [ "${MIX_LARP_RAIN_TABLE+x}" = x ] || [ -f "$rain_table" ] || rain_table="$generated/rain-table.rs"
      fi
    fi
  fi
  if [ -f "$mips_table" ]; then
    export MIX_LARP_MIPS_TABLE="$mips_table"
    d MIX_LARP_MIPS 1
    # And larp's allocator in place of the title's stream pager, with its
    # table (tools/macos/larp-pager-table.py): the title's stream pool is no
    # longer mapped whole (docs/reproduce-mixvi.md).
    [ ! -f "$pager_table" ] || export MIX_LARP_PAGER_TABLE="$pager_table"
  fi
  [ ! -f "$rain_table" ] || export MIX_LARP_RAIN_TABLE="$rain_table"
  # Preserve full resolution for textures the frame actually samples; limit
  # speculative copies to make room for sampled textures and smaller mips.
  mac_memory_bytes="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
  if [ "$mac_memory_bytes" -lt 34359738368 ]; then
    if [ "$mac_memory_bytes" -ge 21474836480 ]; then
      # 24 GB: the cache the 29 fps build was measured with.
      d MIX_METAL_TEXTURE_CACHE_MB 6144
      d MIX_METAL_TEXTURE_LOW_KB 1024
      d MIX_METAL_TEXTURE_FULL_PCT 75
    else
      d MIX_METAL_TEXTURE_FULL_PCT 25
    fi
  fi
  # The native Metal path follows the requested 600p -> 1080p MetalFX target.
  d MIX_METALFX spatial
  d MIX_METALFX_OUTPUT 1920x1080
  d MIX_METALFX_TRACE 1
fi
d MIX_PATCH_MASKED all
# Match MacBox GDK's current Rosetta default: macOS 26.x cannot safely resume
# cross-page 256-bit AVX stores after a write-guard fault. Preserve an explicit
# MIX_FAULT_TRACKING override; enable by default only on macOS 27+.
MACOS_MAJOR="$(sw_vers -productVersion 2>/dev/null | cut -d. -f1)"
if [ "${MACOS_MAJOR:-0}" -ge 27 ] 2>/dev/null; then
  d MIX_FAULT_TRACKING 1
else
  d MIX_FAULT_TRACKING 0
fi
d MIX_HALVES_LOCAL 1;          d MIX_HALVES_SHARED_LDS 1
d MIX_HALVES_EXCHANGE 1;       d MIX_HALVES_WALK 1
d MIX_GUARD_LOOKUP 1;          d MIX_AMBIENT estimate
d MIX_MAPDATA_BUDGET 40;       d MIX_COPY_ORDER split
d MIX_BATCH_CLAMPS 1;          d MIX_UAV_SIZE_LEVEL0 07f451a14b13fecb
d MIX_TEXTURE_BACK 256x256f41,256x256f16,64x64f16,128x128f36
d MIX_HEAP_LOCKS 1;            d MIX_HEAP_SYNC_THREADS 4
d MIX_ASYNC_SUBMIT 1;          d MIX_ASYNC_PREWARM 1
d MIX_ASYNC_HEAP_SYNC 1;       d MIX_ASYNC_SIGNALS 1
d MIX_ASYNC_SETTLE_ALL 1;      d MIX_ALIAS_BUFFERS 1
d MIX_CENSUS_FAST 1;           d MIX_CENSUS_BATCH 1
d MIX_SHADER_OPT 64;           d MIX_AMBIENT_FLOOR 0.28
d MIX_PLACED_TWIN 1;           d MIX_AMBIENT_REFLECT_FLOOR 0.25
d MIX_SKIP_PIPELINES '';      d MIX_HALVES_WHOLE_WAVE 1
# Tuned defaults on <32 GB unified-memory Macs (18 GB M3 Pro target: sustained 15-22+ FPS):
if [ "$(sysctl -n hw.memsize 2>/dev/null || echo 0)" -lt 34359738368 ]; then
  # 24 GB Macs keep every ray pass: on an M5 Pro 24 GB it lights interiors the
  # skip leaves near black, at no fps cost and +0.1 GB of GPU memory. Smaller
  # Macs leave out the activation and the shadow rays but keep the reflection
  # resolve: without it the open sea is not drawn, only the water along the
  # coasts (M1 Pro 16 GB, the mission after the boat cutscene), and keeping it
  # cost no measurable fps there (docs/reproduce-mixvi.md).
  if [ "$(sysctl -n hw.memsize 2>/dev/null || echo 0)" -ge 25769803776 ]; then
    d MIX_RAY_SKIP 0
  else
    d MIX_RAY_SKIP activate,shadow
  fi
  d MIX_OUTPUT 1280x720
  d MIX_UI_SIZE 1280x720
  if [ "${MIX_GPU:-}" = metal ]; then
    d MIX_RENDER_SCALE 0.833334
  else
    d MIX_RENDER_SCALE 0.5
  fi
fi
# The alpha light volume is cleared only when no ray can hit (no BVH
# builder), which is what it stands in for (crates/mix_gpu/src/alpha_light.rs).
# With the builder on, the volume holds the traced light that glass, hair and
# fog are lit from; clearing it leaves car windows dark and solid.
case "${MIX_BVH_BUILDER:-}" in
  1|keep) d MIX_ALPHA_LIGHT 1 ;;
  *) d MIX_ALPHA_LIGHT 0 ;;
esac
d MIX_RAY_SKIP activate,shadow
# Keep four of larp's lighting shaders in the default LDS list. The
# shader-bin offset pass is opt-in after the M4 prison comparison.
lighting_lds=03e3e26783a5799b,fd8393c7f4e0e3da,7168dd781ca7efb9,d2b169b82f67ec5b,edb8e66237fc38e6,049459e0c78e0d50,11276d0c8bbe180a,c4183d3cbee28e8e,e4a9f58e3acfcf7b,136986812880cead
if [ "${MIX_HALVES_SHADER_BIN_LDS:-0}" = 1 ]; then
  lighting_lds="$lighting_lds,8dd8d739047fe557"
fi
d MIX_HALVES_WHOLE_WAVE_LDS "$lighting_lds,ce2378e5e8711aad"
d MIX_NULL_PAGE 1
d MIX_METAL_BC_CASTS 1
d MIX_NO_DEPTH_WRITE edc1cad8ffb79bc9
d MIX_DSTORAGE_ORDER 1
d MIX_AMBIENT_SKY 0.36,0.01,0.4
d MIX_HEAP_SYNC_FAST 1;       d MIX_EXPOSURE_REALTIME 0
d MIX_HALVES_LDS_ROUNDS 1;     d MIX_PLACED_AT_ONCE keep
d MIX_INPUT_LATCH 1;           d MIX_INPUT_REFOCUS 1
d MIX_INPUT_WATCH 1;           d MIX_STICK_DEADZONE 0.15
d MIX_TIME_STEP_MAX 0.25;     d MIX_DESCRIPTOR_AS_DATA 1
d MIX_PAD_REARM 1;            d MIX_PAD_RUMBLE 0
d MIX_SLOT_STEPS batch;       d MIX_QUAD_SWAP 1
d MIX_VETTED_PAGES 1;         d MIX_WATCH_RUNS 1
d MIX_VIEW_INLINE all
# Presses Enter on the first screens (20, 30 and 40 s in). Set MIX_KEYS= to turn it off.
d MIX_KEYS 20:Enter,30:Enter,40:Enter
# Series S profile (--console series-s): show the world's plane, with the subtitles drawn over it.
case " $* " in
  *" series-s "*) d MIX_PRESENT_PLANE 0; d MIX_PRESENT_COMPOSITE 1; d MIX_CONSOLE series-s ;;
  *" series-x "*) d MIX_CONSOLE series-x ;;
esac
# Faster, lower resolution: MIX_OUTPUT=1920x1080
# Slow state (README "Optional: the wire limit"): raising the limit needs root, so only a hint,
# and only on Macs with 48 GB or more (the only size measured).
[ "$(sysctl -n hw.memsize 2>/dev/null || echo 0)" -lt 51539607552 ] ||
  [ "$(sysctl -n vm.global_user_wire_limit 2>/dev/null || echo 0)" -ge 68719476736 ] ||
  echo "play-main-mac.sh: runs may slow down partway; see README \"Optional: the wire limit\" (needs sudo)" >&2
if [ "$mode" = translate ]; then
  case "$input" in
    ?:*) pack="$input" ;;
    *) [ -f "$input" ] || [ -d "$input" ] || { echo "shader pack or directory does not exist: $input" >&2; exit 1; }
       pack_dir="$(cd "$(dirname "$input")" && pwd)" || exit 1
       pack="Z:$pack_dir/$(basename "$input")" ;;
  esac
  exec "$(dirname "$0")/mix.sh" translate "$pack" --cache --pipelines "$@"
fi
exec "$(dirname "$0")/mix.sh" "$mode" --execute "$input" "$@"
