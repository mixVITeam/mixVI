#!/bin/sh
# Check which Wine launches receive the HUD and play-profile settings without
# starting the game.
set -eu
root="$(cd "$(dirname "$0")/../../.." && pwd)"
fixture="$(mktemp -d "${TMPDIR:-/tmp}/mix-metal-hud.XXXXXX")"
trap 'rm -rf "$fixture"' EXIT
fixture="$(cd "$fixture" && pwd -P)"

mkdir -p "$fixture/tools/macos" "$fixture/bin" "$fixture/wine/bin" \
    "$fixture/wine/lib/external/D3DMetal.framework"
cp "$root/tools/macos/play-main-mac.sh" "$fixture/tools/macos/"
printf '#!/bin/sh\nexit 0\n' > "$fixture/tools/macos/metal-scratch-cleanup.sh"
# Keep the fixture's Cargo first even when Homebrew Rust is installed.
sed 's|/opt/homebrew/opt/rustup/bin:||' "$root/tools/macos/mix.sh" > "$fixture/tools/macos/mix.sh"
chmod +x "$fixture/tools/macos/mix.sh"
cat > "$fixture/bin/cargo" <<'EOF'
#!/bin/sh
case "$1" in
    build) exit 0 ;;
    metadata) printf '{"target_directory":"%s/target"}\n' "$PWD" ;;
    *) exit 1 ;;
esac
EOF
cat > "$fixture/bin/sysctl" <<'EOF'
#!/bin/sh
case "$2" in
    machdep.cpu.brand_string) printf '%s\n' "${FIXTURE_MAC_CHIP:-Apple M4}" ;;
    hw.memsize) printf '%s\n' "${FIXTURE_MEMSIZE:-17179869184}" ;;
    *) exit 1 ;;
esac
EOF
cat > "$fixture/bin/sw_vers" <<'EOF'
#!/bin/sh
printf '%s\n' "${FIXTURE_MACOS_VERSION:-26.0}"
EOF
chmod +x "$fixture/bin/sysctl" "$fixture/bin/sw_vers"
cat > "$fixture/wine/bin/wine" <<'EOF'
#!/bin/sh
printf '%s %s %s %s\n' "$2" "${MTL_HUD_ENABLED-unset}" "${MIX_METAL_FPS_OVERLAY-unset}" \
    "${MIX_ALPHA_LIGHT-unset}"
if [ "${FIXTURE_PLAYBOOK:-0}" = 1 ]; then
    echo "${MIX_METAL_TIGHT_HEAPS-unset} ${MIX_METAL_DEDICATED_WRITES-unset} ${MIX_METAL_MINIMAL_USAGE-unset} ${MIX_METAL_INDIRECT_BOUNDS-unset} ${MIX_PLACED_VIEW_PADDING-unset}"
    echo "$MIX_RENDER_SCALE $MIX_METAL_FRAMEGEN $MIX_METAL_ARCHIVE_READ_ONLY ${MIX_METAL_CB_RESIDENCY-unset} ${MIX_BVH_BRANCH_TYPES-unset} ${MIX_NMT_PAGES-unset} $MIX_METAL_IR_NO_BOUNDS"
fi
if [ "${FIXTURE_LIGHTING_LDS:-0}" = 1 ]; then
    printf '%s\n' "$MIX_HALVES_WHOLE_WAVE_LDS"
fi
if [ "${FIXTURE_CHECK_RAY_SKIP:-0}" = 1 ]; then
    printf 'ray skip %s\n' "${MIX_RAY_SKIP-unset}"
fi
if [ -n "${FIXTURE_PREPARED_CACHE:-}" ]; then
    [ "$MIX_METAL_CACHE" = "$FIXTURE_PREPARED_CACHE" ] &&
        [ "$MIX_SHADER_CACHE_DIR" = "Z:$FIXTURE_PREPARED_CACHE/shaders" ] || exit 1
fi
if [ -n "${FIXTURE_RUNTIME_EXE:-}" ]; then
    [ "$1" = "$FIXTURE_RUNTIME_EXE" ] && [ -s "$1" ] || exit 1
fi
if [ "${FIXTURE_CHECK_PRESET:-0}" = 1 ]; then
    echo "${MIX_MIXVI_PROFILE-unset} ${MIX_BVH_BUILDER-unset} ${MIX_ALPHA_LIGHT-unset} ${MIX_AMBIENT-unset}" \
        "${MIX_RAY_SKIP-unset} ${MIX_RENDER_SCALE-unset} ${MIX_METAL_FRAMEGEN-unset} ${MIX_OUTPUT-unset}" \
        "${MIX_UI_SIZE-unset} ${MIX_METALFX_OUTPUT-unset} ${PRESET_OUTSIDE-unset}"
fi
EOF
cat > "$fixture/tools/macos/prewarm-metal.sh" <<'EOF'
[ "${FIXTURE_PREPARE_FAIL:-0}" != 1 ] || exit 3
if [ -n "${FIXTURE_RUNTIME_EXE:-}" ]; then
    [ "$2" = "$FIXTURE_RUNTIME_EXE" ] && [ -s "$2" ] || exit 1
fi
if [ "${FIXTURE_CHECK_ARCHIVE_DEFAULTS:-0}" = 1 ]; then
    printf '%s %s %s %s %s\n' "${MIX_METAL4_PREBUILD_ARCHIVE-unset}" "${MIX_METAL4_PREBUILD_MESH-unset}" \
        "${MIX_PREBUILD_PACK_GRAPHICS-unset}" "${MIX_METAL_STRICT_ARCHIVE_WRITES-unset}" "${MIX_PREWARM_RETRY_ARCHIVE-unset}"
    exit 0
fi
if [ "${FIXTURE_CHECK_PREWARM_PROFILE:-0}" = 1 ]; then
    printf 'early seed %s\npack compute %s\n' "${MIX_PREWARM_SEED_EARLY-unset}" "${MIX_PREBUILD_PACK_COMPUTE-unset}"
    exit 0
fi
if [ "${FIXTURE_CHECK_LARP:-0}" = 1 ]; then
    printf 'mips %s\npager %s\nrain %s\n' \
        "${MIX_LARP_MIPS_TABLE-unset}" "${MIX_LARP_PAGER_TABLE-unset}" \
        "${MIX_LARP_RAIN_TABLE-unset}"
    exit 0
fi
if [ "${MIX_PREWARM_REBUILD:-0}" = 1 ]; then
    printf '%s\n' "$FIXTURE_PREPARED_CACHE"
else
    printf 'prewarm %s %s\n' "${MTL_HUD_ENABLED-unset}" "${MIX_METAL_FPS_OVERLAY-unset}"
fi
EOF
cat > "$fixture/tools/macos/run-game-mode.sh" <<'EOF'
printf 'fullscreen launch\n'
case "${FIXTURE_PREPARATION:-}" in
    inline)
        [ "$MIXVI_PREWARM_ACTIVE" = 1 ] && [ -f "$MIXVI_PREWARM_SCRIPT" ] || exit 1
        printf 'inline preparation\n'
        ;;
    outside)
        [ -z "${MIXVI_PREWARM_ACTIVE:-}" ] || exit 1
        ;;
esac
wine="$1"; shift 2
exec "$wine" "$@"
EOF
cat > "$fixture/tools/macos/metal-bridge.sh" <<'EOF'
set -eu
[ "$3" = --ensure ]
[ "${FIXTURE_BRIDGE_FAIL:-0}" != 1 ] || exit 5
mkdir -p "$1/x86_64-windows" "$1/x86_64-unix"
touch "$1/x86_64-windows/mix_metal.dll" "$1/x86_64-unix/mix_metal.so" "$1/ensure-called"
EOF
chmod +x "$fixture/bin/cargo" "$fixture/wine/bin/wine"
touch "$fixture/converter" "$fixture/shader-pack"
unset MTL_HUD_ENABLED MIX_METAL_HUD MIX_METAL_FPS_OVERLAY MIX_ALPHA_LIGHT MIX_GAME_MODE
unset MIX_PREWARM_REBUILD MIX_BVH_BUILDER
unset MIX_PREWARM_SEED_EARLY MIX_PREBUILD_PACK_COMPUTE
unset MIX_PREWARM_IN_APP MIX_METAL_SPARSE_SLOT_LOOKUPS
unset MIX_WINDOWS_RUNTIME_DIR
unset MIX_METAL_EXTEND_ARCHIVE MIX_METAL_PREBUILD_ARCHIVE
unset MIX_METAL4_PREBUILD_ARCHIVE MIX_METAL_STRICT_ARCHIVE_WRITES
unset MIX_METAL4_PREBUILD_MESH MIX_PREBUILD_PACK_GRAPHICS MIX_PREWARM_RETRY_ARCHIVE
unset MIX_SET
export PATH="$fixture/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export WINE="$fixture/wine/bin/wine" MIX_METAL_DLL=fixture
export MIX_MSC_LIB="$fixture/converter" MIX_MIXVI_PROFILE=1
export MIX_GPU=metal MIX_PREWARM=1
export MIX_HELPER_DXC=fixture

check() {
    expected="$1"; shift
    actual="$(sh "$fixture/tools/macos/play-main-mac.sh" "$@")"
    if [ "$actual" != "$expected" ]; then
        printf 'expected <%s>, got <%s>\n' "$expected" "$actual" >&2
        exit 1
    fi
}

# MIX_SET: what a preset hands the game, and what the launcher says about it.
check_preset() {
    got=$(MIX_SET="$1" sh "$fixture/tools/macos/play-main-mac.sh" --prebuild "$fixture/shader-pack" \
        2>"$fixture/preset-log" | tail -1)
    said=$(sed -n 's/^play-main-mac\.sh: //p' "$fixture/preset-log")
    if [ "$got" != "$2" ] || [ "$said" != "$3" ]; then
        printf 'preset <%s>: expected <%s> <%s>, got <%s> <%s>\n' "$1" "$2" "$3" "$got" "$said" >&2
        exit 1
    fi
}
mkdir -p "$fixture/tools/macos/sets"
cat > "$fixture/tools/macos/sets/fixture.txt" <<'EOF'
# label: Fixture
MIX_AMBIENT=estimate
MIX_RAY_SKIP=activate,shadow

MIX_RENDER_SCALE=0.6667
MIX_OUTPUT=1920x1080
PRESET_OUTSIDE=1
EOF
# A name that would run a command if the launcher evaled it unchecked.
printf 'MIX_A}" ]; touch "%s"; [ -n "${MIX_B=1\n' "$fixture/evaled" >> "$fixture/tools/macos/sets/fixture.txt"
# What MIX_SET=../x would read if the name went unchecked.
cp "$fixture/tools/macos/sets/fixture.txt" "$fixture/tools/macos/x.txt"
(
    export FIXTURE_CHECK_PRESET=1
    unset MIX_AMBIENT MIX_RAY_SKIP MIX_RENDER_SCALE MIX_METAL_FRAMEGEN MIX_OUTPUT MIX_UI_SIZE
    unset MIX_METALFX_OUTPUT PRESET_OUTSIDE
    defaults='1 1 1 0 0 0.833334 unset 1280x720 1280x720 1920x1080 unset'
    skipped='preset fixture: line 7 is not MIX_NAME=value; skipped
preset fixture: line 8 is not MIX_NAME=value; skipped'
    refused='no such preset (names are a-z, 0-9 and -); nothing applied'
    check_preset '' "$defaults" ''
    # The preset beats the profile's and the launcher's defaults.
    check_preset fixture '1 1 1 estimate activate,shadow 0.6667 unset 1920x1080 1280x720 1920x1080 unset' \
        "$skipped
preset fixture: 4 settings"
    # A value of your own beats the preset.
    (export MIX_RENDER_SCALE=0.5
        check_preset fixture '1 1 1 estimate activate,shadow 0.5 unset 1920x1080 1280x720 1920x1080 unset' \
            "$skipped
preset fixture: 3 settings, 1 already set")
    check_preset ../x "$defaults" "MIX_SET=../x: $refused"
    check_preset nope "$defaults" "MIX_SET=nope: $refused"
    [ ! -e "$fixture/evaled" ]
)
# The shipped preset: every line of it is read as a setting.
cp "$root/tools/macos/sets/m1-pro.txt" "$fixture/tools/macos/sets/"
(
    export FIXTURE_CHECK_PRESET=1
    unset MIX_MIXVI_PROFILE MIX_AMBIENT MIX_RAY_SKIP MIX_RENDER_SCALE MIX_METAL_FRAMEGEN MIX_OUTPUT
    unset MIX_UI_SIZE MIX_METALFX_OUTPUT PRESET_OUTSIDE
    check_preset m1-pro '1 0 0 estimate activate,shadow 0.6667 0 1280x720 1280x720 1920x1080 unset' \
        'preset m1-pro: 10 settings'
)

(
    export FIXTURE_PLAYBOOK=1 MIX_GAME_MODE=0 MIX_PLAYBOOK_BENCH=1 MIX_METAL_FRAMEGEN=1
    unset MIX_METAL_TIGHT_HEAPS MIX_METAL_DEDICATED_WRITES MIX_METAL_MINIMAL_USAGE MIX_METAL_INDIRECT_BOUNDS MIX_PLACED_VIEW_PADDING
    unset MIX_PLAYBOOK MIX_METAL_CB_RESIDENCY MIX_BVH_BRANCH_TYPES MIX_NMT_PAGES MIX_RENDER_SCALE MIX_METAL_IR_NO_BOUNDS
    check 'prewarm unset 1
run unset 1 1
unset unset unset unset unset
0.666667 0 1 unset unset unset 1' fixture.exe
    export MIX_PLAYBOOK=1 MIX_METAL_CB_RESIDENCY=0
    check 'prewarm unset 1
run unset 1 1
1 1 1 1 1
0.666667 0 1 0 1 1 0' fixture.exe
    if MIX_NMT_PAGES='copies, heaps' sh "$fixture/tools/macos/play-main-mac.sh" fixture.exe 2>/dev/null; then
        exit 1
    fi
)
unset FIXTURE_LIGHTING_LDS MIX_HALVES_WHOLE_WAVE_LDS MIX_HALVES_SHADER_BIN_LDS

MIX_GAME_MODE=0 check 'prewarm unset 1
run unset 1 1' fixture.exe
MIX_METAL_DLL= MIX_GAME_MODE=0 check 'prewarm unset 1
run unset 1 1' fixture.exe
[ -f "$fixture/target/metal/ensure-called" ]
if FIXTURE_BRIDGE_FAIL=1 MIX_METAL_DLL= MIX_GAME_MODE=0 \
    sh "$fixture/tools/macos/play-main-mac.sh" fixture.exe >"$fixture/failed-bridge"; then
    echo 'play unexpectedly succeeded after bridge validation failed' >&2
    exit 1
fi
[ ! -s "$fixture/failed-bridge" ]
MIX_METAL_DLL= MIX_METAL_BRIDGE_DIR="$fixture/target/metal" FIXTURE_BRIDGE_FAIL=1 MIX_GAME_MODE=0 \
    check 'prewarm unset 1
run unset 1 1' fixture.exe
MIX_METAL_HUD=1 MIX_GAME_MODE=0 check 'prewarm unset 1
run 1 0 1' fixture.exe
MIX_METAL_HUD=0 MIX_GAME_MODE=0 check 'prewarm unset 1
run unset 1 1' fixture.exe
# The volume stays on because the profile's BVH builder runs; a value of your own wins.
export MIX_ALPHA_LIGHT=0
MIX_GAME_MODE=0 check 'prewarm unset 1
run unset 1 0' fixture.exe
unset MIX_ALPHA_LIGHT
MIX_METAL_HUD=1 check 'translate unset 1 1' --prebuild "$fixture/shader-pack"
MIX_METAL_HUD=1 check 'prewarm unset 1' --prepare fixture.exe
(FIXTURE_CHECK_PREWARM_PROFILE=1 check 'early seed 1
pack compute 1' --prepare fixture.exe)
(FIXTURE_CHECK_PREWARM_PROFILE=1 MIX_PREWARM_SEED_EARLY=0 MIX_PREBUILD_PACK_COMPUTE=0 check 'early seed 0
pack compute 0' --prepare fixture.exe)
(FIXTURE_CHECK_PREWARM_PROFILE=1 MIX_MIXVI_PROFILE=0 check 'early seed unset
pack compute unset' --prepare fixture.exe)
(FIXTURE_CHECK_ARCHIVE_DEFAULTS=1 check '1 1 1 1 1' --prepare fixture.exe)
(FIXTURE_CHECK_ARCHIVE_DEFAULTS=1 FIXTURE_MACOS_VERSION=15.7 check 'unset unset unset unset unset' --prepare fixture.exe)
(FIXTURE_CHECK_ARCHIVE_DEFAULTS=1 FIXTURE_MAC_CHIP='Apple M4 Pro' check 'unset unset unset unset unset' --prepare fixture.exe)
(FIXTURE_CHECK_ARCHIVE_DEFAULTS=1 MIX_METAL4_PREBUILD_MESH=0 check 'unset 0 unset unset unset' --prepare fixture.exe)
(FIXTURE_CHECK_ARCHIVE_DEFAULTS=1 MIX_METAL_STRICT_ARCHIVE_WRITES=0 check '1 1 1 0 1' --prepare fixture.exe)
# The profile and 24 GB Macs run every ray pass. Under 24 GB the activation and
# the shadow rays are left out, but not the reflection resolve: without it the
# open sea is not drawn.
(FIXTURE_CHECK_RAY_SKIP=1 MIX_METAL_HUD=0 MIX_GAME_MODE=0 check 'prewarm unset 1
run unset 1 1
ray skip 0' fixture.exe)
(FIXTURE_CHECK_RAY_SKIP=1 MIX_METAL_HUD=0 MIX_GAME_MODE=0 MIX_MIXVI_PROFILE=0 check 'prewarm unset 1
run unset 1 0
ray skip activate,shadow' fixture.exe)
(FIXTURE_CHECK_RAY_SKIP=1 MIX_METAL_HUD=0 MIX_GAME_MODE=0 MIX_MIXVI_PROFILE=0 FIXTURE_MEMSIZE=25769803776 check 'prewarm unset 1
run unset 1 0
ray skip 0' fixture.exe)
cat > "$fixture/tools/macos/larp-tables-from-game.py" <<'EOF'
from pathlib import Path
import sys

out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for name in ("mips", "pager", "rain"):
    (out / f"{name}-table.rs").touch()
EOF
touch "$fixture/title.exe"
larp_home="$fixture/larp-home"
generated="$larp_home/Library/Caches/mixVI/larp/generated-series-1.0.2.1"
(HOME="$larp_home" FIXTURE_CHECK_LARP=1 check "mips $generated/mips-table.rs
pager $generated/pager-table.rs
rain $generated/rain-table.rs" --prepare "$fixture/title.exe")
(HOME="$larp_home" FIXTURE_CHECK_LARP=1 MIX_LARP_MIPS=0 check "mips unset
pager unset
rain $generated/rain-table.rs" --prepare "$fixture/title.exe")
if FIXTURE_PREPARE_FAIL=1 MIX_GAME_MODE=0 sh "$fixture/tools/macos/play-main-mac.sh" fixture.exe > "$fixture/failed-play"; then
    echo 'play unexpectedly succeeded after failed preparation' >&2
    exit 1
fi
[ ! -s "$fixture/failed-play" ]
unset MIX_GAME_MODE
MIX_METAL_HUD=1 check 'prewarm unset 1
fullscreen launch
run 1 0 1' fixture.exe
printf '\n# SUPPORTS_INLINE_PREWARM\n' >> "$fixture/tools/macos/run-game-mode.sh"
FIXTURE_PREPARATION=inline MIX_METAL_HUD=1 check 'fullscreen launch
inline preparation
run 1 0 1' fixture.exe
FIXTURE_PREPARATION=outside MIX_PREWARM_IN_APP=0 MIXVI_PREWARM_ACTIVE=1 MIX_METAL_HUD=1 \
    check 'prewarm unset 1
fullscreen launch
run 1 0 1' fixture.exe
if FIXTURE_PREPARE_FAIL=1 MIX_PREWARM_IN_APP=0 \
    sh "$fixture/tools/macos/play-main-mac.sh" fixture.exe > "$fixture/failed-fullscreen"; then
    echo 'Game Mode started after preparation failed' >&2
    exit 1
fi
[ ! -s "$fixture/failed-fullscreen" ]
FIXTURE_PREPARATION=outside FIXTURE_PREPARED_CACHE="$fixture/ready build" MIX_PREWARM_REBUILD=1 \
    MIX_PREWARM_IN_APP=0 MIX_METAL_HUD=0 check 'fullscreen launch
run unset 1 1' fixture.exe
unset FIXTURE_PREPARATION FIXTURE_PREPARED_CACHE MIX_PREWARM_IN_APP MIXVI_PREWARM_ACTIVE
unset MIX_PREWARM_REBUILD MIX_METAL_HUD
runtime_dir="$fixture/Windows runtime"
fixture_exe="$fixture/target/x86_64-pc-windows-gnullvm/release/mix.exe"
mkdir -p "$(dirname "$fixture_exe")"
printf 'fixture runtime\n' > "$fixture_exe"
build_id=$(shasum -a 256 "$fixture_exe" | cut -d ' ' -f 1)
installed_exe="$runtime_dir/$build_id/mix.exe"
FIXTURE_RUNTIME_EXE="$installed_exe" MIX_WINDOWS_RUNTIME_DIR="$runtime_dir" MIX_PREWARM_IN_APP=0 \
    check 'prewarm unset 1
fullscreen launch
run unset 1 1' fixture.exe
cmp "$fixture_exe" "$installed_exe"
installed_inode=$(stat -f %i "$installed_exe")
FIXTURE_RUNTIME_EXE="$installed_exe" MIX_WINDOWS_RUNTIME_DIR="$runtime_dir" \
    check 'prewarm unset 1' --prepare fixture.exe
[ "$(stat -f %i "$installed_exe")" = "$installed_inode" ]
printf 'updated fixture runtime\n' > "$fixture_exe"
updated_id=$(shasum -a 256 "$fixture_exe" | cut -d ' ' -f 1)
updated_exe="$runtime_dir/$updated_id/mix.exe"
FIXTURE_RUNTIME_EXE="$updated_exe" MIX_WINDOWS_RUNTIME_DIR="$runtime_dir" \
    check 'prewarm unset 1' --prepare fixture.exe
cmp "$fixture_exe" "$updated_exe"
grep -qx 'fixture runtime' "$installed_exe"
unset FIXTURE_RUNTIME_EXE MIX_WINDOWS_RUNTIME_DIR MIX_PREWARM_IN_APP
MIX_GAME_MODE=1 check 'translate unset 1 1' --prebuild "$fixture/shader-pack"
default_lds=$(FIXTURE_LIGHTING_LDS=1 sh "$fixture/tools/macos/play-main-mac.sh" --prebuild "$fixture/shader-pack" | tail -1)
exact_lds=$(FIXTURE_LIGHTING_LDS=1 MIX_HALVES_SHADER_BIN_LDS=1 sh "$fixture/tools/macos/play-main-mac.sh" --prebuild "$fixture/shader-pack" | tail -1)
[ "$exact_lds" = "${default_lds%,ce2378e5e8711aad},8dd8d739047fe557,ce2378e5e8711aad" ]
case ",$default_lds," in
    *,8dd8d739047fe557,*) echo 'shader-bin offset synchronization unexpectedly defaulted on' >&2; exit 1 ;;
esac
(
    FIXTURE_LIGHTING_LDS=1 MIX_HALVES_SHADER_BIN_LDS=1 MIX_HALVES_WHOLE_WAVE_LDS=11276d0c8bbe180a \
        check 'translate unset 1 1
11276d0c8bbe180a' --prebuild "$fixture/shader-pack"
)
FIXTURE_PREPARED_CACHE="$fixture/ready build" MIX_PREWARM_REBUILD=1 MIX_GAME_MODE=0 MIX_METAL_HUD=0 \
    check 'run unset 1 1' fixture.exe

export MIX_METAL_CACHE="$fixture/cache" MIX_PREWARM_WINDOW=0 MIX_PREWARM_REBUILD=0 WINEPREFIX="$fixture/prefix"
export MIX_METAL_DLL="$fixture/metal/x86_64-windows/mix_metal.dll"
export FIXTURE_SHADER_CACHE="$fixture/cache-shaders/fixture" FIXTURE_WARM_CALLS="$fixture/warm-calls"
export FIXTURE_TITLE="$fixture/game files/title.exe" FIXTURE_PACK="$fixture/game files/shaders.rpf"
mkdir -p "$fixture/game files" "$fixture/metal/x86_64-windows" "$fixture/metal/x86_64-unix" \
    "$FIXTURE_SHADER_CACHE/ab" "$MIX_METAL_CACHE/metal-cache-v1-fixture"
touch "$FIXTURE_TITLE" "$FIXTURE_PACK" "$fixture/mix.exe" \
    "$MIX_METAL_DLL" "$fixture/metal/x86_64-unix/mix_metal.so"
printf 'fixture\n' > "$FIXTURE_SHADER_CACHE/ab/entry"
printf 'fixture\n' > "$MIX_METAL_CACHE/metal-cache-v1-fixture/pipelines.metallib"
cat > "$fixture/bin/prebuild" <<'EOF'
#!/bin/sh
set -eu
[ "$2" = translate ]
[ "$3" = "Z:$FIXTURE_PACK" ]
[ "$4" = "Z:$FIXTURE_TITLE" ]
[ "$5" = --cache ] && [ "$6" = --pipelines ]
[ "$MIX_METAL_PREBUILD_ARCHIVE" = "${FIXTURE_ARCHIVE_WAIT:-1}" ]
[ "$MIX_METAL_EXTEND_ARCHIVE" = "${FIXTURE_ARCHIVE_EXTEND:-1}" ]
printf 'warm\n' >> "$FIXTURE_WARM_CALLS"
shader_cache="$FIXTURE_SHADER_CACHE"
archive_failures=${FIXTURE_ARCHIVE_WRITE_FAILURES:-0}
pack_total=3
unresolved='Compute(2646)'
if [ "${MIX_PREWARM_REBUILD:-0}" = 1 ]; then
    shader_cache="${MIX_SHADER_CACHE_DIR#Z:}/fixture"
    archive="$MIX_METAL_CACHE/metal-cache-v1-fixture/pipelines.metallib"
    [ "$shader_cache" = "$MIX_METAL_CACHE/shaders/fixture" ]
    [ ! -e "$shader_cache" ]
    [ ! -e "$archive" ]
    mkdir -p "$shader_cache/ab" "$(dirname "$archive")"
    printf 'fresh\n' > "$shader_cache/ab/entry"
    printf 'fresh\n' > "$archive"
    if [ "${FIXTURE_CACHED_SHADER_REFUSALS:-0}" = 1 ]; then
        printf 'containers  2 in 0.1 s: 0 already cached, 1 translated, 1 refused, 1 cached refusals\n'
    else
        printf 'containers  2 in 0.1 s: 0 already cached, 1 translated, 1 refused\n'
    fi
fi
if [ -n "${FIXTURE_MESH_ARCHIVE_FAILURE:-}" ]; then
    if [ "${MIX_PREWARM_REBUILD:-0}" = 0 ]; then
        shader_cache="${MIX_SHADER_CACHE_DIR#Z:}/fixture"
        [ -s "$shader_cache/ab/entry" ]
        [ -s "$MIX_METAL_CACHE/metal-cache-v1-fixture/pipelines.metallib" ]
        printf 'containers  2 in 0.1 s: 1 already cached, 0 translated, 1 refused, 1 cached refusals\n'
        [ "$FIXTURE_MESH_ARCHIVE_FAILURE" != degraded ] || pack_total=4
        [ "$FIXTURE_MESH_ARCHIVE_FAILURE" != different ] || unresolved='Compute(2647)'
    fi
    if [ "${MIX_PREWARM_REBUILD:-0}" = 1 ] || [ "$FIXTURE_MESH_ARCHIVE_FAILURE" = always ]; then
        archive_failures=2
        printf "mix_metal: binary archive serialization failed (expecting 'mesh' stage in pipeline no. '12')\n"
    fi
fi
printf 'cache  %s (1 MB)\n' "$shader_cache"
printf 'mixVI shader coverage 1 2\n'
omit_report=${FIXTURE_ARCHIVE_NO_REPORT:-0}
if [ "$omit_report" = once ] && [ "$(wc -l < "$FIXTURE_WARM_CALLS")" -eq 1 ]; then
    omit_report=1
fi
if [ "$omit_report" != 1 ]; then
    printf 'mix_metal: prebuild archive queue waits=0 saturated_skips=%s rescue_dropped=%s write_failures=%s hits=0 misses=1\n' \
        "${FIXTURE_ARCHIVE_SKIPS:-0}" "${FIXTURE_ARCHIVE_DROPS:-0}" "$archive_failures"
fi
printf '%s\n' "${FIXTURE_QUEUED:-1} of ${FIXTURE_QUEUED:-1} pipelines to make (100%), 1 native Metal states resolved" \
    "pipelines  $pack_total in the pack, fixture: 1 native Metal pipeline states resolved (complete)" \
    "  unresolved shader-pack record $unresolved: pack compute program uses a wave halt" \
    "  1 more skipped records. Set MIX_PREBUILD_KEYS to list every record."
EOF
chmod +x "$fixture/bin/prebuild"
warm() {
    sh "$root/tools/macos/prewarm-metal.sh" "$fixture/bin/prebuild" "$fixture/mix.exe" "$FIXTURE_TITLE"
}
cd "$fixture"
printf '# fixture config\n' > mix.toml
MIX_METAL_HUD=0 MIX_LARP_SHARE_RETAINED_STAGING=0 MIX_PREWARM_LOG_FILE="$fixture/prepare.log" warm
grep -qx 'mixVI prewarm coverage 1 3' "$fixture/prepare.log"
grep -qx 'mixVI shader coverage 1 2' "$fixture/prepare.log"
MIX_METAL_HUD=1 MIX_METAL_COMPILE_HUD=1 MIX_GAME_MODE=1 MIX_APP_NAME=mixVI MIX_CONFIG="Z:$fixture/mix.toml" \
    MIX_DATA_DIR="Z:$fixture/launch data" MIX_INPUT_SCRIPT="Z:$fixture/route" \
    MIX_INPUT_RECORD="Z:$fixture/recording" MIX_KEYS_FILE="Z:$fixture/shared controls" MIX_SHOTS="$fixture/shots" MIX_KEY_PROMPTS=0 \
    MIX_CONTROL_HOTKEYS=1 MIX_MOUSE_CAPTURE_TOGGLE=1 MIX_SET=fixture \
    MIX_SHOT_TIMES=120 MIX_SHOT_GAME=180,210 MIX_GIT_COMMIT=fixture MIX_GIT_BRANCH=main \
    MIX_LOG=info MIX_LOG_WINDOW=1 MIX_PREWARM_SEED_EARLY=1 MIX_PREWARM_IN_APP=0 MIX_METAL_SPARSE_SLOT_LOOKUPS=1 MIX_METAL_CANDIDATE_SLOT_SCAN=verify \
    MIX_METAL_BATCH_FORGET_WRAPS=1 MIX_LARP_PRIORITY_MATERIAL=1 MIX_METAL_STAGING_POOL_IDLE=1 MIX_METAL_ORDERED_RESTORE=1 MIX_METAL_SKIP_UNUSED_CLAMP_SCRATCH=1 \
    MIX_DSTORAGE_FAST_STORE_CRC=1 MIX_METAL_PRESENT_SAMPLES=1 MIX_LARP_REUSE_WHOLE_READ=1 MIX_LARP_UPLOAD_TIMING=1 MIX_XMEM_PUBLISH_GPU_WAITS=1 \
    MIX_LARP_PRESERVE_PENDING_MIPS=1 MIX_LARP_SHARE_RETAINED_STAGING=1 \
    MIX_METAL_FRAMEGEN_SOURCE_GUARD=1 MIX_DSTORAGE_COMPACT_SCRATCH=1 MIX_METAL_RECT_GS_RETRY=1 MIX_METAL_STAGGER_SWEEP=1 \
    MIX_METAL_PROGRESS_WAIT=1 MIX_GPU_PASS_STATS=1 MIX_METAL_PASS_TIMING=1 MIX_PERF_STATS=1 MIX_METAL_TRACE_LONG_GPU_MS=80 \
    MIX_METAL_STALL_DIAGNOSTICS=1 MIX_METAL_STALL_DIAGNOSTICS_MS=500 \
    MIX_METAL_ENCODER_FENCES=deps \
    MIX_METAL_PASS_TIMING_GAME_WINDOW=60:115 MIX_METAL_MESH_INDIRECT_SAMPLE=1 MIX_METAL_FAST_TEXTURE_KEYS=1 \
    MIX_METAL_DEAD_STORES=1 MIX_METAL_MERGE_CLEARS=1 MIX_METAL_CAPTURE_FRAMEGEN_PAIR=1 \
        MIX_PREWARM_LOG_FILE="$fixture/launch.log" warm
grep -qx 'mixVI prewarm reused' "$fixture/launch.log"
grep -qx 'mixVI prewarm coverage 1 3' "$fixture/launch.log"
grep -qx 'mixVI shader coverage 1 2' "$fixture/launch.log"
grep -Fxq '  unresolved shader-pack record Compute(2646): pack compute program uses a wave halt' "$fixture/launch.log"
grep -Fxq '  1 more skipped records. Set MIX_PREBUILD_KEYS to list every record.' "$fixture/launch.log"
[ "$(cat "$FIXTURE_WARM_CALLS")" = warm ]

# Older receipts still validate their shader and archive paths without
# making another preparation pass.
receipt=$(find "$MIX_METAL_CACHE/prewarm" -name '[0-9a-f]*.ready')
cp "$receipt" "$fixture/receipt-with-both-counts"
sed '2d' "$fixture/receipt-with-both-counts" >"$receipt.legacy"
mv "$receipt.legacy" "$receipt"
MIX_PREWARM_LOG_FILE="$fixture/pipelines-only-receipt.log" warm
grep -qx 'mixVI prewarm reused' "$fixture/pipelines-only-receipt.log"
grep -qx 'mixVI prewarm coverage 1 3' "$fixture/pipelines-only-receipt.log"
if grep -q '^mixVI shader coverage ' "$fixture/pipelines-only-receipt.log"; then exit 1; fi
sed -E '1,2d; /^  unresolved shader-pack record /d; /^  [0-9]+ more skipped records[.] /d' \
    "$fixture/receipt-with-both-counts" >"$receipt.legacy"
mv "$receipt.legacy" "$receipt"
MIX_PREWARM_LOG_FILE="$fixture/legacy-receipt.log" warm
[ "$(cat "$fixture/legacy-receipt.log")" = 'mixVI prewarm reused' ]
[ "$(cat "$FIXTURE_WARM_CALLS")" = warm ]

printf '# change profile\n' >> mix.toml
if FIXTURE_QUEUED=2 MIX_PREWARM_LOG_FILE="$fixture/partial.log" warm; then
    echo 'incomplete preparation unexpectedly passed' >&2
    exit 1
fi
for failure in FIXTURE_ARCHIVE_SKIPS FIXTURE_ARCHIVE_DROPS; do
    if env "$failure=1" FIXTURE_QUEUED=1 FIXTURE_WARM_CALLS="$fixture/archive-failures" \
        MIX_PREWARM_LOG_FILE="$fixture/archive-failure.log" \
        sh "$root/tools/macos/prewarm-metal.sh" "$fixture/bin/prebuild" "$fixture/mix.exe" "$FIXTURE_TITLE" \
            >"$fixture/archive-failure.out" 2>&1; then
        echo 'preparation with an incomplete archive unexpectedly passed' >&2
        exit 1
    fi
    grep -q 'prebuild could not save every queued Metal pipeline' "$fixture/archive-failure.out"
done
FIXTURE_QUEUED=1 MIX_PREWARM_LOG_FILE="$fixture/retry.log" warm
[ "$(wc -l < "$FIXTURE_WARM_CALLS")" -eq 3 ]

printf 'updated title\n' > "$FIXTURE_TITLE"
MIX_PREWARM_LOG_FILE="$fixture/title-changed.log" warm
[ "$(wc -l < "$FIXTURE_WARM_CALLS")" -eq 4 ]
FIXTURE_ARCHIVE_EXTEND=0 MIX_METAL_EXTEND_ARCHIVE=0 FIXTURE_ARCHIVE_WAIT=1 MIX_METAL_PREBUILD_ARCHIVE=1 \
    MIX_PREWARM_LOG_FILE="$fixture/legacy-archive.log" warm
[ "$(wc -l < "$FIXTURE_WARM_CALLS")" -eq 5 ]

export MIX_PREWARM_REBUILD=1 MIX_PREWARM_BUILD_ROOT="$fixture/rebuilt" MIX_PREWARM_SEED_EARLY=1
if (FIXTURE_CACHED_SHADER_REFUSALS=1 FIXTURE_WARM_CALLS="$fixture/shader-failures" \
    MIX_PREWARM_LOG_FILE="$fixture/shader-failure.log" warm) >"$fixture/shader-failure.out" 2>&1; then
    echo 'cold preparation using a cached shader refusal unexpectedly passed' >&2
    exit 1
fi
grep -q 'the shader rebuild did not report a fresh translation pass' "$fixture/shader-failure.out"
first=$(warm)
[ -s "$first/shaders/fixture/ab/entry" ]
[ -s "$first/metal-cache-v1-fixture/pipelines.metallib" ]
mkdir "$first/pipelines"
key0=0123456789abcdef0123456789abcdef
key1=fedcba9876543210fedcba9876543210
printf '%s\n' "$key0" invalid "$key1" "$key0" > "$first/pipelines/early-pipelines.txt"
[ "$(MIX_METAL_HUD=1 MIX_PREWARM_LOG_FILE="$fixture/cold-receipt.log" warm)" = "$first" ]
grep -qx 'mixVI shader coverage 1 2' "$fixture/cold-receipt.log"
grep -Fxq '  unresolved shader-pack record Compute(2646): pack compute program uses a wave halt' "$fixture/cold-receipt.log"
[ "$(env -u MIX_PREWARM_BUILD_ROOT sh "$root/tools/macos/prewarm-metal.sh" \
    "$fixture/bin/prebuild" "$fixture/mix.exe" "$FIXTURE_TITLE")" = "$first" ]
printf 'new build\n' > "$fixture/mix.exe"
second=$(warm)
[ "$second" != "$first" ]
[ -s "$second/shaders/fixture/ab/entry" ]
[ -s "$first/shaders/fixture/ab/entry" ]
printf '%s\n' "$key0" "$key1" > "$fixture/expected-early-list"
cmp "$fixture/expected-early-list" "$second/pipelines/early-pipelines.txt"
[ "$(wc -l < "$FIXTURE_WARM_CALLS")" -eq 7 ]

# A prepared cache may be missing its learned priorities, or the runtime
# may already have written a newer list. Receipt reuse only fills the gap.
history=$(grep -Flx "$second/pipelines/early-pipelines.txt" "$MIX_METAL_CACHE/prewarm"/early-*.path)
printf '%s\n' "$first/pipelines/early-pipelines.txt" > "$history"
printf '%s\n' "$key1" > "$second/pipelines/early-pipelines.txt"
[ "$(warm)" = "$second" ]
[ "$(cat "$second/pipelines/early-pipelines.txt")" = "$key1" ]
printf '%s\n' "$first/pipelines/early-pipelines.txt" > "$history"
rm "$second/pipelines/early-pipelines.txt"
[ "$(warm)" = "$second" ]
cmp "$fixture/expected-early-list" "$second/pipelines/early-pipelines.txt"
[ "$(wc -l < "$FIXTURE_WARM_CALLS")" -eq 7 ]

printf 'another title update\n' > "$FIXTURE_TITLE"
third=$(warm)
[ "$third" != "$second" ]
[ ! -e "$third/pipelines/early-pipelines.txt" ]
[ "$(wc -l < "$FIXTURE_WARM_CALLS")" -eq 8 ]

printf '# verify cold mesh archive recovery\n' >> mix.toml
archive_retry_build=$(MIX_METAL_STRICT_ARCHIVE_WRITES=1 MIX_PREWARM_RETRY_ARCHIVE=1 \
    FIXTURE_MESH_ARCHIVE_FAILURE=once FIXTURE_WARM_CALLS="$fixture/archive-retry-calls" \
    MIX_PREWARM_LOG_FILE="$fixture/archive-retry.log" warm)
[ -s "$archive_retry_build/shaders/fixture/ab/entry" ]
grep -qx 'mixVI prewarm retrying archives' "$fixture/archive-retry.log"
grep -qx 'mixVI prewarm coverage 1 3' "$fixture/archive-retry.log"
[ "$(MIX_METAL_STRICT_ARCHIVE_WRITES=1 FIXTURE_WARM_CALLS="$fixture/archive-retry-calls" warm)" = "$archive_retry_build" ]
[ "$(wc -l < "$fixture/archive-retry-calls")" -eq 2 ]

for outcome in always degraded different; do
    printf '# %s archive retry\n' "$outcome" >> mix.toml
    if (MIX_METAL_STRICT_ARCHIVE_WRITES=1 MIX_PREWARM_RETRY_ARCHIVE=1 \
        FIXTURE_MESH_ARCHIVE_FAILURE="$outcome" FIXTURE_WARM_CALLS="$fixture/failed-$outcome-calls" \
        MIX_PREWARM_LOG_FILE="$fixture/failed-$outcome.log" warm) >"$fixture/failed-$outcome.out" 2>&1; then
        echo 'strict preparation accepted a failed archive retry' >&2
        exit 1
    fi
    [ "$(wc -l < "$fixture/failed-$outcome-calls")" -eq 2 ]
    if grep -q '^mixVI prewarm coverage ' "$fixture/failed-$outcome.log"; then exit 1; fi
done
grep -q 'prebuild could not save every queued Metal pipeline' "$fixture/failed-always.out"
grep -q 'archive retry changed shader or pipeline coverage' "$fixture/failed-degraded.out"
grep -q 'archive retry changed shader or pipeline coverage' "$fixture/failed-different.out"

unset MIX_PREWARM_REBUILD
printf '# unique archive warning profile\n' >> mix.toml
FIXTURE_ARCHIVE_WRITE_FAILURES=2 FIXTURE_WARM_CALLS="$fixture/archive-warning-calls" \
    MIX_PREWARM_LOG_FILE="$fixture/archive-warning.log" warm 2>"$fixture/archive-warning.out"
grep -qx 'mixVI archive write failures 2' "$fixture/archive-warning.log"
grep -q '2 pipeline archive writes failed during preparation' "$fixture/archive-warning.out"
MIX_PREWARM_LOG_FILE="$fixture/archive-warning-reused.log" warm 2>"$fixture/archive-warning-reused.out"
grep -qx 'mixVI prewarm reused' "$fixture/archive-warning-reused.log"
grep -qx 'mixVI archive write failures 2' "$fixture/archive-warning-reused.log"
grep -Fxq '  unresolved shader-pack record Compute(2646): pack compute program uses a wave halt' "$fixture/archive-warning-reused.log"
grep -Fxq '  unresolved shader-pack record Compute(2646): pack compute program uses a wave halt' "$fixture/archive-warning-reused.out"
grep -q '2 pipeline archive writes failed during preparation' "$fixture/archive-warning-reused.out"
[ "$(cat "$fixture/archive-warning-calls")" = warm ]
if MIX_METAL_STRICT_ARCHIVE_WRITES=1 FIXTURE_ARCHIVE_WRITE_FAILURES=2 FIXTURE_WARM_CALLS="$fixture/archive-warning-calls" \
    MIX_PREWARM_LOG_FILE="$fixture/archive-strict.log" warm 2>"$fixture/archive-strict.out"; then
    echo 'strict preparation accepted an incomplete archive' >&2
    exit 1
fi
grep -q 'prebuild could not save every queued Metal pipeline' "$fixture/archive-strict.out"
[ "$(wc -l < "$fixture/archive-warning-calls")" -eq 2 ]
unset FIXTURE_ARCHIVE_WRITE_FAILURES MIX_METAL_STRICT_ARCHIVE_WRITES

printf '# missing archive completion counters\n' >> mix.toml
(FIXTURE_ARCHIVE_NO_REPORT=1 FIXTURE_WARM_CALLS="$fixture/no-report-calls" \
    MIX_PREWARM_LOG_FILE="$fixture/no-report-relaxed.log" warm)
if (MIX_METAL_STRICT_ARCHIVE_WRITES=1 FIXTURE_ARCHIVE_NO_REPORT=1 FIXTURE_WARM_CALLS="$fixture/no-report-calls" \
    MIX_PREWARM_LOG_FILE="$fixture/no-report-strict.log" warm) 2>"$fixture/no-report-strict.out"; then
    echo 'strict preparation accepted missing archive completion counters' >&2
    exit 1
fi
[ "$(wc -l < "$fixture/no-report-calls")" -eq 2 ]
grep -q 'prebuild did not report archive writes' "$fixture/no-report-strict.out"
if grep -qx 'mixVI prewarm reused' "$fixture/no-report-strict.log"; then exit 1; fi

printf '# verify archive confirmation on retry\n' >> mix.toml
(MIX_METAL_STRICT_ARCHIVE_WRITES=1 MIX_PREWARM_RETRY_ARCHIVE=1 FIXTURE_ARCHIVE_NO_REPORT=once \
    FIXTURE_WARM_CALLS="$fixture/no-report-retry-calls" MIX_PREWARM_LOG_FILE="$fixture/no-report-retry.log" warm)
grep -qx 'mixVI prewarm retrying archives' "$fixture/no-report-retry.log"
grep -qx 'mixVI prewarm coverage 1 3' "$fixture/no-report-retry.log"
(MIX_METAL_STRICT_ARCHIVE_WRITES=1 FIXTURE_WARM_CALLS="$fixture/no-report-retry-calls" \
    MIX_PREWARM_LOG_FILE="$fixture/no-report-retry-reused.log" warm)
grep -qx 'mixVI prewarm reused' "$fixture/no-report-retry-reused.log"
[ "$(wc -l < "$fixture/no-report-retry-calls")" -eq 2 ]

printf '# verify a retry without confirmation still fails\n' >> mix.toml
if (MIX_METAL_STRICT_ARCHIVE_WRITES=1 MIX_PREWARM_RETRY_ARCHIVE=1 FIXTURE_ARCHIVE_NO_REPORT=1 \
    FIXTURE_WARM_CALLS="$fixture/no-report-twice-calls" MIX_PREWARM_LOG_FILE="$fixture/no-report-twice.log" \
    warm) 2>"$fixture/no-report-twice.out"; then
    echo 'strict preparation accepted missing archive confirmation on retry' >&2
    exit 1
fi
grep -q 'archive retry did not report archive writes' "$fixture/no-report-twice.out"
[ "$(wc -l < "$fixture/no-report-twice-calls")" -eq 2 ]
if grep -q '^mixVI prewarm coverage ' "$fixture/no-report-twice.log"; then exit 1; fi

printf '# use only the Metal 4 archive\n' >> mix.toml
mv "$MIX_METAL_CACHE/metal-cache-v1-fixture/pipelines.metallib" \
   "$MIX_METAL_CACHE/metal-cache-v1-fixture/pipelines-metal4-100.metallib"
if FIXTURE_WARM_CALLS="$fixture/metal4-calls" MIX_PREWARM_LOG_FILE="$fixture/metal4.log" warm 2>"$fixture/metal4.out"; then
    echo 'standard preparation accepted an opt-in Metal 4 archive' >&2
    exit 1
fi
grep -q 'prepared shaders or Metal archives are missing' "$fixture/metal4.out"
MIX_METAL4_PREBUILD_ARCHIVE=1 FIXTURE_WARM_CALLS="$fixture/metal4-calls" MIX_PREWARM_LOG_FILE="$fixture/metal4.log" warm
MIX_METAL4_PREBUILD_ARCHIVE=1 MIX_PREWARM_LOG_FILE="$fixture/metal4-reuse.log" warm
grep -qx 'mixVI prewarm reused' "$fixture/metal4-reuse.log"
[ "$(wc -l < "$fixture/metal4-calls")" -eq 2 ]
printf 'Metal launch, cache reuse, full shader rebuild, and early pipeline checks passed\n'
