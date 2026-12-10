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
cat > "$fixture/wine/bin/wine" <<'EOF'
#!/bin/sh
printf '%s %s %s %s\n' "$2" "${MTL_HUD_ENABLED-unset}" "${MIX_METAL_FPS_OVERLAY-unset}" \
    "${MIX_ALPHA_LIGHT-unset}"
if [ -n "${FIXTURE_PREPARED_CACHE:-}" ]; then
    [ "$MIX_METAL_CACHE" = "$FIXTURE_PREPARED_CACHE" ] &&
        [ "$MIX_SHADER_CACHE_DIR" = "Z:$FIXTURE_PREPARED_CACHE/shaders" ] || exit 1
fi
EOF
cat > "$fixture/tools/macos/prewarm-metal.sh" <<'EOF'
[ "${FIXTURE_PREPARE_FAIL:-0}" != 1 ] || exit 3
if [ "${MIX_PREWARM_REBUILD:-0}" = 1 ]; then
    printf '%s\n' "$FIXTURE_PREPARED_CACHE"
else
    printf 'prewarm %s %s\n' "${MTL_HUD_ENABLED-unset}" "${MIX_METAL_FPS_OVERLAY-unset}"
fi
EOF
cat > "$fixture/tools/macos/run-game-mode.sh" <<'EOF'
printf 'fullscreen launch\n'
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
unset MIX_METAL_EXTEND_ARCHIVE MIX_METAL_PREBUILD_ARCHIVE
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
check 'prewarm unset 1
run unset 1 0' fixture.exe
unset MIX_ALPHA_LIGHT
MIX_METAL_HUD=1 check 'translate unset 1 1' --prebuild "$fixture/shader-pack"
MIX_METAL_HUD=1 check 'prewarm unset 1' --prepare fixture.exe
if FIXTURE_PREPARE_FAIL=1 MIX_GAME_MODE=0 sh "$fixture/tools/macos/play-main-mac.sh" fixture.exe > "$fixture/failed-play"; then
    echo 'play unexpectedly succeeded after failed preparation' >&2
    exit 1
fi
[ ! -s "$fixture/failed-play" ]
unset MIX_GAME_MODE
MIX_METAL_HUD=1 check 'prewarm unset 1
fullscreen launch
run 1 0 1' fixture.exe
MIX_GAME_MODE=1 check 'translate unset 1 1' --prebuild "$fixture/shader-pack"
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
if [ "${MIX_PREWARM_REBUILD:-0}" = 1 ]; then
    shader_cache="${MIX_SHADER_CACHE_DIR#Z:}/fixture"
    archive="$MIX_METAL_CACHE/metal-cache-v1-fixture/pipelines.metallib"
    [ "$shader_cache" = "$MIX_METAL_CACHE/shaders/fixture" ]
    [ ! -e "$shader_cache" ]
    [ ! -e "$archive" ]
    mkdir -p "$shader_cache/ab" "$(dirname "$archive")"
    printf 'fresh\n' > "$shader_cache/ab/entry"
    printf 'fresh\n' > "$archive"
    printf 'containers  1 in 0.1 s: 0 already cached, 1 translated, 0 refused\n'
fi
printf 'cache  %s (1 MB)\n' "$shader_cache"
printf 'mix_metal: prebuild archive queue waits=0 saturated_skips=%s rescue_dropped=%s hits=0 misses=1\n' \
    "${FIXTURE_ARCHIVE_SKIPS:-0}" "${FIXTURE_ARCHIVE_DROPS:-0}"
printf '%s\n' "${FIXTURE_QUEUED:-1} of ${FIXTURE_QUEUED:-1} pipelines to make (100%), 1 native Metal states resolved" \
    'pipelines  1 in the pack, fixture: 1 native Metal pipeline states resolved (complete)'
EOF
chmod +x "$fixture/bin/prebuild"
warm() {
    sh "$root/tools/macos/prewarm-metal.sh" "$fixture/bin/prebuild" "$fixture/mix.exe" "$FIXTURE_TITLE"
}
cd "$fixture"
printf '# fixture config\n' > mix.toml
MIX_METAL_HUD=0 MIX_PREWARM_LOG_FILE="$fixture/prepare.log" warm
MIX_METAL_HUD=1 MIX_GAME_MODE=1 MIX_APP_NAME=mixVI MIX_CONFIG="Z:$fixture/mix.toml" \
    MIX_DATA_DIR="Z:$fixture/launch data" MIX_INPUT_SCRIPT="Z:$fixture/route" \
    MIX_INPUT_RECORD="Z:$fixture/recording" MIX_KEYS_FILE="Z:$fixture/shared controls" MIX_SHOTS="$fixture/shots" \
    MIX_SHOT_TIMES=120 MIX_SHOT_GAME=180,210 MIX_GIT_COMMIT=fixture MIX_GIT_BRANCH=main \
    MIX_LOG=info MIX_LOG_WINDOW=1 MIX_PREWARM_LOG_FILE="$fixture/launch.log" warm
grep -qx 'mixVI prewarm reused' "$fixture/launch.log"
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
first=$(warm)
[ -s "$first/shaders/fixture/ab/entry" ]
[ -s "$first/metal-cache-v1-fixture/pipelines.metallib" ]
mkdir "$first/pipelines"
key0=0123456789abcdef0123456789abcdef
key1=fedcba9876543210fedcba9876543210
printf '%s\n' "$key0" invalid "$key1" "$key0" > "$first/pipelines/early-pipelines.txt"
[ "$(MIX_METAL_HUD=1 warm)" = "$first" ]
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
printf 'another title update\n' > "$FIXTURE_TITLE"
third=$(warm)
[ "$third" != "$second" ]
[ ! -e "$third/pipelines/early-pipelines.txt" ]
[ "$(wc -l < "$FIXTURE_WARM_CALLS")" -eq 8 ]
printf 'Metal launch, cache reuse, full shader rebuild, and early pipeline checks passed\n'
