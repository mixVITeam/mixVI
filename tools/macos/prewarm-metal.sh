#!/bin/sh
# Keep the profiles that use this gate on a consistently warmed Metal cache.
set -eu

wine=$1
exe=$2
title=$3

fail() {
    printf 'Metal prewarm: %s\n' "$1" >&2
    if [ -n "${window_pid:-}" ]; then
        printf '\nmixVI prewarm failed: %s\n' "$1" >>"$log"
        wait "$window_pid" || :
    fi
    exit 1
}

start_loading() {
    [ "${MIX_PREWARM_WINDOW:-1}" != 0 ] || return 0
    source_dir=$(cd "$(dirname "$0")" && pwd)
    window="$source_dir/../../target/mixvi-prewarm-window"
    if [ ! -x "$window" ] || [ "$source_dir/prewarm-window.swift" -nt "$window" ]; then
        mkdir -p "$(dirname "$window")"
        build=$(mktemp "$(dirname "$window")/prewarm-window.XXXXXXXX")
        if ! swiftc -swift-version 5 "$source_dir/prewarm-window.swift" -o "$build"; then
            printf 'Metal prewarm: loading window unavailable. Follow %s for progress.\n' "$log" >&2
            return 0
        fi
        mv -f "$build" "$window"
    fi
    "$window" "$log" "$$" &
    window_pid=$!
}

finish_loading() {
    if [ -n "${window_pid:-}" ]; then
        printf '\nmixVI prewarm ready\n' >>"$log"
        wait "$window_pid" || :
    fi
}

posix_path() {
    case "$1" in
        /*) printf '%s\n' "$1" | tr '\\\\' '/' ;;
        [zZ]:*) printf '%s\n' "${1#??}" | tr '\\\\' '/' ;;
        [A-Za-z]:*)
            drive=$(printf '%.1s' "$1" | tr '[:upper:]' '[:lower:]')
            tail=$(printf '%s\n' "${1#??}" | tr '\\\\' '/')
            printf '%s/dosdevices/%s:%s\n' "$WINEPREFIX" "$drive" "$tail"
            ;;
        *) printf '%s\n' "$1" ;;
    esac
}

list_metal_archives() {
    for archive in "$cache_dir"/metal-cache-v1-f*/pipelines*.metallib; do
        [ ! -s "$archive" ] || printf '%s\n' "$archive"
    done
}

has_shader_entries() {
    for entry in "$1"/[0-9a-f][0-9a-f]/*; do
        [ -s "$entry" ] && return 0
    done
    return 1
}

seed_early_pipelines() {
    [ "${MIX_PREWARM_SEED_EARLY:-0}" = 1 ] && [ ! -e "$1" ] && [ -s "$early_history" ] || return 0
    previous=$(sed -n '1p' "$early_history")
    [ -s "$previous" ] || return 0
    parent=$(dirname "$1")
    mkdir -p "$parent" || return 0
    seed=$(mktemp "$parent/early.XXXXXXXX") || return 0
    if awk 'length($0)==32 && $0 !~ /[^0-9a-f]/ && !seen[$0]++ { print; if (++n == 8192) exit }' \
        "$previous" >"$seed" && [ -s "$seed" ] && ln "$seed" "$1" 2>/dev/null; then
        printf 'Metal prewarm: restored %s early pipeline keys\n' "$(awk 'END { print NR }' "$seed")" >&2
    fi
    rm -f "$seed"
}

remember_early_pipelines() {
    # The cache path reported by translate is the build inside shaders/.
    target="$(dirname "$(dirname "$1")")/pipelines/early-pipelines.txt"
    seed_early_pipelines "$target"
    if [ ! -s "$target" ] && [ -s "$early_history" ]; then
        previous=$(sed -n '1p' "$early_history")
        [ ! -s "$previous" ] || return 0
    fi
    hint=$(mktemp "$receipts/early-history.XXXXXXXX") || return 0
    if printf '%s\n' "$target" >"$hint" && mv -f "$hint" "$early_history"; then
        return 0
    fi
    rm -f "$hint"
}

[ -z "${MIX_METAL_NO_CACHE+x}" ] && [ "${MIX_METAL_NO_ARCHIVE:-0}" != 1 ] ||
    fail 'shader warming requires Metal caching and binary archives'

cache_dir=$(posix_path "${MIX_METAL_CACHE:-${MIX_CACHE_DIR:-}}")
case "$cache_dir" in /*) ;; *) fail 'set MIX_METAL_CACHE to an absolute cache path' ;; esac
rebuild=${MIX_PREWARM_REBUILD:-0}
receipts="$cache_dir/prewarm"
mkdir -p "$receipts"
if [ "${4:-}" != locked ]; then
    exec /usr/bin/lockf -k "$receipts/prewarm.lock" sh "$0" "$wine" "$exe" "$title" locked
fi
title_path=$(posix_path "$title")
[ -f "$title_path" ] || fail "game executable missing at $title_path"
title_dir=$(cd "$(dirname "$title_path")" && pwd -P)
title_path="$title_dir/$(basename "$title_path")"
pack_path=$(posix_path "${MIX_PREWARM_PACK:-$title_dir/shaders.rpf}")
[ -f "$pack_path" ] || fail "shader pack missing at $pack_path"
pack_dir=$(cd "$(dirname "$pack_path")" && pwd -P)
pack_path="$pack_dir/$(basename "$pack_path")"

pack_version=$(stat -f '%d:%i:%z:%m:%c' "$pack_path")
title_version=$(stat -f '%d:%i:%z:%m:%c' "$title_path")
title_key=$(printf '%s\n' "$title_path" "$title_version" "$pack_path" "$pack_version" "${MIX_CONSOLE:-}" | shasum -a 256 | cut -d ' ' -f 1)
early_history="$receipts/early-$title_key.path"
binary_id=$(shasum -a 256 "$exe")
converter_id=$(stat -f '%d:%i:%z:%m:%c' "${MIX_MSC_LIB:?set MIX_MSC_LIB}")
bridge=$(posix_path "${MIX_METAL_DLL:?set MIX_METAL_DLL}")
bridge_id=$(stat -f '%d:%i:%z:%m:%c' "$bridge")
unix_bridge="$(dirname "$(dirname "$bridge")")/x86_64-unix/mix_metal.so"
unix_bridge_id=$(stat -f '%d:%i:%z:%m:%c' "$unix_bridge")
host_build=$(sw_vers -buildVersion)
wine_id=$(stat -f '%d:%i:%z:%m:%c' "$wine")
config_path=${MIX_CONFIG:-}
if [ -z "$config_path" ]; then
    config_path=mix.toml
    [ -f "$config_path" ] || config_path=victory.toml
fi
config_path=$(posix_path "$config_path")
config_id=
[ -z "${MIX_CONFIG:-}" ] || [ -f "$config_path" ] || fail "configuration missing at $config_path"
[ ! -f "$config_path" ] || config_id=$(shasum -a 256 "$config_path" | cut -d ' ' -f 1)
# A progress log gets a different path on every app launch. The config is
# hashed above, even when the app passes its absolute path to Wine.
# Ignore playback paths and presentation metadata. The prebuild reads the
# title, shader pack and translation settings before gameplay starts.
profile=$(
    env | LC_ALL=C sort | sed -n \
        -e '/^MIX_PREWARM_WINDOW=/d; /^MIX_PREWARM_LOG_FILE=/d; /^MIX_PREWARM_BUILD_ROOT=/d' \
        -e '/^MIX_CONFIG=/d; /^MIX_METAL_HUD=/d; /^MIX_METAL_FPS_OVERLAY=/d; /^MIX_GAME_MODE=/d' \
        -e '/^MIX_APP_NAME=/d; /^MIX_APP_ICON=/d; /^MIX_LOG=/d; /^MIX_LOG_WINDOW=/d' \
        -e '/^MIX_DATA_DIR=/d; /^MIX_INPUT_SCRIPT=/d; /^MIX_INPUT_RECORD=/d; /^MIX_KEYS_FILE=/d' \
        -e '/^MIX_SHOTS=/d; /^MIX_SHOT_TIMES=/d; /^MIX_SHOT_GAME=/d' \
        -e '/^MIX_GIT_COMMIT=/d; /^MIX_GIT_BRANCH=/d; /^MIX_/p'
)
archive_prebuild="${MIX_METAL_PREBUILD_ARCHIVE:-1}"
archive_extension="${MIX_METAL_EXTEND_ARCHIVE:-1}"
fingerprint=$(
    printf '%s\n' "$WINEPREFIX" "$wine_id" "$binary_id" "$config_id" "$pack_path" "$pack_version" \
        "$title_path" "$title_version" "$converter_id" "$bridge_id" "$unix_bridge_id" "$host_build" "$profile" \
        "$archive_prebuild" "$archive_extension"
    if [ "$rebuild" = 1 ]; then
        # Launcher-only changes can affect what gets prepared even when the
        # Rust executable and bridge are byte-for-byte the same.
        source_dir=$(cd "$(dirname "$0")" && pwd)
        shasum -a 256 "$0" "$source_dir/play-main-mac.sh" "$source_dir/mix.sh"
    fi
)
fingerprint=$(printf '%s\n' "$fingerprint" | shasum -a 256 | cut -d ' ' -f 1)

receipt="$receipts/$fingerprint.ready"
build_dir=
if [ -s "$receipt" ]; then
    shader_line=1
    if [ "$rebuild" = 1 ]; then
        shader_line=2
        build_dir=$(sed -n '1p' "$receipt")
    fi
    shader_dir=$(sed -n "${shader_line}p" "$receipt")
    archives_line=$((shader_line + 1))
    valid_build=1
    if [ "$rebuild" = 1 ]; then
        case "$shader_dir" in "$build_dir"/shaders/*) [ -n "$build_dir" ] && [ -d "$build_dir" ] || valid_build=0 ;; *) valid_build=0 ;; esac
    fi
    if [ "$valid_build" = 1 ] && has_shader_entries "$shader_dir" && [ -n "$(sed -n "${archives_line}p" "$receipt")" ] &&
        tail -n "+$archives_line" "$receipt" | while IFS= read -r archive; do [ -s "$archive" ] || exit 1; done; then
        remember_early_pipelines "$shader_dir"
        printf 'Metal prewarm: using the prepared shader and pipeline caches\n' >&2
        if [ -n "${MIX_PREWARM_LOG_FILE:-}" ]; then
            printf 'mixVI prewarm reused\n' >"$MIX_PREWARM_LOG_FILE"
        elif [ "${MIX_PREWARM_WINDOW:-1}" != 0 ]; then
            log=$(mktemp "$receipts/prewarm.XXXXXXXX")
            printf 'mixVI prewarm reused\n' >"$log"
            start_loading
            finish_loading
        fi
        if [ "$rebuild" = 1 ]; then printf '%s\n' "$build_dir"; fi
        exit 0
    fi
fi

if [ "$rebuild" = 1 ]; then
    build_root=$(posix_path "${MIX_PREWARM_BUILD_ROOT:-$receipts/builds}")
    case "$build_root" in /*) ;; *) fail 'set MIX_PREWARM_BUILD_ROOT to an absolute path' ;; esac
    mkdir -p "$build_root"
    build_dir=$(mktemp -d "$build_root/build.XXXXXXXX")
    export MIX_SHADER_CACHE_DIR="Z:$build_dir/shaders"
    export MIX_METAL_CACHE="$build_dir"
    cache_dir="$build_dir"
    seed_early_pipelines "$build_dir/pipelines/early-pipelines.txt"
elif [ -n "${MIX_SHADER_CACHE_DIR:-}" ]; then
    shader_root=$(posix_path "$MIX_SHADER_CACHE_DIR")
    case "$shader_root" in
        /*) seed_early_pipelines "$(dirname "$shader_root")/pipelines/early-pipelines.txt" ;;
    esac
fi

if [ -n "${MIX_PREWARM_LOG_FILE:-}" ]; then
    log=$MIX_PREWARM_LOG_FILE
else
    log=$(mktemp "$receipts/prewarm.XXXXXXXX")
fi
if [ "$rebuild" = 1 ]; then
    printf 'Metal prewarm: rebuilding all shaders and pipelines for this build and profile\n' >&2
else
    printf 'Metal prewarm: preparing shaders and pipelines for this build and profile\n' >&2
fi
printf 'Metal prewarm: log at %s\n' "$log" >&2
start_loading
status=0
# Offline preparation waits for every archive addition when the write queue
# fills. Gameplay can continue to use its asynchronous queue.
MIX_METAL_PREBUILD_ARCHIVE="$archive_prebuild" \
    MIX_METAL_EXTEND_ARCHIVE="$archive_extension" \
    "$wine" "$exe" translate "Z:$pack_path" "Z:$title_path" \
    --cache --pipelines >"$log" 2>&1 || status=$?
summary=$(sed -n '/^pipelines  *[0-9][0-9]* in the pack, .*: [1-9][0-9]* native Metal pipeline states resolved (complete)$/p' "$log")
if [ "$status" -ne 0 ]; then
    tail -12 "$log" >&2
    fail "prebuild exited with status $status"
fi
if [ "$rebuild" = 1 ]; then
    translated=$(sed -n '/^containers .*: 0 already cached, [1-9][0-9]* translated, [0-9][0-9]* refused$/p' "$log")
    [ -n "$translated" ] || fail 'the shader rebuild did not report a fresh translation pass'
    printf '%s\n' "$translated" >&2
fi
[ -n "$summary" ] || fail 'prebuild did not finish resolving native Metal pipelines'
queued=$(sed -n 's/.* of \([0-9][0-9]*\) pipelines to make (100%), .* native Metal states resolved$/\1/p' "$log" | tail -1)
resolved=$(printf '%s\n' "$summary" | sed -n 's/.*: \([0-9][0-9]*\) native Metal pipeline states resolved (complete)$/\1/p')
[ "$queued" = "$resolved" ] || fail "prebuild resolved ${resolved:-0} of ${queued:-unknown} queued pipelines"
lost_entries=$(sed -n '/^mix_metal: prebuild archive queue .*[[:space:]]saturated_skips=[1-9][0-9]*/p; /^mix_metal: prebuild archive queue .*[[:space:]]rescue_dropped=[1-9][0-9]*/p' "$log")
if [ -n "$lost_entries" ]; then
    printf '%s\n' "$lost_entries" >&2
    fail 'prebuild could not save every queued Metal pipeline'
fi
shader_dir=$(sed -n 's/^cache  *\(.*\) ([0-9][0-9]* MB)$/\1/p' "$log")
[ -n "$shader_dir" ] || fail 'prebuild did not report its shader-cache directory'
shader_dir=$(posix_path "$shader_dir")
archives=$(list_metal_archives)
has_shader_entries "$shader_dir" && [ -n "$archives" ] || fail 'prepared shaders or Metal archives are missing'
remember_early_pipelines "$shader_dir"
stamp=$(mktemp "$receipts/receipt.XXXXXXXX")
{
    if [ "$rebuild" = 1 ]; then printf '%s\n' "$build_dir"; fi
    printf '%s\n' "$shader_dir" "$archives"
} >"$stamp"
mv -f "$stamp" "$receipt"
printf '%s\n' "$summary" >&2
finish_loading
if [ "$rebuild" = 1 ]; then printf '%s\n' "$build_dir"; fi
