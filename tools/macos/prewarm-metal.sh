#!/bin/sh
# Keep the profiles that use this gate on a consistently warmed Metal cache.
set -eu

wine=$1
exe=$2
title=$3

fail() {
    printf 'Metal prewarm: %s\n' "$1" >&2
    if [ -n "${window_pid:-}" ]; then
        printf '\nMIXVI prewarm failed: %s\n' "$1" >>"$log"
        wait "$window_pid" || :
    fi
    exit 1
}

start_loading() {
    [ "${VICTORY_PREWARM_WINDOW:-1}" != 0 ] || return 0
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
        printf '\nMIXVI prewarm ready\n' >>"$log"
        wait "$window_pid" || :
    fi
}

posix_path() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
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

[ -z "${VICTORY_METAL_NO_CACHE+x}" ] && [ "${VICTORY_METAL_NO_ARCHIVE:-0}" != 1 ] ||
    fail 'shader warming requires Metal caching and binary archives'

cache_dir=$(posix_path "${VICTORY_METAL_CACHE:-${VICTORY_CACHE_DIR:-}}")
case "$cache_dir" in /*) ;; *) fail 'set VICTORY_METAL_CACHE to an absolute cache path' ;; esac
receipts="$cache_dir/prewarm"
mkdir -p "$receipts"
if [ "${4:-}" != locked ]; then
    exec /usr/bin/lockf -k "$receipts/prewarm.lock" sh "$0" "$wine" "$exe" "$title" locked
fi
title_path=$(posix_path "$title")
[ -f "$title_path" ] || fail "game executable missing at $title_path"
pack_path=$(posix_path "${VICTORY_PREWARM_PACK:-$(dirname "$title_path")/shaders.rpf}")
[ -f "$pack_path" ] || fail "shader pack missing at $pack_path"
pack_dir=$(cd "$(dirname "$pack_path")" && pwd -P)
pack_path="$pack_dir/$(basename "$pack_path")"

pack_version=$(stat -f '%d:%i:%z:%m:%c' "$pack_path")
binary_id=$(shasum -a 256 "$exe")
converter_id=$(stat -f '%d:%i:%z:%m:%c' "${VICTORY_MSC_LIB:?set VICTORY_MSC_LIB}")
bridge=$(posix_path "${VICTORY_METAL_DLL:?set VICTORY_METAL_DLL}")
bridge_id=$(stat -f '%d:%i:%z:%m:%c' "$bridge")
unix_bridge="$(dirname "$(dirname "$bridge")")/x86_64-unix/victory_metal.so"
unix_bridge_id=$(stat -f '%d:%i:%z:%m:%c' "$unix_bridge")
host_build=$(sw_vers -buildVersion)
wine_id=$(stat -f '%d:%i:%z:%m:%c' "$wine")
config_path=$(posix_path "${VICTORY_CONFIG:-victory.toml}")
config_id=
[ ! -f "$config_path" ] || config_id=$(shasum -a 256 "$config_path")
profile=$(
    env | LC_ALL=C sort | sed -n '/^VICTORY_PREWARM_WINDOW=/d; /^VICTORY_/p'
)
fingerprint=$(
    printf '%s\n' "$WINEPREFIX" "$wine_id" "$binary_id" "$config_id" "$pack_path" "$pack_version" \
        "$converter_id" "$bridge_id" "$unix_bridge_id" "$host_build" "$profile" |
        shasum -a 256 | cut -d ' ' -f 1
)

receipt="$receipts/$fingerprint.ready"
if [ "${VICTORY_PREWARM_EARLY_ONLY:-0}" != 1 ] && [ -s "$receipt" ]; then
    shader_dir=$(sed -n '1p' "$receipt")
    if has_shader_entries "$shader_dir" && [ -n "$(sed -n '2p' "$receipt")" ] &&
        tail -n +2 "$receipt" | while IFS= read -r archive; do [ -s "$archive" ] || exit 1; done; then
        printf 'Metal prewarm: using the prepared shader and pipeline caches\n' >&2
        if [ "${VICTORY_PREWARM_WINDOW:-1}" != 0 ]; then
            log=$(mktemp "$receipts/prewarm.XXXXXXXX")
            printf 'MIXVI prewarm reused\n' >"$log"
            start_loading
            finish_loading
        fi
        exit 0
    fi
fi

log=$(mktemp "$receipts/prewarm.XXXXXXXX")
printf 'Metal prewarm: preparing shaders and pipelines for this build and profile\n' >&2
printf 'Metal prewarm: log at %s\n' "$log" >&2
start_loading
status=0
VICTORY_METAL_PREBUILD_EARLY_ONLY="${VICTORY_PREWARM_EARLY_ONLY:-0}" \
    "$wine" "$exe" translate "Z:$pack_path" --cache --pipelines >"$log" 2>&1 || status=$?
summary=$(sed -n '/^pipelines  *[0-9][0-9]* in the pack, .*: [1-9][0-9]* native Metal pipeline states resolved (complete)$/p' "$log")
if [ "$status" -ne 0 ]; then
    tail -12 "$log" >&2
    fail "prebuild exited with status $status"
fi
[ -n "$summary" ] || fail 'prebuild did not finish resolving native Metal pipelines'
queued=$(sed -n 's/.* of \([0-9][0-9]*\) pipelines to make (100%), .* native Metal states resolved$/\1/p' "$log" | tail -1)
resolved=$(printf '%s\n' "$summary" | sed -n 's/.*: \([0-9][0-9]*\) native Metal pipeline states resolved (complete)$/\1/p')
[ "$queued" = "$resolved" ] || fail "prebuild resolved ${resolved:-0} of ${queued:-unknown} queued pipelines"
shader_dir=$(sed -n 's/^cache  *\(.*\) ([0-9][0-9]* MB)$/\1/p' "$log")
[ -n "$shader_dir" ] || fail 'prebuild did not report its shader-cache directory'
shader_dir=$(posix_path "$shader_dir")
archives=$(list_metal_archives)
has_shader_entries "$shader_dir" && [ -n "$archives" ] || fail 'prepared shaders or Metal archives are missing'
# A partial prewarm must read the learned list again next launch, since the
# game can add pipeline keys to it after this prebuild exits.
if [ "${VICTORY_PREWARM_EARLY_ONLY:-0}" != 1 ]; then
    stamp=$(mktemp "$receipts/receipt.XXXXXXXX")
    printf '%s\n' "$shader_dir" "$archives" >"$stamp"
    mv -f "$stamp" "$receipt"
fi
printf '%s\n' "$summary" >&2
finish_loading
