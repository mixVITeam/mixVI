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
        case "$archive" in
            */pipelines-metal4-*) [ "${MIX_METAL4_PREBUILD_ARCHIVE:-0}" = 1 ] || continue ;;
        esac
        [ ! -s "$archive" ] || printf '%s\n' "$archive"
    done
    return 0
}

unresolved_records() {
    sed -nE '/^  unresolved shader-pack record /p; /^  [0-9]+ more skipped records[.] /p' "$@"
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
    # Rename within the cache volume. External exFAT drives cannot hard-link
    # the seed, and an existing list may already contain newer priorities.
    if awk 'length($0)==32 && $0 !~ /[^0-9a-f]/ && !seen[$0]++ { print; if (++n == 8192) exit }' \
        "$previous" >"$seed" && [ -s "$seed" ] &&
        mv -n "$seed" "$1" && [ ! -e "$seed" ]; then
        printf 'Metal prewarm: restored %s early pipeline keys\n' "$(awk 'END { print NR }' "$1")" >&2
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
# Playback paths, profiling and command encoding do not affect the prepared
# shaders or pipeline descriptors.
# Early priorities change the order of preparation, and receipt reuse still
# restores them through remember_early_pipelines.
# A preset's name adds nothing: the settings it set are in the list below.
profile=$(
    env | LC_ALL=C sort | sed -n \
        -e '/^MIX_PREWARM_WINDOW=/d; /^MIX_PREWARM_LOG_FILE=/d; /^MIX_PREWARM_BUILD_ROOT=/d' \
        -e '/^MIX_PREWARM_SEED_EARLY=/d; /^MIX_PREWARM_IN_APP=/d' \
        -e '/^MIX_PREWARM_RETRY_ARCHIVE=/d; /^MIX_METAL_PRUNE_SCRATCH=/d' \
        -e '/^MIX_METAL_SPARSE_SLOT_LOOKUPS=/d; /^MIX_METAL_CANDIDATE_SLOT_SCAN=/d' \
        -e '/^MIX_METAL_SKIP_UNUSED_CLAMP_SCRATCH=/d' \
        -e '/^MIX_LARP_BATCH_TEXTURE_REQUEUES=/d' \
        -e '/^MIX_LARP_KEEP_SAME_TEXTURE_HANDOFF=/d' \
        -e '/^MIX_METAL_BATCH_FORGET_WRAPS=/d; /^MIX_LARP_PRIORITY_MATERIAL=/d' \
        -e '/^MIX_METAL_STAGING_POOL_IDLE=/d; /^MIX_METAL_ORDERED_RESTORE=/d' \
        -e '/^MIX_XMEM_PUBLISH_GPU_WAITS=/d' \
        -e '/^MIX_METAL_PRESENT_SAMPLES=/d; /^MIX_METAL_FRAMEGEN_SOURCE_GUARD=/d' \
        -e '/^MIX_METAL_CAPTURE_FRAMEGEN_PAIR=/d' \
        -e '/^MIX_GPU_PASS_STATS=/d; /^MIX_METAL_PASS_TIMING=/d; /^MIX_METAL_PASS_TIMING_GAME_WINDOW=/d' \
        -e '/^MIX_PERF_STATS=/d; /^MIX_METAL_TRACE_LONG_GPU_MS=/d' \
        -e '/^MIX_METAL_STALL_DIAGNOSTICS=/d; /^MIX_METAL_STALL_DIAGNOSTICS_MS=/d' \
        -e '/^MIX_METAL_ENCODER_FENCES=/d' \
        -e '/^MIX_METAL_MESH_INDIRECT_SAMPLE=/d; /^MIX_METAL_DEAD_STORES=/d; /^MIX_METAL_MERGE_CLEARS=/d' \
        -e '/^MIX_DSTORAGE_FAST_STORE_CRC=/d; /^MIX_LARP_REUSE_WHOLE_READ=/d; /^MIX_LARP_UPLOAD_TIMING=/d' \
        -e '/^MIX_LARP_PRESERVE_PENDING_MIPS=/d; /^MIX_LARP_REUSE_READY_QUEUE=/d; /^MIX_LARP_SHARE_RETAINED_STAGING=/d' \
        -e '/^MIX_METAL_FAST_TEXTURE_KEYS=/d' \
        -e '/^MIX_DSTORAGE_COMPACT_SCRATCH=/d; /^MIX_METAL_RECT_GS_RETRY=/d; /^MIX_METAL_STAGGER_SWEEP=/d' \
        -e '/^MIX_METAL_PROGRESS_WAIT=/d' \
        -e '/^MIX_CONFIG=/d; /^MIX_METAL_HUD=/d; /^MIX_METAL_FPS_OVERLAY=/d; /^MIX_METAL_COMPILE_HUD=/d; /^MIX_GAME_MODE=/d' \
        -e '/^MIX_APP_NAME=/d; /^MIX_APP_ICON=/d; /^MIX_LOG=/d; /^MIX_LOG_WINDOW=/d' \
        -e '/^MIX_DATA_DIR=/d; /^MIX_INPUT_SCRIPT=/d; /^MIX_INPUT_RECORD=/d; /^MIX_KEYS_FILE=/d; /^MIX_KEY_PROMPTS=/d' \
        -e '/^MIX_CONTROL_HOTKEYS=/d; /^MIX_MOUSE_CAPTURE_TOGGLE=/d' \
        -e '/^MIX_SHOTS=/d; /^MIX_SHOT_TIMES=/d; /^MIX_SHOT_GAME=/d' \
        -e '/^MIX_SET=/d' \
        -e '/^MIX_GIT_COMMIT=/d; /^MIX_GIT_BRANCH=/d; /^MIX_/p'
)
archive_prebuild="${MIX_METAL_PREBUILD_ARCHIVE:-1}"
archive_extension="${MIX_METAL_EXTEND_ARCHIVE:-1}"
strict_archive_writes="${MIX_METAL_STRICT_ARCHIVE_WRITES:-0}"
fingerprint=$(
    printf '%s\n' "$WINEPREFIX" "$wine_id" "$binary_id" "$config_id" "$pack_path" "$pack_version" \
        "$title_path" "$title_version" "$converter_id" "$bridge_id" "$unix_bridge_id" "$host_build" "$profile" \
        "$archive_prebuild" "$archive_extension"
    if [ "$strict_archive_writes" = 1 ]; then
        printf '%s\n' 'confirmed archive flush'
    fi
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
    coverage=
    shader_coverage=
    archive_warning=
    header=$(sed -n '1p' "$receipt")
    case "$header" in
        'mixVI prewarm coverage '*)
            coverage=$header
            shader_line=2
            shader_coverage=$(sed -n '2s/^mixVI shader coverage [0-9][0-9]* [0-9][0-9]*$/&/p' "$receipt")
            if [ -n "$shader_coverage" ]; then shader_line=3; fi
            ;;
    esac
    archive_warning=$(sed -n "${shader_line}s/^mixVI archive write failures [1-9][0-9]*$/&/p" "$receipt")
    if [ -n "$archive_warning" ]; then shader_line=$((shader_line + 1)); fi
    unresolved=$(unresolved_records "$receipt")
    if [ -n "$unresolved" ]; then
        detail_lines=$(printf '%s\n' "$unresolved" | awk 'END { print NR }')
        shader_line=$((shader_line + detail_lines))
    fi
    if [ "$rebuild" = 1 ]; then
        build_dir=$(sed -n "${shader_line}p" "$receipt")
        shader_line=$((shader_line + 1))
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
        log=${MIX_PREWARM_LOG_FILE:-}
        if [ -z "$log" ] && [ "${MIX_PREWARM_WINDOW:-1}" != 0 ]; then
            log=$(mktemp "$receipts/prewarm.XXXXXXXX")
        fi
        if [ -n "$log" ]; then
            printf 'mixVI prewarm reused\n' >"$log"
            if [ -n "$coverage" ]; then printf '%s\n' "$coverage" >>"$log"; fi
            if [ -n "$shader_coverage" ]; then printf '%s\n' "$shader_coverage" >>"$log"; fi
            if [ -n "$archive_warning" ]; then printf '%s\n' "$archive_warning" >>"$log"; fi
            if [ -n "$unresolved" ]; then printf '%s\n' "$unresolved" >>"$log"; fi
        fi
        if [ -n "$unresolved" ]; then printf '%s\n' "$unresolved" >&2; fi
        if [ -n "$archive_warning" ]; then
            printf 'Metal prewarm: %s pipeline archive writes failed during preparation\n' "${archive_warning##* }" >&2
        fi
        if [ -z "${MIX_PREWARM_LOG_FILE:-}" ] && [ -n "$log" ]; then
            start_loading
            finish_loading
        fi
        if [ "$rebuild" = 1 ]; then printf '%s\n' "$build_dir"; fi
        exit 0
    fi
fi

if [ "${MIX_METAL_PRUNE_SCRATCH:-0}" = 1 ]; then
    trap 'sh "$(dirname "$0")/metal-scratch-cleanup.sh" || true' EXIT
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
: >"$log"
start_loading

read_pass() {
    tail -n "+$pass_start" "$log"
}

pass_start=1
pass_rebuild=$rebuild
archive_warning=
while :; do
    status=0
    # Keep the same cache paths for a retry. Offline preparation waits for
    # archive additions when the write queue fills.
    MIX_PREWARM_REBUILD="$pass_rebuild" MIX_METAL_PREBUILD_ARCHIVE="$archive_prebuild" \
        MIX_METAL_EXTEND_ARCHIVE="$archive_extension" \
        "$wine" "$exe" translate "Z:$pack_path" "Z:$title_path" \
        --cache --pipelines >>"$log" 2>&1 || status=$?
    if [ "$status" -ne 0 ]; then
        tail -12 "$log" >&2
        fail "prebuild exited with status $status"
    fi
    if [ "$pass_rebuild" = 1 ]; then
        translated=$(read_pass | sed -n '/^containers .*: 0 already cached, [1-9][0-9]* translated, [0-9][0-9]* refused$/p')
        [ -n "$translated" ] || fail 'the shader rebuild did not report a fresh translation pass'
        printf '%s\n' "$translated" >&2
    fi
    summary=$(read_pass | sed -n '/^pipelines  *[0-9][0-9]* in the pack, .*: [1-9][0-9]* native Metal pipeline states resolved (complete)$/p')
    [ -n "$summary" ] || fail 'prebuild did not finish resolving native Metal pipelines'
    queued=$(read_pass | sed -n 's/.* of \([0-9][0-9]*\) pipelines to make (100%), .* native Metal states resolved$/\1/p' | tail -1)
    resolved=$(printf '%s\n' "$summary" | sed -n 's/.*: \([0-9][0-9]*\) native Metal pipeline states resolved (complete)$/\1/p')
    [ "$queued" = "$resolved" ] || fail "prebuild resolved ${resolved:-0} of ${queued:-unknown} queued pipelines"
    total=$(printf '%s\n' "$summary" | sed -n 's/^pipelines  *\([0-9][0-9]*\) in the pack,.*/\1/p')
    [ "$total" -ge "$resolved" ] || fail 'prebuild returned inconsistent pipeline coverage'
    coverage="mixVI prewarm coverage $resolved $total"
    shader_coverage=$(read_pass | sed -n '/^mixVI shader coverage [0-9][0-9]* [0-9][0-9]*$/p' | tail -1)
    lost_entries=$(read_pass | sed -nE '/^mix_metal: prebuild archive queue .*[[:space:]](saturated_skips|rescue_dropped)=[1-9][0-9]*/p')
    if [ -n "$lost_entries" ]; then
        printf '%s\n' "$lost_entries" >&2
        fail 'prebuild could not save every queued Metal pipeline'
    fi
    write_failures=$(read_pass | sed -nE 's/^mix_metal: prebuild archive queue .* write_failures=([0-9]+) .*/\1/p' | tail -1)
    unresolved=$(read_pass | unresolved_records)
    if [ "$pass_start" -gt 1 ]; then
        [ "$coverage" = "$first_coverage" ] && [ "$shader_coverage" = "$first_shader_coverage" ] &&
            [ "$(printf '%s\n' "$unresolved" | LC_ALL=C sort)" = "$first_unresolved" ] ||
            fail 'archive retry changed shader or pipeline coverage'
        [ -n "$write_failures" ] || fail 'archive retry did not report archive writes'
    fi
    if [ "$strict_archive_writes" = 1 ] && [ -z "$write_failures" ]; then
        [ "${MIX_PREWARM_RETRY_ARCHIVE:-0}" = 1 ] || fail 'prebuild did not report archive writes'
        printf 'Metal prewarm: missing archive write report. Retrying with the prepared shaders\n' >&2
    elif [ -z "$write_failures" ] || [ "$write_failures" = 0 ]; then
        break
    else
        archive_errors=$(read_pass | sed -nE '/^mix_metal: binary archive (addition|replacement|serialization|Metal 4 serialization) failed/p')
        printf '%s\n' "$archive_errors" >&2
        printf 'Metal prewarm: %s pipeline archive writes failed during preparation\n' "$write_failures" >&2
        if [ "$strict_archive_writes" != 1 ]; then
            archive_warning="mixVI archive write failures $write_failures"
            printf '\n%s\n' "$archive_warning" >>"$log"
            break
        fi
        # Metal can reject a mixed archive on the cold pass.
        if [ "${MIX_PREWARM_RETRY_ARCHIVE:-0}" != 1 ] || [ "$pass_rebuild" != 1 ] ||
            ! printf '%s\n' "$archive_errors" | grep -q "^mix_metal: binary archive serialization failed .*expecting 'mesh' stage in pipeline"; then
            fail 'prebuild could not save every queued Metal pipeline'
        fi
        printf 'Metal prewarm: retrying archive serialization with the rebuilt shaders\n' >&2
    fi
    # Keep the first pass's shaders and archives for one fresh Wine process.
    first_coverage=$coverage
    first_shader_coverage=$shader_coverage
    first_unresolved=$(printf '%s\n' "$unresolved" | LC_ALL=C sort)
    printf '\nmixVI prewarm retrying archives\n' >>"$log"
    pass_start=$(( $(wc -l <"$log") + 1 ))
    pass_rebuild=0
done
shader_dir=$(read_pass | sed -n 's/^cache  *\(.*\) ([0-9][0-9]* MB)$/\1/p')
[ -n "$shader_dir" ] || fail 'prebuild did not report its shader-cache directory'
shader_dir=$(posix_path "$shader_dir")
if [ "$rebuild" = 1 ]; then
    case "$shader_dir" in
        "$build_dir"/shaders/*) ;;
        *) fail 'prebuild reported shaders outside the rebuild directory' ;;
    esac
fi
archives=$(list_metal_archives)
has_shader_entries "$shader_dir" && [ -n "$archives" ] || fail 'prepared shaders or Metal archives are missing'
remember_early_pipelines "$shader_dir"
stamp=$(mktemp "$receipts/receipt.XXXXXXXX")
{
    printf '%s\n' "$coverage"
    if [ -n "$shader_coverage" ]; then printf '%s\n' "$shader_coverage"; fi
    if [ -n "$archive_warning" ]; then printf '%s\n' "$archive_warning"; fi
    if [ -n "$unresolved" ]; then printf '%s\n' "$unresolved"; fi
    if [ "$rebuild" = 1 ]; then printf '%s\n' "$build_dir"; fi
    printf '%s\n' "$shader_dir" "$archives"
} >"$stamp"
mv -f "$stamp" "$receipt"
printf '%s\n' "$summary" >&2
if [ -n "$unresolved" ]; then printf '%s\n' "$unresolved" >&2; fi
printf '\n%s\n' "$coverage" >>"$log"
finish_loading
if [ "$rebuild" = 1 ]; then printf '%s\n' "$build_dir"; fi
