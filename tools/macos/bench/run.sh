#!/bin/bash
# One bounded, measured mixVI run: a fixed duration, a fixed measurement window,
# a self-describing log, and one row in the results table.
#
#   tools/macos/bench/run.sh [options] -- <game executable> [launcher arguments]
#
# Options
#   --seconds S      the bound on the whole run, in seconds (default 600)
#   --window A:B     the measurement window, seconds after `gameinput: GameInputCreate`
#                    in the log (default 60:590: skip the loading, stop with margin)
#   --label NAME     the run's id (default bench-<utc>)
#   --out DIR        the run's folder (default ~/mixVI-runs/<label>)
#   --arm NAME       which arm of a batch this is (default control)
#   --batch ID       the batch id, so a summary can find its rows
#   --scene NAME     the scene label recorded in the row (default -)
#   --shots S        save the presented image every S seconds into <out>/shots
#   --shots-at LIST  save it at those game seconds (comma-separated), the clock
#                    an input script's `clock game` counts in, so two runs reach
#                    the same place whatever their frame rate (see --shots)
#   --set K=V        a switch for this run only (repeatable)
#   --keep NAME      an inherited variable to keep past the scrub (repeatable)
#   --print          print the header and the command, run nothing
#
# Rules this script exists to enforce:
#   * one game process at a time, through `/usr/bin/lockf` on
#     ~/Library/Caches/mix-macos/game.lock (a queued run waits, it never fails);
#   * `--set MIX_PREWARM=1` prepares the same profile before the timer starts;
#   * the switches are scrubbed to a known set, so a stray export cannot make one
#     arm differ in more than the switch it means to compare;
#   * the header (commit, dirty flag, every live MIX_*, chip, macOS, cache
#     state) is written into the run's log, so a log found later explains itself;
#   * swap and memory pressure are sampled every 10 s;
#   * the row goes to ~/mixVI-reports/results.tsv, and the log and screenshots to
#     ~/mixVI-runs/<label>/: never into Git.
set -u

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
runs_root="${MIXVI_RUNS:-$HOME/mixVI-runs}"
reports="${MIXVI_REPORTS:-$HOME/mixVI-reports}"
lock="${MIX_GAME_LOCK:-$HOME/Library/Caches/mix-macos/game.lock}"

seconds=600
window="60:590"
label=""
out=""
arm="control"
batch="-"
scene="-"
shot_every=0
shot_game=""
print_only=0
sets=()
keeps=()
exe=""
extra=()

usage() {
    sed -n '2,30p' "$0" | sed -n 's/^# \{0,1\}//p'
}

while [ $# -gt 0 ]; do
    case "$1" in
        --seconds) seconds="${2:?}"; shift 2 ;;
        --window) window="${2:?}"; shift 2 ;;
        --label) label="${2:?}"; shift 2 ;;
        --out) out="${2:?}"; shift 2 ;;
        --arm) arm="${2:?}"; shift 2 ;;
        --batch) batch="${2:?}"; shift 2 ;;
        --scene) scene="${2:?}"; shift 2 ;;
        --shots) shot_every="${2:?}"; shift 2 ;;
        --shots-at) shot_game="${2:?}"; shift 2 ;;
        --set) sets[${#sets[@]}]="${2:?}"; shift 2 ;;
        --keep) keeps[${#keeps[@]}]="${2:?}"; shift 2 ;;
        --print) print_only=1; shift ;;
        --help|-h) usage; exit 0 ;;
        --) shift; exe="${1:-}"; shift; extra=("$@"); break ;;
        *) echo "run.sh: unknown option $1 (see --help)" >&2; exit 2 ;;
    esac
done
[ -n "$exe" ] || { echo "run.sh: no game executable; put it after -- (see --help)" >&2; exit 2; }
# A Windows executable usually has no execute bit here (Wine does not need one),
# so this asks for a readable file, not an executable one.
[ -f "$exe" ] && [ -r "$exe" ] || { echo "run.sh: not a readable file: $exe" >&2; exit 2; }

# A run is only comparable with a known environment: keep what a Mac needs, drop
# every inherited MIX_*, then set this bench's own profile.
# `MIX_INPUT_SCRIPT` is kept because a route is an input to the run, not a
# performance switch: `--set` would work too, but a route already exported before
# the run means what it says.
kept() {
    case "$1" in
        MIX_GAME_DIR|MIX_CONFIG|MIX_METAL_CACHE|MIX_CACHE_DIR|MIX_METAL_BRIDGE_DIR|MIX_MSC_LIB|MIX_INPUT_SCRIPT|WINEPREFIX|WINE) return 0 ;;
    esac
    for wanted in ${keeps[@]+"${keeps[@]}"}; do
        [ "$1" = "$wanted" ] && return 0
    done
    return 1
}
kept_list=()
for name in $(compgen -e); do
    kept "$name" && kept_list[${#kept_list[@]}]="$name=${!name}"
done
for name in $(compgen -e); do
    case "$name" in MIX_*) unset "$name" ;; esac
done
for entry in ${kept_list[@]+"${kept_list[@]}"}; do export "$entry"; done

# The measured profile, the same in every arm unless --set says otherwise.
# MIX_PREWARM=0 is deliberate: the prepared caches are on disk and shared, and
# the prewarm's completeness gate belongs before a session, not inside a timed run.
export MIX_MIXVI_PROFILE=1
export MIX_GPU=metal
export MIX_HEADLESS=1
export MIX_LOG="${MIX_LOG:-info}"
export MIX_METAL_STATS=1
export MIX_METAL_PIPELINE_MISS_LOG=1
export MIX_PREWARM=0
# Unattended runs make no sound; the title still mixes its audio, so CPU load is
# unchanged (crates/mix_hle/src/modules/audio/mute.rs). --set MIX_MUTE=0 plays it.
export MIX_MUTE=1
for assignment in ${sets[@]+"${sets[@]}"}; do
    case "$assignment" in
        *=*) export "$assignment" ;;
        *) export "$assignment=1" ;;
    esac
done

[ -n "$label" ] || label="bench-$(date -u +%Y%m%d-%H%M%S)"
[ -n "$out" ] || out="$runs_root/$label"
mkdir -p "$out" || exit 1
shots_dir="$out/shots"
if [ "$shot_every" != 0 ] || [ -n "$shot_game" ]; then
    mkdir -p "$shots_dir"
    export MIX_SHOTS="$shots_dir"
fi
if [ "$shot_every" != 0 ]; then
    times=""
    at="$shot_every"
    while [ "$at" -le "${seconds%%.*}" ]; do
        times="${times:+$times,}$at"
        at=$((at + shot_every))
    done
    export MIX_SHOT_TIMES="$times"
fi
# The game clock's list goes through as it was given: it is the route's own
# clock, not a wall clock the bound could turn into a list.
[ -z "$shot_game" ] || export MIX_SHOT_GAME="$shot_game"

switches="$(env | grep '^MIX_' | sort)"
switches_hash="$(printf '%s\n' "$switches" | shasum -a 256 | cut -c1-16)"
commit="$(git -C "$repo" rev-parse --short HEAD 2>/dev/null || echo -)"
dirty="$(git -C "$repo" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
chip="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo -)"
memory_gb="$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))"
macos="$(sw_vers -productVersion 2>/dev/null || echo -) ($(sw_vers -buildVersion 2>/dev/null || echo -))"
wine="${WINE:-}"
if [ -z "$wine" ]; then
    for candidate in "$repo/target/wine-cx/bin/wine" "$HOME/Library/Caches/mix-macos/target/wine-cx/bin/wine"; do
        [ -x "$candidate" ] && { wine="$candidate"; break; }
    done
fi
[ -n "$wine" ] || wine=-
wine_version="$([ "$wine" = - ] && echo - || "$wine" --version 2>/dev/null || echo -)"
gptk="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' \
    "$HOME/Library/Caches/mix-macos/target/wine-cx/lib/external/D3DMetal.framework/Versions/A/Resources/Info.plist" \
    2>/dev/null || echo -)"
metal_cache="${MIX_METAL_CACHE:-$HOME/Library/Caches/mixVI/Radicle}"
if [ "$print_only" = 0 ] && [ "${MIX_PREWARM:-0}" = 1 ]; then
    echo "run.sh: preparing the cache before timing, log at $out/preparation.log" >&2
    if ! MIX_PREWARM_LOG_FILE="$out/preparation.log" /usr/bin/lockf -k "$lock" \
        "$repo/tools/macos/play-main-mac.sh" --prepare "$exe" ${extra[@]+"${extra[@]}"} \
        >"$out/preparation-runner.log" 2>&1; then
        tail -n 12 "$out/preparation-runner.log" >&2
        exit 1
    fi
fi
cache_state() {
    [ -d "$1" ] || { echo "-"; return; }
    printf '%s MiB in %s files, newest %s' \
        "$(du -sm "$1" 2>/dev/null | cut -f1)" \
        "$(find "$1" -type f 2>/dev/null | wc -l | tr -d ' ')" \
        "$(find "$1" -type f -exec stat -f '%m %Sm' -t '%Y-%m-%d' {} + 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)"
}
receipts="$(find "$metal_cache/prewarm" -name '*.ready' 2>/dev/null | wc -l | tr -d ' ')"
# The native bridge is half of what a Metal run measures, and it is a build
# product: name it and hash it, so a row says which one it ran.
bridge="${MIX_METAL_BRIDGE_DIR:-$repo/target/metal}/x86_64-unix/mix_metal.so"
bridge_state="$bridge"
[ -f "$bridge" ] && bridge_state="$bridge ($(shasum -a 256 "$bridge" | cut -c1-16), $(stat -f '%Sm' -t '%Y-%m-%dT%H:%M' "$bridge"))"
# The route a run plays, with its hash: the same path can hold a different route.
input_script="${MIX_INPUT_SCRIPT:--}"
route_file="${MIX_INPUT_SCRIPT:-}"
# The Windows runtime reads Z: paths. Hash the same file on the Mac side.
case "$route_file" in
    [Zz]:*) route_file="$(printf '%s' "${route_file#??}" | tr '\\' '/')" ;;
esac
[ -f "$route_file" ] && input_script="$input_script ($(shasum -a 256 "$route_file" | cut -c1-16))"
# The lock is taken outside the bound, so a queued run waits for the game lock
# without spending the bound it was given: `--seconds` counts the run, never the
# queue. It also means the lock is held for exactly the game's life.
command_line=("$repo/tools/macos/play-main-mac.sh" "$exe" ${extra[@]+"${extra[@]}"})
invocation=(/usr/bin/lockf -k "$lock" python3 "$here/bounded.py" --seconds "$seconds"
    --samples "$out/samples.tsv" --status "$out/status.txt" -- "${command_line[@]}")

{
    echo "# mixVI bench run $label"
    echo "utc              $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "commit           $commit"
    echo "dirty_files      $dirty"
    echo "switches_hash    $switches_hash"
    echo "chip             $chip"
    echo "memory_gb        $memory_gb"
    echo "macos            $macos"
    echo "wine             $wine ($wine_version)"
    echo "gptk             $gptk"
    echo "metal_cache      $metal_cache"
    echo "metal_bridge     $bridge_state"
    echo "metal_cache_state $([ -d "$metal_cache" ] && cache_state "$metal_cache" || echo -)"
    echo "shader_cache_state $([ -d "$HOME/Library/Caches/mix-macos/cache" ] && cache_state "$HOME/Library/Caches/mix-macos/cache" || echo -)"
    echo "prewarm_receipts $receipts"
    echo "input_script     $input_script"
    echo "lock             $lock"
    echo "seconds          $seconds"
    echo "window           $window"
    echo "shots            $([ "$shot_every" = 0 ] && echo - || echo "$shots_dir every ${shot_every}s")"
    echo "shots_at         $([ -z "$shot_game" ] && echo - || echo "$shots_dir at $shot_game game s")"
    echo "arm              $arm"
    echo "batch            $batch"
    echo "command          ${invocation[*]}"
    echo "switches:"
    printf '%s\n' "$switches" | sed 's/^/  /'
} > "$out/header.txt"

if [ "$print_only" = 1 ]; then
    cat "$out/header.txt"
    exit 0
fi

cat "$out/header.txt" > "$out/game.log"
echo "run.sh: log at $out/game.log, waiting for $lock" >&2
started="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
"${invocation[@]}" >> "$out/game.log" 2>&1
status_text="$(cat "$out/status.txt" 2>/dev/null || echo 'status=-')"
echo "run.sh: $status_text" >&2

run_exit="$(printf '%s\n' "$status_text" | sed -n 's/.*status=\([^ ]*\).*/\1/p')"
[ -n "$run_exit" ] || run_exit="-"

shot_count="$(find "$shots_dir" -name '*.png' 2>/dev/null | wc -l | tr -d ' ')"
[ "$shot_every" = 0 ] || echo "run.sh: $shot_count screenshots in $shots_dir" >&2

python3 "$here/report.py" --log "$out/game.log" --results "$reports/results.tsv" \
    --run-id "$label" --commit "$commit" --dirty "$dirty" --switches "$switches_hash" \
    --arm "$arm" --batch "$batch" --seconds "$seconds" --window "$window" \
    --exit "$run_exit" --samples "$out/samples.tsv" --scene "$scene" --shots "$shots_dir"
echo "run.sh: $label started $started, $status_text, log $out/game.log" >&2
exit 0
