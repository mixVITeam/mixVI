#!/bin/bash
# Profiles one or more windows of one MIXVI run: GPU time per pass and per
# shader from Instruments, and a CPU sample of the same seconds, in a report.
#
#   tools/macos/profile/profile.sh <window-start-s> <seconds> [options]
#   tools/macos/profile/profile.sh --window 150:30 --window 400:30 [options]
#
#     --window <start>:<seconds>[:<name>]
#                       profile another window of the same run (repeatable); a
#                       bare <window-start-s> <seconds> is the same as one of these
#     --exe <path>      the game's executable (default $VICTORY_GAME_EXE)
#     --attach <pid>    profile a game that is already running
#     --from launch|frame
#                       what a window's start counts from: the moment the game
#                       begins (default; a wait for another run's lock does not
#                       count) or its first frame
#     --name <text>     a label for the reports' file names
#     --no-trace        skip Instruments (the GPU sections then say so): the CPU
#                       side and the game's own frame lines still land in the report
#     --no-sample       skip `sample` too, so a window measures the title with no
#                       tool attached at all (what a window costs to watch)
#     --set K=V         another environment setting for the launch (repeatable), so
#                       a switch can be A/B'd against the same windows
#
# Each window is the whole Instruments attachment, so <seconds> is how long the GPU
# is watched; `sample` covers the first 20 s of it. A window's own log lines are
# selected by file offset (taken when the window opens and closes), not by
# timestamps, so nothing sits in the game's output path.
#
# Everything lands in ~/MIXVI-reports/profile-<id>/ with each window's report beside
# it at ~/MIXVI-reports/profile-<id>-<window>.md. Traces are tens of MB and the log
# holds game output: both stay outside the repository.
set -eu

here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
out_root="${MIXVI_REPORTS:-$HOME/MIXVI-reports}"
lock="$HOME/Library/Caches/victory-macos/game.lock"
sample_seconds=20
exe="${VICTORY_GAME_EXE:-}"
attach=""
anchor="launch"
name=""
trace_on=1
sample_on=1
extra_env=()
window_start=""
seconds=""
windows=()

usage() { sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
say() { printf 'profile.sh: %s\n' "$*" >&2; }
alive() { [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null; }

while [ $# -gt 0 ]; do
    case "$1" in
        --exe) exe=$2; shift 2 ;;
        --attach) attach=$2; shift 2 ;;
        --from) anchor=$2; shift 2 ;;
        --name) name=$2; shift 2 ;;
        --window) windows+=("$2"); shift 2 ;;
        --no-trace) trace_on=0; shift ;;
        --no-sample) sample_on=0; shift ;;
        --set) extra_env+=("$2"); shift 2 ;;
        -h|--help) usage ;;
        *) if [ -z "$window_start" ]; then window_start=$1; shift
           elif [ -z "$seconds" ]; then seconds=$1; shift
           else usage; fi ;;
    esac
done
[ -n "$window_start" ] && [ -n "$seconds" ] && windows+=("${window_start}:${seconds}")
[ ${#windows[@]} -gt 0 ] || usage
case "$anchor" in launch|frame) ;; *) say "--from is launch or frame"; exit 2 ;; esac
if [ -z "$attach" ] && [ -z "$exe" ]; then
    say "give --exe <the game's executable> or --attach <pid>"; exit 2
fi

# Windows run in the order they start.
sorted=$(printf '%s\n' "${windows[@]}" | sort -t: -k1,1n)

id="$(date -u +%Y%m%d-%H%M%S)-$anchor${name:+-$name}"
dir="$out_root/profile-$id"
mkdir -p "$dir"
log="$dir/game.log"
commit=$(git -C "$repo" rev-parse --short HEAD 2>/dev/null || echo unknown)
say "windows: $(printf '%s ' $sorted); reports under $out_root/profile-$id"

launcher=""
game_pid=""
stopped=""
# Ends the game this run started, on every way out: the end of the run, a
# failed command under `set -e`, or Ctrl-C. Otherwise the game outlives the
# script while the lock goes with the launcher.
stop_game() {
    [ -z "$attach" ] && [ -z "$stopped" ] || return 0
    stopped=1
    [ -n "$launcher" ] || return 0
    say "stopping the game"
    [ -n "$game_pid" ] || game_pid=$(find_game 2>/dev/null || true)
    [ -n "$game_pid" ] && kill -TERM "$game_pid" 2>/dev/null || true
    alive "$launcher" && kill -TERM "$launcher" 2>/dev/null || true
    for _ in $(seq 1 15); do
        alive "$launcher" || break
        sleep 1
    done
    [ -n "$game_pid" ] && kill -KILL "$game_pid" 2>/dev/null || true
    kill -KILL "$launcher" 2>/dev/null || true
}
trap stop_game EXIT
trap 'exit 130' INT TERM HUP
before=$(/usr/bin/pgrep -f -- "victory.exe" 2>/dev/null | tr '\n' ' ')
if [ -z "$attach" ]; then
    say "starting the game"
    : > "$log"
    (
        cd "$repo"
        exec /usr/bin/lockf -k "$lock" /usr/bin/env \
            VICTORY_GAME_MODE=0 \
            VICTORY_MIXVI_PROFILE=1 \
            VICTORY_GPU=metal \
            VICTORY_PREWARM=0 \
            VICTORY_METAL_STATS=1 \
            VICTORY_METAL_PROFILE_LABELS=1 \
            ${extra_env[@]+"${extra_env[@]}"} \
            tools/macos/play-main-mac.sh "$exe" --console series-s
    ) >> "$log" 2>&1 &
    launcher=$!
    say "launcher $launcher"
else
    game_pid=$attach
    : > "$log"
    say "attaching to $game_pid"
fi

find_game() {
    # The Wine process that runs the title: `victory.exe run --execute <image>`.
    # Matching the loader's own name keeps shells and other runs' launchers out
    # (`pgrep` sees any command line holding the image's path). Only processes
    # that were not running before this launch count: another worker's game is
    # the same image under the same loader, and profiling it would be silent
    # and wrong.
    local base first pid
    base=$(basename "${exe:-}")
    for pid in $(/usr/bin/pgrep -f -- "victory.exe" 2>/dev/null); do
        case "$pid" in
            "$$"|"$launcher") continue ;;
        esac
        case " $before " in *" $pid "*) continue ;; esac
        first=$(ps -p "$pid" -o command= 2>/dev/null | awk '{print $1}')
        case "$first" in *victory.exe) ;; *) continue ;; esac
        ps -p "$pid" -o command= 2>/dev/null | grep -q -- "$base" || continue
        printf '%s\n' "$pid"
        return 0
    done
    return 0
}

base_epoch=$(date +%s)
if [ -n "$attach" ]; then
    base_epoch=$(date +%s)
elif [ "$anchor" = frame ]; then
    say "waiting for the game's first frame"
    for _ in $(seq 1 900); do
        grep -q 'metal frame summary' "$log" 2>/dev/null && break
        alive "$launcher" || { say "the launcher exited before the first frame"; break; }
        sleep 1
    done
    base_epoch=$(date +%s)
else
    # The launcher's first byte marks the real start: a wait for another run's
    # lock must not eat the window.
    say "waiting for the game to start"
    for _ in $(seq 1 1800); do
        [ -s "$log" ] && break
        alive "$launcher" || { say "the launcher exited before it started"; break; }
        sleep 1
    done
    base_epoch=$(date +%s)
fi

for spec in $sorted; do
    start=${spec%%:*}
    rest=${spec#*:}
    secs=${rest%%:*}
    label=""
    case "$rest" in *:*) label=${rest#*:} ;; esac
    tag="${label:-w$start}"
    wdir="$dir/$tag"
    mkdir -p "$wdir/tables"
    report="$out_root/profile-$id-$tag.md"

    target=$(( base_epoch + start ))
    while [ "$(date +%s)" -lt "$target" ]; do
        if [ -n "$launcher" ] && ! alive "$launcher"; then
            say "the launcher exited before the ${start}s window"; break
        fi
        sleep 1
    done
    [ -n "$game_pid" ] || game_pid=$(find_game)
    if [ -z "$game_pid" ]; then
        say "no game process to profile for the ${start}s window"
        continue
    fi
    say "window $tag opens at +$(( $(date +%s) - base_epoch ))s on pid $game_pid, ${secs}s"

    start_offset=$(wc -c < "$log" | tr -d ' ')
    window_start_epoch=$(date +%s)
    if [ "$trace_on" = 1 ]; then
        xcrun xctrace record --template 'Game Performance' \
            --attach "$game_pid" --time-limit "${secs}s" --output "$wdir/game.trace" \
            > "$wdir/xctrace.log" 2>&1 &
        trace_pid=$!
    fi
    if [ "$sample_on" = 1 ]; then
        sample "$game_pid" "$sample_seconds" -file "$wdir/game.sample.txt" > /dev/null 2>&1 ||
            say "sample failed; the CPU section will be empty"
    fi
    if [ "$trace_on" = 1 ]; then
        for _ in $(seq 1 $(( secs + 60 ))); do
            alive "$trace_pid" || break
            sleep 1
        done
        alive "$trace_pid" && kill -TERM "$trace_pid" 2>/dev/null || true
        wait "$trace_pid" 2>/dev/null || true
    elif [ "$sample_on" != 1 ]; then
        # Nothing is watching this window: still cover the same seconds, so the
        # log slice it reports is the stretch of gameplay asked for.
        sleep "$secs"
    fi
    end_offset=$(wc -c < "$log" | tr -d ' ')
    window_end_epoch=$(date +%s)

    python3 "$here/report.py" \
        --dir "$wdir" --report "$report" \
        --log "$log" --offset-start "$start_offset" --offset-end "$end_offset" \
        --window-start "$window_start_epoch" --window-end "$window_end_epoch" \
        --trace "$wdir/game.trace" --trace-on "$trace_on" --sample "$wdir/game.sample.txt" \
        --commit "$commit" --anchor "$anchor" --window-spec "${start}s+${secs}s" \
        --exe "${exe:-}" --pid "$game_pid" --repo "$repo" ||
        say "report.py failed for the ${start}s window; its data stays in $wdir"
    say "report: $report"
done

stop_game
