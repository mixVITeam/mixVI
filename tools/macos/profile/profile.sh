#!/bin/bash
# Profiles one window of a MIXVI run: GPU time per pass and per shader from
# Instruments, and a CPU sample of the same seconds, in one report.
#
#   tools/macos/profile/profile.sh <window-start-s> <seconds> [options]
#
#     --exe <path>      the game's executable (default $VICTORY_GAME_EXE)
#     --attach <pid>    profile a game that is already running
#     --from launch|frame
#                       what <window-start-s> counts from: the launcher's start
#                       (default) or the game's first frame
#     --name <text>     a label for the report's file name
#     --no-trace        skip Instruments (the GPU sections then say so): the CPU
#                       side and the game's own frame lines still land in the report
#
# The window is the whole Instruments attachment, so <seconds> is how long the GPU
# is watched; `sample` covers the first 20 s of it. The window's own log lines are
# selected by file offset (the offsets taken when the window opens and closes), not
# by timestamps, so nothing has to sit in the game's output path.
#
# Everything lands in ~/MIXVI-reports/profile-<id>/ with the report beside it at
# ~/MIXVI-reports/profile-<id>.md. Traces are tens of MB and the log holds game
# output: both stay outside the repository.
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
window_start=""
seconds=""

usage() { sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
say() { printf 'profile.sh: %s\n' "$*" >&2; }

while [ $# -gt 0 ]; do
    case "$1" in
        --exe) exe=$2; shift 2 ;;
        --attach) attach=$2; shift 2 ;;
        --from) anchor=$2; shift 2 ;;
        --name) name=$2; shift 2 ;;
        --no-trace) trace_on=0; shift ;;
        -h|--help) usage ;;
        *) if [ -z "$window_start" ]; then window_start=$1; shift
           elif [ -z "$seconds" ]; then seconds=$1; shift
           else usage; fi ;;
    esac
done
[ -n "$window_start" ] && [ -n "$seconds" ] || usage
case "$anchor" in launch|frame) ;; *) say "--from is launch or frame"; exit 2 ;; esac
if [ -z "$attach" ] && [ -z "$exe" ]; then
    say "give --exe <the game's executable> or --attach <pid>"; exit 2
fi

id="$(date -u +%Y%m%d-%H%M%S)-$anchor${window_start}s-${seconds}s${name:+-$name}"
dir="$out_root/profile-$id"
mkdir -p "$dir/tables"
log="$dir/game.log"
trace="$dir/game.trace"
sample_file="$dir/game.sample.txt"
report="$out_root/profile-$id.md"
commit=$(git -C "$repo" rev-parse --short HEAD 2>/dev/null || echo unknown)
say "window ${window_start}s+${seconds}s from $anchor; report $report"

launcher=""
game_pid=""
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
    # The Wine process that runs the title: its command line names the image.
    local base pid
    base=$(basename "$exe")
    for pid in $(/usr/bin/pgrep -f -- "$base" 2>/dev/null); do
        case "$pid" in
            "$$"|"$launcher") continue ;;
        esac
        if ps -p "$pid" -o command= 2>/dev/null | grep -q -- "$EXEC_MARK"; then
            printf '%s\n' "$pid"
            return 0
        fi
    done
    return 0
}

alive() { [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null; }

start_epoch=$(date +%s)
elapsed() { echo $(( $(date +%s) - start_epoch )); }

if [ -z "$attach" ]; then
    if [ "$anchor" = frame ]; then
        say "waiting for the game's first frame"
        for _ in $(seq 1 900); do
            grep -q 'metal frame summary' "$log" 2>/dev/null && break
            alive "$launcher" || { say "the launcher exited before the first frame"; break; }
            sleep 1
        done
        start_epoch=$(date +%s)
    fi
    target=$(( start_epoch + window_start ))
    while [ "$(date +%s)" -lt "$target" ]; do
        alive "$launcher" || { say "the launcher exited during the window's wait"; break; }
        sleep 1
    done
    EXEC_MARK=$(basename "${exe:-game}")
    game_pid=$(find_game)
fi
if [ -z "$game_pid" ]; then
    say "no game process to profile; the run's log is $log"
    [ -n "$launcher" ] && { kill -TERM "$launcher" 2>/dev/null || true; }
    exit 1
fi
say "game pid $game_pid; window opens at +$(elapsed)s"

start_offset=$(wc -c < "$log" | tr -d ' ')
window_start_epoch=$(date +%s)
if [ "$trace_on" = 1 ]; then
    say "recording 'Game Performance' for ${seconds}s"
    xcrun xctrace record --template 'Game Performance' \
        --attach "$game_pid" --time-limit "${seconds}s" --output "$trace" \
        > "$dir/xctrace.log" 2>&1 &
    trace_pid=$!
    vmmap "$game_pid" > "$dir/vmmap.txt" 2>/dev/null || true
    sample "$game_pid" "$sample_seconds" -file "$sample_file" > /dev/null 2>&1 ||
        say "sample failed; the CPU section will be empty"
    # Wait for the recording's own time limit rather than for the process: a
    # recorder that dies early still leaves the trace it wrote.
    for _ in $(seq 1 $(( seconds + 60 ))); do
        alive "$trace_pid" || break
        sleep 1
    done
    alive "$trace_pid" && kill -TERM "$trace_pid" 2>/dev/null || true
    wait "$trace_pid" 2>/dev/null || true
fi
end_offset=$(wc -c < "$log" | tr -d ' ')
window_end_epoch=$(date +%s)

if [ -z "$attach" ]; then
    say "stopping the game"
    kill -TERM "$game_pid" 2>/dev/null || true
    alive "$launcher" && kill -TERM "$launcher" 2>/dev/null || true
    for _ in $(seq 1 15); do
        alive "$launcher" || break
        sleep 1
    done
    kill -KILL "$game_pid" 2>/dev/null || true
    kill -KILL "$launcher" 2>/dev/null || true
fi

python3 "$here/report.py" \
    --dir "$dir" --report "$report" \
    --log "$log" --offset-start "$start_offset" --offset-end "$end_offset" \
    --window-start "$window_start_epoch" --window-end "$window_end_epoch" \
    --trace "$trace" --trace-on "$trace_on" --sample "$sample_file" \
    --commit "$commit" --anchor "$anchor" --window-spec "${window_start}s+${seconds}s" \
    --exe "${exe:-}" --repo "$repo"
say "report: $report"
