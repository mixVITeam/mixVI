#!/bin/sh
# Checks the log parser and the results row against a log with known numbers.
#
#   tools/macos/bench/tests/test-report.sh
#
# The fake log (`fake-log.txt`) is synthetic: a run anchored at
# `gameinput: GameInputCreate`, eight `metal frame summary` lines 100 frames apart
# and their `metal present intervals` (p50 50 ms, p95 60 ms, max 100 ms), and a
# screenshot line. The window 10:25 keeps four of the summaries, so the expected
# numbers are arithmetic, not a recording:
#   frames 300 (three windows of 100), median_fps 1000/50, low5 1000/60,
#   low1 1000/100, peak device_mib 9000 (the whole run, not only the window).
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
bench="$(cd "$here/.." && pwd)"
log="$here/fake-log.txt"
work="$(mktemp -d "${TMPDIR:-/tmp}/mixvi-bench-test.XXXXXX")"
trap 'rm -rf "$work"' EXIT

fail=0
expect() {
    if [ "$2" = "$3" ]; then
        printf 'ok   %s = %s\n' "$1" "$3"
    else
        printf 'FAIL %s: expected %s, got %s\n' "$1" "$2" "$3"
        fail=1
    fi
}

# The parser's own fields.
parsed="$(python3 "$bench/logparse.py" "$log" --window 10:25)"
field() { printf '%s\n' "$parsed" | sed -n "s/^$1=//p"; }
expect anchor gameinput "$(field anchor)"
expect frames 300 "$(field frames)"
expect mean_fps 20.0 "$(field mean_fps)"
expect median_fps 20.0 "$(field median_fps)"
expect low5_fps 16.67 "$(field low5_fps)"
expect low1_fps 10.0 "$(field low1_fps)"
expect frame_median_ms 50.0 "$(field frame_median_ms)"
expect frame_p95_ms 60.0 "$(field frame_p95_ms)"
expect frame_max_ms 100.0 "$(field frame_max_ms)"
expect longest_gap_ms 100.0 "$(field longest_gap_ms)"
expect peak_device_mib 9000 "$(field peak_device_mib)"
expect gpu_errors 0 "$(field gpu_errors)"
expect drawable 1920x1080 "$(field drawable)"
expect windows 4 "$(field windows)"
expect shaders_translated 1 "$(field shaders_translated)"
expect shot /tmp/fake-run/shots/shot-0010-frame-000200.png "$(field shot)"

# The first two reports overlap or precede the start marker. The end marker
# excludes the report after it, even when the log has timestamps for all of them.
{
    sed 's/intervals frame=200 samples=100 over_100_ms=0 p50_ms=50.0 p95_ms=60.0 max_ms=100.0/intervals frame=200 samples=100 over_100_ms=1 p50_ms=60.0 p95_ms=70.0 max_ms=450.0/' "$log"
    printf '%s\n' \
        'mix_metal: shot saved /tmp/fake staging/game-0100-frame-000150.png (1920x1080, 2000 bytes)' \
        'mix_metal: shot saved /tmp/fake staging/game-0115-frame-000350.png (1920x1080, 2000 bytes)'
} > "$work/game-window.txt"
parsed="$(python3 "$bench/logparse.py" "$work/game-window.txt" --game-window 100:115)"
expect game_window_clock game "$(field window_clock)"
expect game_window_frames '[150, 350]' "$(field window_frames)"
expect game_window_reports 1 "$(field windows)"
expect game_window_p95 60.0 "$(field frame_p95_ms)"
expect game_window_longest_gap 100.0 "$(field longest_gap_ms)"
expect game_window_cpu_encode 5.0 "$(field encode_median_ms)"
if python3 "$bench/logparse.py" "$work/game-window.txt" --game-window 100:116 >"$work/missing.log" 2>&1; then
    echo "FAIL game window accepted a missing capture"
    fail=1
fi
grep -q 'missing game-clock capture at 116' "$work/missing.log" || fail=1

# Diagnostic lines share the summary prefix. A stall can also delay the next sample.
cat > "$work/stalled.txt" <<'LOG'
2026-12-05T12:00:00.000000Z INFO mix_hle::modules::gameinput: GameInputCreate
2026-12-05T12:00:05.000000Z INFO mix_gpu::metal: metal frame summary frame=100 fps=20.0 drawable=1920x1080
2026-12-05T12:00:05.000000Z INFO mix_gpu::metal: metal frame summary gpu-ro: no warnings
2026-12-05T12:00:15.000000Z INFO mix_gpu::metal: metal frame summary frame=200 fps=10.0 drawable=1920x1080
2026-12-05T12:00:15.000000Z INFO mix_gpu::metal: metal frame summary dropped=0
LOG
parsed="$(python3 "$bench/logparse.py" "$work/stalled.txt")"
expect stalled_frames 100 "$(field frames)"
expect stalled_mean_fps 10.0 "$(field mean_fps)"
expect stalled_windows 2 "$(field windows)"
expect stalled_drawable 1920x1080 "$(field drawable)"

# A Wine-visible route path still gets the content hash in the Mac-side header.
route="$work/route with spaces.txt"
printf 'clock game\n1 A press\n' > "$route"
touch "$work/title.exe"
hash="$(shasum -a 256 "$route" | cut -c1-16)"
wine_route="Z:$(printf '%s' "$route" | tr '/' '\\')"
header="$(MIX_INPUT_SCRIPT="$wine_route" MIX_METAL_CACHE="$work/no-cache" WINE=/usr/bin/false \
    bash "$bench/run.sh" --print --out "$work/header" -- "$work/title.exe")"
expect route_hash "$wine_route ($hash)" "$(printf '%s\n' "$header" | sed -n 's/^input_script     //p')"

# A window with no summaries is a run that never got there: no numbers, no crash.
empty="$(python3 "$bench/logparse.py" "$log" --window 900:1000)"
printf '%s\n' "$empty" | grep -q '^frames=-$' || { echo "FAIL empty window should report -"; fail=1; }

# The row: headers of the samples file, the swap peak from it, and the table.
cat > "$work/samples.tsv" <<'SAMPLES'
elapsed_s	utc	swapusage	memory_free_pct	game_rss_mib
0	2026-12-05T12:00:00Z	total = 4096.00M  used = 500.00M  free = 3596.00M  (encrypted)	70%	100
10	2026-12-05T12:00:10Z	total = 4096.00M  used = 1200.00M  free = 2896.00M  (encrypted)	40%	9000
20	2026-12-05T12:00:20Z	total = 4096.00M  used = 900.00M  free = 3196.00M  (encrypted)	55%	9000
SAMPLES

row="$(python3 "$bench/report.py" --print-only --log "$log" --results "$work/results.tsv" \
    --run-id fake-c1 --commit abc1234 --dirty 0 --switches deadbeef \
    --arm control --batch fake --seconds 600 --window 10:25 --exit exited0 \
    --samples "$work/samples.tsv" --scene diner)"
body="$(printf '%s\n' "$row" | sed -n 2p)"
column() { printf '%s\n' "$body" | cut -f"$1"; }
expect run_id fake-c1 "$(column 1)"
expect commit abc1234 "$(column 3)"
expect arm control "$(column 6)"
expect batch fake "$(column 7)"
expect seconds 600 "$(column 8)"
expect frames 300 "$(column 10)"
expect median_fps 20.00 "$(column 11)"
expect low5_fps 16.67 "$(column 12)"
expect low1_fps 10.00 "$(column 13)"
expect peak_device_mib 9000 "$(column 18)"
expect peak_swap_mib 1200 "$(column 19)"
expect exit exited0 "$(column 21)"
expect scene diner "$(column 22)"

# Appending: one header row, then one row per run.
python3 "$bench/report.py" --log "$log" --results "$work/results.tsv" --run-id fake-c1 \
    --commit abc1234 --dirty 0 --switches deadbeef --arm control --batch fake \
    --seconds 600 --window 10:25 --exit exited0 --samples "$work/samples.tsv" --scene diner >/dev/null 2>&1
python3 "$bench/report.py" --log "$log" --results "$work/results.tsv" --run-id fake-t1 \
    --commit abc1234 --dirty 0 --switches deadbeef --arm trial --batch fake \
    --seconds 600 --window 10:25 --exit exited0 --samples "$work/samples.tsv" --scene diner >/dev/null 2>&1
expect table_lines 3 "$(wc -l < "$work/results.tsv" | tr -d ' ')"
expect table_header "run_id" "$(head -1 "$work/results.tsv" | cut -f1)"

# The summary: the arms, and the control spread as the batch's own floor.
python3 "$bench/summary.py" --batch fake --results "$work/results.tsv" > "$work/summary.txt" || {
    echo "FAIL summary.py exited non-zero"
    fail=1
}
grep -q '^control *median median_fps 20.00' "$work/summary.txt" || {
    echo "FAIL summary should report the control median"
    sed 's/^/  /' "$work/summary.txt"
    fail=1
}
grep -q 'no floor measured' "$work/summary.txt" || {
    echo "FAIL one control run is no floor"
    fail=1
}

if [ "$fail" = 0 ]; then
    echo "bench tests passed"
else
    echo "bench tests FAILED"
fi
exit "$fail"
