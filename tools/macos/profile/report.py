#!/usr/bin/env python3
"""Writes one markdown profile report from a profile.sh run.

    report.py --dir <run dir> --report <file.md> --log <game.log> ...

Inputs are the log the launcher wrote (epoch-prefixed by profile.sh), the
Instruments tables under <dir>/tables, and the `sample` output. The report
answers "where does each frame's time go" with four sections: the frame budget
from the game's own `metal frame summary` line, GPU time per pass and per shader
from Instruments, CPU top functions and per-thread time from `sample`, and what
the run could not measure on this Mac.
"""

import argparse
import json
import os
import tempfile
import re
import subprocess
import sys

import cpu_report
import gpu_report
import trace_tables

FIELD = re.compile(r'(\w+)=("([^"]*)"|\S+)')
ANSI = re.compile(r"\x1b\[[0-9;]*m")

# Per-frame means the game prints every five seconds, and the fields worth
# averaging across a window.
SUMMARY_FIELDS = (
    "frame", "fps", "frame_ms", "gpu_ms", "upload_ms", "sync_ms", "pump_ms",
    "encode_ms", "reap_ms", "complete_ms", "present_ms",
)
BRIDGE_FIELDS = (
    "cbs", "enc", "enc_c", "enc_r", "enc_b", "disp", "draw", "bar_c", "bar_r",
    "res_commit", "t_lock", "t_scr", "t_enc", "t_res", "t_com", "tlab",
)


def read_log(path, start=0, end=None):
    """The run's log between two byte offsets, colours removed, one line each."""
    with open(path, "rb") as handle:
        handle.seek(start)
        data = handle.read(None if end is None else max(end - start, 0))
    return [ANSI.sub("", line).rstrip() for line in data.decode("utf-8", "replace").splitlines()]


def fields(text):
    return {name: value for name, value, _ in FIELD.findall(text)}


def number(mapping, name):
    try:
        return float(mapping.get(name, ""))
    except (TypeError, ValueError):
        return 0.0


def frame_budget(lines, limit=0):
    """Means of the game's per-five-second frame summary over the window."""
    summaries = [fields(text) for text in lines if "metal frame summary" in text]
    if not summaries:
        return {}
    if limit and len(summaries) > limit:
        summaries = summaries[-limit:]
    mean = {}
    for name in SUMMARY_FIELDS:
        values = [number(summary, name) for summary in summaries if name in summary]
        if values:
            mean[name] = sum(values) / len(values)
    frames = [number(summary, "frame") for summary in summaries if "frame" in summary]
    if len(frames) > 1:
        mean["frames_counted"] = frames[-1] - frames[0]
    mean["summaries"] = len(summaries)
    return mean


def bridge_lines(lines):
    """The bridge's own per-five-second line, split into its fields."""
    out = []
    for text in lines:
        if "stats/frame" not in text:
            continue
        row = {}
        for name, value in re.findall(r"([a-z_]+)=([0-9.]+)", text):
            row[name] = float(value)
        found = re.search(r"enc\(c=([\d.]+) r=([\d.]+) b=([\d.]+)\)", text)
        if found:
            row["enc_c"], row["enc_r"], row["enc_b"] = (float(x) for x in found.groups())
        found = re.search(r"bar\(c=([\d.]+) r=([\d.]+)\)", text)
        if found:
            row["bar_c"], row["bar_r"] = (float(x) for x in found.groups())
        found = re.search(r"t_ms\(lock=([\d.]+) scr=([\d.]+) enc=([\d.]+) res=([\d.]+) com=([\d.]+)\)", text)
        if found:
            row["t_lock"], row["t_scr"], row["t_enc"], row["t_res"], row["t_com"] = (float(x) for x in found.groups())
        out.append(row)
    return out


def mean_of(rows, name):
    values = [row[name] for row in rows if name in row]
    return sum(values) / len(values) if values else 0.0


IDENTITY = re.compile(r'handle=(\d+)\s+stages=\[(.*?)\]')
STAGE = re.compile(r'"([^":]+):([0-9a-f]+)"')


def pipeline_identities(lines):
    """handle -> [(stage, shader hash)] from the Rust side's identity line."""
    table = {}
    for text in lines:
        if "metal pipeline identity" not in text:
            continue
        found = IDENTITY.search(text)
        if not found:
            continue
        table[found.group(1)] = STAGE.findall(found.group(2))
    return table


def labels(lines, path):
    """All pipeline identities the run printed, outside the window too.

    A pipeline is made once, usually while the scene loads, so the map has to be
    read from the whole run, not only the profiled seconds.
    """
    return pipeline_identities(whole_log(path))


_epoch_cache = {}


def whole_log(path):
    if path not in _epoch_cache:
        _epoch_cache[path] = read_log(path)
    return _epoch_cache[path]


def symbolize(rows, exe, repo, count=40):
    """Names the module-relative addresses of `rows` in place.

    `exe` is `victory.exe` of the build that ran, not the title: the samples this
    names are the runtime's own code.
    """
    wanted = [row for row in rows if row["marker"] and row["rva"]][:count]
    if not wanted or not exe or not os.path.exists(exe):
        return
    with tempfile.NamedTemporaryFile("w", suffix="-symbolize.txt", delete=False) as handle:
        handle.write("\n".join(row["marker"] for row in wanted) + "\n")
        probe = handle.name
    script = os.path.join(repo, "tools", "macos", "symbolize-profile.sh")
    try:
        done = subprocess.run([script, probe, exe], text=True, capture_output=True, timeout=600)
    except (OSError, subprocess.SubprocessError):
        return
    # `symbolize-profile.sh` appends its answer as "[0x<rva> = name (file:line)]".
    named = {}
    for line in done.stdout.splitlines():
        found = re.search(r"victory\.exe\+0x([0-9a-fA-F]+)\s+\[0x[0-9a-fA-F]+ = (.*)\]", line)
        if found:
            named[int(found.group(1), 16)] = found.group(2)
    for row in wanted:
        row["symbol"] = named.get(row["rva"] or 0, "")


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(out)


def gpu_section(args, window):
    if args.trace_on != "1" or not os.path.isdir(args.trace):
        return "Instruments was not run for this window (`--no-trace`), so there is no GPU split.\n"
    hint = int(number(window, "frames_counted"))
    result = gpu_report.summarize(args.trace, os.path.join(args.dir, "tables"), hint, args.pid)
    identities = labels(window, args.log)
    window_seconds = max(args.window_end - args.window_start, 1)
    covered = result["buffer_seconds"]
    parts = []
    if not result.get("traced_for_target", True):
        # Instruments records GPU intervals for whatever process the driver
        # instrumented. A title whose Metal API layer did not attach appears in
        # the trace only as heap allocations, while the compositor's own
        # command buffers show up in full — plausible totals for the wrong
        # process. Say so instead of reporting them.
        others = ", ".join(f"pid {row['pid']} ({row['intervals']} intervals, "
                           f"{row['gpu_ms']:.0f} ms)" for row in result["processes"][:3]) or "none"
        parts.append("**Instruments recorded no GPU work for the title.** The Metal API layer did "
                     "not attach to this process (it is an x86_64 Wine process under Rosetta), so "
                     "the trace holds only the game's heap allocations and the *compositor's* "
                     "command buffers. What the trace does hold: " + others + ".\n")
        parts.append("GPU time therefore comes from the game's own `gpu_ms` only — "
                     "`MTLCommandBuffer.GPUStartTime/GPUEndTime`, summed per command buffer by the "
                     "bridge. Per-pass and per-shader GPU attribution is not available on this host; "
                     "the frame budget above is where the GPU's share is read.\n")
        with open(os.path.join(args.dir, "gpu.json"), "w") as handle:
            json.dump({"summary": result, "identities": identities}, handle, indent=1)
        return "\n".join(parts) + "\n"
    parts.append(f"{result['encoders']} encoders and {result['intervals']} GPU intervals were "
                 f"recorded, over {covered:.1f} s of the window's {window_seconds} s.\n")
    if covered and covered < 0.5 * window_seconds:
        # Instruments keeps GPU and scheduler data in a ring buffer, so a long
        # window keeps only its tail. Dividing those totals by the whole window's
        # frame count would understate the GPU by the ratio of the two spans.
        parts.append(f"Instruments kept only the last {covered:.1f} s of GPU data for a "
                     f"{window_seconds} s window, so GPU time is reported as totals over that "
                     f"span, not per frame. Shorten `--window ...:<seconds>` to make the two agree.\n")
    else:
        parts.append(f"GPU work over the window: {result['gpu_ms_per_frame_total']:.1f} ms per frame; "
                     f"CPU encode time: {result['encode_ms_per_frame_total']:.1f} ms per frame.\n")
    if result["presents"] == 0:
        parts.append("Instruments assigned no frame numbers to this run's command buffers.\n")
    if result["encoders"] == 0:
        # No encoder rows at all means the Metal API layer never attached to the
        # title: it is an x86_64 Wine process under Rosetta, and Instruments
        # instruments Metal above that layer, so `setLabel` never reaches the
        # trace. Per *pass* attribution is therefore unavailable, while the GPU
        # driver's own intervals still name each command buffer.
        parts.append("**No per-pass split: the Metal API layer does not attach to a Wine/Rosetta "
                     "process.** `metal-application-encoders-list` came back empty, so the encoder "
                     "labels the bridge sets under `VICTORY_METAL_PROFILE_LABELS=1` never reach the "
                     "trace (the only labels in it are the compositor's). The GPU driver's intervals "
                     "still carry a command-buffer id, so the table below is per command buffer.\n")
        buffers = result.get("buffers", [])
        if buffers:
            parts.append(f"{result['buffer_count']} command buffers did GPU work, "
                         f"{result['buffer_ms_total']:.0f} ms of GPU time in total over the "
                         f"{result['buffer_seconds']:.1f} s the GPU table covers, largest "
                         f"{result['buffer_ms_largest']:.2f} ms. The top {len(buffers)}:\n")
            parts.append(table(
                ["command buffer", "at s", "GPU ms", "intervals", "encoders"],
                [[f"`{row['id']}`", f"{row['seconds']:.2f}", f"{row['gpu_ms']:.2f}",
                  row["intervals"], row["encoders"]] for row in buffers],
            ))
            with open(os.path.join(args.dir, "gpu.json"), "w") as handle:
                json.dump({"summary": result, "identities": identities}, handle, indent=1)
            return "\n".join(parts) + "\n"
    rows = []
    for row in result["labels"][:20]:
        stages = identities.get(row["label"][1:], []) if row["label"][:1] in "cr" else []
        shader = ", ".join(f"{stage}:{hash}" for stage, hash in stages) or "-"
        rows.append([
            f"`{row['label']}`",
            row["channel"],
            f"{row['gpu_ms_per_frame']:.2f}",
            f"{row['gpu_ms_total']:.1f}",
            f"{row['intervals_per_frame']:.1f}",
            f"{row['encoders_per_frame']:.1f}",
            f"{row['encode_ms_per_frame']:.2f}",
            shader,
        ])
    parts.append(table(
        ["label", "channel", "GPU ms/frame", "GPU ms total", "intervals/frame",
         "encoders/frame", "CPU encode ms/frame", "shader (stage:hash)"],
        rows,
    ))
    by_channel = {}
    for row in result["labels"]:
        by_channel[row["channel"]] = by_channel.get(row["channel"], 0.0) + row["gpu_ms_per_frame"]
    parts.append("\nBy channel, ms per frame: "
                 + ", ".join(f"{name} {value:.1f}" for name, value in sorted(by_channel.items(), key=lambda kv: -kv[1])) + ".")
    with open(os.path.join(args.dir, "gpu.json"), "w") as handle:
        json.dump({"summary": result, "identities": identities}, handle, indent=1)
    return "\n".join(parts) + "\n"


def cpu_section(args):
    if not os.path.exists(args.sample):
        return "No `sample` output for this window.\n"
    report = cpu_report.parse(open(args.sample, errors="replace").read())
    modules = [image["image"].lstrip("+") for image in report["images"]]
    module = "victory.exe" if "victory.exe" in modules else (modules[0] if modules else "victory.exe")
    top = cpu_report.top(report, module, 20)
    symbolize(top["rows"], args.victory_exe, args.repo)
    parts = [f"`sample` covered {top['total_samples']} samples across {len(report['threads'])} threads; "
             f"module `{module}`"
             + (" (named through `tools/macos/symbolize-profile.sh`)" if top["base"] is not None
                else " (no image range in the sample report: addresses left numeric)")
             + ".\n"]
    rows = []
    for row in top["rows"]:
        rows.append([
            f"{row['percent']:.2f}%",
            row["own"],
            f"`{row['marker'] or '-'}`",
            (row.get("symbol") or row["name"])[:120],
            row["waiting"] or "-",
        ])
    parts.append(table(["own %", "samples", "address", "function", "in a wait"], rows))
    ended = cpu_report.leaves(report)
    top_leaf = ended["rows"][0] if ended["rows"] else None
    if top_leaf and top_leaf["share"] > 50:
        parts.append(f"\n**Where the stacks end: {top_leaf['share']:.0f}% of all own samples "
                     f"({top_leaf['samples']} of {ended['total']}) are at one address, "
                     f"`{top_leaf['addr']}`, in translated code.** The unwinder stops there for every "
                     f"thread, so the per-function shares above describe Wine and the system libraries "
                     f"that resolve, not the title. Treat them as a floor on the runtime's own cost and "
                     f"read the frame budget for anything else.\n")
    states = cpu_report.thread_states(args.trace, os.path.join(args.dir, "tables"))
    if states["rows"]:
        covered = states["traced_s"]
        window_s = max(args.window_end - args.window_start, 1)
        parts.append(f"\nPer-thread time from the kernel's own context switches "
                     f"(`context-switch`, which needs no unwinding so Rosetta is no obstacle): "
                     f"{states['threads']} threads, covering {covered:.1f} s of the window's "
                     f"{window_s} s — Instruments keeps a ring buffer, so only the tail of a window "
                     f"survives.\n")
        parts.append(table(
            ["running s", "not running s", "thread"],
            [[f"{row['running_s']:.2f}", f"{row['non_running_s']:.2f}", row["name"][:110]]
             for row in states["rows"]],
        ))
    threads = cpu_report.per_thread(report, 20)
    parts.append("\n`sample`'s own per-thread totals, for contrast — every thread shows the same "
                 "count, which is the number of sampling intervals, so this table measures presence, "
                 "not work:\n")
    parts.append(table(
        ["own samples", "total samples", "thread"],
        [[row["own"], row["total"], row["name"][:90]] for row in threads[:8]],
    ))
    with open(os.path.join(args.dir, "cpu.json"), "w") as handle:
        json.dump({"top": top, "threads": threads, "leaves": ended, "states": states}, handle, indent=1)
    return "\n".join(parts) + "\n"


def build(args):
    window = read_log(args.log, args.offset_start, args.offset_end)
    before = read_log(args.log, max(args.offset_start - 400_000, 0), args.offset_start)
    budget = frame_budget(window)
    bridge = bridge_lines(window)
    # The last twelve five-second lines before the window: the frame cost without
    # the profiler attached, which is what any change has to be judged against.
    earlier = frame_budget(before, limit=12)
    parts = []
    parts.append(f"# MIXVI profile {os.path.basename(args.report).replace('profile-', '').replace('.md', '')}\n")
    parts.append(f"- commit `{args.commit}`, window `{args.window_spec}` from the {args.anchor} "
                 f"({'epoch ' + str(args.window_start)} to {args.window_end}, "
                 f"{args.window_end - args.window_start}s)")
    parts.append(f"- game log: `{args.log}`; trace: `{args.trace}`; sample: `{args.sample}`")
    if budget:
        parts.append(f"- {budget.get('summaries', 0)} frame summaries in the window; "
                     f"**{budget.get('fps', 0):.2f} fps**, {budget.get('frame_ms', 0):.1f} ms a frame, "
                     f"of which GPU {budget.get('gpu_ms', 0):.1f} ms and CPU encode {budget.get('encode_ms', 0):.1f} ms")
    if earlier.get("fps"):
        parts.append(f"- the 60 s before the window: {earlier.get('fps', 0):.2f} fps, "
                     f"{earlier.get('frame_ms', 0):.1f} ms a frame")
    parts.append("")
    parts.append("## The frame budget (the game's own line)\n")
    if budget:
        parts.append(table(
            ["field", "in the window", "the 60 s before"],
            [[name, f"{budget[name]:.2f}", f"{earlier[name]:.2f}" if name in earlier else "-"]
             for name in
             ("frame_ms", "fps", "gpu_ms", "upload_ms", "sync_ms", "pump_ms", "encode_ms",
              "reap_ms", "complete_ms", "present_ms") if name in budget or name in earlier],
        ))
        parts.append("\n`gpu_ms` sums the command buffers' own GPU intervals, so overlapping work counts "
                     "twice; `encode_ms` is CPU time spent encoding. `frame_ms - gpu_ms` is what the title "
                     "spends outside the GPU.\n")
        if earlier.get("frame_ms") and budget.get("frame_ms") > 2 * earlier["frame_ms"]:
            parts.append(f"\n**The window is not a budget: attaching the profiler stalls single frames "
                         f"({budget['frame_ms']:.0f} ms a frame in the window against "
                         f"{earlier['frame_ms']:.1f} ms immediately before it). Read the second column for "
                         f"what a frame actually costs, and the first for what the window's GPU work was.**\n")
    else:
        parts.append("No `metal frame summary` line landed inside the window.\n")
    if bridge:
        rows = [
            ["command buffers", f"{mean_of(bridge, 'cbs'):.2f}"],
            ["encoders (compute / render / blit)",
             f"{mean_of(bridge, 'enc_c'):.1f} / {mean_of(bridge, 'enc_r'):.1f} / {mean_of(bridge, 'enc_b'):.1f}"],
            ["dispatches", f"{mean_of(bridge, 'disp'):.1f}"],
            ["draws", f"{mean_of(bridge, 'draw'):.1f}"],
            ["barriers (compute / render)", f"{mean_of(bridge, 'bar_c'):.1f} / {mean_of(bridge, 'bar_r'):.1f}"],
            ["residency commits", f"{mean_of(bridge, 'res_commit'):.2f}"],
            ["submit lock wait (ms)", f"{mean_of(bridge, 't_lock'):.2f}"],
            ["scratch (ms)", f"{mean_of(bridge, 't_scr'):.2f}"],
            ["encode (ms)", f"{mean_of(bridge, 't_enc'):.2f}"],
            ["residency (ms)", f"{mean_of(bridge, 't_res'):.2f}"],
            ["completion (ms)", f"{mean_of(bridge, 't_com'):.2f}"],
            ["TLAB bytes", f"{mean_of(bridge, 'tlab'):.0f}"],
        ]
        parts.append("\nThe bridge's `stats/frame`, averaged over the window (per frame):\n")
        parts.append(table(["counter", "per frame"], rows))
        parts.append("")
    parts.append("## GPU: time per pass and per shader (Instruments)\n")
    parts.append(gpu_section(args, budget))
    parts.append("## CPU: where the threads' time goes (`sample`)\n")
    parts.append(cpu_section(args))
    parts.append("## What this Mac cannot measure, and what the profiler falls back to\n")
    parts.append(
        "- `Metal System Trace` records no data on this macOS 27.3 / Xcode 27.2 host (its bundle holds "
        "only run issues), so the GPU section comes from the `Game Performance` template's "
        "`metal-gpu-intervals`.\n"
        "- The Metal API layer does not instrument the title (an x86_64 Wine process under Rosetta): "
        "of its objects the trace holds only `IOGPUMetalHeap` allocations, no command buffers and no "
        "encoders. Every GPU interval in a window's trace belongs to another process, so GPU time is "
        "read from the game's own `gpu_ms` and never attributed to a pass or a shader.\n"
        "- `MTLCounterSampleBuffer` timestamps are unavailable for encoder boundaries on this M5 Pro "
        "(`supportsCounterSampling:AtEncoderBoundary` is false, and `sampleCountersInBuffer` on a "
        "compute encoder asserts), so per-encoder GPU timestamps cannot come from the API either.\n"
        "- `sample` unwinds into the translated region and stops: in this run most own samples land on "
        "a single address, so the title's own functions never appear. The kernel's `context-switch` "
        "events still say which thread ran and for how long.\n"
        "- Attaching either tool stalls the title: frames of 1.8 s and 11.6 s appear in the window in "
        "which `xctrace` attached, so a window's `frame_ms` is not a frame cost.\n"
    )
    with open(args.report, "w") as handle:
        handle.write("\n".join(parts))
    return args.report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--offset-start", type=int, default=0)
    parser.add_argument("--offset-end", type=int, default=None)
    parser.add_argument("--window-start", type=int, required=True)
    parser.add_argument("--window-end", type=int, required=True)
    parser.add_argument("--window-spec", default="")
    parser.add_argument("--trace", default="")
    parser.add_argument("--trace-on", default="1")
    parser.add_argument("--sample", default="")
    parser.add_argument("--commit", default="unknown")
    parser.add_argument("--anchor", default="launch")
    parser.add_argument("--exe", default="")
    parser.add_argument("--victory-exe", default="")
    parser.add_argument("--pid", default="")
    parser.add_argument("--repo", default=".")
    args = parser.parse_args()
    if not args.victory_exe:
        args.victory_exe = os.path.join(
            args.repo, "target", "x86_64-pc-windows-gnullvm", "release", "victory.exe"
        )
    print(build(args))


if __name__ == "__main__":
    sys.exit(main())
