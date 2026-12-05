#!/usr/bin/env python3
"""GPU time per pass and per shader from a 'Game Performance' trace.

    gpu_report.py <trace> <out-dir> [--json out.json]

Metal's own trace data is the only reliable source of GPU time on this Mac
(`Metal System Trace` records nothing here, and the M5 Pro refuses counter
samples at encoder boundaries). `metal-gpu-intervals` holds one row per GPU
execution interval with its duration and encoder id; the encoders table holds
the same ids with the labels `metal-bridge.sh` sets under
`VICTORY_METAL_PROFILE_LABELS=1` (`c<handle>` for a compute encoder, `r<handle>`
for a render one, `blit`, `present`, `metalfx`). Joining the two attributes GPU
time to the label, and the Rust side's `metal pipeline identity` lines turn a
handle into shader hashes.
"""

import json
import sys

import trace_tables


def _num(text):
    try:
        return int(text)
    except (TypeError, ValueError):
        return 0


def summarize(trace, out_dir, frames_hint=0, pid=""):
    encoders = trace_tables.load(trace, out_dir, "metal-application-encoders-list")
    gpu = trace_tables.load(trace, out_dir, "metal-gpu-intervals")
    assignments = trace_tables.load(trace, out_dir, "metal-command-buffer-frame-assignment")
    # Which process an interval belongs to comes from the object labels: every
    # Metal object Instruments saw carries its owner's pid, and a GPU interval
    # names its command buffer. Without this, a trace of a game whose Metal API
    # layer never attached reports the *compositor's* GPU work as the game's —
    # plausible-looking totals, entirely the wrong process.
    owners, label_of = {}, {}
    for row in trace_tables.load(trace, out_dir, "metal-object-label"):
        if row.get("object-id"):
            owners[row["object-id"]] = row.get("pid") or ""
            # The same table is the only label source when the API layer caught a
            # few objects but not the encoder list (`cb#<serial>`, `present`,
            # `MetalFX_Scale` come from the bridge, everything else from Apple).
            label_of[row["object-id"]] = row.get("label") or ""
    channels = {}
    by_process = {}
    for row in gpu:
        # Stage totals are counted per interval: one encoder can carry both
        # vertex and fragment intervals, so summing per label mixes stages.
        stage = channels.setdefault(row.get("channel-name") or "?", [0.0, 0])
        stage[0] += _num(row.get("duration")) / 1e6
        stage[1] += 1
        owner = owners.get(row.get("cmdbuffer-id") or "", "?") or "?"
        entry = by_process.setdefault(owner, {"intervals": 0, "gpu_ns": 0, "buffers": set()})
        entry["intervals"] += 1
        entry["gpu_ns"] += _num(row.get("duration"))
        entry["buffers"].add(row.get("cmdbuffer-id"))
    mine = by_process.get(pid) if pid else None
    if pid:
        # Keep only this process's intervals: a trace of a Wine title also holds
        # the compositor's work, and mixing the two would report another
        # process's passes as the game's.
        gpu = [row for row in gpu
               if owners.get(row.get("cmdbuffer-id") or "", "") == pid]
    by_encoder = {row["encoder-id"]: row for row in encoders if row.get("encoder-id")}
    presents = sum(1 for row in assignments if row.get("has-present") not in ("", "0"))
    frames = {row.get("frame-number") for row in encoders if row.get("frame-number") not in ("", None, "0")}
    # What the split divides by: the trace's own presents when the API layer
    # attached (they are this title's frame boundaries), otherwise the game's
    # frame counter over the window, which overstates the ratio by however much
    # of the window the ring buffer kept.
    frame_count = presents or frames_hint or len(frames) or 0

    labels = {}
    buffers = {}
    for row in gpu:
        encoder = by_encoder.get(row.get("encoder-id"))
        if encoder is None:
            named = (label_of.get(row.get("encoder-id") or "")
                     or label_of.get(row.get("cmdbuffer-id") or ""))
            label = named or "?unjoined"
            buffer_label = label_of.get(row.get("cmdbuffer-id") or "") or "?"
            frame = _num(row.get("frame-number"))
        else:
            label = encoder.get("encoder-label") or "(unlabelled)"
            buffer_label = encoder.get("cmdbuffer-label") or "?"
            frame = _num(encoder.get("frame-number"))
        entry = labels.setdefault(label, {
            "gpu_ns": 0, "intervals": 0, "channel": row.get("channel-name", "?"),
            "frames": set(), "buffers": set(), "encode_ns": 0, "encoders": 0,
        })
        entry["gpu_ns"] += _num(row.get("duration"))
        entry["intervals"] += 1
        entry["frames"].add(frame)
        entry["buffers"].add(buffer_label)
        # A command buffer's own GPU time, which Instruments reports whether or
        # not the Metal API layer managed to instrument the process.
        buffer = buffers.setdefault(row.get("cmdbuffer-id") or "?", {
            "gpu_ns": 0, "intervals": 0, "start_ns": _num(row.get("start")), "encoders": set(),
        })
        buffer["gpu_ns"] += _num(row.get("duration"))
        buffer["intervals"] += 1
        buffer["encoders"].add(row.get("encoder-id"))
    for encoder in encoders:
        label = encoder.get("encoder-label") or "(unlabelled)"
        entry = labels.setdefault(label, {
            "gpu_ns": 0, "intervals": 0, "channel": "?", "frames": set(),
            "buffers": set(), "encode_ns": 0, "encoders": 0,
        })
        entry["encode_ns"] += _num(encoder.get("duration"))
        entry["encoders"] += 1
    # Encode time is CPU time per encoder, so it divides by frames, not by encoders.
    per_frame = frame_count or 1
    rows = []
    for label, entry in labels.items():
        rows.append({
            "label": label,
            "channel": entry["channel"],
            "gpu_ms_total": entry["gpu_ns"] / 1e6,
            "gpu_ms_per_frame": entry["gpu_ns"] / 1e6 / per_frame,
            "encode_ms_per_frame": entry["encode_ns"] / 1e6 / per_frame,
            "intervals": entry["intervals"],
            "intervals_per_frame": entry["intervals"] / per_frame,
            "encoders_per_frame": entry["encoders"] / per_frame,
            "buffers": len(entry["buffers"]),
        })
    rows.sort(key=lambda row: -row["gpu_ms_per_frame"])
    total_ns = sum(entry["gpu_ns"] for entry in labels.values())
    total_encode = sum(entry["encode_ns"] for entry in labels.values())
    first = min((entry["start_ns"] for entry in buffers.values()), default=0)
    buffer_rows = [
        {
            "id": key,
            "gpu_ms": entry["gpu_ns"] / 1e6,
            "intervals": entry["intervals"],
            "encoders": len(entry["encoders"]),
            "seconds": (entry["start_ns"] - first) / 1e9,
        }
        for key, entry in buffers.items()
    ]
    buffer_rows.sort(key=lambda row: -row["gpu_ms"])
    processes = [
        {
            "pid": key,
            "intervals": entry["intervals"],
            "buffers": len(entry["buffers"]),
            "gpu_ms": entry["gpu_ns"] / 1e6,
            "is_target": bool(pid) and key == pid,
        }
        for key, entry in by_process.items()
    ]
    processes.sort(key=lambda row: -row["gpu_ms"])
    return {
        "channels": [
            {"channel": key, "gpu_ms": value[0], "intervals": value[1],
             "gpu_ms_per_frame": value[0] / per_frame}
            for key, value in sorted(channels.items(), key=lambda kv: -kv[1][0])
        ],
        "processes": processes,
        "traced_for_target": bool(mine),
        "frames": frame_count,
        "frames_from_trace": presents or len(frames),
        "presents": presents,
        "gpu_ms_per_frame_total": total_ns / 1e6 / per_frame,
        "encode_ms_per_frame_total": total_encode / 1e6 / per_frame,
        "encoders": len(encoders),
        "intervals": len(gpu),
        "labels": rows,
        "buffers": buffer_rows[:20],
        "buffer_count": len(buffer_rows),
        "buffer_ms_total": sum(row["gpu_ms"] for row in buffer_rows),
        "buffer_ms_largest": buffer_rows[0]["gpu_ms"] if buffer_rows else 0.0,
        "buffer_seconds": (max(row["seconds"] for row in buffer_rows) if buffer_rows else 0.0),
    }


def main(argv):
    if len(argv) < 3:
        sys.exit(__doc__)
    out = argv[argv.index("--json") + 1] if "--json" in argv else None
    hint = int(argv[argv.index("--frames") + 1]) if "--frames" in argv else 0
    result = summarize(argv[1], argv[2], hint)
    if out:
        with open(out, "w") as handle:
            json.dump(result, handle, indent=1)
    print(f"frames {result['frames']}  presents {result['presents']}  "
          f"gpu {result['gpu_ms_per_frame_total']:.1f} ms/frame  "
          f"encode {result['encode_ms_per_frame_total']:.1f} ms/frame")
    for row in result["labels"][:25]:
        print(f"{row['gpu_ms_per_frame']:7.2f} ms {row['channel']:8s} "
              f"{row['intervals_per_frame']:7.1f} iv/f {row['encoders_per_frame']:6.1f} enc/f "
              f"{row['encode_ms_per_frame']:6.2f} ms enc  {row['label']}")


if __name__ == "__main__":
    main(sys.argv)
