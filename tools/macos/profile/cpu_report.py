#!/usr/bin/env python3
"""Turns a `sample <pid> <seconds>` report into per-function and per-thread time.

    cpu_report.py <sample.txt> [--module victory.exe] [--json out.json]

The call graph `sample` prints is a tree of stacks with a sample count per node,
so a node's own time is its count minus its children's. Each node is placed in
the image its address falls in (the report's "Binary Images" table), and nodes in
`--module` become `<module>+0x<rva>`, the form `tools/macos/symbolize-profile.sh`
names. The printer is `top()`; `waiting()` sums samples blocked in a wait trap so
a report can show what the frame waits on without a debugger.
"""

import json
import re
import sys

import trace_tables

# A node line: a marker column, then the sample count, then the frame. The
# frame is "name  (in image) + off  [0xADDR]" from the report, "???" when it
# cannot be resolved, and ends in "[0xADDR]" for the address sampled. `sample`
# widens the marker column by two characters per level (`    + `, `    +   `,
# `    +     ! `), so the count's column gives the depth.
NODE = re.compile(r"^(?P<prefix>[^0-9]*?)(?P<count>\d+)\s+(?P<frame>.*)$")
ADDR = re.compile(r"\[0x(?P<addr>[0-9a-fA-F]+)\]")
THREAD = re.compile(r"^\s*\d+\s+(?P<name>Thread_\S+.*)$")
IMAGE = re.compile(r"^\s*(0x[0-9a-fA-F]+)\s*-\s*(0x[0-9a-fA-F]+)\s+\+?(\S+)(?:\s+\([^)]*\))?\s+<[^>]*>\s+(?P<path>\S+)\s*$")

# Wait traps: samples here are a thread that is not running.
WAITS = (
    "__psynch_mutexwait", "__psynch_cvwait", "__ulock_wait", "__ulock_wait2",
    "semaphore_wait_trap", "mach_msg2_trap", "swtch_pri", "ksem_wait",
    "__semwait_signal", "psynch_cvwait", "kevent_id", "select$DARWIN_EXTSN",
)


def parse(text):
    """{threads: [{name, total, own}], images: [...], frames: [{...}]}."""
    images, threads = [], []
    in_graph = in_images = False
    thread = None
    stack = []  # (depth, index into frames) of the open path
    frames = []
    for line in text.splitlines():
        if line.startswith("Call graph:"):
            in_graph = True
            continue
        if line.startswith("Binary Images:"):
            in_graph, in_images = False, True
            continue
        # `sample` follows the graph with its own summary sections
        # ("Total number in stack (recursive counted multiple, when >=5):");
        # their lines look like frames but are not under any thread, so reading
        # past the graph files them under the last thread seen.
        if line.startswith("Total number in stack"):
            in_graph = False
            continue
        if in_images:
            found = IMAGE.match(line)
            if found:
                images.append({
                    "start": int(found.group(1), 16),
                    "end": int(found.group(2), 16),
                    "image": found.group(3),
                    "path": found.group("path"),
                })
            continue
        if not in_graph or not line.strip():
            continue
        found = NODE.match(line)
        if not found:
            continue
        name = found.group("frame").strip()
        count = int(found.group("count"))
        where = ADDR.search(name)
        addr = int(where.group("addr"), 16) if where else None
        named = THREAD.match(line)
        if named:
            thread = {"name": named.group("name"), "total": count, "id": len(threads)}
            threads.append(thread)
            stack = []
            continue
        if thread is None:
            continue
        # Two characters of marker column per level, after the four-space margin.
        depth = max((len(found.group("prefix")) - 4) // 2, 1)
        frames.append({
            "thread": thread["id"],
            "depth": depth,
            "count": count,
            "name": name,
            "addr": addr,
            "children": 0,
        })
        while stack and stack[-1][0] >= depth:
            stack.pop()
        if stack:
            frames[stack[-1][1]]["children"] += count
        stack.append((depth, len(frames) - 1))
    return {"threads": threads, "images": images, "frames": frames}


def module_of(images, module):
    """The `(start, end)` of `module` among the images, by path or short name."""
    for image in images:
        name = image["image"].lstrip("+")
        if name == module or image["path"].rstrip("/").endswith("/" + module) \
                or image["path"].rstrip("/").endswith(module):
            return image["start"], image["end"]
    return None, None


def image_at(images, addr):
    """The image holding `addr`, by the report's own address ranges."""
    for image in images:
        if image["start"] <= addr < image["end"]:
            return image
    return None


def own_samples(frame):
    return max(frame["count"] - frame["children"], 0)


def attribute(report, module="victory.exe"):
    """Splits own samples into (module RVA, name) and everything else."""
    start, end = module_of(report["images"], module)
    own, waiting = {}, {}
    for frame in report["frames"]:
        mine = own_samples(frame)
        if not mine:
            continue
        addr, symbol = frame["addr"], _symbol(frame["name"])
        if start is not None and addr is not None and start <= addr < end:
            key = (module, addr - start, symbol)
        elif addr is not None:
            image = image_at(report["images"], addr)
            # An address outside every image range is translated code; `sample`
            # still labels it ("<unknown binary>", "Rosetta JIT"), which is more
            # than a shared "<translated>" would say.
            # `sample` prints an unknown image as "<unknown binary>"; the key adds
            # its own brackets, so keep the name bare.
            where = (image["image"].lstrip("+") if image
                     else (_image_name(frame["name"]).strip("<>") or "translated"))
            key = (f"<{where}>", None, symbol)
        else:
            # A frame with no address is one `sample` could not resolve at all;
            # the only thing left that tells two of them apart is the image it
            # was read from ("Rosetta Runtime Routines", "<unknown binary>"), and
            # without it every such leaf in the process merges into one "???".
            key = (f"<{_image_name(frame['name']) or 'unknown'}>", None, symbol)
        own[key] = own.get(key, 0) + mine
        if any(w in frame["name"] for w in WAITS):
            waiting[key] = waiting.get(key, 0) + mine
    return own, waiting, start


def _image_name(name):
    """The `(in X)` image of a report frame, or \"\"."""
    found = re.search(r"\(in (?P<image>[^)]*)\)", name)
    return found.group("image").strip() if found else ""


def _symbol(name):
    """The report's frame text without the image/offset furniture."""
    name = re.sub(r"\s+\(in [^)]*\)\s+.*$", "", name)
    name = re.sub(r"\s+load address.*$", "", name)
    return name.strip() or "???"


def top(report, module="victory.exe", count=20):
    own, waiting, base = attribute(report, module)
    total = sum(thread["total"] for thread in report["threads"]) or 1
    rows = sorted(own.items(), key=lambda kv: -kv[1])[:count]
    return {
        "base": base,
        "total_samples": total,
        "rows": [
            {
                "module": key[0],
                "rva": key[1],
                "name": key[2],
                "own": samples,
                "percent": 100.0 * samples / total,
                "waiting": waiting.get(key, 0),
                "marker": f"{key[0]}+0x{key[1]:x}" if key[1] is not None else "",
            }
            for key, samples in rows
        ],
    }


def per_thread(report, count=20):
    thread_own = {}
    for frame in report["frames"]:
        mine = own_samples(frame)
        if not mine:
            continue
        thread_own[frame["thread"]] = thread_own.get(frame["thread"], 0) + mine
    rows = []
    for thread in report["threads"]:
        rows.append({
            "name": thread["name"],
            "total": thread["total"],
            "own": thread_own.get(thread["id"], 0),
        })
    rows.sort(key=lambda t: -t["own"])
    return rows[:count]


def leaves(report, count=5):
    """Where the sampled stacks end, to show an unwinder that stops early.

    A leaf in the title's translated code is a frame no unwinding step could get
    past. When most samples land on one address, the call graph is measuring the
    unwinder, not the program, and every per-function share below it is an
    artefact.
    """
    own = {}
    for frame in report["frames"]:
        mine = own_samples(frame)
        if mine and frame["addr"] is not None:
            own[frame["addr"]] = own.get(frame["addr"], 0) + mine
    total = sum(own.values()) or 1
    rows = sorted(own.items(), key=lambda kv: -kv[1])[:count]
    return {
        "total": total,
        "rows": [{"addr": f"0x{addr:x}", "samples": samples, "share": 100.0 * samples / total}
                 for addr, samples in rows],
    }


def thread_states(trace, tables_dir, count=15):
    """Per-thread running and non-running time, from Instruments' context switches.

    `sample` cannot answer this for the title: its per-thread totals are the
    number of sample intervals, and its leaves all land on one translated stub.
    The scheduler's own events can: each row is one thread's state change, so the
    time between two consecutive rows is spent in the earlier row's state.
    """
    events = trace_tables.load(trace, tables_dir, "context-switch")
    by_thread = {}
    for row in events:
        try:
            at = int(row.get("time") or 0)
        except (TypeError, ValueError):
            continue
        by_thread.setdefault(row.get("thread") or "?", []).append((at, row.get("event") or ""))
    if not by_thread:
        return {"rows": [], "traced_s": 0.0, "threads": 0}
    end = max(at for rows in by_thread.values() for at, _ in rows)
    start = min(at for rows in by_thread.values() for at, _ in rows)
    out = []
    for name, rows in by_thread.items():
        rows.sort()
        running = non_running = 0
        for index, (at, state) in enumerate(rows):
            nxt = rows[index + 1][0] if index + 1 < len(rows) else end
            spent = max(nxt - at, 0)
            if state == "Running":
                running += spent
            else:
                non_running += spent
        out.append({
            "name": name,
            "running_s": running / 1e9,
            "non_running_s": non_running / 1e9,
        })
    out.sort(key=lambda row: -row["running_s"])
    return {"rows": out[:count], "traced_s": (end - start) / 1e9, "threads": len(by_thread)}


def main(argv):
    if len(argv) < 2:
        sys.exit(__doc__)
    text = open(argv[1], errors="replace").read()
    module = "victory.exe"
    out = None
    rest = argv[2:]
    for index, arg in enumerate(rest):
        if arg == "--module" and index + 1 < len(rest):
            module = rest[index + 1]
        if arg == "--json" and index + 1 < len(rest):
            out = rest[index + 1]
    report = parse(text)
    result = {
        "top": top(report, module),
        "threads": per_thread(report),
        "images": report["images"],
    }
    if out:
        with open(out, "w") as handle:
            json.dump(result, handle, indent=1)
    for row in result["top"]["rows"]:
        print(f"{row['percent']:6.2f}% {row['own']:6d} {row['marker']:34s} {row['name']}"
              + (f"  [{row['waiting']} waiting]" if row["waiting"] else ""))
    print("\nthreads")
    for row in result["threads"]:
        print(f"{row['own']:6d} own {row['total']:6d} all  {row['name']}")


if __name__ == "__main__":
    main(sys.argv)
