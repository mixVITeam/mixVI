#!/usr/bin/env python3
"""Exports the Instruments tables the profiler reads, one XML file per table.

    trace_tables.py <trace> <out-dir> [<schema> ...]

`xctrace export --xpath` returns a whole table as XML. Columns are placed by
order, not by tag name: two of the Metal tables print `cmdbuffer-id` and
`encoder-id` as the same `metal-command-buffer-id` element, so a row is read with
the schema's ordered mnemonic list. A value that the export shares between rows
(`<col ref="5"/>`) is resolved here, so callers see plain strings.
"""

import subprocess
import sys
import xml.etree.ElementTree as ET

DEFAULT = [
    "metal-application-encoders-list",
    "metal-gpu-intervals",
    "metal-command-buffer-frame-assignment",
]


def load(trace, out_dir, schema):
    """The rows of one table, exported through `xctrace` (cached on disk)."""
    path = f"{out_dir}/{schema}.xml"
    try:
        columns, rows = _read(path)
        if columns:
            return rows
    except (OSError, ET.ParseError):
        pass
    xpath = f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]'
    with open(path, "wb") as out:
        done = subprocess.run(
            ["xcrun", "xctrace", "export", "--input", trace, "--xpath", xpath],
            stdout=out, stderr=subprocess.DEVNULL,
        )
    if done.returncode != 0:
        return []
    try:
        return _read(path)[1]
    except ET.ParseError:
        return []


def _read(path):
    """(column mnemonics, rows) of one exported table."""
    columns, rows, shared = [], [], {}
    for _, element in ET.iterparse(path, events=("end",)):
        if element.tag == "schema":
            columns = [col.findtext("mnemonic") or "" for col in element.findall("col")]
        elif element.tag == "row":
            row = {}
            for index, col in enumerate(element):
                # A cell is readable text, a reference to one seen earlier, or a
                # nested element (`<thread><tid/>...</thread>`) whose own text is
                # empty and whose readable form is its `fmt` ("wine (0x90a53)
                # (wine, pid: 7908)"). Without the `fmt` fallback every thread and
                # process cell in the thread tables reads as an empty string.
                value = col.text or ""
                if not value and col.get("ref"):
                    value = shared.get(col.get("ref"), "")
                elif not value and col.get("fmt"):
                    value = col.get("fmt")
                if col.get("id"):
                    shared[col.get("id")] = value
                if index < len(columns):
                    row[columns[index]] = value
            rows.append(row)
            element.clear()
    return columns, rows


def export_all(trace, out_dir, schemas=None):
    """Exports each table once; {schema: rows}."""
    return {s: load(trace, out_dir, s) for s in (schemas or DEFAULT)}


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    for schema in sys.argv[3:] or DEFAULT:
        print(f"{schema}\t{len(load(sys.argv[1], sys.argv[2], schema))}")
