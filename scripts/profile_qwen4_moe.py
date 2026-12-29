"""Summarize a Qwen4 Nsight Systems SQLite export and optional QWEN4_ROUTE_STATS JSONL."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sqlite3


def report_kernels(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("""
            SELECT s.value, count(*), sum(k.end - k.start), min(k.start), max(k.end)
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName = s.id
            GROUP BY s.value
        """).fetchall()
    if not rows:
        raise ValueError("No CUDA kernels recorded. Use --cuda-graph-trace=node.")
    total = sum(row[2] for row in rows)
    span = max(row[4] for row in rows) - min(row[3] for row in rows)
    print(f"Kernel span {span/1e6:.2f} ms, summed GPU kernel time {total/1e6:.2f} ms (streams overlap)")
    groups = defaultdict(int)
    for symbol, _, duration, _, _ in rows:
        name = symbol.split("(", 1)[0].split("::")[-1].split("<", 1)[0]
        groups[name] += duration
    print("Share of summed GPU kernel time")
    for name, duration in sorted(groups.items(), key=lambda x: -x[1])[:12]:
        print(f"{duration/1e6:8.2f} ms {100*duration/total:5.1f}%  {name}")
    print("Grouped expert projections, shared and routed")
    for symbol, count, duration, _, _ in sorted(rows, key=lambda x: -x[2]):
        if "gg_moe_grouped_vec_kernel" not in symbol:
            continue
        match = re.search(r"GgType\)(\d+),\s*\(bool\)([01]),\s*\(bool\)([01])", symbol)
        if match:
            fmt, gate, staged = match.groups()
            fmt = {"8": "Q8_0", "12": "Q4_K", "13": "Q5_K", "14": "Q6_K"}.get(fmt, fmt)
            symbol = f"{fmt} {'gate/up' if gate == '1' else 'down'} staged={staged}"
        print(f"{duration/1e6:8.2f} ms {count:6} launches  {symbol}")


def report_routes(path):
    # route_stats_dump writes 40 layers, pairs of (sum of distinct experts, calls)
    # for prefill (index zero) and each decode width. The MTP layer is excluded.
    totals = defaultdict(lambda: [0, 0])
    with path.open() as f:
        for line in f:
            union = json.loads(line)["union"]
            if not union or len(union) % 80:
                raise ValueError("Unexpected Qwen4-35B route statistics layout")
            stride = len(union) // 40
            for i in range(0, len(union), 2):
                width = (i % stride) // 2
                if width and union[i + 1]:
                    totals[width][0] += union[i]
                    totals[width][1] += union[i + 1]
    print("Target routing, including warmup and any other steps in the route log")
    for width, (distinct, calls) in sorted(totals.items()):
        print(f"{width:3} rows {calls:6} layer calls {distinct/calls:6.2f} distinct experts per call "
              f"for {8*width} assignments")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--routes", type=Path)
    args = parser.parse_args()
    report_kernels(args.trace)
    if args.routes:
        report_routes(args.routes)
