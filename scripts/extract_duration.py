"""Read-only Duration extraction; prevent silent pooling of shapes/ranks/variants."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def quantile(values, probability):
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def stats(rows):
    values = [float(row["Duration(us)"]) for row in rows]
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("Duration(us) must be finite and positive")
    return {"count": len(values), "p10_us": quantile(values, 0.1),
            "p50_us": quantile(values, 0.5), "p90_us": quantile(values, 0.9),
            "max_us": max(values)}


def extract(source, kernel_substring):
    if not kernel_substring:
        raise ValueError("Kernel substring cannot be empty")
    source = Path(source)
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = reader.fieldnames or []
        if "Name" not in headers or "Duration(us)" not in headers:
            raise ValueError("Expected device kernel CSV with Name and Duration(us)")
        selected = []
        for row_number, row in enumerate(reader, 2):
            if kernel_substring in row["Name"]:
                selected.append({**row, "_csv_row": row_number})
    if not selected:
        raise ValueError("No matching device kernels")
    dimensions = [name for name in headers
        if name in {"Name", "Type", "Device_id", "Device ID", "Rank", "Rank ID"}
        or "shape" in name.lower() or "data type" in name.lower()
        or "format" in name.lower() or "accelerator core" in name.lower()]
    grouped = {}
    for row in selected:
        key = tuple(row.get(name, "") for name in dimensions)
        grouped.setdefault(key, []).append(row)
    groups = [{"signature": dict(zip(dimensions, key)), **stats(rows), "samples": rows}
              for key, rows in grouped.items()]
    return {"source": str(source.resolve()),
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "count": len(selected), "pooled_summary": stats(selected) if len(groups) == 1 else None,
        "groups": groups,
        "warning": "All matched rows retained with source row numbers. Different names/shapes/ranks are not pooled. Same shape does not prove same inputs, phase, or implementation. Verify sample window and full-operation scope; no warmup removal, Wait addition or Event substitution is performed."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--kernel-substring", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = extract(args.csv, args.kernel_substring)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"{result['count']} samples in {len(result['groups'])} groups; no hardware workloads launched.")


if __name__ == "__main__":
    main()
