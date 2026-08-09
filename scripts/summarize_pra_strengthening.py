"""Aggregate completed strict-PRA runs into an auditable CSV table."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


METRICS = {
    "heldout_grid_td": ("final", "heldout_grid_td"),
    "heldout_final_td": ("final", "heldout_final_td"),
    "final_sigma": ("final", "final_sigma"),
    "spectral_radius": ("final", "spectral_radius"),
    "peak_sigma_proxy": ("peak_sigma_proxy",),
    "core_training_time_s": ("core_training_time_s",),
    "wall_time_s": ("wall_time_s",),
}


def nested(record, path):
    value = record
    for key in path:
        value = value[key]
    return float(value)


def summarize(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    config = payload["config"]
    environment = payload["environment"]
    runs = [run for run in payload["runs"].values() if run.get("status") == "complete"]
    rows = []
    for integrator in config["integrators"]:
        selected = [run for run in runs if run["integrator"] == integrator]
        row = {
            "source": path.name,
            "system": config["system"],
            "d": config["dim"],
            "gpu": environment.get("gpu_name"),
            "integrator": integrator,
            "n_complete": len(selected),
            "n_expected": len(config["seeds"]),
        }
        for name, metric_path in METRICS.items():
            values = [nested(run, metric_path) for run in selected]
            row[f"{name}_mean"] = statistics.mean(values) if values else ""
            row[f"{name}_sd"] = statistics.stdev(values) if len(values) > 1 else ""
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = [row for path in args.inputs for row in summarize(path)]
    fieldnames = list(rows[0])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        handle = args.out.open("w", encoding="utf-8", newline="")
    else:
        import sys

        handle = sys.stdout
    try:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if args.out:
            handle.close()


if __name__ == "__main__":
    main()
