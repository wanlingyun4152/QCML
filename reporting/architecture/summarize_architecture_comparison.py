#!/usr/bin/env python3
"""Reproduce the 17-task table from the archived validation results (stdlib only).
Run from any directory. Output is printed in CSV format; input files are read-only.
"""
import csv
import math
import statistics
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "data" / "core"
benchmark = root / "architecture_comparison"

def read(path, delimiter=","):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))

def summarize(values):
    return [statistics.mean(values), statistics.stdev(values)]

inventory = read(root / "reference_dataset_inventory.csv")
runs = read(benchmark / "by_seed.tsv", "\t")
tasks = read(benchmark / "by_task_and_seed.tsv", "\t")
writer = csv.writer(sys.stdout)
writer.writerow(["task","transformer_mean","transformer_sample_SD","gnn_mean","gnn_sample_SD"])
for task in inventory:
    row = [task["task"]]
    for model in ("transformer","gnn"):
        selected = [r for r in tasks if r["model"] == model and r["task"] == task["task"]]
        assert sorted(int(r["seed"]) for r in selected) == [0,1,2]
        row.extend(summarize([float(r["parameter_RMSE_micro"]) for r in selected]))
    writer.writerow(row)

row = ["all_valid_amplitudes"]
for model in ("transformer","gnn"):
    pooled = []
    for seed in ("0","1","2"):
        selected = [r for r in tasks if r["model"] == model and r["seed"] == seed]
        assert len(selected) == len(inventory) == 17
        n = sum(int(r["n_valid_parameters"]) for r in selected)
        assert n == 37689 and sum(int(r["n_samples"]) for r in selected) == 605
        rmse = math.sqrt(sum(int(r["n_valid_parameters"])*float(r["parameter_RMSE_micro"])**2 for r in selected)/n)
        run, = [r for r in runs if r["model"] == model and r["seed"] == seed]
        assert math.isclose(rmse, float(run["parameter_RMSE_micro"]), rel_tol=1e-10)
        pooled.append(rmse)
    row.extend(summarize(pooled))
writer.writerow(row)
