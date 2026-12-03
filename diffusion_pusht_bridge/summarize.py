"""Recompute both evaluation protocols from the released per-seed records."""
import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).parent / "results"


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as file:
        data = list(csv.DictReader(file))
    assert [int(r["seed"]) for r in data] == list(range(96000, 96020))
    return data


for name, field in [("native2d_vs_3d.csv", "peak2"), ("coverage.csv", "vision"), ("coverage.csv", "truth")]:
    peaks = [float(r[field]) for r in rows(name)]
    print(field, "coverage hits", sum(x > .95 for x in peaks),
          "mean peak", round(mean(peaks), 5),
          "mean score", round(mean(min(x / .95, 1) for x in peaks), 5))

for name in ["stop20.csv", "stopxy20.csv", "stoptruth20.csv"]:
    data = rows(name)
    print(name, "triggered", sum(bool(r["trigger"]) for r in data),
          "succeeded", sum(r["success"].lower() == "true" for r in data))
