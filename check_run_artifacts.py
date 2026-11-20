"""Check completed checkpoints and read actual offline scalars back from SDK."""
import argparse
import json
from pathlib import Path
import torch
from swanlab.proto.swanlab.record.v1.record_pb2 import Record
from swanlab.sdk.internal.core_python.store import DataStoreReader

parser = argparse.ArgumentParser()
parser.add_argument("runs", nargs="+")
args = parser.parse_args()
for directory in args.runs:
    root = Path(directory)
    config = json.loads((root / "config.json").read_text())["arguments"]
    rows = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
    metric = config["best_metric"]
    expected_best = min((r for r in rows if metric in r), key=lambda r: r[metric])
    best = torch.load(root / "best.pt", map_location="cpu", weights_only=False)
    last = torch.load(root / "last.pt", map_location="cpu", weights_only=False)
    assert last["step"] == config["steps"] == rows[-1]["step"]
    assert best["step"] == expected_best["step"]
    assert abs(best["best_validation"] - expected_best[metric]) < 1e-8
    assert sorted(p.name for p in root.glob("*.pt")) == ["best.pt", "last.pt"]
    for key in ["optimizer", "sampler_rng", "torch_rng", "cuda_rng", "python_rng", "numpy_rng", "base_lrs"]:
        assert key in last, key
    actual = {}
    finished = False
    for path in root.glob("swanlog/run-*/run-*.swanlab"):
        reader = DataStoreReader()
        reader.open(path)
        try:
            while (payload := reader.scan()) is not None:
                record = Record.FromString(payload)
                finished |= record.HasField("finish")
                if record.HasField("scalar"):
                    scalar = record.scalar
                    actual[(scalar.key, scalar.step)] = scalar.value.number
        finally:
            reader.close()
    assert finished
    for row in rows:
        for key, value in row.items():
            assert (key, row["step"]) in actual, (key, row["step"])
            assert abs(actual[(key, row["step"])] - value) < max(1e-6, abs(value) * 1e-6)
    result = dict(passed=True, last_step=last["step"], best_step=best["step"],
                  best_metric=metric, best_value=best["best_validation"],
                  resume_state_complete=True, offline_records=len(rows), logger_finished=finished)
    (root / "artifact_acceptance.json").write_text(json.dumps(result, indent=2) + "\n")
    print(root, json.dumps(result))
