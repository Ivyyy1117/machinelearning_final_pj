import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results")
    args = parser.parse_args()
    data = json.loads(Path(args.results).read_text())
    episodes = data["episodes"]
    report = {
        "checkpoint": data["checkpoint"],
        "training_step": data["training_step"],
        "arguments": data["arguments"],
        "episodes": len(episodes),
        "sustained_successes": sum(item["success"] for item in episodes),
        "sustained_success_rate": float(np.mean([item["success"] for item in episodes])),
        "ever_successes": sum(item["ever_success"] for item in episodes),
    }
    if all("final_metrics" in item for item in episodes):
        report.update(
            mean_final_iou=float(np.mean([item["final_metrics"]["iou"] for item in episodes])),
            mean_max_iou=float(np.mean([item["max_iou"] for item in episodes])),
            max_iou=float(max(item["max_iou"] for item in episodes)),
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
