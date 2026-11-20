"""Export training curves, dataset audit, and paired test counts after a run."""
import json
import csv
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
out = root / "outputs"
audit = {}
for path in sorted((root / "data/push_t").glob("*-previews/data-preparation.json")):
    report = json.loads(path.read_text())
    accepted = [x for x in report["attempts"] if x["success"]]
    audit[path.parent.name] = dict(attempts=len(report["attempts"]), accepted=len(accepted),
        action_noise=report["arguments"]["action_noise"], data_sha256=report["data_sha256"],
        min_stable_steps=min(x["stable_steps"] for x in accepted),
        min_contact_steps=min(x["contact_steps"] for x in accepted),
        mean_final_iou=float(np.mean([x["final_metrics"]["iou"] for x in accepted])))
(out / "data_audit.json").write_text(json.dumps(audit, indent=2) + "\n")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for name in ["fixed_decoder_50", "fixed_decoder_50_native96", "improved_300"]:
    path = out / name / "metrics.jsonl"
    if not path.exists():
        continue
    records = [json.loads(line) for line in path.read_text().splitlines()]
    axes[0].plot([r["step"] for r in records], [r["l1"] for r in records], label=name, alpha=0.8)
    valid = [r for r in records if "inference_l1" in r]
    axes[1].plot([r["step"] for r in valid], [r["inference_l1"] for r in valid], label=name)
for ax, title in zip(axes, ["Training action MAE", "Held-out action MAE (zero latent)"]):
    ax.set(xlabel="Optimizer updates", ylabel="Normalized action MAE", title=title)
    ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.legend()
fig.tight_layout()
fig.savefig(out / "training_curves.png", dpi=160)
plt.close(fig)

summary_path = out / "experiment_summary.json"
if summary_path.exists():
    summary = json.loads(summary_path.read_text())
    pairing = {}
    for execute in ["1", "5"]:
        paths = [out / name / f"test-execute{execute}/results.json" for name in ["fixed_decoder_50_native96", "improved_300"]]
        if all(p.exists() for p in paths):
            a, b = [json.loads(p.read_text())["episodes"] for p in paths]
            assert [e["seed"] for e in a] == [e["seed"] for e in b]
            assert [e["initial_state_sha256"] for e in a] == [e["initial_state_sha256"] for e in b]
            pairing[execute] = {"both_success": sum(x["success"] and y["success"] for x, y in zip(a, b)),
                "improved_only": sum(not x["success"] and y["success"] for x, y in zip(a, b)),
                "baseline_only": sum(x["success"] and not y["success"] for x, y in zip(a, b)),
                "both_fail": sum(not x["success"] and not y["success"] for x, y in zip(a, b)),
                "identical_initial_states": True}
    (out / "paired_test_audit.json").write_text(json.dumps(pairing, indent=2) + "\n")
    native_path = out / "fixed_decoder_50_native96/summary.json"
    if native_path.exists():
        native = json.loads(native_path.read_text())
        summary["metrics"]["fixed_decoder_50_native96"] = native["metrics"]
        summary["selected_execute"]["fixed_decoder_50_native96"] = native["selected_execute"]
    recommendation = out / "recommendation_before_test_review.json"
    if recommendation.exists():
        summary["recommendation_from_validation"] = json.loads(recommendation.read_text())
    summary["notes"] = [
        "All new experiments are PandaPushT only; no ShapeMix or randomized clutter training.",
        "fixed_decoder_50 is a pilot with training downsampling/native rollout mismatch; use native96 as control.",
        "Expanded recipe changes multiple factors; this is not a single-factor ablation.",
        "Original published reference uses a different Python/PyTorch stack; compare as reference, not exact reproduction.",
        "All final-test seeds are 30000..30029, IoU>=0.85 for 20 consecutive steps. Best is selected on held-out data."]
    rows = []
    for name, executions in summary["metrics"].items():
        for execute, metrics in executions.items():
            n, k = metrics["episodes"], metrics["successes"]
            p, z = k / n, 1.959963984540054
            center = (p + z*z/(2*n)) / (1+z*z/n)
            delta = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1+z*z/n)
            rows.append(dict(model=name, execute=int(execute), **metrics, ci95_low=center-delta, ci95_high=center+delta))
    if rows:
        with (out / "comparison.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary["paired_test"] = pairing
    (out / "final_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
print(json.dumps(audit, indent=2))
