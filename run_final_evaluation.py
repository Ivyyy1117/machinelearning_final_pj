"""Final evaluation amendment: exclude the inconsistent downsampling pilot."""
import json
from pathlib import Path
import run_improvement as experiment

root = Path(__file__).resolve().parent
name = "improved_300"
experiment.event("final-evaluation", "started", amendment="native96 control replaces downsampling pilot")
validation = {str(ex): experiment.evaluate(name, 20000, 10, ex, "validation") for ex in [1, 5]}
selected = max([5, 1], key=lambda ex: (validation[str(ex)]["success_rate"],
    sum(e["final_metrics"]["iou"] for e in validation[str(ex)]["episodes"])))
choice = dict(selected_execute={name: selected}, results={name: validation})
(root / "outputs/validation_selection.json").write_text(json.dumps(choice, indent=2) + "\n")
test = {"5": experiment.evaluate(name, 30000, 30, 5, "test")}
if selected != 5:
    test[str(selected)] = experiment.evaluate(name, 30000, 30, selected, "test")
summary = dict(selected_execute={name: selected}, metrics={name: {}})
for execute, result in test.items():
    episodes = result["episodes"]
    summary["metrics"][name][execute] = dict(successes=sum(e["success"] for e in episodes), episodes=len(episodes),
        success_rate=result["success_rate"], mean_final_iou=sum(e["final_metrics"]["iou"] for e in episodes)/len(episodes),
        mean_max_iou=sum(e["max_iou"] for e in episodes)/len(episodes), training_step=result["training_step"])
(root / "outputs/experiment_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
experiment.event("final-evaluation", "complete", summary=summary)
