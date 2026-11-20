"""Freeze a recommendation using validation only, before reviewing test outcomes."""
import json
from pathlib import Path
import time

root = Path(__file__).resolve().parent
global_path = root / "outputs/validation_selection.json"
native_path = root / "outputs/fixed_decoder_50_native96/validation_selection.json"
while not (global_path.exists() and native_path.exists()):
    time.sleep(10)
expanded = json.loads(global_path.read_text())
native = json.loads(native_path.read_text())
candidates = {}
for name, execute, result in [
    ("improved_300", expanded["selected_execute"]["improved_300"],
     expanded["results"]["improved_300"][str(expanded["selected_execute"]["improved_300"])]),
    ("fixed_decoder_50_native96", native["selected_execute"], native["validation"][str(native["selected_execute"])])]:
    episodes = result["episodes"]
    assert [e["seed"] for e in episodes] == list(range(20000, 20010))
    candidates[name] = dict(execute=execute, successes=sum(e["success"] for e in episodes),
        episodes=len(episodes), mean_final_iou=sum(e["final_metrics"]["iou"] for e in episodes)/len(episodes),
        best_step=result["training_step"])
selected = max(candidates, key=lambda name: (candidates[name]["successes"], candidates[name]["mean_final_iou"]))
decision = dict(time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    criterion="validation successes, then mean final IoU; no test data read", recommended_model=selected,
    candidates=candidates)
(root / "outputs/recommendation_before_test_review.json").write_text(json.dumps(decision, indent=2) + "\n")
print(json.dumps(decision, indent=2), flush=True)
