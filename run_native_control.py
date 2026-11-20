"""Additional native-resolution control declared in experiment_plan_v2.json."""
import json
from pathlib import Path
import time
import run_improvement as experiment

ROOT = Path(__file__).resolve().parent


def event(stage, state, **details):
    record = dict(time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  stage=stage, state=state, **details)
    print(json.dumps(record), flush=True)
    (ROOT / "native_control_status.json").write_text(json.dumps(record, indent=2) + "\n")
    with (ROOT / "logs/native_control_events.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")


def main():
    experiment.event = event
    name = "fixed_decoder_50_native96"
    event("native-control", "waiting-for-data")
    while not (ROOT / "data/push_t/native_50.hdf5").exists():
        time.sleep(15)
    experiment.run("train-" + name, ["train_lift.py", "--data", "data/push_t/native_50.hdf5",
        "--output", "outputs/" + name, "--steps", "5000", "--train-demos", "50",
        "--best-metric", "inference_l1"])
    validation = {str(ex): experiment.evaluate(name, 20000, 10, ex, "validation") for ex in [1, 5]}
    selected = max([5, 1], key=lambda ex: (validation[str(ex)]["success_rate"],
        sum(e["final_metrics"]["iou"] for e in validation[str(ex)]["episodes"])))
    choice = dict(selected_execute=selected, validation=validation)
    (ROOT / "outputs" / name / "validation_selection.json").write_text(json.dumps(choice, indent=2) + "\n")
    # Wait for the expanded model's choices to be fixed, before accessing test seeds.
    event("native-control", "waiting-for-final-model-selection", selected_execute=selected)
    while not (ROOT / "outputs/validation_selection.json").exists():
        time.sleep(15)
    test = {"5": experiment.evaluate(name, 30000, 30, 5, "test")}
    if selected != 5:
        test[str(selected)] = experiment.evaluate(name, 30000, 30, selected, "test")
    summary = dict(selected_execute=selected, metrics={})
    for execute, result in test.items():
        episodes = result["episodes"]
        summary["metrics"][execute] = dict(successes=sum(e["success"] for e in episodes), episodes=len(episodes),
            success_rate=result["success_rate"], mean_final_iou=sum(e["final_metrics"]["iou"] for e in episodes) / len(episodes),
            mean_max_iou=sum(e["max_iou"] for e in episodes) / len(episodes), training_step=result["training_step"])
    (ROOT / "outputs" / name / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    event("native-control", "complete", summary=summary)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        event("native-control", "failed", error=str(error))
        raise
