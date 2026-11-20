"""Continue training on broadened tasks, replaying the original demonstrations."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import torch
import run_improvement as runner

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/transfer_round2"
PLAN = json.loads((OUT / "plan.json").read_text())
SOURCE = OUT / "source_training_v2"
runner.LOGS = OUT / "logs"


def event(stage, state, **details):
    record = dict(time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), stage=stage, state=state, **details)
    print(json.dumps(record), flush=True)
    (OUT / "status.json").write_text(json.dumps(record, indent=2) + "\n")
    with (OUT / "events.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")


runner.event = event


def wait_for(paths):
    while not all(p.exists() for p in paths):
        status = OUT / "collection_status.json"
        if status.exists() and json.loads(status.read_text())["failed"]:
            raise RuntimeError("A collection shard failed; inspect collection_status.json")
        time.sleep(10)


def link_task(task):
    path = ROOT / f"data/transfer_round2/{task}.hdf5"
    shards = [ROOT / f"data/transfer_round2/{job['name']}.hdf5" for job in PLAN["collection_jobs"] if job["task"] == task]
    event("data-" + task, "waiting", shards=[str(p) for p in shards])
    wait_for(shards)
    if not path.exists():
        runner.run("link-" + task, ["link_datasets.py", str(path), *map(str, shards)])
    return str(path.relative_to(ROOT))


def evaluate_candidate(checkpoint, label, split, tasks):
    jobs = []
    for name, spec in tasks.items():
        path = OUT / "evaluations" / label / split / name
        seed_file = OUT / f"{split}-{name}-seeds.json"
        seed_file.write_text(json.dumps(spec["seeds"]) + "\n")
        jobs.append(runner.launch(f"eval-{label}-{split}-{name}", [str(SOURCE / "evaluate_lift.py"),
            "--checkpoint", str(checkpoint), "--output", str(path), "--episodes", str(len(spec["seeds"])),
            "--seeds-file", str(seed_file), "--task", spec["task"], "--execute", str(spec["execute"]),
            "--horizon", "400", "--hold-steps", "20", "--gpu-memory-gb", "4"]))
    runner.wait_all(jobs)
    groups = {}
    for name in tasks:
        result = json.loads((OUT / "evaluations" / label / split / name / "results.json").read_text())
        episodes = result["episodes"]
        groups[name] = dict(successes=sum(e["success"] for e in episodes), episodes=len(episodes),
            success_rate=result["success_rate"], mean_final_iou=sum(e["final_metrics"]["iou"] for e in episodes)/len(episodes),
            checkpoint_step=result["training_step"], checkpoint_sha256=result["checkpoint_sha256"])
    return dict(checkpoint=str(checkpoint), groups=groups,
        macro_success=sum(g["success_rate"] for g in groups.values())/len(groups),
        macro_final_iou=sum(g["mean_final_iou"] for g in groups.values())/len(groups))


def train_stage(name, domains, weights, initialize):
    parameters = PLAN[name]
    spec = dict(domains=[dict(name=n, path=p) for n, p in domains], statistics_weights=weights,
                phases=[dict(until_step=parameters["steps"], weights=weights)])
    config = OUT / (name + "-mixture.json")
    config.write_text(json.dumps(spec, indent=2) + "\n")
    args = [str(SOURCE / "train_lift.py"), "--mixture-config", str(config), "--initialize", str(initialize),
        "--output", str(OUT / name), "--steps", str(parameters["steps"]), "--batch-size", "128",
        "--learning-rate", str(parameters["learning_rate"]), "--backbone-learning-rate", str(parameters["backbone_lr"]),
        "--warmup", str(parameters["warmup"]), "--cosine", "--augment", "--kl-weight", "1",
        "--seed", "17", "--best-metric", "inference_l1", "--gpu-memory-gb", "8"]
    runner.run("train-" + name, args)
    state = torch.load(OUT / name / "last.pt", map_location="cpu", weights_only=False)
    names = ["best"] + (["last"] if state["best_step"] != state["step"] else [])
    del state
    candidates = {candidate: evaluate_candidate(OUT / name / (candidate + ".pt"), name + "-" + candidate,
                  "validation", PLAN["validation_rollout"]) for candidate in names}
    choice = max(candidates, key=lambda key: (candidates[key]["macro_success"], candidates[key]["macro_final_iou"]))
    decision = dict(selected=choice, checkpoint=candidates[choice]["checkpoint"],
        criterion="macro validation success across 3 tasks, then macro final IoU", candidates=candidates)
    (OUT / name / "closed_loop_selection.json").write_text(json.dumps(decision, indent=2) + "\n")
    event(name + "-selection", "complete", decision=decision)
    return Path(decision["checkpoint"])


def main():
    SOURCE.mkdir(exist_ok=True)
    for name in ["train_lift.py", "mixture_training.py", "lift_common.py", "evaluate_lift.py", "push_t_env.py", "push_t_random_env.py"]:
        shutil.copyfile(ROOT / name, SOURCE / name)
    (SOURCE / "manifest.json").write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in SOURCE.glob("*.py")}, indent=2) + "\n")
    event("transfer", "waiting-for-smoke")
    wait_for([OUT / "smoke_acceptance.json"])
    baseline = evaluate_candidate(ROOT / PLAN["initial_checkpoint"], "old-model", "validation", PLAN["validation_rollout"])
    (OUT / "baseline_validation.json").write_text(json.dumps(baseline, indent=2) + "\n")
    yaw = link_task("yaw60")
    stage1 = train_stage("stage1", [("basic", "data/push_t/improved_300.hdf5"), ("yaw60", yaw)],
                         PLAN["stage1"]["weights"], ROOT / PLAN["initial_checkpoint"])
    wide, clutter = link_task("wide360"), link_task("random360")
    stage2 = train_stage("stage2", [("basic", "data/push_t/improved_300.hdf5"), ("yaw60", yaw),
        ("wide360", wide), ("random360", clutter)], PLAN["stage2"]["weights"], stage1)
    selections = {"original": baseline}
    for stage in ["stage1", "stage2"]:
        choice = json.loads((OUT / stage / "closed_loop_selection.json").read_text())
        selections[stage] = choice["candidates"][choice["selected"]]
    winner = max(selections, key=lambda key: (selections[key]["macro_success"], selections[key]["macro_final_iou"]))
    recommendation = dict(selected=winner, checkpoint=selections[winner]["checkpoint"],
        validation=selections, time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), test_data_read=False)
    (OUT / "recommendation_before_test.json").write_text(json.dumps(recommendation, indent=2) + "\n")
    final = dict(recommendation=recommendation, test={})
    for label, path in [("original", ROOT / PLAN["initial_checkpoint"]), ("continued", Path(recommendation["checkpoint"]))]:
        final["test"][label] = evaluate_candidate(path, label, "test", PLAN["test_rollout"])
    (OUT / "final_report.json").write_text(json.dumps(final, indent=2) + "\n")
    event("transfer", "complete", report=final)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        event("transfer", "failed", error=str(error))
        raise
