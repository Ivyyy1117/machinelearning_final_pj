"""Frozen-weight audit with fresh random seeds, including distribution shifts."""
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
OUT = ROOT / "outputs/generalization_audit_20261117"
OUT.mkdir(exist_ok=True)
CHECKPOINT = ROOT / "outputs/improved_300/best.pt"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024**2):
            h.update(chunk)
    return h.hexdigest()


def main():
    if (OUT / "plan.json").exists():
        raise FileExistsError("Audit already planned; use its recorded seeds to resume individual evaluations")
    model_hash = digest(CHECKPOINT)
    expected = json.loads((ROOT / "outputs/checkpoint_sha256.json").read_text())["outputs/improved_300/best.pt"]
    assert model_hash == expected, "Previously evaluated model weights changed"
    used = set()
    for base in [ROOT / "outputs", ROOT / "reference_results"]:
        for path in base.rglob("results.json"):
            data = json.loads(path.read_text())
            used.update(e["seed"] for e in data.get("episodes", []))
    for path in (ROOT / "data/push_t").glob("*-previews/data-preparation.json"):
        used.update(e["seed"] for e in json.loads(path.read_text())["attempts"])
    seeds = secrets.SystemRandom().sample(range(1_000_000, 10_000_000), 64)
    assert not set(seeds) & used
    groups = [("iid40", "checkpoint", seeds[:40]), ("yaw60_12", "yaw60", seeds[40:52]),
              ("random360_12", "random360", seeds[52:])]
    plan = dict(created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        checkpoint=str(CHECKPOINT), checkpoint_sha256=model_hash, training_allowed=False,
        seed_generator="secrets.SystemRandom.sample; uniform integers [1000000,10000000)",
        previous_used_seed_count=len(used), seed_overlap_with_previous_runs=0,
        execute=5, horizon=400, hold_steps=20, overlap_threshold=0.85,
        gpu=2, per_process_memory_limit_GiB=4,
        groups=[dict(name=name, task=task, seeds=episode_seeds) for name, task, episode_seeds in groups])
    (OUT / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (OUT / "evaluate_lift.frozen.py").write_bytes((ROOT / "evaluate_lift.py").read_bytes())
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="2", MUJOCO_EGL_DEVICE_ID="2", OMP_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2", NUMBA_NUM_THREADS="2",
               MPLCONFIGDIR=str(ROOT / ".cache/matplotlib"), NUMBA_CACHE_DIR=str(ROOT / ".cache/numba"))
    jobs = []
    for name, task, episode_seeds in groups:
        seed_file = OUT / (name + "-seeds.json")
        seed_file.write_text(json.dumps(episode_seeds) + "\n")
        command = [sys.executable, "-u", "evaluate_lift.py", "--checkpoint", str(CHECKPOINT),
            "--output", str(OUT / name), "--episodes", str(len(episode_seeds)),
            "--seeds-file", str(seed_file), "--task", task, "--execute", "5",
            "--horizon", "400", "--hold-steps", "20", "--gpu-memory-gb", "4"]
        log = (OUT / (name + ".log")).open("w")
        child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        jobs.append((name, child, log))
        print(json.dumps(dict(group=name, pid=child.pid, command=command)), flush=True)
    failures = []
    while jobs:
        for job in jobs[:]:
            name, child, log = job
            code = child.poll()
            if code is not None:
                log.close()
                jobs.remove(job)
                print(json.dumps(dict(group=name, exit_code=code)), flush=True)
                if code:
                    failures.append(name)
        if jobs:
            time.sleep(10)
    assert not failures, failures
    assert digest(CHECKPOINT) == model_hash, "Model weights changed during audit"
    summary = dict(checkpoint_sha256=model_hash, weights_unchanged=True, groups={})
    initial_hashes = set()
    for name, task, episode_seeds in groups:
        result = json.loads((OUT / name / "results.json").read_text())
        episodes = result["episodes"]
        assert [e["seed"] for e in episodes] == episode_seeds
        assert result["checkpoint_sha256"] == model_hash
        for e in episodes:
            assert e["initial_state_sha256"] not in initial_hashes
            initial_hashes.add(e["initial_state_sha256"])
            metrics = json.loads((OUT / name / f"episode-{e['episode']:03d}-metrics.json").read_text())
            assert len(metrics) == e["steps"]
            if e["success"]:
                assert all(m["iou"] >= .85 and m["upright"] and m["on_table"] for m in metrics[-20:])
        summary["groups"][name] = dict(task=task, successes=sum(e["success"] for e in episodes),
            episodes=len(episodes), success_rate=result["success_rate"],
            mean_final_iou=sum(e["final_metrics"]["iou"] for e in episodes)/len(episodes),
            mean_max_iou=sum(e["max_iou"] for e in episodes)/len(episodes),
            failed_seeds=[e["seed"] for e in episodes if not e["success"]])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
