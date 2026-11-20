"""Parallelize the already fixed old/new tests, without changing training."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import run_transfer_curriculum as job

out = job.OUT
parent = 2405613
paused = False


def event(stage, state, **details):
    record = dict(time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), stage=stage, state=state, **details)
    print(json.dumps(record), flush=True)
    (out / "parallel_test_status.json").write_text(json.dumps(record, indent=2) + "\n")


def complete_original_results():
    groups = {}
    for name in job.PLAN["test_rollout"]:
        path = out / "evaluations/original/test" / name / "results.json"
        if not path.exists():
            return None
        result = json.loads(path.read_text())
        episodes = result["episodes"]
        if len(episodes) != 30:
            return None
        groups[name] = dict(successes=sum(e["success"] for e in episodes), episodes=len(episodes),
            success_rate=result["success_rate"], mean_final_iou=sum(e["final_metrics"]["iou"] for e in episodes)/len(episodes),
            checkpoint_step=result["training_step"], checkpoint_sha256=result["checkpoint_sha256"])
    return dict(checkpoint=str(job.ROOT / job.PLAN["initial_checkpoint"]), groups=groups,
        macro_success=sum(g["success_rate"] for g in groups.values())/len(groups),
        macro_final_iou=sum(g["mean_final_iou"] for g in groups.values())/len(groups))


try:
    while True:
        status = json.loads((out / "status.json").read_text())
        if status["stage"] == "eval-original-test-random360" and status["state"] == "running":
            break
        if status["state"] == "failed":
            raise RuntimeError(status)
        time.sleep(2)
    assert b"run_transfer_curriculum.py" in Path(f"/proc/{parent}/cmdline").read_bytes()
    # This is our CPU coordinator, after all training and model selection ended.
    # Its three GPU2 test workers keep running; no GPU process is signalled.
    os.kill(parent, signal.SIGSTOP)
    paused = True
    choice = json.loads((out / "recommendation_before_test.json").read_text())
    event("parallel-test", "started", gpu_for_original=2, gpu_for_continued=3, recommendation=choice["checkpoint"])
    env = job.runner.ENV.copy()
    env.update(CUDA_VISIBLE_DEVICES="3", MUJOCO_EGL_DEVICE_ID="3")
    jobs = []
    for name, spec in job.PLAN["test_rollout"].items():
        seed_file = out / ("test-" + name + "-seeds.json")
        assert json.loads(seed_file.read_text()) == spec["seeds"]
        destination = out / "evaluations/continued/test" / name
        command = [sys.executable, "-u", str(job.SOURCE / "evaluate_lift.py"), "--checkpoint", choice["checkpoint"],
            "--output", str(destination), "--episodes", "30", "--seeds-file", str(seed_file),
            "--task", spec["task"], "--execute", str(spec["execute"]), "--horizon", "400",
            "--hold-steps", "20", "--gpu-memory-gb", "2"]
        log = (out / "logs" / ("parallel-continued-test-" + name + ".log")).open("w")
        child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        jobs.append((name, child, log))
        event(name, "running", pid=child.pid, command=command)
    failures = []
    while jobs:
        for entry in jobs[:]:
            name, child, log = entry
            code = child.poll()
            if code is not None:
                log.close()
                jobs.remove(entry)
                event(name, "complete" if code == 0 else "failed", exit_code=code)
                if code:
                    failures.append(name)
        if jobs:
            time.sleep(10)
    assert not failures, failures
    original = complete_original_results()
    while original is None:
        time.sleep(5)
        original = complete_original_results()
    groups = {}
    for name in job.PLAN["test_rollout"]:
        result = json.loads((out / "evaluations/continued/test" / name / "results.json").read_text())
        episodes = result["episodes"]
        assert len(episodes) == 30
        groups[name] = dict(successes=sum(e["success"] for e in episodes), episodes=len(episodes),
            success_rate=result["success_rate"], mean_final_iou=sum(e["final_metrics"]["iou"] for e in episodes)/len(episodes),
            checkpoint_step=result["training_step"], checkpoint_sha256=result["checkpoint_sha256"])
    continued = dict(checkpoint=choice["checkpoint"], groups=groups,
        macro_success=sum(g["success_rate"] for g in groups.values())/len(groups),
        macro_final_iou=sum(g["mean_final_iou"] for g in groups.values())/len(groups))
    final = dict(recommendation=choice, test=dict(original=original, continued=continued),
                 evaluation_resources=dict(original_gpu=2, continued_gpu=3, training_configuration_unchanged=True))
    (out / "final_report.json").write_text(json.dumps(final, indent=2) + "\n")
    # The paused parent has no training work remaining. Supersede only that
    # coordinator so it does not launch the same continued-model tests again.
    os.kill(parent, signal.SIGKILL)
    paused = False
    event("transfer", "complete", report=final)
    (out / "status.json").write_text(json.dumps(dict(stage="transfer", state="complete", report=str(out / "final_report.json")), indent=2) + "\n")
finally:
    if paused and Path(f"/proc/{parent}").exists():
        os.kill(parent, signal.SIGCONT)
