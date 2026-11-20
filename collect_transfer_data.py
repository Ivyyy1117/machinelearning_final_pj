"""Collect angle-balanced curriculum shards from a frozen source snapshot."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parent
os.chdir(root)
out = root / "outputs/transfer_round2"
plan = json.loads((out / "plan.json").read_text())
env = os.environ.copy()
env.update(CUDA_VISIBLE_DEVICES="2", MUJOCO_EGL_DEVICE_ID="2", OMP_NUM_THREADS="2",
           OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2", NUMBA_NUM_THREADS="2")
queue = list(plan["collection_jobs"])
running = []
failed = []
while queue or running:
    while queue and len(running) < 5:
        job = queue.pop(0)
        path = root / "data/transfer_round2" / (job["name"] + ".hdf5")
        if path.exists():
            continue
        command = [sys.executable, "-u", str(out / "source_collection_v2/collect_push_t.py"),
            "--output", str(path), "--task", job["task"], "--train-demos", str(job["train_demos"]),
            "--valid-demos", str(job["valid_demos"]), "--train-seed", str(job["train_seed"]),
            "--valid-seed", str(job["valid_seed"]), "--action-noise", str(job["action_noise"]),
            "--size", "160", "--horizon", "400", "--orientation-bins", "12", "--full-rotation-expert"]
        log = (out / "logs" / ("collect-" + job["name"] + ".log")).open("a")
        child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        running.append((job, child, log))
        print(json.dumps(dict(job=job["name"], pid=child.pid, command=command)), flush=True)
    for entry in running[:]:
        job, child, log = entry
        code = child.poll()
        if code is not None:
            log.close()
            running.remove(entry)
            if code:
                failed.append(job["name"])
            print(json.dumps(dict(job=job["name"], exit_code=code)), flush=True)
    (out / "collection_status.json").write_text(json.dumps(dict(queued=[j["name"] for j in queue],
        running=[j["name"] for j, _, _ in running], failed=failed), indent=2) + "\n")
    if queue or running:
        time.sleep(10)
assert not failed, failed
print("All collection jobs finished", flush=True)
