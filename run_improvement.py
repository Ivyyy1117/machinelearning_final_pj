"""Run the preregistered local experiment; never manage other GPU processes."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
LOGS = ROOT / "logs"
LOGS.mkdir(exist_ok=True)
ENV = os.environ.copy()
ENV.update(CUDA_VISIBLE_DEVICES="2", MUJOCO_EGL_DEVICE_ID="2", OMP_NUM_THREADS="2",
           OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2", NUMBA_NUM_THREADS="2",
           MPLCONFIGDIR=str(ROOT / ".cache/matplotlib"), NUMBA_CACHE_DIR=str(ROOT / ".cache/numba"))


def event(stage, state, **details):
    record = dict(time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  stage=stage, state=state, **details)
    print(json.dumps(record), flush=True)
    (ROOT / "experiment_status.json").write_text(json.dumps(record, indent=2) + "\n")
    with (LOGS / "experiment_events.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")


def launch(stage, arguments):
    command = [sys.executable, "-u", *arguments]
    stream = (LOGS / (stage + ".log")).open("a")
    child = subprocess.Popen(command, env=ENV, stdout=stream, stderr=subprocess.STDOUT)
    event(stage, "running", command=command, pid=child.pid)
    return stage, child, stream


def wait_all(jobs):
    pending = list(jobs)
    failures = []
    while pending:
        with (LOGS / "gpu_usage.csv").open("a") as f:
            f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()))
            subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu",
                            "--format=csv,noheader"], stdout=f, check=True)
        for job in pending[:]:
            stage, child, stream = job
            code = child.poll()
            if code is not None:
                stream.close()
                pending.remove(job)
                event(stage, "complete" if code == 0 else "failed", exit_code=code)
                if code:
                    failures.append(stage)
        if pending:
            time.sleep(15)
    if failures:
        raise RuntimeError(f"Failed stages: {failures}; inspect their logs")


def run(stage, arguments):
    wait_all([launch(stage, arguments)])


def evaluate(name, seed, episodes, execute, suffix):
    out = f"outputs/{name}/{suffix}-execute{execute}"
    run(f"{name}-{suffix}-execute{execute}", ["evaluate_lift.py", "--checkpoint", f"outputs/{name}/best.pt",
        "--output", out, "--episodes", str(episodes), "--seed", str(seed), "--execute", str(execute),
        "--horizon", "400", "--hold-steps", "20"])
    return json.loads((ROOT / out / "results.json").read_text())


def main():
    event("pipeline", "started", pid=os.getpid())
    manifest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [*ROOT.glob("*.py"), ROOT / "experiment_plan.json",
                          ROOT / "third_party/act/detr/models/detr_vae.py"]}
    (LOGS / "source_sha256.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if not (LOGS / "preflight.ok").exists():
        run("preflight", ["preflight.py"])
        (LOGS / "preflight.ok").touch()
    if not Path("data/smoke.hdf5").exists():
        run("collect-smoke", ["collect_push_t.py", "--output", "data/smoke.hdf5", "--train-demos", "2", "--valid-demos", "1"])
    if not Path("outputs/smoke/last.pt").exists():
        run("train-smoke", ["train_lift.py", "--data", "data/smoke.hdf5", "--output", "outputs/smoke", "--steps", "3",
                            "--train-demos", "2", "--validation-batches", "2"])
        run("resume-smoke", ["train_lift.py", "--data", "data/smoke.hdf5", "--output", "outputs/smoke", "--steps", "5",
                             "--train-demos", "2", "--validation-batches", "2", "--resume", "outputs/smoke/last.pt"])
    jobs = []
    for index, (count, noise) in enumerate([(50, 0), (100, 0), (75, 0.08), (75, 0.08)]):
        path = f"data/push_t/shard{index}.hdf5"
        if not Path(path).exists():
            jobs.append(launch(f"collect-shard{index}", ["collect_push_t.py", "--output", path,
                "--train-demos", str(count), "--valid-demos", "20" if index == 0 else "0",
                "--train-seed", str(100 + index * 1000), "--action-noise", str(noise), "--size", "160"]))
    wait_all(jobs)
    if not Path("data/push_t/improved_300.hdf5").exists():
        run("link-data", ["link_datasets.py", "data/push_t/improved_300.hdf5", *[f"data/push_t/shard{i}.hdf5" for i in range(4)]])
    run("inspect-data", ["inspect_dataset.py", "data/push_t/improved_300.hdf5"])
    settings = [("fixed_decoder_50", 50, 5000, ["--image-size", "96"]),
                ("improved_300", 300, 15000, ["--kl-weight", "1", "--warmup", "500", "--cosine", "--augment", "--best-metric", "inference_l1"])]
    validation = {}
    selected = {}
    for name, count, steps, extra in settings:
        args = ["train_lift.py", "--data", "data/push_t/improved_300.hdf5", "--output", f"outputs/{name}",
                "--steps", str(steps), "--train-demos", str(count), *extra]
        if Path(f"outputs/{name}/last.pt").exists():
            args.extend(["--resume", f"outputs/{name}/last.pt"])
        run(f"train-{name}", args)
        validation[name] = {str(ex): evaluate(name, 20000, 10, ex, "validation") for ex in [1, 5]}
        selected[name] = max([5, 1], key=lambda ex: (validation[name][str(ex)]["success_rate"],
            sum(x["final_metrics"]["iou"] for x in validation[name][str(ex)]["episodes"])))
    (ROOT / "outputs/validation_selection.json").write_text(json.dumps({"selected_execute": selected, "results": validation}, indent=2) + "\n")
    # All model and execution choices are fixed before accessing any final test results.
    test = {}
    for name, _, _, _ in settings:
        test[name] = {"5": evaluate(name, 30000, 30, 5, "test")}
        if selected[name] != 5:
            test[name][str(selected[name])] = evaluate(name, 30000, 30, selected[name], "test")
    summary = {"selected_execute": selected, "metrics": {}}
    for name, runs in test.items():
        summary["metrics"][name] = {}
        for execute, result in runs.items():
            episodes = result["episodes"]
            summary["metrics"][name][execute] = dict(successes=sum(e["success"] for e in episodes), episodes=len(episodes),
                success_rate=result["success_rate"], mean_final_iou=sum(e["final_metrics"]["iou"] for e in episodes) / len(episodes),
                mean_max_iou=sum(e["max_iou"] for e in episodes) / len(episodes), training_step=result["training_step"])
    (ROOT / "outputs/experiment_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    event("pipeline", "complete", summary=summary)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        event("pipeline", "failed", error=str(error))
        raise
