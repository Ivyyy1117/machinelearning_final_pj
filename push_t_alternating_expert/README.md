# Alternating Push-T Expert

This standalone experiment applies short geometry-based pushes to the existing
Panda Push-T task. It alternates translation pushes from the support edge
opposite the target direction with torque-producing pushes against either side
of the T stem's free end. The pose is measured again after each stroke.

The runner uses paired `+30` and `-30` degree initial yaw offsets and records
every control step in `steps.jsonl`. Episode outcomes, hashes, and failure
reasons are incrementally written to `summary.json`.

Run from the repository root with the `pj7` environment active:

```sh
python push_t_alternating_expert/run_experiment.py --episodes 8
```

The default horizon is 3000 control steps. The expert deliberately retracts,
aligns the wrist, descends, seeks contact, and releases between short strokes;
some valid episodes therefore need more than 2500 steps. Override the budget
with `--horizon` only when a shorter diagnostic run is intentional.

Add `--save-video` to write one MP4 per episode alongside `steps.jsonl` and
`summary.json`.
