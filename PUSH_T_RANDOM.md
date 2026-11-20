# Randomized Push-T experiment

## Scope and naming

This experiment is a **robosuite / MuJoCo randomized Push-T extension**. It is
inspired by RoboDojo's `push_T_random`, but it is not an official RoboDojo run
and must not be reported as one. Official RoboDojo uses Isaac Sim 5.1 and its
own assets, task implementation, data, and evaluation stack.

Relevant upstream repositories:

- robosuite: <https://github.com/ARISE-Initiative/robosuite>
- RoboDojo: <https://github.com/robodojo-benchmark/RoboDojo>
- ACT: <https://github.com/tonyzhaozh/act>

## Data provenance

All demonstrations were generated locally in MuJoCo by
`collect_push_t_random.py` and `PushTExpert`; no trajectory dataset was
downloaded. Each reset samples a wider table position, a full 360-degree target
orientation, and eight physical clutter objects. Two RGB cameras, the 9-D robot
state, and the 7-D control action are recorded.

A trajectory is retained only when it contacts the T, starts below 0.1 IoU,
and satisfies the environment success condition for 20 consecutive control
steps. With fixed seeds, 234 attempts produced 120 training and 24 validation
trajectories; 90 failed attempts were rejected. The resulting HDF5 is 464 MB.

## Training and evaluation

The ACT policy was initialized independently (ImageNet ResNet-18 visual
backbone, randomly initialized ACT layers) and trained for 20,000 steps. It was
not fine-tuned from the baseline Push-T or ShapeMix checkpoints.

- Best checkpoint: step 18,000, validation loss 0.0475849
- Evaluation: 30 unseen seeded resets, action execution length 1
- Formal success: IoU >= 0.85, upright and on-table, held for 20 consecutive
  steps (1 second at 20 Hz)
- Sustained success: 2/30 (6.7%)
- Ever reached success threshold: 3/30 (10.0%)
- Mean final IoU: 0.346
- Mean maximum IoU: 0.443
- Episodes reaching maximum IoU >= 0.80: 6/30

Artifacts:

- Dataset: `data/push_t_random/images_120.hdf5`
- Best checkpoint: `outputs/act-push-t-random-120/best.pt`
- Evaluation summary: `outputs/act-push-t-random-120/eval/results.json`
- Per-episode videos and metric traces: `outputs/act-push-t-random-120/eval/`

## Reproduction

From this directory, with the existing local runtime available:

```bash
PUSH_T_RANDOM_GPU=1 bash run_push_t_random.sh
```

The official RoboDojo route was not installed on this server. Its documentation
states that the Docker image is about 200 GB and recommends 300 GB or more free
space; the smallest published demo bundle is gigabyte-scale. Those downloads
conflict with the server's restriction on downloads larger than a few hundred
MB. Run the official route later on a rented machine with sufficient disk and
the permitted Isaac Sim / RoboDojo downloads.
