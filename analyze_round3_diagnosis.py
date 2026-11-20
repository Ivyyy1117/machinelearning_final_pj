"""Audit matched clutter comparisons and describe observable failure flags."""
import json
from pathlib import Path
import numpy as np

out = Path(__file__).resolve().parent / 'outputs/recovery_round3'
groups = {}
raw = {}
for name in ['angle360', 'wide360', 'clutter360']:
    directory = out / 'diagnosis' / name
    data = json.loads((directory / 'results.json').read_text())
    assert len(data['episodes']) == 30
    raw[name] = data
    flags = dict(no_target_contact=0, final_position_error_over_3cm=0,
                 final_yaw_error_over_10deg=0, close_but_not_sustained=0,
                 ever_over_threshold_without_20_step_hold=0, off_table_or_tilted=0)
    failures = []
    for e in data['episodes']:
        metrics = json.loads((directory / f"episode-{e['episode']:03d}-metrics.json").read_text())
        if e['success']:
            continue
        f = dict(no_target_contact=not any(m['contact'] for m in metrics),
            final_position_error_over_3cm=e['final_metrics']['position_error'] > .03,
            final_yaw_error_over_10deg=e['final_metrics']['yaw_error_degrees'] > 10,
            close_but_not_sustained=e['max_iou'] >= .7,
            ever_over_threshold_without_20_step_hold=e['ever_success'],
            off_table_or_tilted=not (e['final_metrics']['on_table'] and e['final_metrics']['upright']))
        for k, v in f.items():
            flags[k] += int(v)
        failures.append(dict(seed=e['seed'], target_yaw_degrees=float(np.rad2deg(e['initial_scene']['target_yaw_radians'])),
            flags=f, final_metrics=e['final_metrics'], max_iou=e['max_iou']))
    groups[name] = dict(successes=sum(e['success'] for e in data['episodes']), episodes=30,
        mean_final_iou=float(np.mean([e['final_metrics']['iou'] for e in data['episodes']])),
        failure_flags_nonexclusive=flags, failures=failures)
wide, clutter = raw['wide360'], raw['clutter360']
assert wide['episode_seeds'] == clutter['episode_seeds']
assert all(a['initial_scene'] == b['initial_scene'] and a['initial_metrics'] == b['initial_metrics']
           for a, b in zip(wide['episodes'], clutter['episodes']))
report = dict(groups=groups, wide_vs_clutter_identical_initial_T_pose=True,
    protocol='All 3 groups: initial yaw error +/-0.15 rad, execute 1, horizon400, IoU>=.85 held20.',
    caveats=['Angle-only retains the basic initial-position distribution, but rotating the push direction also rotates the target displacement.',
             'The wide condition changes the complete pose sampler, including displacement bounds; it is not a pure position-range ablation.',
             'Flags are observable symptoms and can overlap; they are not proven physical causes.',
             'These seeds are development diagnostics, not held-out final tests.'])
(out / 'diagnosis-analysis.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({n: {k:v for k,v in g.items() if k!='failures'} for n,g in groups.items()},indent=2))
