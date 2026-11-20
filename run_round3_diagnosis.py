"""Controlled diagnostics and a policy-roll-in recovery collection smoke."""
import json
import time
from pathlib import Path
import run_improvement as runner

OUT = runner.ROOT / 'outputs/recovery_round3'
SOURCE = OUT / 'source_v1'
PLAN = json.loads((OUT / 'plan.json').read_text())
runner.LOGS = OUT / 'logs'


def event(stage, state, **details):
    record = dict(time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                  stage=stage, state=state, **details)
    print(json.dumps(record), flush=True)
    temporary = OUT / 'diagnosis-status.partial.json'
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    temporary.replace(OUT / 'diagnosis-status.json')
    with (OUT / 'diagnosis-events.jsonl').open('a') as stream:
        stream.write(json.dumps(record) + '\n')


runner.event = event


def main():
    jobs = []
    for name in PLAN['diagnosis']['groups']:
        jobs.append(runner.launch('diagnose-' + name, [str(SOURCE / 'evaluate_lift.py'),
            '--checkpoint', PLAN['initial_checkpoint'], '--output', str(OUT / 'diagnosis' / name),
            '--metadata-file', str(OUT / (name + '-metadata.json')),
            '--seeds-file', str(OUT / 'diagnostic-seeds.json'), '--episodes', '30',
            '--execute', '1', '--hold-steps', '20', '--horizon', '400', '--gpu-memory-gb', '2', '--diagnostics']))
    runner.ENV.update(CUDA_VISIBLE_DEVICES='3', MUJOCO_EGL_DEVICE_ID='3')
    jobs.append(runner.launch('recovery-smoke', [str(SOURCE / 'collect_push_t.py'),
        '--output', 'data/recovery_round3/smoke.hdf5', '--task', 'random360',
        '--train-demos', '6', '--valid-demos', '2', '--train-seed', '500000000', '--valid-seed', '700000000',
        '--size', '160', '--horizon', '400', '--full-rotation-expert',
        '--rollin-checkpoint', PLAN['initial_checkpoint']]))
    runner.wait_all(jobs)
    groups = {}
    for name in PLAN['diagnosis']['groups']:
        data = json.loads((OUT / 'diagnosis' / name / 'results.json').read_text())
        assert len(data['episodes']) == 30
        assert data['checkpoint_sha256'] == PLAN['initial_sha256']
        groups[name] = dict(successes=sum(e['success'] for e in data['episodes']),
            episodes=30, mean_final_iou=sum(e['final_metrics']['iou'] for e in data['episodes'])/30)
    (OUT / 'diagnosis-summary.json').write_text(json.dumps(groups, indent=2) + '\n')
    event('diagnosis', 'complete', groups=groups)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        event('diagnosis', 'failed', error=str(error))
        raise
