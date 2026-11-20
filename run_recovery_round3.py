"""Independent tmux pipeline: checked recovery data, fine-tuning, paired tests."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path.cwd()
OUT = ROOT / 'outputs/recovery_round3'
SOURCE = OUT / 'source_v3'
PLAN = json.loads((OUT / 'training-plan.json').read_text())
ENV = os.environ.copy()
ENV.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2', NUMBA_NUM_THREADS='2',
    MPLCONFIGDIR=str(ROOT / '.cache/matplotlib'), NUMBA_CACHE_DIR=str(ROOT / '.cache/numba'),
    SWANLAB_ROOT=str(ROOT / '.swanlab'))
CHILDREN = []
CHILD_STARTED = {}


def save(path, data):
    temporary = path.with_suffix('.partial.json')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def event(stage, state, **details):
    data = dict(time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), stage=stage, state=state, **details)
    save(OUT / 'status.json', data)
    with (OUT / 'events.jsonl').open('a') as stream:
        stream.write(json.dumps(data) + '\n')
    print(json.dumps(data), flush=True)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(8 * 1024**2):
            h.update(chunk)
    return h.hexdigest()


def wait_gpu(gpu, gib):
    deadline = time.monotonic() + 24 * 3600
    while True:
        text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
        free = dict(tuple(int(x.strip()) for x in line.split(',')) for line in text.strip().splitlines())
        if free[gpu] >= gib * 1024:
            return
        event('resource', 'waiting', gpu=gpu, required_free_GiB=gib, available_free_MiB=free[gpu])
        if time.monotonic() > deadline:
            raise TimeoutError('GPU resource wait exceeded 24 hours')
        time.sleep(30)


def launch(name, arguments, gpu=None):
    env = ENV.copy()
    env['CUDA_VISIBLE_DEVICES'] = '' if gpu is None else str(gpu)
    if gpu is not None:
        env['MUJOCO_EGL_DEVICE_ID'] = str(gpu)
    path = OUT / 'logs' / (name + '.log')
    stream = path.open('a')
    command = [sys.executable, '-u', *map(str, arguments)]
    child = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
    entry = (name, child, stream)
    CHILDREN.append(entry)
    CHILD_STARTED[child.pid] = time.monotonic()
    event(name, 'running', pid=child.pid, command=command, log=str(path))
    return entry


def wait(jobs):
    pending = list(jobs)
    failures = []
    while pending:
        for entry in pending[:]:
            name, child, stream = entry
            if child.poll() is None and time.monotonic() - CHILD_STARTED[child.pid] > PLAN.get('child_timeout_seconds', 14400):
                raise TimeoutError(f'{name} exceeded its child-process time limit')
            code = child.poll()
            if code is not None:
                stream.close()
                pending.remove(entry)
                CHILDREN.remove(entry)
                del CHILD_STARTED[child.pid]
                event(name, 'complete' if code == 0 else 'failed', exit_code=code)
                if code:
                    failures.append(name)
        if pending:
            time.sleep(5)
    if failures:
        raise RuntimeError('Failed jobs; no automatic retry: ' + ', '.join(failures))


def run(name, args, gpu=None):
    wait([launch(name, args, gpu)])


def evaluate(checkpoint, label, split):
    groups = list(PLAN['rollouts'])
    for offset in range(0, len(groups), 2):
        wait_gpu(2, 6)
        jobs = []
        for name in groups[offset:offset+2]:
            spec = PLAN['rollouts'][name]
            seeds = spec[split + '_seeds']
            seed_file = OUT / f'{split}-{name}-seeds.json'
            assert json.loads(seed_file.read_text()) == seeds
            jobs.append(launch(f'{label}-{split}-{name}', [SOURCE/'evaluate_lift.py',
                '--checkpoint', checkpoint, '--output', OUT/'evaluations'/label/split/name,
                '--metadata-file', OUT/(name+'-metadata.json'), '--seeds-file', seed_file,
                '--episodes', len(seeds), '--execute', spec['execute'], '--horizon', '400',
                '--hold-steps', '20', '--gpu-memory-gb', '2', '--synchronize-observations'], 2))
        wait(jobs)
    return summarize(label, split, checkpoint)


def summarize(label, split, checkpoint):
    groups = {}
    for name, spec in PLAN['rollouts'].items():
        data = json.loads((OUT/'evaluations'/label/split/name/'results.json').read_text())
        assert len(data['episodes']) == len(spec[split+'_seeds'])
        groups[name] = dict(successes=sum(e['success'] for e in data['episodes']), episodes=len(data['episodes']),
            success_rate=data['success_rate'], mean_final_iou=sum(e['final_metrics']['iou'] for e in data['episodes'])/len(data['episodes']))
    return dict(checkpoint=str(checkpoint), groups=groups,
        macro_success=sum(g['success_rate'] for g in groups.values())/len(groups),
        macro_final_iou=sum(g['mean_final_iou'] for g in groups.values())/len(groups))


def main():
    event('pipeline', 'waiting-for-data-smoke', pid=os.getpid(), tmux_session='pj7-recovery-r3')
    deadline = time.monotonic() + 1200
    gates = [OUT/'smoke-sync-acceptance.json', OUT/'diagnosis-summary.json']
    while not all(p.exists() for p in gates):
        if time.monotonic() > deadline:
            raise TimeoutError('Diagnostic / synchronized recovery smoke did not pass within 20 minutes')
        time.sleep(5)
    assert all(r['passed'] and r['first_label_recomputed'] and r['first_frame_replayed'] for r in json.loads(gates[0].read_text()))
    run('diagnosis-analysis', [ROOT/'analyze_round3_diagnosis.py'])
    for name, digest in json.loads((SOURCE/'manifest.json').read_text()).items():
        assert sha256(SOURCE/name) == digest
    assert sha256(PLAN['initial_checkpoint']) == PLAN['initial_sha256']

    for offset in range(0, len(PLAN['collection']), 2):
        wait_gpu(3, 6)
        jobs = []
        for job in PLAN['collection'][offset:offset+2]:
            path = ROOT/'data/recovery_round3'/(job['name']+'.hdf5')
            args = [SOURCE/'collect_push_t.py', '--output', path, '--task', job['task'],
                '--train-demos', job['train'], '--valid-demos', job['valid'], '--train-seed', job['train_seed'],
                '--valid-seed', job['valid_seed'], '--size', '160', '--horizon', '400',
                '--orientation-bins', '12', '--full-rotation-expert', '--synchronize-observations']
            if job['recover']:
                args += ['--rollin-checkpoint', PLAN['initial_checkpoint']]
            jobs.append(launch('collect-'+job['name'], args, 3))
        wait(jobs)
    recovery_paths = [ROOT/'data/recovery_round3'/(j['name']+'.hdf5') for j in PLAN['collection'] if j['recover']]
    run('check-recovery-data', [SOURCE/'check_recovery_dataset.py', *recovery_paths,
        '--output', OUT/'recovery-data-acceptance.json'])
    import h5py
    all_seeds = set()
    held_out = {seed for spec in PLAN['rollouts'].values() for split in ['validation', 'test'] for seed in spec[split+'_seeds']}
    data_report = []
    for job in PLAN['collection']:
        path = ROOT/'data/recovery_round3'/(job['name']+'.hdf5')
        with h5py.File(path, 'r') as data:
            splits = json.loads(data.attrs['splits'])
            for split, count in [('train', job['train']), ('valid', job['valid'])]:
                assert len(splits[split]) == count
                bins = [0]*12
                for name in splits[split]:
                    g = data[f'{split}/{name}']; seed = int(g.attrs['seed'])
                    assert seed not in all_seeds and seed not in held_out
                    all_seeds.add(seed)
                    quality = json.loads(g.attrs['quality'])
                    assert quality['success'] and quality['stable_steps'] >= 20 and quality['contact_steps'] > 0
                    bins[quality['orientation_bin']] += 1
                assert max(bins)-min(bins) <= 1
        data_report.append(dict(name=job['name'], train=job['train'], valid=job['valid'], sha256=sha256(path)))
    save(OUT/'new-data-acceptance.json', dict(passed=True, shards=data_report, seed_overlap=0))
    for domain in ['angle_clean', 'angle_recovery', 'complex_recovery']:
        shards = [ROOT/'data/recovery_round3'/(j['name']+'.hdf5') for j in PLAN['collection'] if j['domain']==domain]
        run('link-'+domain, [SOURCE/'link_datasets.py', ROOT/'data/recovery_round3'/(domain+'.hdf5'), *shards])

    wait_gpu(2, 10)
    smoke_base = [SOURCE/'train_lift.py', '--data', ROOT/'data/recovery_round3/smoke_sync.hdf5',
        '--output', OUT/'training-smoke', '--batch-size', '128', '--train-demos', '6', '--kl-weight', '1',
        '--learning-rate', '1e-5', '--backbone-learning-rate', '3e-6', '--best-metric', 'inference_l1',
        '--validation-batches', '2', '--gpu-memory-gb', '8']
    run('training-smoke', [*smoke_base, '--steps', '3', '--initialize', PLAN['initial_checkpoint']], 2)
    run('training-smoke-resume', [*smoke_base, '--steps', '5', '--resume', OUT/'training-smoke/last.pt'], 2)
    run('training-smoke-artifacts', [SOURCE/'check_run_artifacts.py', OUT/'training-smoke'])
    wait_gpu(2, 10)
    run('train', [SOURCE/'train_lift.py', '--mixture-config', OUT/'mixture.json',
        '--initialize', PLAN['initial_checkpoint'], '--output', OUT/'training', '--steps', '8000',
        '--batch-size', '128', '--learning-rate', '1e-5', '--backbone-learning-rate', '3e-6',
        '--warmup', '300', '--cosine', '--augment', '--kl-weight', '1', '--seed', '23',
        '--best-metric', 'inference_l1', '--gpu-memory-gb', '8'], 2)
    run('training-artifacts', [SOURCE/'check_run_artifacts.py', OUT/'training'])
    acceptance = json.loads((OUT/'training/artifact_acceptance.json').read_text())
    candidates = {'baseline': evaluate(PLAN['initial_checkpoint'], 'baseline', 'validation')}
    names = ['best'] + (['last'] if acceptance['best_step'] != acceptance['last_step'] else [])
    for name in names:
        candidates[name] = evaluate(OUT/'training'/(name+'.pt'), name, 'validation')
    eligible = [n for n,c in candidates.items() if all(c['groups'][g]['successes'] >= candidates['baseline']['groups'][g]['successes'] for g in ['basic','yaw60'])]
    winner = max(eligible, key=lambda n:(candidates[n]['macro_success'],candidates[n]['macro_final_iou']))
    choice = dict(selected=winner, checkpoint=candidates[winner]['checkpoint'], candidates=candidates,
        criterion='No basic/yaw60 validation regression; maximize six-group validation success, then IoU', test_data_read=False)
    save(OUT/'recommendation-before-test.json', choice)
    # Every old/new test uses the same frozen environment, seed and observation synchronization.
    labels = [('baseline-test', PLAN['initial_checkpoint'], 2), ('selected-test', choice['checkpoint'], 3)]
    group_names = list(PLAN['rollouts'])
    for offset in range(0, len(group_names), 2):
        for _,_,gpu in labels:
            wait_gpu(gpu, 6)
        jobs=[]
        for label, checkpoint, gpu in labels:
            for name in group_names[offset:offset+2]:
                spec=PLAN['rollouts'][name]
                jobs.append(launch(f'{label}-{name}', [SOURCE/'evaluate_lift.py', '--checkpoint', checkpoint,
                    '--output', OUT/'evaluations'/label/'test'/name, '--metadata-file', OUT/(name+'-metadata.json'),
                    '--seeds-file', OUT/f'test-{name}-seeds.json', '--episodes', '30', '--execute', spec['execute'],
                    '--horizon','400','--hold-steps','20','--gpu-memory-gb','2','--synchronize-observations'], gpu))
        wait(jobs)
    final=dict(recommendation=choice, test={label:summarize(label,'test',checkpoint) for label,checkpoint,_ in labels})
    save(OUT/'final-report.json', final)
    run('final-audit', [ROOT/'audit_recovery_round3.py'])
    assert sha256(PLAN['initial_checkpoint']) == PLAN['initial_sha256']
    event('pipeline','complete',report=str(OUT/'final-report.json'),results=str(OUT/'RESULTS.txt'))


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        event('pipeline','failed',error=repr(error),note='Inspect logs; no model/data is overwritten and no automatic retry occurs.')
        for name,child,stream in CHILDREN:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill(); child.wait()
            stream.close()
        raise
