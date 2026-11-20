"""Check full-angle expert and policy-takeover coverage before scaling data."""
from pathlib import Path
import run_round3_diagnosis as job

job.runner.ENV.update(CUDA_VISIBLE_DEVICES='3', MUJOCO_EGL_DEVICE_ID='3')
jobs = []
for name, seed, recover in [('angle-clean-smoke', 501000000, False), ('angle-recovery-smoke', 502000000, True)]:
    args = [str(job.SOURCE / 'collect_push_t.py'), '--task', 'angle360', '--output',
            f'data/recovery_round3/{name}.hdf5', '--train-demos', '12', '--valid-demos', '0',
            '--train-seed', str(seed), '--size', '160', '--horizon', '400',
            '--orientation-bins', '12', '--full-rotation-expert']
    if recover:
        args += ['--rollin-checkpoint', job.PLAN['initial_checkpoint']]
    jobs.append(job.runner.launch(name, args))
job.runner.wait_all(jobs)
