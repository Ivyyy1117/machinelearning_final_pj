"""Validate recovery labels and optionally replay their first stored frame."""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np


def check(path, replay=False):
    seeds = set()
    summary = {'path': str(path), 'splits': {}, 'frames': 0, 'rollin_lengths': {}}
    with h5py.File(path, 'r') as data:
        for split, names in json.loads(data.attrs['splits']).items():
            summary['splits'][split] = len(names)
            for name in names:
                g = data[f'{split}/{name}']
                quality = json.loads(g.attrs['quality'])
                seed = int(g.attrs['seed'])
                assert seed not in seeds
                seeds.add(seed)
                assert quality['success'] and quality['stable_steps'] >= 20 and quality['contact_steps'] > 0
                assert quality['initial_metrics']['iou'] < .1
                recovery = 'rollin_actions' in g
                if recovery:
                    assert quality['takeover_metrics']['iou'] < .85
                    assert quality['takeover_metrics']['upright'] and quality['takeover_metrics']['on_table']
                n = len(g['actions'])
                assert g['images'].shape == (n, 2, 160, 160, 3)
                assert g['state'].shape == (n, 9) and g['actions'].shape == (n, 7)
                assert len(g['simulator_states']) == n
                if recovery:
                    assert len(g['rollin_simulator_states']) == len(g['rollin_actions']) == quality['rollin_steps']
                assert np.isfinite(g['state'][:]).all() and np.isfinite(g['actions'][:]).all()
                if float(json.loads(data.attrs['collection_arguments']).get('action_noise', 0)) == 0:
                    assert np.array_equal(g['actions'][:], g['executed_actions'][:])
                else:
                    assert np.array_equal(g['actions'][:,3:], g['executed_actions'][:,3:])
                    assert np.isfinite(g['executed_actions'][:]).all()
                if recovery:
                    assert not np.array_equal(g['rollin_simulator_states'][0], g['simulator_states'][0])
                summary['frames'] += n
                k = str(quality.get('rollin_steps', 0))
                summary['rollin_lengths'][k] = summary['rollin_lengths'].get(k, 0) + 1
        if replay:
            from lift_common import make_environment, render_images, robot_state
            from push_t_expert import PushTExpert
            split, names = next((s, ns) for s, ns in json.loads(data.attrs['splits']).items() if ns)
            g = data[f'{split}/{names[0]}']
            seed = int(g.attrs['seed'])
            environment = make_environment(json.loads(data.attrs['env_args']), seed=seed)
            try:
                # Recreate the floating-point scene through its original sampler.
                # Reloading mj_saveLastXML rounds body poses and changes edge pixels.
                environment.rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
                environment.reset()
                assert environment.sim.model.get_xml() == g.attrs['model_file'], 'Seeded scene differs from collected scene'
                environment.sim.set_state_from_flattened(g['simulator_states'][0])
                environment.sim.forward()
                obs = environment._get_observations(force_update=True)
                assert np.allclose(robot_state(obs), g['state'][0], atol=1e-6), (robot_state(obs).tolist(), g['state'][0].tolist())
                expected = PushTExpert(environment, full_rotation=True).action(obs)
                assert np.allclose(expected, g['actions'][0], atol=1e-6)
                rendered = render_images(environment, 160)
                difference = np.abs(rendered.astype(int)-g['images'][0].astype(int))
                pixel_error = int(difference.max())
                if pixel_error > 1:
                    import imageio.v2 as imageio
                    debug = Path(path).parent / (Path(path).stem+'-replay')
                    debug.mkdir(exist_ok=True)
                    imageio.imwrite(debug/'stored.png', np.concatenate(g['images'][0], axis=1))
                    imageio.imwrite(debug/'replayed.png', np.concatenate(rendered, axis=1))
                    print(json.dumps(dict(pixel_max=pixel_error,pixel_mean=float(difference.mean()),
                        fraction_over_one=float((difference>1).mean()),fraction_over_ten=float((difference>10).mean()))),flush=True)
                assert pixel_error <= 1, pixel_error
                summary.update(first_label_recomputed=True, first_frame_replayed=True, max_pixel_error=pixel_error)
            finally:
                environment.close()
    summary['passed'] = True
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('paths', nargs='+')
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    results = [check(path, args.replay) for path in args.paths]
    Path(args.output).write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))
