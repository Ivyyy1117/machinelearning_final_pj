import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from lift_common import make_environment, synchronized_observation
from push_t_env import default_metadata, independent_pose_metadata
from push_t_expert import PushTExpert, RepositioningPushTExpert


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=30000)
    parser.add_argument("--output", default="outputs/push_t/expert-eval-final.json")
    parser.add_argument("--independent-poses", action="store_true")
    parser.add_argument("--repositioning-expert", action="store_true")
    parser.add_argument("--simulate-candidate-pushes", action="store_true")
    args = parser.parse_args()
    if args.simulate_candidate_pushes and not args.repositioning_expert:
        parser.error("--simulate-candidate-pushes requires --repositioning-expert")
    if args.repositioning_expert and not args.independent_poses:
        parser.error("--repositioning-expert requires --independent-poses")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = independent_pose_metadata() if args.independent_poses else default_metadata()
    environment = make_environment(metadata, seed=args.seed, render=False)
    environment.hard_reset = True
    results = []
    trial = None
    try:
        if args.simulate_candidate_pushes:
            trial = make_environment(metadata, seed=args.seed, render=False)
        for episode in range(args.episodes):
            seed = args.seed + episode
            np.random.seed(seed)
            environment.rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
            environment.unset_ep_meta()
            observation = environment.reset()
            state_hash = hashlib.sha256(environment.sim.get_state().flatten().tobytes()).hexdigest()
            model_hash = hashlib.sha256(environment.sim.model.get_xml().encode()).hexdigest()
            initial_metrics = environment.task_metrics()
            if args.repositioning_expert:
                expert = RepositioningPushTExpert(environment, trial_environment=trial)
            else:
                expert = PushTExpert(environment, full_rotation=args.independent_poses)
            consecutive = 0
            first_success = None
            best_iou = initial_metrics["iou"]
            for step in range(400):
                observation, _, _, _ = environment.step(expert.action(observation))
                if args.independent_poses:
                    observation = synchronized_observation(environment)
                metrics = environment.task_metrics()
                best_iou = max(best_iou, metrics["iou"])
                success = metrics["iou"] >= environment.overlap_threshold and metrics["upright"] and metrics["on_table"]
                if success and first_success is None:
                    first_success = step + 1
                consecutive = consecutive + 1 if success else 0
                if consecutive >= 20:
                    break
            result = dict(seed=seed, success=consecutive >= 20, first_success_step=first_success,
                          steps=step + 1, best_iou=best_iou, initial_state_sha256=state_hash, initial_model_sha256=model_hash,
                          initial_metrics=initial_metrics, final_metrics=environment.task_metrics())
            results.append(result)
            print(json.dumps(result), flush=True)
            temporary = output_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(dict(arguments=vars(args), metadata=metadata, episodes=results,
                                                 success_rate=float(np.mean([result["success"] for result in results]))), indent=2) + "\n")
            temporary.replace(output_path)
    finally:
        if trial is not None:
            trial.close()
        environment.close()


if __name__ == "__main__":
    main()
