import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def wilson(successes, count):
    multiplier = 1.96
    rate = successes / count
    denominator = 1 + multiplier ** 2 / count
    center = (rate + multiplier ** 2 / (2 * count)) / denominator
    radius = multiplier * math.sqrt(rate * (1 - rate) / count + multiplier ** 2 / (4 * count ** 2)) / denominator
    return [max(0, center - radius), min(1, center + radius)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    output = parser.parse_args().output
    results = {}
    evaluations = {}
    configs = {}
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for count in [20, 50]:
        directory = output / f"act-lift-{count}"
        evaluation = json.loads((directory / "eval-final/results.json").read_text())
        config = json.loads((directory / "config.json").read_text())
        metrics = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
        episodes = evaluation["episodes"]
        expected_seeds = list(range(20000, 20030))
        if [episode["seed"] for episode in episodes] != expected_seeds:
            raise ValueError(f"Expected 30 complete evaluation episodes for {count} demos")
        if len(config["train_names"]) != count or len(config["valid_names"]) != 10:
            raise ValueError(f"Unexpected training or validation split for {count} demos")
        if evaluation.get("evaluation_metadata", {"env_name": "Lift"})["env_name"] != "Lift":
            raise ValueError("Expected a Lift checkpoint")
        evaluations[count] = evaluation
        configs[count] = config
        successes = sum(episode["success"] for episode in episodes)
        success_steps = [episode["first_success_step"] for episode in episodes if episode["success"]]
        completion_steps = [episode["steps"] for episode in episodes if episode["success"]]
        summary = dict(train_demos=count, train_frames=config["train_frames"],
                       optimization_steps=metrics[-1]["step"], selected_step=evaluation["training_step"],
                       eval_episodes=len(episodes), successes=successes, success_rate=successes / len(episodes),
                       wilson_95=wilson(successes, len(episodes)),
                       mean_first_success_step=float(np.mean(success_steps)) if success_steps else None,
                       mean_completion_step=float(np.mean(completion_steps)) if completion_steps else None,
                       episodes=episodes)
        results[str(count)] = summary
        axes[0].plot([record["step"] for record in metrics], [record["l1"] for record in metrics], label=f"{count} demos")
        validation = [record for record in metrics if "validation_loss" in record]
        axes[1].plot([record["step"] for record in validation], [record["validation_loss"] for record in validation], marker=".", label=f"{count} demos")
    for axis, title in zip(axes, ["Training reconstruction L1", "Held-out validation total loss"]):
        axis.set(xlabel="Optimization step", ylabel="Loss", title=title)
        axis.set_yscale("log")
        axis.legend()
        axis.grid(alpha=0.2)
    episodes_20 = results["20"]["episodes"]
    episodes_50 = results["50"]["episodes"]
    if (configs[20]["train_names"] != configs[50]["train_names"][:20]
            or configs[20]["valid_names"] != configs[50]["valid_names"]
            or configs[20]["config"] != configs[50]["config"]):
        raise ValueError("Training splits, validation splits, or architectures are inconsistent")
    for key in ("seed", "batch_size", "chunk_size", "kl_weight"):
        if configs[20]["arguments"][key] != configs[50]["arguments"][key]:
            raise ValueError(f"Training setting differs between groups: {key}")
    if any(result["optimization_steps"] != 5000 for result in results.values()):
        raise ValueError("Both groups must complete 5,000 optimization steps")
    for evaluation in evaluations.values():
        arguments = evaluation.get("arguments", {})
        for key, expected in (("execute", 5), ("horizon", 400), ("hold_steps", 5)):
            if arguments.get(key, expected) != expected:
                raise ValueError(f"Unexpected evaluation setting: {key}")
    for first, second in zip(episodes_20, episodes_50):
        for key in ("initial_state_sha256", "initial_model_sha256"):
            if first[key] != second[key]:
                raise ValueError(f"Paired reset mismatch for seed {first['seed']}: {key}")
    figure.tight_layout()
    figure.savefig(output / "training-curves.png", dpi=160)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(5, 4))
    rates = [results[str(count)]["success_rate"] for count in [20, 50]]
    lower = [rate - results[str(count)]["wilson_95"][0] for count, rate in zip([20, 50], rates)]
    upper = [results[str(count)]["wilson_95"][1] - rate for count, rate in zip([20, 50], rates)]
    axis.bar(["20 demos", "50 demos"], rates, yerr=[lower, upper], capsize=6, color=["#5684b8", "#4c9f70"])
    axis.set(ylim=(0, 1.1), ylabel="Success rate", title="Paired Lift evaluation (95% Wilson intervals)")
    figure.tight_layout()
    figure.savefig(output / "success-comparison.png", dpi=160)
    plt.close(figure)
    (output / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")
    gpu = configs[50]["gpu"]
    lines = ["# Lift 单卡 ACT 实验结果", "", "## 设置", "",
             "- 使用官方 robomimic Lift 熟练人类示范。20 条训练示范是 50 条组的子集，两组共用 10 条验证示范。[数据来源](https://huggingface.co/datasets/robomimic/robomimic_datasets/blob/main/v1.5/lift/ph/low_dim_v15.hdf5)",
             f"- 训练使用 {gpu}。ACT 输入两路 84×84 RGB 和 9 维机器人自身状态，输出 7 维 OSC_POSE 动作。",
             "- ACT 21.87M 参数，batch 32，动作块 20，每次执行 5 步后重新观察。",
             "- 两组各训练 5000 个优化步，按验证损失选择检查点。20 条组的每帧平均采样次数更多。",
             "- 最终评估使用种子 20000–20029，每回合完整重建场景，两组初态和 XML SHA-256 全部匹配。每回合最多 400 步。",
             "- 方块中心高于桌面 4 cm 并连续维持 5 个控制步（0.25 秒）即判成功。",
             "", "## 最终独立评估", "",
             "| 训练示范 | 训练帧数 | 选中训练步 | 成功次数 | 成功率 | 95% Wilson 区间 | 平均首次达标步数 | 平均完成步数 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for count in [20, 50]:
        result = results[str(count)]
        lower, upper = result["wilson_95"]
        average = result["mean_first_success_step"]
        average_text = f"{average:.1f}" if average is not None else "N/A"
        completion = result["mean_completion_step"]
        completion_text = f"{completion:.1f}" if completion is not None else "N/A"
        lines.append(f"| {count} | {result['train_frames']} | {result['selected_step']} | {result['successes']}/{result['eval_episodes']} | {result['success_rate']:.1%} | {lower:.1%}–{upper:.1%} | {average_text} | {completion_text} |")
    both = sum(left["success"] and right["success"] for left, right in zip(episodes_20, episodes_50))
    only_20 = results["20"]["successes"] - both
    only_50 = results["50"]["successes"] - both
    neither = len(episodes_20) - both - only_20 - only_50
    lines.extend(["", f"配对结果为两组均成功 {both} 个初态，仅 20 条组成功 {only_20} 个，仅 50 条组成功 {only_50} 个，两组均失败 {neither} 个。步数均值以各组成功回合为分母。"])
    paired_steps = [left["steps"] - right["steps"] for left, right in zip(episodes_20, episodes_50)
                    if left["success"] and right["success"]]
    if paired_steps:
        lines.extend(["", f"两组都成功的初态中，20 条组减去 50 条组的平均完成步数差为 {np.mean(paired_steps):+.1f} 步。"])
    failures = [(count, episode) for count in (20, 50) for episode in results[str(count)]["episodes"]
                if not episode["success"]]
    if failures:
        lines.extend(["", "## 失败回合", ""])
        for count, episode in failures:
            relative_video = f"act-lift-{count}/eval-final/episode-{episode['episode']:03d}.mp4"
            outcome = "曾超过高度阈值，持续时间不足 5 步" if episode["ever_success"] else "未超过高度阈值"
            lines.append(f"- {count} 条组，种子 {episode['seed']}，{episode['steps']} 步内{outcome}。[视频]({relative_video})")
    lines.extend(["", "## 解读与限制", "",
                  "- 本次使用单个训练随机种子，Wilson 区间描述当前两组模型在随机初态下的成功率估计。",
                  "", "## 文件", "",
                  "- 双相机、控制和种子重置证据。[检查记录](environment-check.json) · [相机截图](lift-smoke.png)",
                  "- 官方示范数据的 SHA-256、划分及回放校验。[数据准备记录](data-preparation.json)",
                  "- 训练与验证损失。[损失曲线](training-curves.png)",
                  "- 闭环成功率及置信区间。[成功率对照](success-comparison.png)",
                  "- 机器可读结果和逐回合记录。[对照结果](comparison.json)",
                  "- 闭环视频及评估结果。[20 条组](act-lift-20/eval-final/) · [50 条组](act-lift-50/eval-final/)", ""])
    (output / "RESULTS.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
