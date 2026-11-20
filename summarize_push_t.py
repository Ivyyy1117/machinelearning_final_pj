import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from summarize_lift import wilson


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation", default="outputs/act-push-t-50/eval-final/results.json")
    args = parser.parse_args()
    evaluation = json.loads(Path(args.evaluation).read_text())
    preparation = json.loads(Path("outputs/push_t/data-preparation.json").read_text())
    expert = json.loads(Path("outputs/push_t/expert-eval-final.json").read_text())
    episodes = evaluation["episodes"]
    if len(episodes) != evaluation["arguments"]["episodes"]:
        raise RuntimeError("Evaluation has not finished")
    assert len(expert["episodes"]) == len(episodes)
    for policy_episode, expert_episode in zip(episodes, expert["episodes"]):
        for key in ["seed", "initial_state_sha256", "initial_model_sha256"]:
            assert policy_episode[key] == expert_episode[key], f"Unpaired test: {key}"
    successes = sum(episode["success"] for episode in episodes)
    lower, upper = wilson(successes, len(episodes))
    final_iou = np.array([episode["final_metrics"]["iou"] for episode in episodes])
    coverage = np.array([episode["final_metrics"]["coverage"] for episode in episodes])
    success_steps = [episode["first_success_step"] for episode in episodes if episode["success"]]
    failures = [episode for episode in episodes if not episode["success"]]
    summary = dict(successes=successes, episodes=len(episodes), success_rate=successes / len(episodes),
                   wilson_95=[lower, upper], mean_final_iou=float(final_iou.mean()),
                   mean_final_coverage=float(coverage.mean()), expert_success_rate=expert["success_rate"],
                   mean_first_success_step=float(np.mean(success_steps)) if success_steps else None,
                   failed_seeds=[episode["seed"] for episode in failures],
                   selected_training_step=evaluation["training_step"],
                   source_evaluation=args.evaluation)
    output = Path("outputs/push_t")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    figure, axis = plt.subplots(figsize=(10, 4))
    axis.bar(np.arange(len(episodes)), final_iou, color=["#4c9f70" if episode["success"] else "#cb6464" for episode in episodes])
    axis.axhline(0.85, color="black", linestyle="--", label="IoU threshold (also requires 1s hold)")
    axis.set(xlabel="Evaluation episode", ylabel="Final IoU", ylim=(0, 1), title="Panda Push-T: independent random resets")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "final-iou.png", dpi=160)
    plt.close(figure)
    training = [json.loads(line) for line in Path("outputs/act-push-t-50/metrics.jsonl").read_text().splitlines()]
    validation = [record for record in training if "validation_loss" in record]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot([record["step"] for record in training], [record["l1"] for record in training])
    axes[1].plot([record["step"] for record in validation], [record["validation_loss"] for record in validation])
    for axis, title in zip(axes, ["Training action L1", "Validation total loss"]):
        axis.set(xlabel="Optimization step", ylabel="Loss", title=title)
        axis.set_yscale("log")
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output / "training-curves.png", dpi=160)
    plt.close(figure)
    accepted = sum(attempt["success"] for attempt in preparation["attempts"])
    mean_steps = summary["mean_first_success_step"]
    mean_steps_text = f"{mean_steps:.1f}" if mean_steps is not None else "N/A"
    lines = ["# Panda 推 T 实验结果", "", "## 任务", "",
             "本地 robosuite 机械臂任务：Panda 用张开的双指推动真实刚体 T，与绿色目标对齐。",
             "不是标准二维 PushT，也不是任意全姿态推 T；目标角度限制在 ±17.2°，初始相对角度误差 ±8.6°，",
             "推动距离 11–16 cm、侧向偏移 ±8 mm，机器人初始关节不加噪声。", "",
             "## 数据与模型", "",
             f"- 脚本物理示范共尝试 {len(preparation['attempts'])} 次，保留 {accepted} 条成功示范；50 条训练、10 条验证。",
             "- 示范脚本可读取物体/目标真值；ACT 只使用两路 96×96 RGB 和机器人自身状态。",
             "- 单张 A100，ACT 21.87M 参数；检查点按验证损失选择，不按最终测试成功率选择。",
             f"- 总训练预算 15000 步；最终检查点来自第 {evaluation['training_step']} 个优化步；每次执行 {evaluation['arguments']['execute']} 步后重新观察。",
             "- 前 5000 步主学习率 1e-4，后 10000 步为 3e-5；执行长度根据开发场景选择，最终测试不参与调参。", "",
             "## 最终评估", "",
             f"- 未参与训练/开发的测试种子：{episodes[0]['seed']}–{episodes[-1]['seed']}。",
             "- 每个回合完整重建场景；与真值脚本基线逐个核验初态和场景 XML 的 SHA256。",
             "- 成功要求：IoU≥0.85、物体平放桌面，连续保持 20 个控制步（1 秒）。",
             f"- ACT 持续成功：**{successes}/{len(episodes)}（{successes / len(episodes):.1%}）**。",
             f"- 95% Wilson 区间：{lower:.1%}–{upper:.1%}。",
             f"- 平均最终 IoU：{final_iou.mean():.3f}；平均目标覆盖率：{coverage.mean():.3f}。",
             f"- 成功回合平均首次达到阈值步数：{mean_steps_text}。",
             f"- 相同测试初态下的真值脚本持续成功率：{expert['success_rate']:.1%}。", "",
             "## 失败与限制", "",
             "单个训练种子和有限测试回合不足以证明泛化能力。训练只保留成功示范，存在成功筛选偏差。",
             "推杆侧滑、对齐时的毫米级偏差、停止时机与闭环分布偏移均可能造成失败。",
             "下面是失败回合的数值记录；具体运动原因需要结合对应视频判断。", "",
             "| 种子 | 最终 IoU | 最大 IoU | 最终位置误差 mm | 最终角度误差 ° |",
             "|---:|---:|---:|---:|---:|"]
    for episode in failures:
        metrics = episode["final_metrics"]
        lines.append(f"| {episode['seed']} | {metrics['iou']:.3f} | {episode['max_iou']:.3f} | {metrics['position_error'] * 1000:.1f} | {metrics['yaw_error_degrees']:.1f} |")
    if not failures:
        lines.append("| 无 | — | — | — | — |")
    lines.extend(["", "## 文件", "", f"- 最终测试记录：`{args.evaluation}`。",
                  "- 同目录 `episode-*.mp4` 为闭环视频，`episode-*-metrics.json` 为逐步重合率。",
                  "- `outputs/push_t/final-iou.png`：逐回合最终 IoU 图。",
                  "- `outputs/push_t/data-preparation.json`：数据来源、所有采集尝试与源文件 SHA256。", ""])
    (output / "RESULTS.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
