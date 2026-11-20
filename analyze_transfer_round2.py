"""Audit paired held-out rollouts and export the curriculum training figures."""
import json
from pathlib import Path
import hashlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
out = root / "outputs/transfer_round2"
report = json.loads((out / "final_report.json").read_text())
plan = json.loads((out / "plan.json").read_text())
audit = {}
def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(8 * 1024**2):
            digest.update(chunk)
    return digest.hexdigest()

checkpoint_hashes = {label: sha256(data['checkpoint']) for label, data in report['test'].items()}
assert checkpoint_hashes['original'] == 'b8ada64a6f039421920c68cac38fca3c13bc90fccb822a194fd33ae30a46ae1a'
evaluator_hash = sha256(out / 'source_training_v2/evaluate_lift.py')
for task in plan["test_rollout"]:
    a = json.loads((out / "evaluations/original/test" / task / "results.json").read_text())
    b = json.loads((out / "evaluations/continued/test" / task / "results.json").read_text())
    assert a["episode_seeds"] == b["episode_seeds"] == plan["test_rollout"][task]["seeds"]
    assert all(x["initial_state_sha256"] == y["initial_state_sha256"] and
               x["initial_model_sha256"] == y["initial_model_sha256"] for x, y in zip(a["episodes"], b["episodes"]))
    for label, data in [("original", a), ("continued", b)]:
        assert len(data['episodes']) == 30
        assert data['checkpoint_sha256'] == checkpoint_hashes[label]
        assert data['evaluator_sha256'] == evaluator_hash
        assert [e['seed'] for e in data['episodes']] == plan['test_rollout'][task]['seeds']
        assert data["arguments"]["execute"] == plan["test_rollout"][task]["execute"]
        assert data["arguments"]["hold_steps"] == 20 and data["arguments"]["horizon"] == 400
        assert data["evaluation_metadata"]["env_kwargs"]["overlap_threshold"] == .85
        for e in data["episodes"]:
            metrics = json.loads((out / "evaluations" / label / "test" / task /
                                 f"episode-{e['episode']:03d}-metrics.json").read_text())
            current = longest = 0
            for m in metrics:
                current = current + 1 if m["iou"] >= .85 and m["upright"] and m["on_table"] else 0
                longest = max(longest, current)
            assert (longest >= 20) == e["success"]
    audit[task] = dict(episodes_per_model=30, checkpoint_hashes_verified=True,
        identical_evaluator=True, sustained_success_recomputed=True,
        identical_initial_states=True, identical_initial_models=True,
        both_success=sum(x["success"] and y["success"] for x, y in zip(a["episodes"], b["episodes"])),
        continued_only=sum(not x["success"] and y["success"] for x, y in zip(a["episodes"], b["episodes"])),
        original_only=sum(x["success"] and not y["success"] for x, y in zip(a["episodes"], b["episodes"])))
(out / "paired_protocol_acceptance.json").write_text(json.dumps(audit, indent=2) + "\n")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for stage, ax in zip(["stage1", "stage2"], axes):
    rows = [json.loads(s) for s in (out / stage / "metrics.jsonl").read_text().splitlines()]
    valid = [r for r in rows if "inference_l1" in r]
    ax.plot([r["step"] for r in rows], [r["l1"] for r in rows], label="Train action MAE", alpha=.7)
    ax.plot([r["step"] for r in valid], [r["inference_l1"] for r in valid], label="Balanced validation / zero latent")
    ax.set(xlabel="Optimizer updates", ylabel="Per-stage normalized MAE", title=stage)
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(out / "training_curves.png", dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4))
tasks = list(plan["test_rollout"])
for offset, label in [(-.18, "original"), (.18, "continued")]:
    groups = report["test"][label]["groups"]
    rates = [groups[t]["success_rate"] for t in tasks]
    ax.bar([i + offset for i in range(len(tasks))], rates, width=.36, label=label)
    for i, t in enumerate(tasks):
        ax.text(i + offset, rates[i] + .025, f"{groups[t]['successes']}/{groups[t]['episodes']}", ha="center", fontsize=9)
ax.set(xticks=list(range(len(tasks))), xticklabels=tasks, ylim=(0, 1.15), ylabel="Held-out success rate")
ax.legend()
fig.tight_layout()
fig.savefig(out / "heldout_success.png", dpi=160)
plt.close(fig)
names = {'basic': '基础推T', 'yaw60': '推T角度扩张至±60°',
         'random360': '推T全360°、扩大工作区、8个干扰物'}
lines = ['第二轮续训最终结果', '',
    '训练：从第一轮改进模型继续监督模仿学习；batch128；阶段1共6000步，阶段2共18000步。',
    '数据：1308条训练轨迹、116条离线验证轨迹；本轮所有任务物体均为T。',
    '模型先按固定闭环验证集选择，再进行以下独立测试；测试结果未用于调参或选模型。',
    '每组30个全新seed，新旧模型的初始状态和场景模型哈希逐一相同。',
    '成功要求IoU>=0.85、直立且在桌面、连续20步；上限400控制步。',
    '基础/角度扩张每次执行5步动作；复杂场景每次执行1步；同组新旧模型一致。', '']
for task in tasks:
    a, b = (report['test'][label]['groups'][task] for label in ['original', 'continued'])
    lines.append(f"{names[task]}：原模型 {a['successes']}/30 → 续训模型 {b['successes']}/30；"
                 f"平均最终IoU {a['mean_final_iou']:.4f} → {b['mean_final_iou']:.4f}。")
if report['test']['continued']['groups']['random360']['success_rate'] < .5:
    lines += ['', '复杂多场景的持续成功率仍低，不能视为已经解决；平均IoU提升也不等于完成任务。']
lines += ['', '推荐权重：' + report['test']['continued']['checkpoint'],
    'SHA256：' + checkpoint_hashes['continued'], '',
    '角度扩张测试保持原来的初始位置分布、无干扰物；复杂场景同时改变角度、工作区和干扰物，不能归因于单一因素。',
    '本轮没有随机初始化从头训练的对照，不能单独量化热启动的收益。',
    '每组仅30次测试，不能证明任意随机场景都成功；当前结论仅适用于自建Panda推T任务。',
    '训练及检查点恢复状态检查通过；旧模型哈希未改变；逐步指标重算成功判定通过。',
    '详情见final_report.json、paired_protocol_acceptance.json；曲线见training_curves.png、heldout_success.png。']
(out / 'RESULTS.txt').write_text('\n'.join(lines) + '\n')
print(json.dumps(dict(protocol_acceptance=audit, final_report=report), indent=2))
