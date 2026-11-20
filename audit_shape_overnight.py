"""Check untouched paired tests and export a bounded single-object claim."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path.cwd()
out=root/'outputs/shape_transfer_round1'
plan=json.loads((out/'overnight-plan.json').read_text())
report=json.loads((out/'final-report.json').read_text())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk:=stream.read(8*1024**2):
            h.update(chunk)
    return h.hexdigest()


model_hash={n:sha(d['checkpoint']) for n,d in report['test'].items()}
assert model_hash['baseline-test']==plan['initial_sha256']
evaluator_hash=sha(out/'source_v2/evaluate_lift.py')
audits={}
for name,spec in plan['rollouts'].items():
    raw={}
    for label in ['baseline-test','selected-test']:
        path=out/'evaluations'/label/'test'/name
        d=json.loads((path/'results.json').read_text());raw[label]=d
        assert d['checkpoint_sha256']==model_hash[label] and d['evaluator_sha256']==evaluator_hash
        assert len(d['episodes'])==30 and [e['seed'] for e in d['episodes']]==spec['test_seeds']
        assert d['arguments']['synchronize_observations']
        assert d['arguments']['execute']==5 and d['arguments']['horizon']==400 and d['arguments']['hold_steps']==20
        assert d['evaluation_metadata']['env_kwargs']['overlap_threshold']==.85
        for e in d['episodes']:
            rows=json.loads((path/f"episode-{e['episode']:03d}-metrics.json").read_text())
            current=longest=0
            for m in rows:
                current=current+1 if m['iou']>=.85 and m['upright'] and m['on_table'] else 0
                longest=max(longest,current)
            assert (longest>=20)==e['success']
    pairs=list(zip(raw['baseline-test']['episodes'],raw['selected-test']['episodes']))
    assert all(a['initial_state_sha256']==b['initial_state_sha256'] and a['initial_model_sha256']==b['initial_model_sha256'] for a,b in pairs)
    audits[name]=dict(passed=True,episodes=30,identical_initial_scenes=True,sustained_success_recomputed=True,
        gained=sum(not a['success'] and b['success'] for a,b in pairs),lost=sum(a['success'] and not b['success'] for a,b in pairs))
(out/'paired-protocol-acceptance.json').write_text(json.dumps(audits,indent=2)+'\n')
labels={'t_basic':'T形基础','t_yaw60':'T形±60°','i_basic':'工字形基础','l_basic':'L形基础'}
lines=['三轮T / 工字形 / L形监督微调结果','',
    '三轮各8000个optimizer steps；batch128；先T+I，再加入L，再混合纠正示范。',
    '旧模型和最终推荐模型使用相同的新测试seed、场景及执行协议，每组30次。',
    '成功要求IoU>=0.85、直立、在桌面、连续20控制步；最多400步。',
    '所有形状物体均为相同的红色，目标轮廓为绿色。', '']
for name in plan['rollouts']:
    a=report['test']['baseline-test']['groups'][name];b=report['test']['selected-test']['groups'][name]
    lines.append(f"{labels[name]}：训练前 {a['successes']}/30 → 推荐模型 {b['successes']}/30；平均最终IoU {a['mean_final_iou']:.4f} → {b['mean_final_iou']:.4f}。")
lines+=['','推荐权重：'+report['recommendation']['checkpoint'],'SHA256：'+model_hash['selected-test'],'',
    '本次检验的是单物体多形状视觉模仿学习。没有独立的形状分类准确率实验，也没有同桌多物体的指令选择实验。',
    '因此不能据此声称策略已能在三个同桌物体中按名称挑选目标。下一阶段需要明确目标条件及多物体训练数据。',
    '工字形和L形本次只覆盖原工作区、小角度、无障碍物。每组30次结果不代表任意角度/场景都成功。',
    '模型选择仅使用固定闭环验证集；最终测试在三轮全部完成、推荐冻结后才访问。',
    '训练是监督模仿学习，不是强化学习；未做从头训练对照，不能单独量化初始化收益。']
(out/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
fig,axes=plt.subplots(1,3,figsize=(14,4))
for i,ax in enumerate(axes,1):
    rows=[json.loads(s) for s in (out/f'round{i}/training/metrics.jsonl').read_text().splitlines()]
    v=[r for r in rows if 'inference_l1' in r]
    ax.plot([r['step'] for r in rows],[r['l1'] for r in rows],label='Train MAE',alpha=.7)
    ax.plot([r['step'] for r in v],[r['inference_l1'] for r in v],label='Held-out inference MAE')
    ax.set(title=f'Round {i}',xlabel='Optimizer updates',ylabel='Per-stage normalized action MAE');ax.legend(fontsize=7);ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(out/'training-curves.png',dpi=150);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4));names=list(plan['rollouts'])
for offset,label in [(-.18,'baseline-test'),(.18,'selected-test')]:
    g=report['test'][label]['groups'];rates=[g[n]['success_rate'] for n in names]
    ax.bar([i+offset for i in range(len(names))],rates,width=.36,label=label)
    for i,n in enumerate(names):
        ax.text(i+offset,rates[i]+.02,f"{g[n]['successes']}/30",ha='center',fontsize=8)
ax.set(xticks=list(range(len(names))),xticklabels=names,ylim=(0,1.15),ylabel='Held-out success');ax.legend()
fig.tight_layout();fig.savefig(out/'heldout-success.png',dpi=150);plt.close(fig)
print(json.dumps(dict(passed=True,paired_tests=audits,model_hash=model_hash),indent=2))
