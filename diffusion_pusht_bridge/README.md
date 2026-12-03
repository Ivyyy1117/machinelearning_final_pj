# 用冻结的 2D Diffusion Policy‑CNN 建立 3D Panda 推 T 基线

同一份二维视觉策略通过桥接控制 MuJoCo 中的 Panda 手臂，无需用 3D 示范微调。20 个固定场景上，双相机输入配合真值触发的抬升控制器成功 **11/20**；另一个使用完整真值位姿的诊断版本成功 **13/20**。后者衡量推送和执行能力，使用了额外的仿真状态信息。

## 任务、权重和指标

固定使用官方视觉 Push‑T CNN 的 EMA 权重 `epoch=0500-test_mean_score=0.884.ckpt`。两台相机估计 T 的中心及朝向，结合推头运动学位置，重绘为二维策略熟悉的 96×96 RGB 图像。模型读取连续两帧和推头 XY，每次执行 8 个二维绝对目标点；坐标映射、定高 0.817 m、逆运动学和物理推送沿用组员的 Panda 桥接。每场最多 300 步。开发 seed 为 95000，测试 seed 为 96000–96019。目标固定，T 与推头的初始位置、T 的初始朝向随 seed 改变。[官方仓库](https://github.com/real-stanford/diffusion_policy) · [权重目录](https://diffusion-policy.cs.columbia.edu/data/experiments/image/pusht/diffusion_policy_cnn/train_0/checkpoints/)

覆盖率是交集面积除以目标面积；IoU 是交集面积除以并集面积。官方分数先对每局取最高奖励，再跨场景平均，即 `mean(min(peak_coverage / 0.95, 1))`。另行统计覆盖率严格超过 95% 的场数。固定 300 步、持续保持、抬升后的完成率分别回答不同问题。

## 1. 直接部署冻结权重

用相机估计重绘观测，达到阈值后继续跑满 300 步。视觉桥接的**平均峰值覆盖率 84.1%，官方公式均分 0.880，7/20（35%）曾超过 95% 覆盖率**。只有 2/20 连续 20 步保持 IoU ≥0.85；两项都满足的有 1 场。平均峰值 IoU 为 0.762，平均最终 IoU 为 0.391。说明模型能把 T 推近目标，但常常无法保持。[覆盖率数据](results/coverage.csv) · [含 ACT 的逐场对照](results/bridge_test20.csv)

## 2. 排查感知和推头跟踪

重放全部场景，6,000 个动作步的 IoU 与原测试逐步一致。在 2,424 个接触步中，指令与实际推头的 XY 端点误差中位数为 **1.24 mm**，95 分位为 **4.54 mm**；高度误差的 95 分位为 0.058 mm。典型接触步的跟踪较准，但端点准确无法证明三维接触力与二维相同。

1,500 次视觉观测的位置误差中位数 **1.01 mm**、角度误差中位数 **0.53°**；95 分位分别达到 **28.73 mm、106.31°**。视觉偶尔会大幅误判。换成完整真值位姿后，无抬升测试的平均最终 IoU 从 0.391 升至 0.520，连续保持 20 步的场数从 2 增至 4。感知解释了部分损失，单靠修正位姿仍不能稳定收尾。[诊断统计（三列为中位数、95 分位、最大值）](results/bridge_audit_metrics.json) · [真值对照](results/bridge_oracle20.csv)

## 3. 到位后继续推，以及显式收尾

96013 的真值轨迹在第 111 步首次通过官方覆盖率阈值，恰是旧动作块末步。第 112 步重新采样，IoU 先升至 0.944；第 113 步开始下降，第 115 步跌出覆盖率阈值。这几步实际推头与指令仅差约 0.3–0.4 mm。原二维环境在首次达标时结束；桥接测试继续调用只输出 XY 的策略，暴露了到位后再次推动的问题。[同步动作与接触诊断图](results/xy96013.png)

增加外部控制器：每步检查 T 在桌面、直立且 IoU ≥0.85，首次达标立即清空队列、锁定当前 XY，将推头目标高度提高 5 cm。仿真继续推进；连续满足条件 10 步（含首次达标步），且实测末端高度 ≥0.895 m 才记成功。**三组的触发器均使用 MuJoCo 真值**，变化的是策略图像中 T 的来源。

|策略图像中 T 的位姿|触发抬升|完整成功|触发后未保持|未触发|
|---|---:|---:|---:|---:|
|相机中心和朝向|13/20|11/20（55%）|2|7|
|真值中心、相机朝向|11/20|10/20（50%）|1|9|
|真值中心和朝向|14/20|13/20（65%）|1|6|

单独修正中心没有净收益。完整真值下，已到位的 14 场有 13 场完成收尾，剩余失败主要发生在触发前。早期的 2/20 使用另一套保持标准，不能与 11/20 相减来估算控制器增益。[相机](results/stop20.csv) · [真值中心](results/stopxy20.csv) · [完整真值](results/stoptruth20.csv)

## 4. 二维与三维的配对基线

为隔离平面推动能力，比较时关闭抬升。逐场读取 Panda 重置后的实际推头及 T 位姿，换算到官方 Pymunk 环境并显式重置，位置误差低于 10⁻¹² 像素。目标为二维参考点 (256,256)、45°。二维达标即结束，三维继续运行并按是否曾达标计分；峰值覆盖率按各自实际运行区间统计。三维策略输入使用真值重绘。

| 指标 | 原版二维 Pymunk | 三维 MuJoCo 真值桥接 |
|---|---:|---:|
|覆盖率曾超过 95%|6/20（30%）|9/20（45%）|
|平均峰值覆盖率|78.5%|89.1%|
|按官方公式计算的平均分|0.824|0.929|

这说明桥接能让冻结的二维策略在三维物理中有效执行推 T。2 场两边都成功，4 场仅二维成功，7 场仅三维成功，7 场都失败；每个初态仅采样一次。结果支持二维技能可迁移，不能据此断言三维普遍更容易。公开权重名中的 0.884 来自作者自己的测试集。[配对结果](results/native2d_vs_3d.csv) · [初态与重置核验](results/native2d_result.json)

## 运行

仅复核报告数字需要 Python 标准库，在本目录执行 `python summarize.py` 即可。历史轨迹已完成评测，表格按 seed 配对。下列入口整理自实际评测代码。

三维运行需要 Linux、CUDA、MuJoCo、robosuite、官方 diffusion_policy 及其 Hydra/dill/PyTorch 依赖，还需要组内 Panda 工程的完整运行环境。将 `PANDA_PROJECT` 指向含 `tools/pusht_transfer/bootstrap.py`、`vision.py`、`plane_robot.py` 和该 bootstrap 引用的历史适配模块的工程；公共仓库基础版不包含全部历史模块。先激活该环境，将官方 diffusion_policy 加入 Python 路径。配置 `EXPERIMENT_ROOT` 为允许写入的真实目录，HOME、临时目录和各依赖缓存也应指向该目录内部。每次使用新的输出目录；指定输出的父目录须已存在。

```bash
python run_bridge.py "$CHECKPOINT" "$EXPERIMENT_ROOT/vision96000" --seed 96000 --pose vision
python run_bridge.py "$CHECKPOINT" "$EXPERIMENT_ROOT/truth96000" --seed 96000 --pose truth
python run_bridge.py "$CHECKPOINT" "$EXPERIMENT_ROOT/lift96000" --seed 96000 --pose vision --lift
python audit.py "$CHECKPOINT" "$EXPERIMENT_ROOT/audit96000" --seed 96000
python native2d.py "$CHECKPOINT" "$EXPERIMENT_ROOT/native2d.json"
```

三维全套测试遍历 seed 96000–96019。`--pose xy` 仅替换 T 的中心；`--pose truth` 同时替换中心与朝向。二维入口读取已发布的 20 局实测位姿，使用官方 PushTImageEnv；原实验用 Pymunk 6.11.1、pygame 2.6.1 并兼容 Gymnasium 导入，作者环境锁定 Pymunk 6.2.1。更换物理库版本可能影响精确轨迹。
