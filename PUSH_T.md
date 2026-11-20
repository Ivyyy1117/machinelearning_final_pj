# Panda 机械臂推 T

这是本地实现的 robosuite / MuJoCo 机械臂推 T 任务，不是标准二维 PushT 基准，
也不声称复现了课件示例的全部环境参数。

## 环境与范围

- Panda 的两个手指作为推杆，通过实际刚体碰撞推动桌面上的 T 形物体。
- 红色 T 由两个不重叠的长方体构成，整体宽高各 12 cm，厚 3 cm，带自由关节。
- 绿色目标只用于显示，不参与碰撞；桌面摩擦系数设为 0.35。
- 物体初始 x ∈ [-0.13, -0.08] m、y ∈ [-0.055, 0.055] m。
- 目标 yaw ∈ [-0.30, 0.30] rad；物体初始 yaw 相对目标再扰动 ±0.15 rad。
- 沿目标局部 x 方向推动 11–16 cm，侧向偏移 ±8 mm。
- 这是有限角度、小侧向扰动的入门版本，不包括全桌面随机姿态或 180° 翻转对齐。
- 默认不施加机械臂初始关节噪声；实际训练与评估使用相同的任务分布。

## 数据来源

与 Lift 不同，这个自建任务使用本地脚本示范，不下载不匹配的二维鼠标推 T 数据。
示范脚本读取物体与目标真值，输出机械臂 OSC_POSE 控制动作；
除 reset 外不直接修改物体位姿。保存真实执行过程中每一步的图像、自身状态、动作和仿真状态。

只保留接触推动后达到 IoU 阈值并持续稳定的成功示范。
所有尝试（包括失败）写入数据报告，避免把过滤后的示范成功率当作脚本整体成功率。
训练种子从 100 起，验证从 10000 起；正式评估另用未参与调试的种子。

ACT 只读取 agentview / wrist 两路 RGB 和 9 维机器人自身状态，
不读取 T 坐标、目标坐标、重合率或示范脚本阶段。
ACT 模型和数据加载器复用 Lift 已验证的实现。

## 成功定义

由两个 T 的真实平面投影多边形计算：

- IoU = 交集面积 / 并集面积。
- 目标覆盖率 = 交集面积 / 目标面积。
- 成功要求 IoU ≥ 0.85，并且物体平放在桌面上，连续保持 20 个控制步（20 Hz 下 1 秒）。
- 报告初始、最终和最大重合率，以及首次成功步数和持续成功率。
- 一次短暂经过目标不计持续成功，物体悬空或翻倒不计成功。

## 命令

```bash
cd /mnt/data1/workspace-whk/robotics
source ./activate.sh
export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
python collect_push_t.py
python train_lift.py --data data/push_t/images_50.hdf5 --output outputs/act-push-t-50 --steps 5000
python train_lift.py --data data/push_t/images_50.hdf5 --output outputs/act-push-t-50 --steps 15000 --resume outputs/act-push-t-50/last.pt --learning-rate 0.00003
python evaluate_lift.py --checkpoint outputs/act-push-t-50/best.pt --output outputs/act-push-t-50/eval-dev --episodes 10 --seed 20000 --execute 1 --hold-steps 20
```

这里 `train_lift.py` / `evaluate_lift.py` 是复用的通用入口，实际任务由数据和检查点内的环境元数据决定。
不覆盖已有 Lift 数据、模型或报告。只有单张物理 GPU 2 被本任务使用。

可恢复的一键入口：`bash run_push_t.sh`，可用 `PUSH_T_GPU` 改变单卡编号。
最终独立评估与配对脚本基线：

```bash
python evaluate_push_t_expert.py
python evaluate_lift.py --checkpoint outputs/act-push-t-50/best.pt --output outputs/act-push-t-50/eval-final --episodes 30 --seed 30000 --execute 5 --hold-steps 20
python summarize_push_t.py
```

最终 30 个测试种子从 30000 起，不用于选择超参数。
报告入口为 `outputs/push_t/RESULTS.md`，自动核验脚本基线和 ACT 的每个测试初态一致。

初版 5000 步预算内按验证损失选出的模型，在 10 次开发测试中只有 1 次持续成功。
因此不降低成功阈值，继续训练至 15000 步，后 10000 步主学习率为 3e-5、视觉骨干为 3e-6。
初版检查点保存在 `outputs/push_t/checkpoints/`，开发失败视频保留供分析。

最终评估固定使用每次执行 5 步后重新观察，动作块仍为 20 步。
该选择参考开发集上的后期模型表现（5000 步模型、5 个开发场景中成功 3 个），
不是根据最终测试集调参。15000 步预算内仍按验证损失选取 best.pt。

## 本轮结果

单卡训练与 30 个独立初态的最终评估已完成，不继续追加训练。
按验证损失选中的检查点来自第 12500 步；ACT 持续成功 15/30（50.0%），
平均最终 IoU 为 0.829，平均目标覆盖率为 0.902。
同初态真值脚本为 30/30；它读取物体和目标真值，不是视觉策略的同等输入对照。
这表明完整流程已跑通，但视觉策略还不够稳定；成功阈值未因结果调整。
逐回合指标、置信区间与失败记录见 `outputs/push_t/RESULTS.md`。

## 文件

- `push_t_env.py`：T 几何、目标、随机初始化与重合率。
- `push_t_expert.py`：读取真值的示范控制器。
- `collect_push_t.py`：真实接触示范采集与质量筛选。
- `data/push_t/`：独立于 Lift 的训练数据。
- `outputs/push_t/`：示范、环境验证、数据来源报告。
- `outputs/act-push-t-50/`：ACT 检查点与闭环评估。
