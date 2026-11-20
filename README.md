# ACT + robosuite 机器人模仿学习

机械臂推 T 的独立环境、数据来源、训练与评估说明见 `PUSH_T.md`。

## 必做 Lift 复现

在本目录执行 `LIFT_GPU=2 bash run_lift.sh`，按设备空闲情况调整 GPU 编号。
脚本使用项目内的 `.venv`，对官方示范文件校验 SHA-256，验证双相机、控制和确定性重置，
训练 20 条和 50 条示范两组 ACT，并在相同的 30 个随机初态下进行闭环评估。
实验输出位于 `outputs/lift-required/`，汇总入口为 `outputs/lift-required/RESULTS.md`。

以下记录保留了原始项目路径和导出前的实验背景。

项目目录：`/mnt/data1/workspace-whk/robotics`。

## 路线

先使用 MuJoCo + robosuite 的 Panda Lift 验证相机、控制、重置，
再使用官方 robomimic 人类示范、适配 ACT，最后做闭环评估和示范数量对照实验。
Lift 与自建机械臂推 T 均已完成训练和闭环评估；推 T 不声称与课件或标准二维基准完全一致。
最终报告分别见 `outputs/RESULTS.md` 与 `outputs/push_t/RESULTS.md`。

## 官方代码

- ACT：https://github.com/tonyzhaozh/act ，提交 `742c753c0d4a5d87076c8f69e5628c79a8cc5488`。
- robosuite：https://github.com/ARISE-Initiative/robosuite ，标签 `v1.5.2`。

ACT 原仓库内置双臂 Transfer Cube 和 Insertion，不是 Panda Lift。
原始策略将状态和动作维度硬编码为 14；本地已将 ACT 模型接口参数化，
保留默认 14 维兼容性，Lift 使用 9 维自身状态和 7 维动作。
原始 ACT 的旧 MuJoCo / dm_control 环境不与本环境混装。
本环境使用其策略代码，仿真由 robosuite 提供。

## 环境

```bash
source /mnt/data1/workspace-whk/robotics/activate.sh
python --version
```

环境、缓存、数据和输出均放置在本项目内，避免使用接近满盘的系统分区。
此激活脚本用于新的 Bash 终端，不会修改全局 shell 配置。

依赖安装命令：

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r "$ROBOTICS_ROOT/requirements.txt" -e "$ROBOTICS_ROOT/third_party/robosuite"
```

原版 ACT 不提供开箱即用的四卡 DDP 训练；先验证单卡流程，再考虑四卡并行跑实验。
共享 GPU 上存在其他进程，运行前应检查占用，不终止其他任务。

## 已验证（2026-10-28）

- Python 3.10，PyTorch 2.5.1 + CUDA 12.1，torchvision 0.20.1。
- MuJoCo 3.3.0，robosuite 1.5.2；`pip check` 通过。
- CUDA 张量运算通过，检测到 4 张 GPU；ACTPolicy 导入通过。
- Panda Lift 无窗口 EGL 渲染、双相机观测、20 次控制步进与再次重置通过。
- ResNet-18 ImageNet 预训练权重已下载并校验，Lift 与推 T 的 ACT 策略均已训练完成。
- 检查结果：`outputs/environment-check.json`；相机截图：`outputs/lift-smoke.png`。
- 实际依赖清单：`requirements.lock.txt`。

上述环境检查仅证明基础环境可运行；策略表现以各任务最终评估报告为准。
robosuite 提示缺少可选的 robosuite_models 和私有 macros；当前 Panda Lift 检查不受影响。

## 数据与输出

- `data/`：官方下载的示范数据及重渲染的双相机图像。
- `outputs/`：检查点、评估结果与视频。
- `third_party/`：上游代码。
- `envs/`：隔离 Python 环境。
- `cache/`：依赖及模型下载缓存。

## 官方示范与数据校验

数据来自官方 Hugging Face 数据仓库 `robomimic/robomimic_datasets`：
`v1.5/lift/ph/low_dim_v15.hdf5`，约 20 MiB，包含 200 条熟练人类示范。
来源链接：https://huggingface.co/datasets/robomimic/robomimic_datasets

该数据标记 robosuite 1.5.1，使用 Panda、20 Hz、世界坐标系 OSC_POSE 增量控制。
创建环境时直接使用文件内完整控制器和物理参数，包括 `lite_physics=false`，
而不是使用之前环境检查的默认配置。当前 1.5.2 安装已通过动作回放验证。

`prepare_lift.py` 从官方互不相交的 train / valid 划分中，用固定种子 42
选取 50 条训练和 10 条验证示范。逐条恢复原始场景 XML 和仿真状态，
渲染 84×84 的 agentview / robot0_eye_in_hand 图像，并与同一时刻动作配对。
验证所有示范起始机器人状态和末态成功标志，额外完整执行三条示范动作，
三条均抓取成功。来源 SHA256、划分与校验结果见 `outputs/data-preparation.json`。

训练输入仅包含两路 RGB、末端位置、末端四元数、夹爪位置。
方块真实位置仅用于仿真恢复和环境成功判定，不输入 ACT。
标准化统计仅由训练集计算；动作块不跨越示范边界，尾部 padding 不计入重建损失。

## 单卡训练与评估

```bash
cd /mnt/data1/workspace-whk/robotics
source ./activate.sh
export CUDA_VISIBLE_DEVICES=2
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
python prepare_lift.py
python train_lift.py --steps 5000
python evaluate_lift.py
```

图像数据已存在时跳过 prepare；训练目录已存在时必须显式恢复或选择新目录：

```bash
python train_lift.py --steps 5000 --resume outputs/act-lift-50/last.pt
```

可恢复的一键入口：`bash run_lift.sh`。默认仅使用物理 GPU 2，
通过 `LIFT_GPU=0 bash run_lift.sh` 可选择其他单张 GPU。不会终止其他用户进程。

当前模型是官方 ACT 的小规模配置：ResNet-18、hidden_dim 256、
4 层编码器 / 4 层解码器、动作块长度 20、batch 32、BF16，约 21.87M 参数。
训练视觉骨干学习率 1e-5，其余 1e-4，KL 权重 10。
每 500 步验证并保存最近和最佳检查点，不按每个 epoch 堆积模型文件。
`best.pt` 按验证损失选取，不按测试成功率选取。

评估默认运行 10 个独立随机重置（种子 10000 起），每次预测执行 5 步后重新观察，
对 robosuite 自身的 Generator 设置种子，每回合完整重建场景，记录初态 SHA256。
最长 400 步。成功定义为 robosuite Lift 成功判定连续保持 5 个控制步（0.25 秒）。
另记录是否曾成功及首次成功步数。小样本评估是流程检查，不代表稳定总体成功率。
改变执行长度或模型后，应使用新的随机种子进行最终独立评估。
最初的 `eval/` 是未正确绑定 robosuite Generator 种子的随机烟雾检查，
仅用于验证流程；正式的可复现配对对照使用 `eval-final/`、种子 20000 起。

输出位置：

- `outputs/replay-*.mp4`：官方示范动作回放。
- `outputs/act-lift-50/config.json`：模型、数据划分与训练参数。
- `outputs/act-lift-50/metrics.jsonl`：训练 / 验证损失及耗时。
- `outputs/act-lift-50/best.pt`、`last.pt`：检查点。
- `outputs/act-lift-50/eval/results.json`：逐回合评估结果。
- `outputs/act-lift-50/eval/episode-*.mp4`：策略闭环视频。

20 条示范对照使用同一 50 条训练集的前 20 条，验证集保持一致：

```bash
python train_lift.py --train-demos 20 --steps 5000 --output outputs/act-lift-20
python evaluate_lift.py --checkpoint outputs/act-lift-20/best.pt --output outputs/act-lift-20/eval
```

此对照固定优化步数而非 epoch 数；正式报告应注明预算，并考虑重复随机种子。

正式配对评估与汇总命令：

```bash
python evaluate_lift.py --checkpoint outputs/act-lift-20/best.pt --output outputs/act-lift-20/eval-final --episodes 30 --seed 20000
python evaluate_lift.py --checkpoint outputs/act-lift-50/best.pt --output outputs/act-lift-50/eval-final --episodes 30 --seed 20000
python summarize_lift.py
```

汇总入口为 `outputs/RESULTS.md`，包含成功率、95% Wilson 区间和成功步数。
汇总脚本会验证两组每个回合的初态及场景 XML 完全一致后才生成对照报告。
`outputs/reset-check.json` 记录独立环境间的种子可复现检查；
`outputs/data-check.json` 记录数据维度、划分、标准化与 padding 检查。
