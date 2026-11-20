# PJ7 Panda Push‑T：AI/组员复现手册

本文档面向第一次接触本项目的人或代码型 AI。目标是让复现者仅凭本源码包、固定的上游链接和一张 NVIDIA GPU，重新生成数据、训练 ACT，并按完全相同的协议评估三条实验线。

## 0. 必须先理解的边界

- 本项目运行于 **MuJoCo + robosuite + Panda**，不是官方 RoboDojo。
- 三条实验线分别是 `PandaPushT`、`ShapeMixPush`、`PandaPushTRandom`。
- 示范由规则专家读取 MuJoCo 真值并闭环生成；ACT 只读取两路 RGB 和 9 维机器人状态。
- 数据合成和从头训练允许出现用户所说的不确定性。除此以外，不允许擅自修改阈值、seed、任务范围、执行长度、相机、分辨率或挑选测试回合。
- GPU、驱动、CUDA、cuDNN 和 PyTorch kernel 不同时，不能承诺逐 bit 相同。使用同一份 HDF5 与同一检查点时，环境与评估协议应一致；最终指标应按本手册的验收方式报告。

## 1. 源码与上游版本

本包只包含我们编写/修改的代码；不要从本包中寻找完整 ACT 或 robosuite 源码。

```bash
git clone https://github.com/tonyzhaozh/act.git third_party/act
git -C third_party/act checkout 742c753c0d4a5d87076c8f69e5628c79a8cc5488

git clone https://github.com/ARISE-Initiative/robosuite.git third_party/robosuite
git -C third_party/robosuite checkout 824ac14cefcfb7ec125fe5eb2e0bad7364466154

git -C third_party/act apply ../../patches/act-variable-dim.patch
```

固定链接：

- ACT：<https://github.com/tonyzhaozh/act/tree/742c753c0d4a5d87076c8f69e5628c79a8cc5488>
- robosuite：<https://github.com/ARISE-Initiative/robosuite/tree/824ac14cefcfb7ec125fe5eb2e0bad7364466154>
- RoboDojo（仅背景对比，没有用于当前结果）：<https://github.com/robodojo-benchmark/RoboDojo>

## 2. 实际运行环境

最终三条 Push‑T 实验的实际运行环境，而非旧 `requirements.lock.txt` 中的历史环境：

```text
OS                 Linux x86_64
Python             3.11.18
GPU                NVIDIA A100 80GB PCIe
NVIDIA driver      535.216.03
PyTorch            2.7.0+cu118
torchvision        0.22.0+cu118
CUDA runtime       11.8
cuDNN               9.1.0
MuJoCo              3.3.0
NumPy               1.26.4
h5py                3.16.0
OpenCV headless     4.11.0.86
PyOpenGL            3.1.10
imageio             2.38.1
imageio-ffmpeg      0.7.0
Shapely             2.2.0
SciPy               1.17.1
einops              0.8.2
```

推荐在空的 Python 3.11 环境中安装。不要安装整个服务器的 pip freeze；它包含大量与本项目无关的软件。

```bash
python -m pip install --upgrade pip
python -m pip install \
  torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-repro.txt
python -m pip install -e third_party/robosuite
```

ResNet‑18 使用 torchvision 的 `IMAGENET1K_V1` 权重。首次构建 ACT 时 torchvision 会下载 `resnet18-f37072fd.pth`；其 SHA256 应为：

```text
f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec
```

## 3. 激活环境

从复现包根目录执行：

```bash
source ./activate_repro.sh
```

该脚本只设置本项目路径、缓存目录和 EGL 无窗口渲染；不会创建 Python 环境。检查：

```bash
python -c 'import torch, mujoco, robosuite; print(torch.__version__, mujoco.__version__, robosuite.__version__)'
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
```

训练与评估时必须只暴露一张 GPU：

```bash
export CUDA_VISIBLE_DEVICES=0
```

## 4. 三个任务的精确定义

### 4.1 基础 `PandaPushT`

- 红色 T 推到绿色 T。
- 初始 XY：`[-0.13,-0.055]` 到 `[-0.08,0.055]`。
- 目标角：`[-0.30,0.30]` rad，约 ±17°。
- 初始角相对目标误差：±0.15 rad。
- 推送距离：0.11–0.16 m。
- 无干扰物。

### 4.2 `ShapeMixPush`

- 每次 hard reset 在 T、L、I 中选择一种。
- 红色物体与绿色目标几何一致。
- 位置和角度分布继承基础任务。

### 4.3 `PandaPushTRandom`

- 仍然只推 T。
- 目标角覆盖 `[-π,π]`，即 360°。
- 起点和目标覆盖更大的桌面区域。
- 每回合随机放置 8 个有碰撞的实体干扰物。
- 这是 RoboDojo-inspired 自建任务，不是 RoboDojo 官方结果。

三者共同成功标准：IoU ≥ 0.85、物体直立、物体仍在桌面。

## 5. 专家怎样生成数据

`push_t_expert.py` 是规则闭环专家，不是神经网络。每一步读取物体、目标和 Panda 末端的 MuJoCo 精确状态，依次执行：

```text
approach -> descend -> push -> release
```

专家能看到物体与目标精确位置/角度、IoU 和接触信息。ACT 不能；ACT 只看到：

```text
agentview RGB                 3×H×W
robot0_eye_in_hand RGB        3×H×W
robot0_eef_pos                3
robot0_eef_quat               4
robot0_gripper_qpos           2
```

动作是 7 维 OSC_POSE 增量：3 维平移、3 维旋转、1 维夹爪。

只有同时满足下列条件的轨迹写入 HDF5：

```python
stable_steps >= 20
contact_steps > 0
initial_iou < 0.1
```

HDF5 结构：

```text
attrs: env_args, cameras, state_keys, size, splits, source
train/demo_<seed>/images
train/demo_<seed>/state
train/demo_<seed>/actions
train/demo_<seed>/simulator_states
valid/demo_<seed>/...
```

## 6. 从空目录生成数据

所有命令都在包根目录执行。

### 基础 Push‑T：50 train + 10 valid

```bash
python -u collect_push_t.py \
  --output data/push_t/images_50.hdf5 \
  --train-demos 50 --valid-demos 10 --size 96 --horizon 250
```

### ShapeMix：90 train + 18 valid

```bash
python -u collect_shape_mix.py \
  --output data/shape_mix/images_90.hdf5 \
  --train-demos 90 --valid-demos 18 --size 96 --horizon 250
```

### 随机化：120 train + 24 valid

```bash
python -u collect_push_t_random.py \
  --output data/push_t_random/images_120.hdf5 \
  --train-demos 120 --valid-demos 24 --size 96 --horizon 300
```

原始数据文件参考 SHA256（精确相同环境和确定性合成时用于强校验；跨 MuJoCo/渲染版本不同时只做信息记录）：

```text
c7365736315700b198d8c2e4238a19e761e464f33a2acd0929f441a5a0d83692  data/push_t/images_50.hdf5
ba61e7d8fc0da9e92638fac9c294fc4b23c0f044b14625e12ea604623805fcfe  data/shape_mix/images_90.hdf5
d75739736abbf70ecd334b084c9a8c2bf23fa506f61f2be048d2fbee71b39023  data/push_t_random/images_120.hdf5
```

运行 `python inspect_dataset.py <hdf5>` 检查结构、数量、维度和质量统计。

## 7. ACT 模型与损失

共同配置：

```text
state_dim=9, action_dim=7, num_queries=20
two ResNet-18 backbones, ImageNet initialization
hidden_dim=256, nheads=8, feedforward=1024
4 transformer encoder layers, 4 decoder layers
batch=32, AdamW, weight_decay=1e-4
ACT learning rate=1e-4; backbone learning rate=1e-5
gradient clipping=1.0; BF16 autocast; TF32 matmul
```

从轨迹随机采样时刻 t，监督未来 20 个专家动作。轨迹尾部复制最后动作补齐，但 padding 不计入重建损失。

总损失：

```text
L = L_action + 10 * L_KL
L_action = masked mean absolute error over valid 7-D actions
L_KL = -0.5 * mean(sum(1 + logvar - mean^2 - exp(logvar)))
```

具体实现以 `lift_common.py::losses` 和 `train_lift.py` 为准。

## 8. 训练命令

### 基础：先 5k，再低学习率续训到 15k

```bash
python -u train_lift.py --data data/push_t/images_50.hdf5 \
  --output outputs/act-push-t-50 --steps 5000 --train-demos 50 --seed 0

python -u train_lift.py --data data/push_t/images_50.hdf5 \
  --output outputs/act-push-t-50 --steps 15000 --train-demos 50 --seed 0 \
  --resume outputs/act-push-t-50/last.pt --learning-rate 0.00003
```

### ShapeMix：同样先 5k，再续训到 15k

```bash
python -u train_lift.py --data data/shape_mix/images_90.hdf5 \
  --output outputs/act-shape-mix-90 --steps 5000 --train-demos 90 --seed 0

python -u train_lift.py --data data/shape_mix/images_90.hdf5 \
  --output outputs/act-shape-mix-90 --steps 15000 --train-demos 90 --seed 0 \
  --resume outputs/act-shape-mix-90/last.pt --learning-rate 0.00003
```

### 随机化：从头训练 20k

```bash
python -u train_lift.py --data data/push_t_random/images_120.hdf5 \
  --output outputs/act-push-t-random-120 --steps 20000 \
  --train-demos 120 --seed 0
```

训练每 500 步在固定采样协议下验证，`best.pt` 按最低验证总损失选择，而不是按测试成功率选择。禁止看测试结果后改选检查点。

## 9. 正式闭环评估命令

基础与 ShapeMix 保持原正式协议：每次预测执行 5 步；随机化执行 1 步以获得更强视觉反馈。

```bash
python -u evaluate_lift.py \
  --checkpoint outputs/act-push-t-50/best.pt \
  --output outputs/act-push-t-50/eval-final-rerun \
  --episodes 30 --seed 30000 --horizon 400 --execute 5 --hold-steps 20

python -u evaluate_lift.py \
  --checkpoint outputs/act-shape-mix-90/best.pt \
  --output outputs/act-shape-mix-90/eval-final \
  --episodes 30 --seed 40000 --horizon 400 --execute 5 --hold-steps 20

python -u evaluate_lift.py \
  --checkpoint outputs/act-push-t-random-120/best.pt \
  --output outputs/act-push-t-random-120/eval \
  --episodes 30 --seed 40000 --horizon 400 --execute 1 --hold-steps 20
```

不要把三个任务的 execute 参数写成相同值后声称复现了原结果。

## 10. 原实验参考结果

```text
任务                 best step   正式持续成功   成功率    平均最终 IoU
PandaPushT             4500         14/30        46.7%       0.819
ShapeMixPush          10500         12/30        40.0%       0.774
PandaPushTRandom      18000          2/30         6.7%       0.346
```

ShapeMix 按形状：T 4/8、L 4/11、I 4/11。随机版另有 3/30 回合曾瞬时达到成功阈值，但只有 2/30 保持满 20 步。

原最佳检查点 SHA256（本包不包含权重）：

```text
b015552ebce5ef73a96c74a92fe020a8a859fcd9933e13d857ae7c2d5566ebeb  act-push-t-50/best.pt
a4691a8daf091489d4480ae5e209f548b16fb6679da49cbe781ecbb803aa7702  act-shape-mix-90/best.pt
3f37bbe4538b2046a59dfc5893e24aa797f6d2e1f75521beceb31ce7f8b313cb  act-push-t-random-120/best.pt
```

## 11. 验收等级

### A. 强复现

- 上游提交、ACT patch、依赖版本、数据 SHA256、检查点 SHA256 全匹配。
- 对固定 seed 的环境 reset，初态 hash 与参考 `reference_results/**/results.json` 相同。
- 逐回合 success、first_success_step 和指标一致；视频像素允许受编码器影响。

### B. 从头训练复现

- 数据结构和参数完全一致；若数据 SHA256 因允许的数据合成不确定性不同，应保存并报告新的 hash。
- 训练过程无 NaN，模型参数量约 21.87M，训练/验证 loss 数量级合理。
- 用预注册的 30 个测试 seed 和原 execute/hold 参数，不允许重抽“更好看的”seed。
- 成功率属于小样本二项统计，单次训练可能波动。必须报告成功次数/30、平均最终 IoU、平均最大 IoU和完整逐回合结果，而不是只给最好视频。

### C. 仅功能复现

- 先用 `--train-demos 2 --valid-demos 1` 生成 smoke 数据；训练几十步；评估 1 回合。
- 仅证明环境、数据、模型和评估链路可运行，不能与正式数字比较。

## 12. 禁止的“伪复现”

- 把专家真值坐标输入 ACT。
- 将失败测试回合删掉或更换测试 seed。
- 降低 IoU 0.85 或连续保持 20 步的门槛。
- 混用训练与验证轨迹，或用测试成功率选 checkpoint。
- 把自建随机化任务称为官方 RoboDojo 结果。
- 只展示专家视频，声称那是 ACT 策略输出。

## 13. 给 AI 的推荐执行顺序

1. 完整阅读本文档、`SOURCE_MAP.md` 和 `patches/act-variable-dim.patch`。
2. 克隆固定上游提交并应用 patch。
3. 创建 Python 3.11 环境，安装固定核心依赖。
4. `source activate_repro.sh`，运行 `python preflight.py`。
5. 先运行 2+1 条 smoke 数据和几十步训练，确认链路。
6. 按第 6 节生成正式数据并记录 SHA256。
7. 按第 8 节训练，不改变超参数。
8. 按第 9 节一次性评估固定 seed。
9. 使用 `inspect_results.py` 输出统一摘要，并与 `reference_results/` 对照。
10. 保存环境版本、数据 hash、权重 hash、完整日志与失败视频。

若任何一步失败，先报告命令、完整错误、环境版本和当前 hash，不要静默修改任务定义绕过错误。
