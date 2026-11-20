# 先读这里：PJ7 源码复现包

这是一个 **仅代码与文档** 的小型分发包，不包含数据集、模型权重、视频、Python环境、ACT源码或robosuite源码。

建议阅读顺序：

1. `REPRODUCE_FOR_AI.md`：从环境、数据、模型、损失、训练到评估的完整复现协议。
2. `SOURCE_MAP.md`：每个源码文件负责什么。
3. `patches/act-variable-dim.patch`：官方ACT的9维状态/7维动作适配。
4. `reference_results/`：原实验的小型配置、训练日志、数据报告和正式逐回合结果。
5. `MANIFEST_SHA256.txt`：包内每个文件的完整性校验。

快速开始：

```bash
git clone https://github.com/tonyzhaozh/act.git third_party/act
git -C third_party/act checkout 742c753c0d4a5d87076c8f69e5628c79a8cc5488
git clone https://github.com/ARISE-Initiative/robosuite.git third_party/robosuite
git -C third_party/robosuite checkout 824ac14cefcfb7ec125fe5eb2e0bad7364466154
git -C third_party/act apply ../../patches/act-variable-dim.patch

source ./activate_repro.sh
python preflight.py
```

之后严格按照 `REPRODUCE_FOR_AI.md` 的数据生成、两阶段训练和固定seed评估命令执行。

## 包内没有什么

- `third_party/act`：从固定GitHub提交克隆。
- `third_party/robosuite`：从固定GitHub提交克隆。
- `data/*.hdf5`：按固定seed本地合成。
- `outputs/*/best.pt`：按手册从头训练。
- ResNet‑18权重：由torchvision下载，手册提供SHA256。

## 结果命名

当前结果是 **MuJoCo + robosuite上的Panda Push‑T**。随机版只能称为“RoboDojo-inspired”，不能称为RoboDojo官方结果。
