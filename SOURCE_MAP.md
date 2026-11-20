# 源码地图

## 核心环境与专家

- `push_t_env.py`：基础 Panda Push‑T 环境、T 几何、目标、IoU与成功判定。
- `shape_mix_env.py`：T/L/I 多形状环境。
- `push_t_random_env.py`：360°、大工作区和8个实体干扰物。
- `push_t_expert.py`：读取仿真真值的四阶段规则专家。
- `lift_common.py`：相机、状态、环境创建、ACT配置、归一化和损失函数。

## 数据生成

- `collect_push_t.py`：基础50+10示范。
- `collect_shape_mix.py`：ShapeMix 90+18示范。
- `collect_push_t_random.py`：随机化120+24示范。
- `evaluate_push_t_expert.py`：专家行为评估工具。

## 训练与评估

- `train_lift.py`：通用ACT训练器；文件名源自早期Lift实验，但三条Push‑T均使用它。
- `evaluate_lift.py`：通用闭环评估器；同理，文件名不代表只支持Lift。
- `evaluate_robustness.py`：视觉噪声等鲁棒性检查工具，不属于三条正式结果。
- `summarize_push_t.py`：Push‑T结果汇总辅助。
- `run_push_t.sh`、`run_push_t_random.sh`：便捷入口；正式复现以 `REPRODUCE_FOR_AI.md` 的显式命令为准。

## 上游适配

- `patches/act-variable-dim.patch`：使官方ACT从写死14维变为可配置9维状态和7维动作。
- 完整ACT与robosuite代码不在本包；固定GitHub提交见复现手册。

## 验证工具

- `preflight.py`：检查上游、patch结果、依赖、GPU、EGL和环境实例化。
- `inspect_dataset.py`：检查HDF5结构、shape、split和质量属性。
- `inspect_results.py`：统一汇总30回合正式评估。
- `reference_results/`：原实验配置、训练日志、数据生成报告和最终results.json；不含数据或权重。

## 非正式/历史文件

- `prepare_lift.py`、`run_lift.sh`、`summarize_lift.py`：早期Lift路线，非本次三条Push‑T结果所需。
- `requirements.lock.txt`：旧PyTorch 2.5.1环境历史记录；不要用它复现最终Push‑T实验。
- `PUSH_T.md`、`PUSH_T_RANDOM.md`：实验说明，可作为背景材料。
