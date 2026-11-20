本轮范围：基础 PandaPushT，仅推 T，无干扰物；未训练 ShapeMix 或全角度随机场景。

改动：
1. ACT 两个分支的 decoder 索引由 [0] 改为 [-1]；四层真实梯度检查通过。
2. 300 条训练示范，其中 150 条普通、150 条在执行中加入小幅平移扰动的纠偏示范；20 条独立验证示范。
   动作标签始终是规则专家的干净动作，实际执行时才加入扰动。只有符合原成功/接触条件的完整轨迹被接受。
3. 扩充版使用原生 160x160 两路 RGB；控制组使用原生 96x96，训练与执行分辨率一致。
4. batch32、15k 优化器更新、KL权重1、500步warmup、余弦LR从1e-4降至1e-5；backbone LR为其0.1倍。
5. 轻度图像对比度扰动；按固定验证采样的零潜变量推理动作MAE选择best。
6. 图像保留在主机内存，按批送GPU；本次GPU2，PyTorch显存上限8GiB，扩充版峰值allocated约1.013GiB。

正式协议：
控制组与扩充版均在seed20000..20009上比较execute1/5，各自选择execute5。
正式测试seed30000..30029、horizon400、IoU>=0.85且物体直立/在桌面、连续保持20步。
推荐模型只按验证结果选定；推荐冻结记录见 outputs/recommendation_before_test_review.json。
原始参考14/30来自源码包，不是本机重跑；当前Python3.12/Torch2.10与原Python3.11/Torch2.7不同。
这是组合改进实验，不能把增益单独归因于某一项。30回合是有限样本，未进行多训练seed重复实验。

文件：
outputs/final_report.json：正式指标、按验证选定的推荐模型、同初态配对结果。
outputs/comparison.csv：完整比较及Wilson 95%区间。
outputs/training_curves.png：训练与验证动作误差曲线。
outputs/improved_300/best.pt、last.pt：扩充版最佳与完整恢复检查点。
outputs/fixed_decoder_50_native96/best.pt、last.pt：原生96控制组。
outputs/*/test-execute5/：完整逐回合JSON、逐步指标和30段视频。
outputs/data_acceptance.json、data_audit.json：示范质量与数据哈希。
outputs/resolution_consistency_audit.json：原生96与160缩小到96的图像差异诊断。
outputs/*/artifact_acceptance.json：检查点、恢复状态和SwanLab离线日志读回核验。
logs/environment_versions.json：本机实际软件版本。
logs/source_sha256.json、experiment_source_v1.zip：冻结训练源码。
experiment_plan_v3.json：测试前修订的正式对照计划；早期缩图试验仅保留作诊断。
patches/act-project-complete.patch：包含维度适配与decoder修正的完整ACT补丁。

数据由4个HDF5分片组成，improved_300.hdf5使用外部链接；搬迁时须保留同目录的shard0..3.hdf5。
当前项目venv只读复用服务器已有的PyTorch等包；没有改动共享环境。迁移机器时需按版本记录重新创建环境。

重新训练到新的输出目录：
source ./activate_repro.sh
CUDA_VISIBLE_DEVICES=2 MUJOCO_EGL_DEVICE_ID=2 .venv/bin/python train_lift.py --data data/push_t/improved_300.hdf5 --output outputs/retrain-300 --steps 15000 --train-demos 300 --seed 0 --kl-weight 1 --warmup 500 --cosine --augment --best-metric inference_l1 --gpu-memory-gb 8

评估：
CUDA_VISIBLE_DEVICES=2 MUJOCO_EGL_DEVICE_ID=2 .venv/bin/python evaluate_lift.py --checkpoint outputs/retrain-300/best.pt --output outputs/retrain-300/test --episodes 30 --seed 30000 --execute 5 --horizon 400 --hold-steps 20 --gpu-memory-gb 8

GPU2是本次使用的设备；重跑时先按当时剩余显存选择卡，不停止其他人的进程。

最终正式结果（相同30回合、execute5）：原生96控制组12/30，平均最终IoU0.734876；扩充版30/30，平均最终IoU0.900558。两版全部初态和模型XML hash逐回合一致。30/30表示这30个固定测试回合，不代表所有未来场景必然成功。
