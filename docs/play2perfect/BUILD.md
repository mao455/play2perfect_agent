# 新入口与恢复

本项目私有，依赖只读复用/home/CNS2025331827/docs/bc+rl_RSS/.venv_isaacsim/bin/python（Python3.11、IsaacSim5.1、torch2.7）。不修改共享依赖。vendor/play2perfect保留原锁定54环境文件与资产，不改历史冻结。

新入口scripts/run-play（开发中，尚未实跑）；scripts/run和train/run转向Play。旧run-direct/run-learning/run-dexterity及eval/run只作明确历史复现，默认拒绝启动；历史自动队列停用。不再自动接续对照/插入终测。

运行使用新runs目录和本项目simulator.lock；记录完整有效配置/输入schema/源哈希/检查点/日志。恢复需使用最新新路径检查点与新的输出目录，禁止覆盖旧run。训练暂停/继续方法和实测命令将在首次运行后补全。

已实测传感器探针：073三环境/360控制，074六环境/360控制；075发现初始无视觉年龄触发过早reset，保留756控制并在首次训练前停止修复。076正在运行双独立RL训练。
```bash
scripts/run-play --out runs/全新名称 --mode train --cycles 600
scripts/run-play --out runs/全新名称 --mode train --checkpoint runs/076_play_dual_train/latest.pt --cycles 600
scripts/run-play --out runs/全新名称 --mode execute --checkpoint runs/最新训练/latest.pt --cycles 240
```
cycles只是监控分段，绝非技能完成判断；默认0持续运行，写该run/STOP可在决策边界存盘退出。继续用新目录，恢复两个actor/critic/触觉编码器、优化器及RNG；真实环境新reset、因果历史清空，不能称逐物理状态无缝恢复。预测器结构升级会显式重建并记录迁移；跨reset不保留PPO残缺序列。最新已实跑命令与进展以STATUS为准。
