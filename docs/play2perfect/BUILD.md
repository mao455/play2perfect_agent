# 来源、依赖与实测入口

项目 /home/CNS2025331827/docs/play2perfect_agent，私有。接续8066b50，运行冻结443dac9。任务来源 /home/CNS2025331827/docs/bc+rl_RSS，origin mao455/bcrl_visualTactile、upstream kushal2000/play2perfect，来源HEAD 2bfe82e5b5e06afa27fb216979068af56b860f01。本项目锁定提取54个环境文件、781个公开资产约82MB；未复制作者控制器/权重，也未写旧项目。
只读复用 bc+rl_RSS/.venv_isaacsim/bin/python：Python3.11.15、IsaacLab0.54.3、IsaacSim5.1.0.0、torch2.7.0+cu128、numpy1.26.0、scipy1.15.3、OpenCV4.11.0。RTX4090D24GB，CPU物理/GPU渲染；Kit4线程、物理2线程。模拟器由runs/simulator.lock串行；共享GPU上其他项目不动。没有安装/修改共享依赖、购买算力或发布。
当前A入口scripts/run-direct的collect/train/eval和三种action-space均已实跑；train/run及eval/run保留旧D91/旧冻结入口，不能混称新A。下列命令的参数组合已实跑，repro_NEW必须替换成全新目录名：
```bash
cd /home/CNS2025331827/docs/play2perfect_agent
scripts/run-direct --out runs/repro_NEW --mode eval --episodes 32 --env-seed 1220000 --checkpoint runs/054_synergy_pinch_ppo_s103/after.pt --action-space cartesian_synergy --handoff continuous --freeze runs/060_final_freeze_direct/protocol.json --condition after_continuous --physical-audit
scripts/run-direct --out runs/repro_train_NEW --mode train --decisions 8192 --env-seed 1203000 --train-seed 103 --checkpoint runs/050_synergy_dagger_initial/initial.pt --action-space cartesian_synergy --reward pinch
eval/run --out runs/repro_legacy_NEW --condition full_learned --episodes 32 --env-seed 1220000
python scripts/summarize_direct.py
```
重用既有测试清单只能叫复现，不能当新独立终测。所有输出必须新目录；冻结器校验运行源码/资产/权重。070早探针使用其独立source脚本和protocol，不能拿主runner假装同一变体。
当前本项目无活动模拟器或队列。恢复先读STATUS、pid/heartbeat/process_receipt，不能重复已有输出。若初始化缓慢，先核验真实进度；054曾自行恢复。只有确认本项目进程后才允许合作STOP/恢复，保留失败与成本，不终止别人任务。环境不随归档打包；复现依赖上述已安装版本。
