# 本轮新增入口（2026-12-12）

已实跑：`scripts/run-direct` 的 collect/native eval/native train；`scripts/distill_direct.py`、`scripts/distill_cartesian.py`；合法记录重计和动作反事实审计。Cartesian 在线执行、双候选交接与局部课程已实际运行，方法收益未获支持。冻结物理审计尚未执行。

```bash
cd /home/CNS2025331827/docs/play2perfect_agent
scripts/run-direct --out runs/repro_direct_native_NEW --mode eval --episodes 8 --env-seed 1210000 --checkpoint runs/044_direct_ppo_pilot_s101/after.pt
/home/CNS2025331827/docs/bc+rl_RSS/.venv_isaacsim/bin/python scripts/audit_direct_action_change.py runs/044_direct_ppo_pilot_s101
python scripts/summarize_direct.py
```

所有实验输出必须新目录；实际运行源码复制到各自 source 并记录哈希，vendor只读链接到本项目锁定资产。新默认独立actor为122合法特征→29原生命令，131特征→28物理命令的Cartesian改进另标。`--warmup-steps`训练课程尚待实跑，禁止用于正式原生评测。

以下旧入口保持历史可复现：

# 来源、依赖与实测入口

项目 /home/CNS2025331827/docs/play2perfect_agent。来源 /home/CNS2025331827/docs/bc+rl_RSS，origin mao455/bcrl_visualTactile，upstream kushal2000/play2perfect；HEAD 2bfe82e5b5e06afa27fb216979068af56b860f01。来源预存未提交修改保留，结束时git status与初始快照一致。没有写入旧项目或修改共享依赖。
独立提取54个环境/任务定义文件、781个公开资产（约82MB）；源码与资产SHA在runs/000_setup。没有复制旧控制器、旧权重或动作数据。
只读复用 /home/CNS2025331827/docs/bc+rl_RSS/.venv_isaacsim/bin/python：Python3.11.15、isaaclab包0.54.3、IsaacSim5.1.0.0、torch2.7.0+cu128、numpy1.26.0、scipy1.15.3、gymnasium1.2.1、OpenCV4.11.0。RTX4090D 24GB；CPU物理、GPU渲染，Kit线程4、物理线程2。
模拟器入口通过runs/simulator.lock串行。所有输出目录必须全新；不能覆盖旧失败或评测。

下列入口已实跑；repro_*是建议使用的全新输出目录名，不是既有运行记录：
```bash
cd /home/CNS2025331827/docs/play2perfect_agent
scripts/run --out runs/repro_visual_new --mode visual_v2 --steps 2600 --episodes 4
train/run --out runs/repro_dexterity_new --source-root runs/031_dexterity_ppo_seed91/source --program complete_v4 --grasp-checkpoint runs/014_ppo_recovered_continue/after.pt --decisions 8192 --train-seed 91 --env-seed 1150000
eval/run --out runs/repro_final_new --condition full_learned --episodes 32 --env-seed 1160000
python scripts/summarize.py
```
train/run是已实跑scripts/run-dexterity的同脚本软链接，帮助入口也已检查；没有为了别名重复训练。eval/run已实际完成三条件终测，支持baseline、grasp_only、full_learned，并校验034冻结文件和权重。复用1160000测试集只叫结果复现，不能再称新的独立终测。
冻结程序可被复跑，不代表成功。读取STATUS和实际PID/receipt后再恢复；合作停止仅在确认本项目活动输出目录写STOP。013/037启动卡住曾需要终止本项目进程，失败与成本保留；未终止他人任务。
