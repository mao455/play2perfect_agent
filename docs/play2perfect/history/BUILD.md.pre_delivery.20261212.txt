# 来源与实测构建

项目 /home/CNS2025331827/docs/play2perfect_agent。来源 /home/CNS2025331827/docs/bc+rl_RSS，origin mao455/bcrl_visualTactile，upstream kushal2000/play2perfect，HEAD 2bfe82e5b5e06afa27fb216979068af56b860f01。来源预存未提交修改有快照，未写入旧项目。
依赖只读复用 /home/CNS2025331827/docs/bc+rl_RSS/.venv_isaacsim/bin/python：Python3.11.15、isaaclab包0.54.3、IsaacSim5.1.0.0、torch2.7.0+cu128、numpy1.26.0、scipy1.15.3、gymnasium1.2.1、OpenCV4.11.0。无安装或共享环境更改。RTX4090D 24GB；CPU物理、GPU渲染，Kit任务线程4、物理线程2。
只提取54个环境/任务定义文件，不继承旧控制器。781个公开资产已复制为82MB独立快照；源码/资产SHA清单在runs/000_setup。运行生成资产缓存使用独立临时位置。相机原始设施按来源哈希复用。
所有模拟器通过runs/simulator.lock串行。运行目录必须全新，不覆盖历史。以下入口已实跑；运行成功不等于任务成功：

```bash
cd /home/CNS2025331827/docs/play2perfect_agent
scripts/run --out runs/全新基线目录 --mode visual_v2 --steps 2600 --episodes 4
scripts/run-learning --out runs/全新训练目录 --decisions 4096 --train-seed 72 --env-seed 1140000
scripts/run-learning --out runs/全新完整开发目录 --program complete_v2 --checkpoint runs/014_ppo_recovered_continue/after.pt --decisions 4000 --eval-episodes 16 --env-seed 1130000
python scripts/summarize.py
```

complete_v2正在实跑，尚无完成结果。train/run和eval/run尚无稳定候选默认入口。不要把上面目录中文占位符当成已经存在的输出，也不要在恢复时重用旧目录。
合作停止：仅对已确认属于本项目的目标运行创建其STOP文件，程序在下一决策边界保存；不要向他人进程发信号。继续训练须保存来源权重、优化器是否恢复和新训练随机流条件。来源快照通过--source-root载入，实际加载来源需同时登记。

新增实跑入口scripts/run-dexterity已完成028零29维技能残差、固定014抓取、完整16回合评测，原生0/16。130维输入与29维技能接口接通；真实29维技能训练尚在队列031中，不能称已验证训练。该入口仍是开发入口，尚无最终稳定train/run、eval/run默认版本。
