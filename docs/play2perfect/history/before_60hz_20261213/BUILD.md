# 当前 Play 入口、配置与恢复

私有项目路径：`/home/CNS2025331827/docs/play2perfect_agent`。当前实际入口为 `scripts/run-play`；兼容入口 `scripts/run` 与 `train/run` 均转向它。运行器在 `scripts/play_experiment.py`，合法观测与场景适配在 `src/p2p_agent/play_runtime.py`、`play_vision.py`、`play_skill.py`，双策略训练在 `play_learning.py`，可观测动力学和周期交接在 `play_handoff.py`。五指编码与同步 FK 采集在 `tactile.py`、`tactile_fk.py`。

运行使用只读共享环境 `../bc+rl_RSS/.venv_isaacsim/bin/python`（Python 3.11、IsaacSim 5.1、PyTorch 2.7）。没有安装包或修改该环境。`runs/simulator.lock` 串行化项目内模拟器任务。旧 `run-direct`、`run-learning`、`run-dexterity` 仅在明确历史回放参数下开放；旧队列、自动恢复终测及 `eval/run` 停止自动工作，不会默认安排对照或插入任务。

已实跑的恢复示例：

```bash
cd /home/CNS2025331827/docs/play2perfect_agent
scripts/run-play --out runs/NEW --mode train --checkpoint runs/085_play_random_goal_continuation/latest.pt
scripts/run-play --out runs/NEW_EXEC --mode execute --checkpoint runs/085_play_random_goal_continuation/latest.pt
PYTHONPATH=src ../bc+rl_RSS/.venv_isaacsim/bin/python scripts/audit_play_run.py runs/NEW
PYTHONPATH=src ../bc+rl_RSS/.venv_isaacsim/bin/python -m pytest tests -q
```

`NEW` 必须是全新的目录。训练默认 6 环境；执行默认 1 环境。也可显式提供 `--num-envs N`。480 控制步开放手/合法 A 局部起点前缀、1800 控制步技能回合时限和 24 个物理样本触觉窗口来自运行器配置。初始目标从第一个 RL 决策起随机采样。`--cycles N` 只设监控分段；默认 `--cycles 0` 持续运行，创建对应 run 目录下的 `STOP` 文件后，程序在规划周期边界刷新 buffer、保存检查点并退出。

恢复会加载 A/B 各自 actor、critic、触觉编码器、优化器、训练随机状态及兼容的预测器；新模拟环境重新 reset，因果传感和真实动作历史从新 episode 开始。输入/动作映射改变时会保留 actor 并重建可观测动力学模型。执行前会检查预测校准新鲜度，缺少近期有效视觉误差时重新采集，不信任旧 ready 标记。

最新训练检查点为 `runs/085_play_random_goal_continuation/latest.pt`，最终真实策略运行是 `runs/086_play_random_goal_execution/`。086 有 100 个双策略五步规划周期、1000 个候选步，实际交接 0；详见 `STATUS.md` 和 `outputs/play_tactile_review_20261212/acceptance_report.zh-CN.txt`。恢复时先核对具体 PID、heartbeat 和锁占用；不要把其他项目任务当成本项目进程操作。正常 receipt 包含启动与存储墙钟；083 另保留外部恢复收据。启动内部、传感器接入前的物理样本未计量；不能仅按日志静默推断卡死。

`configs/play_skill.json` 中 `implementation_metadata_not_overrides` 仅供阅读；实际常数由当前源码实现。运行会复制配置、非历史文档和源码快照并写入哈希、有效 IsaacSim 配置、传感审计、逐控制步回报、输入快照、episode 记录和 checkpoint。汇总用 `PYTHONPATH=src ../bc+rl_RSS/.venv_isaacsim/bin/python scripts/summarize_play.py --out outputs/play_tactile_review_20261212`。不得将固定步数、监控周期或汇总文件存在性作为学成条件。

源码/恢复检查通过后，运行旧契约检查仅为常规开发验证；本阶段不因该检查启动比较、消融、独立种子或原生插入测试。
