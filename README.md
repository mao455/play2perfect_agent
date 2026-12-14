# Play 技能预训练（私有）

当前先让 A 反复抓起、持稳和交付，再从 A 实际提供的可信持物状态推进 B。物理120 Hz，A/B逐拍推理、控制和训练采样60 Hz；三RGB几何可异步，五指触觉保留24个物理样本。当前只有A分配训练环境，B保留同拍触觉推理。

唯一请求见[当前60 Hz续跑指令](docs/play2perfect/REQUEST.60hz.20261213.zh-CN.txt)，长期边界见[AGENTS.md](AGENTS.md)。保持私有；2026-12-14用户已授权上传相关文件至私有GitHub。不操作真机或其它项目，不做对照、消融或插入终测。

| 文档 | 内容 |
| --- | --- |
| [STATUS](docs/play2perfect/STATUS.md) | 带核验时间的进程、真实采样、阶段机会、阻碍与证据 |
| [BUILD](docs/play2perfect/BUILD.md) | 实际启动入口、环境、合作保存与恢复命令 |
| [ARCHITECTURE](docs/play2perfect/ARCHITECTURE.md) | 60 Hz时基、传感边界、异步训练与交接结构 |
| [METHODS](docs/play2perfect/METHODS.md) | 前缀课程、奖励时间尺度、失败分支与修复依据 |

| 策略与执行代码 | 作用 |
| --- | --- |
| [run-play](scripts/run-play) / [play_experiment.py](scripts/play_experiment.py) | 唯一启动路径，逐拍双actor、真实命令、PPO样本、记录与恢复 |
| [play_learning.py](src/p2p_agent/play_learning.py) | 触觉actor/critic、条件概率、按秒GAE、异步PPO与兼容权重恢复 |
| [play_intent.py](src/p2p_agent/play_intent.py) | 持续意图的真实采样记账；每拍仍重新运行低层actor |
| [play_skill.py](src/p2p_agent/play_skill.py) | 合法观测、短目标、抓持上下文、实际奖励和直接目标适配 |
| [play_runtime.py](src/p2p_agent/play_runtime.py) | 120 Hz物理、每拍两次触觉、实际执行历史及RGB采集 |
| [play_vision.py](src/p2p_agent/play_vision.py) / [camera_rigs.py](src/p2p_agent/camera_rigs.py) | 异步RGB几何、裁边拒收及Play专用取景标定 |
| [play_monitor.py](src/p2p_agent/play_monitor.py) | 60拍因果证明、墙钟超期、阶段进入/可判/通过与有效尝试 |
| [play_handoff.py](src/p2p_agent/play_handoff.py) | 30步预测视野和实际交界复核；未执行预测不进入PPO |

各run保存实际运行的`source/`、`source_hashes.json`、`request.json`、`timebase.json`、`training_allocation.json`和检查点；根目录后续改动不会热更新活跃进程。运行中的最新计数见STATUS所列run里的`heartbeat.json`、`attempt_summary.json`、`timing_summary.json`与`updates.jsonl`，STATUS是核验快照。

2026-12-14：代码已支持显式CUDA物理与异步PPO、8个并行训练环境；CPU actor仍逐拍重新推理，120/60Hz时基不变。48项检查通过。实际运行、GPU利用率与恢复方式以STATUS/BUILD为准；16.67ms墙钟截止仍须单独核验，稀疏抬升候选不等于稳定成功。私有仓库为https://github.com/mao455/play2perfect_agent，历史快照保留在history、runs和outputs。

当前加速版本110使用解析腕Jacobian、批量传感FK与合并传输，PPO每批最多1024个真实样本，保留尾部。正常训练吞吐及恢复方式以STATUS/BUILD为准。
