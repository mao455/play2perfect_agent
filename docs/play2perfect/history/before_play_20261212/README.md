# Play2Perfect Agent（私有研究）

本项目研究三相机RGB＋机器人本体下，自主程序与真实RL的接触技能。当前任务Tight-Insertion，尚未取得原生全任务成功或可重复RL收益。请先读AGENTS.md、docs/play2perfect/STATUS.md与BUILD.md。

实测入口：scripts/run --out runs/全新目录 --mode visual_v2 --episodes 4 --steps 2600；scripts/run-learning --out runs/全新目录 --decisions 4096 --train-seed 72 --env-seed 1112000。当前有活动训练时不要重复启动。依赖只读复用已核验Python/Isaac环境，环境和资产版本独立冻结于vendor。视频/轨迹/权重/私有指导不发布。

每个run保留输入、源码、配置、日志与逐例结果；旧失败与中断记录不覆盖。全部状态、成本缺口和恢复命令见STATUS。研究仍进行中，初始化、更新次数和代理奖励均不作为任务成功证明。
