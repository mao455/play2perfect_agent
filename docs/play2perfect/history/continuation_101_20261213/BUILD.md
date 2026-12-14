# 当前运行与恢复

唯一当前请求：REQUEST.60hz.20261213.zh-CN.txt。私有入口 scripts/run-play；scripts/run 与 train/run转向它。共享Python只读使用 ../bc+rl_RSS/.venv_isaacsim/bin/python；不安装/改包。项目锁 runs/simulator.lock串行化模拟器。

```bash
cd /home/CNS2025331827/docs/play2perfect_agent
scripts/run-play --out runs/NEW --mode train --checkpoint runs/091_play_60hz_load_maintenance/latest.pt
```

输出必须全新。默认6环境先全分配A，B未有真实持物起点不更新。默认无限续跑，STOP文件在每拍边界保存退出；--cycles只用于监控分段，现为60Hz拍数，非旧10Hz周期数，不能作为学成标准。前缀480拍=8s、回合1800拍=30s。实际时基固定120Hz物理/60Hz控制/60Hz策略，启动检查与逐拍断言禁止恢复成10Hz。

085 actor/critic/触觉编码器维度兼容时恢复权重和优化器；.1秒旧动力学不兼容，重建1/60秒预测器、清空旧样本与传感历史、重新采样。GAE基准gamma=.99/lambda=.95仍定义于.1s，内部duration换算一次。腕底层早已按1/60积分，手绝对位不缩放，原生平滑/0–2拍延迟不改。

先查本项目PID/heartbeat/锁；不操作其他作业。正常流记录每拍观测/调用/命令关联、连续无reset60拍120物理步、墙钟分位与超期。模型与源码快照随新run保存；实跑进度/已知障碍和最新核实恢复命令见STATUS。开发检查不触发对照或插入终测。


本轮实际续跑链：085→087（逐拍）→088（异步视觉/PPO）→089（落稳/遮挡可判性）→090（短目标）→091（手部探索维持与实际提交时戳）。每个run独立目录、源码与哈希保留；STOP为部署下一修复的合作边界，不是学成或固定批次结束。当前活跃状态先查STATUS与对应heartbeat/pid/receipt，禁止与现存模拟器重复启动。

090把特征130扩为136：旧本体/视觉列及64维触觉列原样搬移，新六列零初始化；A/B零条件前后输出实测最大误差0。输入形状改变时重建优化器/动力学，不恢复旧采样。后续136维检查点恢复兼容优化器。091的探索幅度兼容转换仅进行一次；gamma换算仍只有advantages内部的duration/.1。

核查命令：
```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src ../bc+rl_RSS/.venv_isaacsim/bin/python -m pytest tests -q
PYTHONPATH=src ../bc+rl_RSS/.venv_isaacsim/bin/python scripts/audit_play_60hz.py runs/FINISHED --out outputs/play_60hz_20261213/FINISHED
PYTHONPATH=src ../bc+rl_RSS/.venv_isaacsim/bin/python scripts/diagnose_play_load.py runs/ACTIVE --out outputs/play_60hz_20261213/ACTIVE --loaded-up
```

timing_summary.json含每环境无reset60拍证明及全部墙钟分位/超期；attempt_summary.json含阶段进入/可判/通过、尝试与PPO真实样本。首次early_lift候选自动保存检查点、帧图、前后日志索引与60拍后续恢复点，仍须复核RGB才能声称可信离台。
