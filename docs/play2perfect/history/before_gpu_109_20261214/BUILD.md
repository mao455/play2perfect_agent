# 当前运行与恢复

唯一请求：REQUEST.60hz.20261213.zh-CN.txt。先读STATUS及实际PID/heartbeat/receipt，禁止在活跃作业旁排队重复启动。共享Python只读使用，不安装/改包；仅本项目runs/simulator.lock串行化。保持私有。

实际入口scripts/run-play（scripts/run、train/run转向它）。默认1环境，独立缓存开启；显式--num-envs可改并行数，但本机近期6/3环境原生初始化阻塞，1环境独立缓存已恢复。缓存全部在新run内，未改共享依赖/其他进程。

```bash
cd /home/CNS2025331827/docs/play2perfect_agent
# 仅在STATUS所列进程已退出且最新检查点存在时；NEW必须不存在
scripts/run-play --out runs/NEW --mode train --num-envs 1 --isolated-cache --checkpoint runs/108_play_60hz_workspace_rgb/latest.pt
```

默认无cycle上限，STOP文件在拍边界合作保存退出，只为用户停止/必要修复部署；停止或固定段结束不是学成。所有新run冻结源码、配置、请求、哈希。新策略持续以120Hz物理/60Hz控制/60Hz训练采样及actor运行，启动打印解析值并逐拍断言。

初始085仅复用兼容权重，10Hz样本不得回放；后续同维模型可恢复优化器。136维特征、24样本触觉、intent_dim=4（加载必须读元数据）。新增意图参数时旧零意图actor/value输出保持兼容、优化器重建。旧动力学/动作适配不匹配则重建，恢复清空视觉校准与所有采样缓存。gamma基准不改，duration/.1仅在GAE内换算一次。原生绝对指位、平滑和0/1/2控制拍延迟不重复缩放。

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src ../bc+rl_RSS/.venv_isaacsim/bin/python -m pytest tests -q
PYTHONPATH=src ../bc+rl_RSS/.venv_isaacsim/bin/python scripts/audit_play_60hz.py runs/FINISHED --out outputs/play_60hz_20261213/FINISHED
PYTHONPATH=src ../bc+rl_RSS/.venv_isaacsim/bin/python scripts/diagnose_play_load.py runs/ACTIVE --out outputs/play_60hz_20261213/ACTIVE --loaded-up
```

timing_summary记录60/60/120因果证据和墙钟分位/漏槽/最长超期；attempt_summary记录阶段与真实样本。first_lift自动保存的是候选，必须看RGB和实际回报。新录像分片便于实跑读取，timeline为skill_execution.frames.jsonl。检查点reload校验不是独立终测。

现场100启动原生reset阻塞后已合理终止并保留记录；101独立缓存恢复，未再处于该阻碍。历史过程存history/continuation_101_20261213，当前结论看STATUS。

当前更新目标由rollout_transitions_per_active_env=256乘实际角色环境数解析，见training_allocation.json；不是固定1536。105/106新增反馈与持物上下文检查点均保留兼容策略，只恢复兼容权重/优化器，新采样。

历史恢复链为106→107→108。107已合作退出；当前恢复源只使用108/latest.pt且必须先核实108退出。实时分位为最新3600拍，完整运行精确分位需离线流式审计timing.jsonl。

108部署记录：107因固定侧视裁边修复合作保存退出，随后新目录runs/108_play_60hz_workspace_rgb从107/latest.pt继续。本次启动已核实107 PID退出且receipt.error=false；108使用独立缓存、1环境，无cycle上限。代码检查42 passed；实际进程以STATUS和heartbeat为准。

当前活跃108 PID2467635（launcher2467634）；除为必要修复部署合作退出外继续运行。恢复只能在108已退出后使用108/latest.pt，保持新输出目录；不要在活跃作业旁启动第二个模拟器。107最终receipt.error=false，其恢复点原样保留。
