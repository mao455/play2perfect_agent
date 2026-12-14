# 当前运行与恢复

唯一请求REQUEST.60hz.20261213.zh-CN.txt；长期边界见根AGENTS。当前110：runs/110_play_60hz_fast_parallel，PID2484695、launcher2484694，8个A环境，CUDA物理及异步CUDA PPO，无cycle上限。109已合作保存退出、receipt.error=false；110从109/latest.pt恢复权重和Adam，已产生自己的latest.pt。48项检查通过，实跑更新与时基通过；墙钟16.67ms截止仍未达。

入口scripts/run-play（scripts/run、train/run转向它）。默认训练8环境、执行1环境，--sim-device cuda:0、--learner-device cuda:0，独立缓存。共享Python只读，不安装或改包，不操作其他项目/真机。runs/simulator.lock仅串行化本项目，不得在活跃作业旁排队第二个模拟器。

必要修复部署先核对110的PID/cmdline，再写110/STOP合作保存；等receipt.error=false、PID退出、latest.pt存在后，用全新目录恢复。停止/保存/检查通过不代表学成。

```bash
cd /home/CNS2025331827/docs/play2perfect_agent
# 仅在110已退出、latest.pt存在且NEW目录不存在时
scripts/run-play --out runs/NEW --mode train --num-envs 8 --sim-device cuda:0 --learner-device cuda:0 --isolated-cache --checkpoint runs/110_play_60hz_fast_parallel/latest.pt
```

新run冻结源码、配置、请求与哈希，根文件修改不自动进入活跃进程。时基120Hz物理/60Hz控制与双actor/训练采样，24个触觉物理样本，每拍新增两次。默认每角色256×环境数的PPO目标受1024上限约束；minibatch256，整批取样、尾部保留，停止残余仍走同一学习器。CPU actor在拍边界接收完整权重和Adam快照，GPU学习不会修改正在推理的模型。

085仅复用兼容部分，不回放10Hz样本。后续136特征、intent_dim=4模型兼容时恢复Adam；语义不匹配的动力学按元数据重建，恢复都重新采样。gamma=.99、lambda=.95以0.1秒为基准，只在GAE按duration/.1换算一次。绝对指位不除六，原生平滑和延迟不重复换算。

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ../bc+rl_RSS/.venv_isaacsim/bin/python -m pytest tests -q
PYTHONPATH=src ../bc+rl_RSS/.venv_isaacsim/bin/python scripts/audit_play_60hz.py runs/FINISHED --out outputs/play_60hz_20261214/FINISHED
PYTHONPATH=src ../bc+rl_RSS/.venv_isaacsim/bin/python scripts/diagnose_play_load.py runs/ACTIVE --out outputs/play_60hz_20261214/ACTIVE --loaded-up
```

timebase包含实际设备，updates包含实际PPO样本、触觉梯度和条件重放，timing_summary保留最近3600拍分位及累计漏槽/连续超期；runtime_*分段区分传输、传感FK、原生模拟器、相机打包。连续因果证明按每个真正进入A训练的环境记录。first_lift仅是候选，必须读RGB、实际命令/FK/载荷与奖励。

历史106→107→108→109→110原样保留，不回流终测。2026-12-14用户明确授权私有GitHub同步，origin为mao455/play2perfect_agent；仅添加相关代码、配置、文档与精选小型证据，核实private后推送。大型轨迹、视频、权重留本机。
