# 当前运行与恢复

唯一请求：REQUEST.60hz.20261213.zh-CN.txt。先读STATUS并核实实际PID、heartbeat、receipt。共享Python只读使用，禁止改包、其他项目或真机；runs/simulator.lock只串行化本项目模拟器，禁止旁路重复排队。

当前109：runs/109_play_60hz_gpu_parallel，PID2475054、launcher2475053，4个A环境、CUDA物理及异步CUDA PPO，无cycle上限。108已合作保存退出，receipt.error=false；109从108/latest.pt恢复兼容模型与优化器，已产生自己的latest.pt。代码检查46 passed，真实CUDA更新已发生，60Hz模拟时基通过；墙钟实时性未达标，详见STATUS。

实际入口scripts/run-play（scripts/run、train/run转向它），默认训练4环境/执行1环境、独立缓存、--sim-device cuda:0与--learner-device cuda:0。设备不可用时报错，不静默回CPU。PPO每实际分配环境256条转移，minibatch256、3个epoch；停止剩余样本走相同学习器。CPU actor及合法FK保留逐拍低延迟路径。

必要修复部署先核对109的PID/cmdline，再写109/STOP请求拍边界保存退出；等待receipt.error=false、PID退出、latest.pt存在，随后才用全新目录恢复。不得把停止/检查通过视为学成。

```bash
cd /home/CNS2025331827/docs/play2perfect_agent
# 仅在109已退出、latest.pt存在且NEW目录不存在时
scripts/run-play --out runs/NEW --mode train --num-envs 4 --sim-device cuda:0 --learner-device cuda:0 --isolated-cache --checkpoint runs/109_play_60hz_gpu_parallel/latest.pt
```

所有新run冻结源码/配置/请求与哈希，根文件修改不会自动进入运行中作业。120Hz物理/60Hz控制、双actor与训练采样、24触觉历史、两次物理新增样本均启动断言并逐拍核查。timebase.json包含实际设备；updates.jsonl包含learner_device、实际样本数、条件重放与触觉梯度；timing_summary按最近3600拍给墙钟分位与累计超期，完整历史在timing.jsonl。

085仅复用兼容部分，不回放10Hz样本。后续136特征、intent_dim=4模型兼容时恢复Adam；视觉/动力学语义变化时按元数据重建，所有恢复都重新采样。gamma=.99、lambda=.95以0.1秒为基准，仅GAE按duration/.1换算一次。绝对指位不除六，原生平滑/延迟不重复换算。

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ../bc+rl_RSS/.venv_isaacsim/bin/python -m pytest tests -q
PYTHONPATH=src ../bc+rl_RSS/.venv_isaacsim/bin/python scripts/audit_play_60hz.py runs/FINISHED --out outputs/play_60hz_20261214/FINISHED
PYTHONPATH=src ../bc+rl_RSS/.venv_isaacsim/bin/python scripts/diagnose_play_load.py runs/ACTIVE --out outputs/play_60hz_20261214/ACTIVE --loaded-up
```

first_lift保存的是候选，必须结合RGB、真实指令/FK/载荷及实际回报判断；未知和未触达不能记失败。历史106→107→108→109的权重、轨迹和报告原样保留，不回流终测。当前实际GPU占用提高，但有效尝试/分钟与墙钟截止仍是待解决问题。

2026-12-14用户已明确授权私有GitHub上传，origin指向mao455/play2perfect_agent；仅提交相关代码、配置、文档和精选小型回执。提交前核查isPrivate=true及暂存文件，禁止git add .吞入大体积outputs，禁止公开发布。
