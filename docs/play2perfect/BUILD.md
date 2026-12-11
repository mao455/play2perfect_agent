# 来源与构建

源 /home/CNS2025331827/docs/bc+rl_RSS，origin mao455/bcrl_visualTactile，upstream kushal2000/play2perfect；HEAD 2bfe82e5b5e06afa27fb216979068af56b860f01。
现有 Python 依赖线索为源仓库 .venv_isaacsim；尚未完成运行验证。仅复用环境/资产/相机，禁止加载旧任务控制和权重。
祖先 /、/home、/home/CNS2025331827、docs 均无 AGENTS.md/AGENTS.override.md。本项目根 AGENTS.md 生效，子目录无覆盖。旧仓库指导仅历史/只读来源范围。
待实际运行后补充入口；不得将历史命令当本项目已验证命令。

已核对安装：Python3.11.15，isaaclab包版本0.54.3，isaacsim5.1.0.0，torch2.7.0+cu128，numpy1.26.0，gymnasium1.2.1；与旧安装文档标称版本不同。无新增依赖或共享环境改动。首次运行：scripts/run --out runs/001_rgb_action_probe --steps 180，结果进行中。
\n资产已由只读引用进一步复制为独立781文件/82MB快照，逐文件SHA在runs/000_setup/assets_manifest.json，避免源文件后改。所有仿真入口用项目内flock串行持有模拟器；无研究机系统配置改动。scripts/run-learning正在执行真实PPO，尚未验证完成。\n