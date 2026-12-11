# 当前：真实RL继续研究；首任务尚未完成

实际项目 /home/CNS2025331827/docs/play2perfect_agent，保持私有。日期按Asia/Shanghai为2026-12-12（任务始于12-11）。
源码源HEAD 2bfe82e5b5e06afa27fb216979068af56b860f01，54个环境/任务文件＋781个资产独立快照；原项目未写入，未加载旧专家或旧权重。
已核验三相机wrist_bracket_close v4，真实448×252 RGB uint8、120Hz物理/60Hz控制、29维动作；FK预测腕相机与实际标定差<0.4微米、<0.6微弧度。原生不是保证持物；实际无进展超时601步。
001–005与008真实接口/视觉程序共多例，原生成功仍0。修复IK float32差分和优化初猜越界；新增完整红块并集以减轻遮挡误检。台账runs/ledger.csv，成本runs/cost_totals.json由python scripts/summarize.py重算；当前汇总不包含正在运行的控制步。
006真实RL16次optimizer更新，9个完整原生回合0成功；RGB视频否定旧奖励0.1635m抬升代理。已停止该路线。Kit SIGINT绕过finally，尾部控制步只能登记4872–4902，19reset；本轮原始动作缓冲丢失，视频/部分诊断/训练前权重/512决策checkpoint保留。此缺口明确计入，不伪造精确成本；后续逐控制步持久日志及合作STOP。
007稳健代理零残差4例0/4；008轴对齐程序4例0/4。009同旧程序训练前配对开发因IK初猜越界中断，2336控制步/9reset；旧失败保留，不删除或当完整8例结果。012为仅修该数值问题的独立源码快照，原006快照不修改。
011第二RL路线2469控制步/13reset/415决策/16更新，6完整回合0成功；为应用已发现IK修复而合作checkpoint。results的complete仅指正常写盘，不表示4096目标批完成；实际415已明确。013从011 after权重继续，优化器重建并披露，4096决策是诊断批，不是结束条件。
活动：013 PID1254449（启动中/训练状态须查日志）；session98882。日志runs/013_learning.log，输出runs/013_ppo_repaired_continue。另检查会话84230是否有待处理旧配对进程，不能重复开Kit；所有入口flock串行。
下一实跑：013完成后同修复程序初始/最终权重的独立开发配对；继续依据接触与RGB误差定位改进。尚无终测、可重复RL收益或迁移结论，不宣称研究结束。
已验证入口scripts/run --out runs/全新目录 --mode visual_v2 --steps 2600 --episodes 4；RL入口scripts/run-learning --out runs/全新目录 --decisions 4096 --train-seed 72 --env-seed 1112000。恢复前先查PID/日志/已有输出；不要覆盖runs，也不要在当前训练仍活动时重复启动。

运行恢复更新：013卡在相机首渲染，SIGINT/TERM无效后仅终止本项目PID；0显式reset/0控制步，启动内部物理步未计量，墙钟见startup_failure.json。014新进程将Kit任务线程从2提高到4，原生物理线程仍2，已恢复真实交互；PID1255372，session50589。已超过6854控制步/32更新，仍运行，不是完成。旧仓库git status再次核对，与初始快照相同。
