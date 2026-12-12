# 当前接口与执行路径

vendor/play2perfect保持锁定任务、公开资产和三相机设施。RGBAssembly保留原生reset、物理、随机化、动作、评分、终止；内部特权观测/dense reward丢弃。合法packet只有三RGB、canonical qpos/qvel、相机帧计数和自身控制时间；策略没有env引用。
新策略在direct.py/cartesian.py，执行入口scripts/run-direct。Tracker从合法RGB和FK更新因果记忆；DirectActorCritic直接输出命令/物理速度与手目标，通用有界IK转原生29维。TransportB只读相同合法packet并生成独立候选。训练初始化的自制程序教师只在采集/监督阶段使用，部署A路径不调用它。
A/B每6个60Hz控制步（10Hz模拟时间）读取同一packet，工作线程独立计算；主执行器等待两候选后选择A、B或18步连接轨迹。每控制步更新实际动作历史和本体，候选保持年龄0–5步有日志。记录A/B计算起止墙钟与实际重叠、相机帧号、native时间、唯一命令、归属、原生命令单位和qvel；不声称已满足真实机器人实时截止期，B有数百毫秒墙钟尾延迟。原生0–3步随机延迟保留，不读取延迟索引作为输入。
每run创建新目录，复制实际src/scripts并保存哈希、初始/末checkpoint、决策、逐控制步issued/completed、三路同步视频、原始关键RGB和成本收据。8192决策训练批结束不等于研究完成。课程/无效前缀的控制步照计，优化计数与监督更新分开。
frozen_audit.py的验证器可在各模式运行；PhysicalRecorder只允许冻结manifest校验后的独立eval进程，真实对象/孔/桌面只写隔离审计文件，不返回策略、奖励或选择器。分析脚本要求所有冻结条件完成后才读取，不能回流候选。该实际真值审计尚未执行。
旧CompleteInsertion、G72/D91及其原入口保留，未改旧冻结文件；新研究不写旧项目、共享依赖，不发布或推送。
