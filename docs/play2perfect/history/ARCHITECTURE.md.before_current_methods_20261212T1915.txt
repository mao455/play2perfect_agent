# 当前接口增量：独立 A/B（2026-12-12）

本轮复用 RGBAssembly 和现有三相机/原生控制、评分、终止。已新增独立直接 actor、对称 PPO、合法视觉时序跟踪和双候选交接执行器；native actor 已训练和独立实跑，双候选执行器尚待实际交接验证。actor 不调用 VisualGrasp 或读取其 base_action；程序蒸馏只允许独立训练阶段从本项目新生成合法轨迹得到监督，部署接口无教师。
每个候选必须带源控制步、相机帧号、仿真时间和单调墙钟时间；每控制步记录 A、B、连接器/选取者及唯一实际命令。两策略历史均由实际执行更新。估计新鲜度与传感新鲜度分开，不把同一缓存的多次读取算多幅证据。滑落或不可判须记录原因和恢复控制归属。

以下为上一轮冻结架构（历史对照）：

# 实际接口与记录

vendor/play2perfect仅锁定环境/任务定义、公开资产与原相机设施；新程序在src/p2p_agent。RGBAssembly继承原生环境，只增加既有三RGB相机、隐藏GoalViz、字段白名单和成本计数。原生reset、物理、动作、评分和终止保持；内部特权观测/dense reward丢弃，策略无env引用。
packet只有RGB、canonical qpos/qvel、控制步与自身时间；公开spec含关节限位、机器人基座、相机静态配置。step_legal向runner返回合法packet和原生完整二值成功/终止；评分不成为部署输入。FK来自公开URDF，几何估计只从RGB推导。
VisualGrasp和CompleteInsertion决定主程序；learning.py训练113维/12维抓取残差；dexterity_learning.py训练130维/29维搬运残差，actor与critic同输入。PPO随机流独立于环境seed，保存前后模型、优化器和新运行随机流状态；历史恢复重建优化器已披露。
逐控制步issued/completed日志记录动作、本体及成本；decisions.jsonl记录实际合法特征和动作。学习/评测视频每两控制步保存同步三视图，30fps；020后阶段切换及每60步另存原始RGB。历史基线保存更密原始RGB。006中断尾部缓冲缺口保留，不伪造补录。
train/run为已实跑训练脚本别名；eval/run核对冻结代码、资产和权重并执行三种终测条件。记录源码快照与实际runner。process_receipt包含新运行末尾压缩；旧receipt不能默认包含。软件合同测试2项通过，只验证白名单、零残差同动作及inactive actor不更新，不证明任务成功。

新增时序：A/B每6原生控制步读取同一packet并各算一个候选（10Hz），60Hz只发一条命令，候选保留年龄0–5步；两策略实际动作历史与Tracker每步更新。日志单列特征/A/B计算起止墙钟、相机帧号、native时间，非实时并行硬件性能声明。native随机延迟保留0–3步；没有读取随机延迟索引作为输入。Cartesian adapter是公开URDF的通用有界速度IK，actor直接输出6维腕速度＋22维手目标，无旧程序残差。
