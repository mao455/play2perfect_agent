# 实际接口

vendor/play2perfect只从固定Git版本提取54个环境/任务定义文件，不包含旧控制器。assets已独立复制并锁定哈希，生成USD使用临时目录；新增源码在src/p2p_agent，入口scripts/launch.py。camera_rigs.py原样保留来源哈希。
RGBAssembly继承原生PreciseAssembly，只增加原有三个RGB相机、隐藏特权GoalViz、传感白名单和成本计数。原生reset/动作/评分/物理定义不改。环境内部仍运算原生观测和回报，但对外丢弃；step_legal只给packet和二值完整成功/终止。策略不得访问env本身。
现已实现VisualGrasp视觉体积/FK/IK基线和对称PPO；scripts/run已实跑，scripts/run-learning已真实交互及更新。初始/训练后checkpoint、actor与critic相同白名单、6步动作保持和完整原生终止接通。逐控制步issued/completed日志保存动作、本体、成本；终态自动reset在可信层完成，部署不接成功或终止评分。
当前train/run与eval/run尚未建立稳定默认候选，避免把未验证完整任务说成已完成。

CompleteInsertion从合法RGB轮廓拟合公开L几何，以FK估计抓取附着，接入搬运、插入、撤手；并未证实成功。020增加单目孔口角点估计（原有三RGB、腕外参由FK更新）和限幅微分IK，所有估计均有不确定性，禁止当对象真值。阶段切换仅由合法观察与自身历史驱动，原生二值完整成功仅到训练器。
