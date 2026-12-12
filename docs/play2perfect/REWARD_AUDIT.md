# 实际奖励链路审计

054与065的request.json均reward=pinch、cartesian_synergy、无warmup和handoff。二者冻结direct.py、learning.py和direct_experiment.py逐字哈希相同。scripts/run-direct → direct_experiment参数 → tracker.reward_variant → Tracker.reward；只有pinch额外对向近物势，初抬仍需要lift_comotion。旧direct.py约50行要求6幅/30控制步，约93行将抬升势乘此门；054/065的8192决策中该门均0，正pinch决策1159/1047。旧日志没有各奖励项优化贡献，不能反推未记录数值或称PPO学会抬升。

旧runner每决策累加6控制步reward，每新视觉估计只算一次；done时跳过末态合法reward，只用10×原生成功；term/trunc合并传learning.py:67的GAE，所有done清bootstrap。旧reward初始previous_potential=0，首可见几何可能有无动作产生的正奖励；持稳按新估计计数而非明确秒。0.99是10Hz决策折扣，不能说与官方60Hz的0.99时域等价。

参考论文https://arxiv.org/abs/2606.26428（下载HTML留runs），官方upstream/main与本地锁定Play源码逐文件哈希见JSON。核对play_env、reward_utils、obs_utils、reset_utils、termination_utils、Play.yaml及PlayPPO/PlaySAPG：指距历史最优改善；0.05+z-z_init的高度项在静止可正；0.15阈值相当相对初始约0.10m；首次奖金锁存；抓后最大关键点误差改善、目标奖金和关节速度惩罚。官方训练reward_shaper=0.01，包含非本协议可用的对象状态和特权critic，不能直接用于本项目。

新play_skill.py把初抬（两个新估计、视觉随动、至少两指对向法向载荷及8mm噪声余量）与持续持稳（三个新估计跨度≥0.15秒；10Hz采样约0.2秒）分开，米计、无0.05偏置，首次奖金按回合锁存。当前持住失效即停目标/持稳奖励，目标更新保留触觉/一次抬升状态，只重置该目标进度。近物用各指到RGB体积的历史最优距离；力只作证据与过载代价，不按力大小加分。

新runner每个实际控制步记项，按0.99**(子步/6)聚合一次，写buffer；play_learning.advantages用真实duration的gamma/lambda，终止与timeout边界分开，timeout在reset前合法传感末态bootstrap，GAE不跨reset。PPO直接保存各项实际优化贡献和actor触觉输入梯度。速度/力代价按秒，未再外乘官方0.01；有效系数见源码与run快照。缺目标/持稳奖励必须按实跑明确报告。

子目标采样还修复了边界裁剪漏洞：随机向下目标可能被最低高度裁回当前位置，连续三帧不移动也可能领奖。现在对裁剪后的最大关键点误差设>35mm下限（达标容差25mm），拒绝已经达标的目标；边界位置100次采样不刷原地目标的代码检查通过。当前实际训练还没有目标奖励，不把此修复说成已学会连续操作。

080正常流发现并修正新奖励漏洞：env4/episode2的3次初抬回报合计0.1563948进入A PPO，对应视觉4.58–6.94mm，与6mm体素分辨率同量级。邻近RGB显示桌面压持/微动，无法证实离台；三次法向力最小两指余弦仅-0.090/-0.053/-0.013，多数向上，拇指横向，不能视为对向抓持。旧记录不改写。当前初抬进度超过8mm噪声余量后才累增，并要求两指合法合力方向余弦<-0.2；持续持稳也要求对向载荷。仍只需两个新视觉估计而非旧0.5秒门。对向力不提供接触对象身份，必须同时满足视觉随手升高/低分位进度；没有把触桌标成抓物。
