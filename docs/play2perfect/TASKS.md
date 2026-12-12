# 当前任务：Play 第一阶段技能

适配已锁定vendor中的Isaacsimenvs-Play-Direct-v0，公开机器人KUKA7+SHARPA22、120Hz物理/60Hz控制、三RGB保持。训练多种程序生成工具（hammer、screwdriver、marker、spatula、eraser、brush），按实际运行清单报告覆盖。随机连续6D技能目标由合法视觉状态/外部目标生成。允许桌面起点与实际执行产生的局部起点，不传递物体真值。

A接近、抓取、抬升；B保持、搬运、重定向，可重叠训练。当前不运行装配或迁移验收。Tight-Insertion原生reset、资产、物理和评分保留在旧适配器，历史成绩见history与outputs/direct_handoff_review_20261212。

覆盖修正：官方一个类别可有多个尺寸分布，num_assets_per_type=1实际生成12个URDF，六环境按顺序只使用前六几何，不等于六类别。新场景在静态资产生成后按请求类别各取第一个几何，确保hammer、screwdriver、marker、spatula、eraser、brush都有实际环境；不按成绩/真值筛选。public_spec保存实际spawned_asset_files，旧073–079覆盖按旧生成顺序另列，不能追认。
