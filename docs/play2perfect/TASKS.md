# 已核对任务定义与实际条件

注册入口 Isaacsimenvs-PreciseAssembly-Direct-v0，选择 precise_assembly.problem=tight_insertion。另有 beam_assembly_step1、beam_assembly_step2、screwing；尚未运行。
Tight-Insertion 对应 Lpeg_matchedmass.tol0p5mm：L型主杆250×30×20mm，侧臂20×80×20mm，质量57.8g。孔碰撞体内边界X±10.5mm、Y±15.5mm，因此孔21×31mm，对应竖直杆20×30mm，每方向总间隙1mm、单侧0.5mm。孔底厚10mm，壁高50mm。这些几何间隙不同于成功阈值。
原生 YAML：120Hz物理、decimation2、60Hz控制；29维=KUKA7＋SHARPA22。原生10秒无进展时限，因浮点dt取整实际601控制步，每次子目标成功会重置计时，不能私加全程600步截断。
任务有预插入和最终插入两个目标，并启用撤手：插入keypoint容差0.01×1.5=15mm；撤手须keypoint误差≤0.005×1.5=7.5mm及平均指尖距物体>100mm。原生完整成功由可信层在自动reset之前记录；包括独立终测在内未观察到完整成功，不能用程序阶段冒充子目标成功；原生失败包括物体落低、手远、超时。
reset独立随机机器人位置/速度、物体位置/朝向、桌高和孔XY；对象位置XY±0.1m、Z=桌根高+0.25±0.02m，不保证已持物。不得把自造已抓取起点当原生任务。
作者观测列表含对象姿态、目标keypoints；本项目仅RGB和本体，原成绩不是同协议比较。没有读取作者策略或动作日志；没有获准示范输入。
