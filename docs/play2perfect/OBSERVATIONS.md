# Play2Perfect任务上的Tight-Insertion三相机RGB＋本体协议

按当前 native_evaluation.make_env 和 camera_rigs.py：wrist_bracket_close v4，fixed_high、fixed_side、wrist_rgbd（保留历史名称但只生成RGB）。当前源码真实分辨率448×252，不采用历史线索224×126。固定高视角eye=(.288,-.405,1.463),target=(0,0,.68)；侧视eye=(-.58,-.06,1.05),target=(0,0,.66)。腕相机安装iiwa14_link_7，eye=(.12,.16,.07),lookat=(0,-.14,.24)，ROS光轴约定。固定焦距40，腕24；水平aperture33.19737869997174；固定裁剪(.1,5)，腕(.015,3)。两偏移0，quality渲染/AA Off，不裁剪。
实际RGB uint8 [0,255]，每控制步读取三相机同一次渲染；启动及动作后更新率/时间戳/非空/视角变化待实跑核验。CameraParams只取三相机自己的标定矩阵，没有额外渲染相机。
白名单：RGB、canonical qpos/qvel、动作及因果历史、静态标定、公开URDF/FK、任务指令。packet中的frame/time只是传感时序；seed只在可信reset接口。机器人编码器取原生关节数据，不接物体状态。原生对象观测和dense reward继续仅在环境内部执行以保留原生副作用，公共适配器丢弃，训练和策略不接收。
二值原生完整成功仅作为训练回报；terminated/truncated只用于runner边界。critic与actor同合法输入。没有深度、接触或真值标签。
\n原生10秒与浮点dt相除导致实际max_episode_length=601，已见三例601步超时；如实保留，不私改为600。相机当前固定场景1个几何资产，reset有真实变化，尚非泛化评测。\n
新增静态先验登记（尚非正式评测候选）：公开table_narrow.urdf高0.30m，原生table_reset_z=0.38±0.01m，孔壁顶面距根0.06m，因此合法图像孔顶拟合的高度支持为[0.58,0.60]m。此区间相同用于全部回合，不读每例table/hole值、seed或随机数。XY和区间内高度仍由RGB轮廓拟合；落在边界须标明不确定，不能称真实位姿。80mm接收件顶面提供比21×31mm暗孔更多像素，原始RGB初帧15/16获得候选（不是15/16定位正确，尚无准确性真值审计）。
