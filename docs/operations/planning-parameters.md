# cuRobo batch 与网页参数

普通任务在目标、目的地、同步观测和测量几何就绪后异步请求 Responses。模型根据全开指尖尺寸、支撑边界和障碍，给出至多 4 个 CAD 或 OBB 的 6D 释放位姿。抓取规划独立进行。抬升、验握、挂载后，用抓姿与物体的相对变换推算释放指端并规划带载路径。只有左盒粉件到 A 点演示固定 XY，保持选中抓姿的朝向，指端 Z 取 A 点实测桌高加 11 cm。实测物高仍用于碰撞几何。

本项目锁定 NVIDIA cuRobo commit `8e734f3ced1df898990bcd92de40abce475907db`。参数定义集中在 `src/tianji_agent/planning/settings.py`，网页通过该 Pydantic schema 生成控件，没有另一套手工维护的 YAML/JSON 参数目录。

## 当前 TCP 与放置间隙

TCP 是两指前端中心，沿模型安装端 TCP_Link 的局部 Z 偏移185 mm。应用目标先固定前端 TCP 世界 XY=slot 中心，再换算安装端目标：p_mount.xy=slot.xy-(R*[0,0,0.185]).xy。内部兼容字段 T_world_tcp、attachment 球坐标及 SDK 求解仍使用安装端参考系；不把两者混称为同一原点。R=Rz(yaw)@R_grasp，yaw绕世界Z，18个方向。安装端 Z=floor_z+(hard_clearance+0.002)-min_i((R*c_i).z-r_i)，前端 Z 由同一刚体变换确定。 目标底面保留完整 hard clearance；默认最小10 mm、规划12 mm、实际允许10–14 mm。2 mm为已有到位容差，不是降低安全间距。前端 TCP 三维位置及 XY 误差≤2 mm、姿态误差≤2°、实际球底与目标间距差≤2 mm。松爪前使用同一次实测反馈，对当前双臂关节、两侧实际夹爪和原 attachment 进行完整三维碰撞复核；失败保持夹持，不开爪、不detach。无需 attachment XY 投影包含约束，不增加盒沿/体素补偿。

## 实际调用链

抓姿通过本臂三项姿态限制和张开指垫检查后，Agent 将 CAD 和 GraspGen 的候选按方向代价从低到高排序。方向代价为指端 +Z 到竖直向下的夹角，加上它偏离基座正前到正下扇区的夹角。两项均用度数，代价越低越好。相同代价时优先抓姿分数高的解，再比较七轴总行程和原始索引。

每组大小为候选总数除以三向上取整，且不超过网页中的 `grasp_goalset_size`。BatchMotionPlanner.plan_grasp 用 goalset IK 排序，每次对选出的一个目标求预抓、进抓、抬升三段轨迹。Agent 用 FK、碰撞、关节限位和最终指令点验证结果，从本组移除已尝试的候选，组内无解后才尝试下一组。优先竖直下抓和向前下方斜抓。首条轨迹通过完整检查后，最多再向 cuRobo 请求两次，按进抓终点的实际 FK 方向选优。两次中失败的请求也占用比较次数。没有合格解时仍按原有冻结候选池和耗尽证据处理，场景失效或证据不完整立即停止。

后续规划复用评估时的起始关节、另一臂关节和目标矩阵；任一关节漂移超过 1° 时停止，不偷偷更换起点。

`plan_grasp` 与 `execute_grasp` 仍各为一个 skill。JEV 在每个 skill 前重新判断；batch 内部的数值筛选由 cuRobo 和确定的选优规则完成。

## 抓取求解与运行证据

每个请求针对同一个目标物、实测起点和冻结场景。抓取与放置的臂轨迹都使用固定全开模型。只有放置三段带挂载。抓取规划与放置规划分开执行。单个抓取 goalset 最多有 32 个候选。内部 IK 搜索起点数、候选数量与完整轨迹数量分别统计。网页的批大小限制每次送入的候选数，不保证每个候选都获得一条轨迹。

回放的 `selection.validated_directions` 保存每条通过完整检查的抓取解及其方向代价。用 `request_index` 定位请求，再用这次请求的 `goalset_index` 找到原始候选。未通过的候选记录在 `prior_failures`，没有被求解器选中并检查的候选仍标为未规划。抓取与独立 IK 参数以实际服务构造后的 `effective_config` 为准。

## 轨迹规划参数

| 网页参数 / API 字段 | 默认 | 可设范围 | 生效位置 |
|---|---:|---:|---|
| soft activation / `optimizer_collision_activation_distance_m` | 30 mm | 30–500 mm，且 ≥ hard clearance | TrajOpt 避障代价开始起作用的距离，不是成功判定间距 |
| TrajOpt seeds / `trajopt_num_seeds` | 2 | 1–8，且 ≤ IK 优化 seeds | 每目标的初始轨迹数量；不能与 IK seeds 混为同一参数 |
| 最大规划 attempts / `plan_max_attempts` | 1 | 1–10 | 每批每个阶段的公开 `plan_pose(max_attempts)` |
| `finetune_attempts` | 1 | 1–10 | 轨迹时间细调尝试次数 |
| `finetune_dt_scale` | 0.55 | >0 且 ≤1 | 内部细调 dt，缩放后限制在 0.002–0.2 s；不是执行时间伸长 |
| SDK 采样频率 / `freq_hz` | 50 Hz | 整数 20–100 Hz | 实际设置 `interpolation_dt=1/freq_hz`，不是 MuJoCo 积分步频 |
| 规划总时限 / `plan_timeout_s` | 180 s | >0 且 ≤1800 s | 整个 plan_grasp skill 的等待上限，包括仅零源IK时的最多两轮追加采样、全部 batch、初始化和复核；每轮不重置；增加 seeds/attempts 后可相应提高 |

TrajOpt 的位置/方向阈值、自碰撞和 random seed 也显式使用共享参数。关节限位、速度、加速度、jerk 与碰撞球由机器人配置约束。其他优化器权重、迭代数、graph planner 设置继续使用锁定 SDK / Tianji wrapper 的配置，不能声称网页已经覆盖全部 cuRobo 参数。

抓取和放置按执行臂共用三项 30° 默认上限，分别检查绕指端 +Z 的滚转、+Z 偏离基座前下扇区的夹角和向本臂外侧的偏角。前下扇区从基座正前 +X 延伸到正下 −Z，允许的俯仰角可大于 30°。

双臂采用 Marvin CCS M6 的 SDK 标定文件 `ccs_m6_40.MvKDCfg`（型号 1017）。每轴取 SDK、URDF 下界的较大值和上界的较小值。算法服务用规划专用的 URDF 副本给 IK、单臂和双臂规划器及轨迹检查器设置独立上下限，避免对同一关节重复扣除对称余量。速度和加速度取较严约束。原始 URDF、碰撞球和对外模型标识保持不变。更换机器人型号或标定时须同时核对算法服务与 Agent 内的限位表。

单轴范围无法表示腕部耦合。Agent 对抓取、放置、退回、观测等轨迹的最终采样点检查 `abs(J7) + 1.025 × abs(J6) ≤ 110.5°`，并按指令时间检查速度和加速度。越限时记录关节、采样点和数值。抓取规划可继续尝试剩余候选，下发前复核实测起点和整条指令，禁止裁剪关节角。VLA 自主执行流保持独立。

成功候选的三段会串接后送入现有轨迹复核器，按关节最大步幅 0.25°加密检查。复核检查 active/peer 的原始碰撞球（夹爪固定张开）。它是离散路径检查，不是连续碰撞的数学证明。每个候选的检查可以依次提交，但三段轨迹求解使用真正的 batch planner。

桌面作为 `semantic_table_forbidden` cuboid 保留；测量高度为上表面，裁去桌面以下点和体素，不保留重复桌面体素，目标排除只禁用对应的 `semantic_instance::<target_id>`。10 mm 是原始规划路径被检查构型中，开爪碰撞球相对 ESDF 的要求间距。具名物体使用配准 CAD 或实测 OBB。匿名环境保留 ESDF。接近/抓取的最终 Hermite 指令和实际起点连接段接受固定开爪检查；lift 按本阶段约定直接执行原有提升，不引入 attachment。

## Approach / Lift 与执行

| 参数 | 默认 | 可设范围 / 含义 |
|---|---|---|
| `approach_axis` | z | x/y/z |
| `approach_offset_m` | −100 mm | −500…+500 mm，不能为 0 |
| `approach_in_tool_frame` | true | true=tool，false=world |
| `lift_axis` | z | x/y/z |
| `lift_offset_m` | +100 mm | −500…+500 mm，不能为 0 |
| `lift_in_tool_frame` | false | 仿真默认 world +Z 提升；原 base 默认 tool −Z，不能盲目照搬 |
| `time_scale` | 3 | 1–10 倍，三段共用 |
| `dwell_approach_s` | 1 s | 0–30 s，Approach 后 |
| `dwell_grasp_s` | 2 s | 0–30 s，夹爪闭合后，记录参考位姿前 |
| `dwell_lift_s` | 1 s | 0–30 s，Lift 后，验证前 |

每条待比较的抓取轨迹都用官方输出的 q/v/a/dt 做五次 Hermite 补点；`执行 dt = SDK dt`，默认 `time_scale=3`。例如原始 101 点、dt=0.02 s，补成 301 点，仍按 0.02 s 的点间隔执行，时长从 2 s 变为 6 s。非整数倍率的区间数向上取整，实际倍率可能有很小偏差。停留、夹爪动作和求解耗时不乘倍率。日志分别保存原始与执行点数、`raw_dt`、`dt`、`raw_duration_s`、`command_duration_s`。

补点复用来自 `tianji_base` 的同一五次 Hermite 函数。“五次”是多项式阶数，补点倍率默认 3，二者没有数值上的对应关系。base 抓取调用的 50 Hz / 20 ms 只是名义点间隔，不能据此断言真机固件按固定 50 Hz 执行。本项目的轨迹采样间隔由 `freq_hz` 明确决定。

项目适配器读取并保留 cuRobo 公开结果的原始 q/v/a/dt；plan_grasp_batch 仅对原始轨迹复核 hard clearance。网页后端先按返回的原始轨迹采样点计算关节运动量，只对选中候选按相同关节顺序和有效长度补点，再走原有接近/抓取命令检查；执行前仍按最新反馈检查。三段均遵守起点连接约束，lift 按本阶段用户约定无碰撞。缺失或无效的导数会明确失败，不使用零导数或数值差分替代。MuJoCo 每 1 ms 仿真时间更新控制参考与力矩，在相邻执行点之间线性取值；这是 1 kHz 仿真控制步长，不等于墙钟必定实时达到 1 kHz，也不同于 SDK 轨迹采样频率。原 base 的 native `velocity_ratio` / `acceleration_ratio` 是真机原生运动设置，当前网页不提供不生效的真机参数。

## 放置与点云滤波

抓取的预抓、进抓和抬升均按执行爪全开、未挂载建模，只略去执行爪两侧 Link3、Link4 的碰撞球。其余连杆、另一臂和环境继续参与检查。验握通过后挂载，允许挂载物与执行爪全部碰撞球交叠。接近、放置和上撤均按执行爪全开、带挂载建模，所有手指参与碰撞检查。开爪动作另核对实测开度和全开两个端点。上撤完成后解除挂载。

普通任务由释放后的视觉验收确认物体是否到达目的地。演示只核对放置到位和开爪回执。

| API 字段 | 默认 | 可设范围 / 含义 |
|---|---|---|
| `place_approach_axis` | z | x/y/z，生成放置接近位姿的轴 |
| `place_approach_offset_m` | +100 mm | −500…+500 mm，不能为 0；相对释放目标偏移 |
| `place_approach_in_tool_frame` | false | true=tool，false=world |
| `place_retreat_axis` | z | x/y/z，释放后撤离的轴 |
| `place_retreat_offset_m` | +100 mm | −500…+500 mm，不能为 0；相对实际释放 TCP 偏移 |
| `place_retreat_in_tool_frame` | false | true=tool，false=world |
| `place_release_height_m` | hard clearance +2 mm（默认12 mm） | 兼容只读的球底规划间隙；实际下限为hard clearance、上限为hard clearance+4 mm |
| `place_timeout_s` | 180 s | >0 且 ≤1800 s，持物后的放置规划及碰撞复核时限 |
| `dwell_place_approach_s` | 1 s | 0–30 s，放置接近后停留 |
| `dwell_place_s` | 2 s | 0–30 s，到释放位姿后、开爪前停留 |
| `dwell_release_s` | 1 s | 0–30 s，开爪并 detach 后、撤离前等待 |
| `dwell_retreat_s` | 1 s | 0–30 s，撤离后、post_place 验证前停留 |

上述距离 API 使用 m，网页显示 mm。`time_scale` 与抓取共用，停留不乘倍率。组合任务的抓取阶段仍独立使用 `plan_timeout_s`，正式放置阶段使用 `place_timeout_s`。

新版流程的验证输出保存在 `data/simplification-20261010/`，历史物理试验不作为新版验收。

无 CAD 物体在观测时用同一实例的合格掩码点云拟合一份与基座 Z 轴对齐的 OBB。场景碰撞、物体中心、物高、挂载和持物投影共用这份 OBB。按选中的抓姿把 OBB 八角点或配准 CAD 网格变换到指端坐标系。验握成功后，cuRoboV2-Fast 的 AttachmentManager 原生拟合并挂载，规划、开爪、上撤与指令复核共用原始球心和半径。拟合球是近似几何，不保证覆盖完整物体。原生拟合的球数预算由 attachment.sphere_budget 指定，允许 1 至 64，默认 32。每臂按预算预热挂载球位，调整预算需要重建规划器。实际数量查看 attachment_geometry.sphere_count，未用槽位禁用。旧分组尺寸仅兼容历史配置。margin_m 只用于建图范围估计。

官方 attachment 的接口和语义见 [AttachmentManager 源码](https://github.com/NVlabs/curobo/blob/8e734f3ced1df898990bcd92de40abce475907db/curobo/_src/collision/attachment_manager.py) 和 [Mapper 文档](https://nvlabs.github.io/curobo/latest/api/curobo.perception.html)。SDK 源码未修改。


2026-10-10 持物验证：高级参数 `holding_position_tolerance_fraction=0.02`（有效行程比例）和 `holding_stable_window_s=0.2` 秒。完整闭合命令后，稳定位置明显早于空夹闭合基准为 held，达到基准为 empty，其余为 unknown。不用力、电流或驱动状态码。位置明确时不调用视觉；位置 unknown 直接调用 OpenAI VLM，不再运行 SAM3 或点云匹配。VLM 仍看不清则保留 unknown；若 JEV 已显式取得同一快照的相反视觉证据，也保留 unknown。放置先用 SAM3/RGBD，未知或分割服务不可用时自动调用 VLM。位置不能区分机械卡滞或辨认夹住对象的身份。

固定请求高度与碰撞检查冲突时报告 `release_clearance_conflict`；不通过改高度消除冲突。以下旧实验的较高释放位置仅为历史记录，不是当前验收依据。

2026-10-11 新版放置验收：真实 RGBD/JEV/SAM3/GraspGen/cuRobo 仿真抓放完成，选择世界偏航 +45°，16 个持物球，实际名义释放高度 28.919 mm（含 10 mm 地图补偿）。明确测试条件为左臂指令和 `plan_max_attempts=2`；不是默认自动选臂或 attempts=1 的成功保证。RGBD 确认放入盒区域，独立物理检查确认物体完整落在盒内。此前不可达、起点间距不足及单次优化未收敛的失败记录均保留在 `data/place-yaw-20261011/`，没有通过禁用碰撞绕过。

2026-10-11 后续故障定位：运行 `804d175f20f448ee99d113662e8f6259` 的八个释放候选全部被背景 ESDF 误报碰撞。锁定 SDK 的体素加载器用 float32 尺寸除以体素大小，将背景网格的 120 个 Y 单元写成 119.999992；碰撞内核转为整数时截断成 119，导致距离场索引错位。项目在每次上传场景后，把公开 `VoxelData.params` 的三个单元数量原位取整，保持距离数据、物理尺寸、位姿、体素大小与碰撞阈值不变；不修改 SDK 或 vendor 源码。独立同布局 RGBD 重建测试使用日志恢复的原始 16 球和八个世界释放位姿，修复后均无端点冲突；盒底和盒壁接触对照仍报碰撞。证据保存于 `data/place-diagnosis-20261011/`；端点检查本身不等于完整轨迹或物理执行成功。

部署后恢复该次已确认场景，复跑原指令“抓取红色物体到蓝色盒子里”：运行 `c987324e6135438a8672f2c515bc54e1` 成功，JEV 自动选择 A 臂，保留 attempts=1、八个世界 yaw 候选与原碰撞参数。选中 yaw 增量 0°，plan_place 用时 15.22 s，名义释放高度 32.559 mm；实际释放、detach、撤离和末次 RGBD 验证全部完成。独立物理评分确认物体八角位于盒内且底部落到盒底，最近侧壁距离 89.46 mm。完整本地测试 901 通过、56 跳过。

历史搜索版本曾按一个实测空余位置的 72 个 yaw 搜索，最多 5 个位置；当前实现使用上述按任务数量固定的区域分区与每处 18 个 yaw。找到完整可行的放置及撤离后仍提前返回。已登记实例使用当前配准网格或实测 OBB，匿名环境保留 TSDF/ESDF；同一场景版本和排除集合复用已上传的 GPU 数据，关节反馈和 attachment 检查仍使用当前值。缓存容量预留 8 层不代表场景增加障碍物。

2026-10-15 标记边界与碰撞网格余量分开：实测 marker 多边形使用上传持物球 + hard clearance；它不是 ESDF 网格边界，不增加一个体素。当时障碍占用筛选和释放高度保留了 hard clearance + map_resolution 补偿；当前已取消释放高度补偿和二维占用筛选。硬间距仍为配置值且最小 10 mm，未缩小持物球、未放宽 cuRobo 检查。

2026-10-17 数值一致性：释放端点和最终指令的 world cost 使用与既有轨迹检查相同的 1e-9 代价容差，仅处理 float16/float32 舍入残差；它不是以米计的间距调整，hard clearance 仍为原配置。
2026-10-17 IK后独立hard checker与轨迹/释放检查统一采用1e-9 activation-cost数值容差；仅项目侧公开RobotCollisionChecker子类处理浮点零附近结果，不降低米制hard clearance，不改SDK收敛条件。


2026-10-19 执行计时：停留参数按实际单调时钟计时，不按仿真时间计时，也不乘 time_scale；设置1 s表示实际等待约1 s。返回 duration_s 为实际等待秒数，simulation_duration_s 单独记录期间仿真推进量。轨迹仍按原仿真时间积分执行，time_scale=3不变；停留前后的夹爪、到位和碰撞检查耗时不包含在停留值中。

2026-10-19 放置准备去重：一次静止的 plan_place 调用在准备 attachment 前读取一份实测快照，持物状态判定、prepare_carrying、后续 IK 和放置轨迹规划共用该快照，避免夹爪反馈微小变化立即废弃刚初始化的持物模型。执行前和松爪前仍独立读取最新反馈并进行原有碰撞检查；不量化夹爪角度，不复用旧碰撞结论，不改变 batched IK 或 plan_place_batch 算法。
