# Luna 当前技能与模型边界

## 三相机观测与抓放验收

初始 Responses 输入任务、技能契约、区域与三路 RGB，一次生成 graph、本帧框、同物分组及任务角色。后续 graph 节点需要当前场景事实时，同一次调查给出所需框、身份、角色和来源状态。模型返回临时组名，SQLite 登记器分配永久 ID。批次未领取物体仅在当帧建碰撞几何。来源完全可见且已无目标、任务单无欠项时才可清台完成。

抓取、释放、落点分别由 `verify_grasp`、`verify_release`、`verify_placement` 登记。verify_release 只用同一执行臂的动作后实测开度判断释放。投盒另以同一开爪事件的实测位姿和开度结算。桌面 A 检查原件、承托及区域占用；通用空间关系由初始 graph 指明相对哪个实例和使用哪个坐标系，规划与放后核对共享同一组条件。默认基座 +X 向前、+Y 向左、+Z 向上。支撑需要接触证据，单纯的上下关系按三维边界和水平投影核对。

释放帧用于更新父图中发生变化的碰撞层。回位后有下一件且两臂各关节在新采集期间稳定时，按该帧实测姿态发布下一张全局图。普通投盒用本次目标、盒 ID、放置位姿及实测空爪回执结算。其他落点先核对本帧原件 ID 和非空掩码，再测支撑及方位。桌面 A 的区域见证来自同一次 Responses 关联。未移动且与本次落点无关的 CAD 障碍沿用父图。来源盒仅在它也是本步支撑或方位参照时才是落点证据。实际发生几何变化的障碍仍需更新。

从盒子取物时，identify_target 在当前 CAD 盒体坐标系内核对目标水平范围、盒底和盒口；抓取高度取目标下方的实测倾斜盒底。入盒释放使用当前配准的盒底中心和盒口实测高度。

「放进右侧盒子里」绑定目标盒的永久 ID，释放 XY 取实测 CAD 内底面多边形顶点在基座 XY 的平均值。实测在绑定位姿全开即登记入盒，撤退单独验收。三台相机均看不到物体时保留身份、目标盒和释放回执，实际落点记为未测量。桌面位置 A 使用基座固定 XY，释放后的同步 RGBD 核对桌面承托，同帧关联 Responses 判断原件是否占到投影的 A 区，包括压线。

局部更新继承已发布的物体层。已移动、首次出现或实测与上一版不符的物体重新测量。头部 RGBD 确认几何稳定时沿用原始测量来源。匿名 TSDF/ESDF 继续接收当前头部深度中扣除机器人和显式几何后的环境表面。桌面碰撞 cuboid 的顶面沿 RANSAC 实测平面，桌面放置高度按目标 XY 求值。

普通新任务用一次 Responses 输出 graph、初始三图框、同物分组和角色顺序。有活动历史 ID 时独立比对编号图和历史参考，初始按数量原地结束时独立核验计数。后续有新定位需求的帧在一次请求中输出框和归属。对给定的首帧候选框逐一分组、拒绝或暂缓。后续新帧直接按物理实例返回每路可见框。每组至多包含每路相机的一个框，再匹配一个活动 ID、声明新物体或暂不绑定。一个历史 ID 在一帧内只能使用一次。放后观测可以参考已执行的开爪记录，实际落点由当帧证据确认。必要证据不足时，graph 结束并保留诊断。

本页当前说明包含 [2026-11-15 可靠性修正](scoped-reliability-20261115.md)。开发约束见 AGENTS.md；技能参数、前提、效果、结果与失败码见 skill_catalog 对应 contract.json 和 SKILL.md。下方历史记录只描述当时验证，不能作为当前 prompt 或合同。

首帧用 Responses 分相机框提示 SAM3。同一框有多个 SAM3 掩码时先按框内匹配选原始前景面积最大者。每个视角保留 RGB 掩码，独立达到 30 个有效点且深度覆盖至少 50% 的视角提供点云。桌面仅在头部相机 3 取框及分割。每个视角保留 RGB 掩码，独立达到 30 个有效点且深度覆盖至少 50% 的视角提供点云。初始 Responses 直接在原始三图中建立同物框组。后续需要比对活动 ID 时使用原 graph 指定的角色和带时间的历史参考。抬升后先读执行臂的 Base 实测开度。超过 10000 判空，300 至 10000（含边界）判持物，小于 300 调用一次执行臂腕图 Decisions。其余技能复用已采帧，身份不明、采集无效或需要新地图而无当前帧时结束待确认。释放帧可同时核验空爪、落点和建图。后续新帧由同一次 Responses 返回当前框和历史归属。SAM3 只在同帧 Responses 框中取掩码。Responses 按当前三图、任务角色、历史参考和动作回执分组、绑定 ID 和排序。任意入盒任务按绑定释放位姿和全开反馈确认交付。投盒后保留交付回执，移除该件具名碰撞层。头部看到的内容物表面进入匿名 TSDF/ESDF，遮挡处保持原有观测状态。盒壁与盒底保留 CAD。其余放置按任务要求以新观测验收落点。已入盒物体保留原 ID、目的盒和到位开爪回执。 多物体和加工任务使用同一组逐相机框和实例绑定。Responses 按当前三图、任务角色、历史参考和动作回执分组、绑定 ID 和排序。 每帧的历史 ID 绑定保持一对一。必要证据不足会终止任务并保留旧记录。

## 执行中的 Responses

Graph 只在开局编译。采集新帧只更新观测。执行节点仅在缺少所需事实时发起请求，同帧同一事实复用已有结果。

- 需要重新定位原件、支撑、参照物或局部图所需的已失效障碍时，返回指定类别的框和活动 ID。
- 逐件清台回位后调查来源覆盖、余件及顺序。指定 ID 或数量的总验收根据已经验证的交付记录计算。
- 桌面 A 或相对方位放置，在释放后的观测找回原件，再用同帧区域证据及 RGBD 核对已编译的空间关系。普通入盒使用到达指定释放位置并实测全开的动作记录。
- 用户明确指定的独立视觉分支或最终条件，只能返回既有选项或事实。任务显式使用加工技能时，技能内可核验加工前后的变化。

后续响应的 schema 只接受对应事实。图的节点、边、执行顺序和验收要求沿用开局版本。SQLite 登记或绑定物体 ID，抓取与放置规划更新数值轨迹。

## 编排与固定子图

初始 Responses 接收任务、原始三相机 RGB、配置区域、CAD 目录与技能契约，输出 version=2 完整 graph。可以引用 resources/policy/subgraphs.json 的固定模板，也可以写自定义子图；全部展开后执行相同拓扑、数据流、失败终止和完成校验。仅调用一次，校验失败即终止。运行中不重新调用 Responses 编排。

TaskSpec 一次绑定来源、目标、处理要求、顺序、允许中间区域及额外视觉要求。已知顺序、选臂、建图和固定放置区域由程序处理。每个物理动作均在展开 graph 中。visual router 只判断已有图像中的事实。单一路径直接连 edge。所有路径保留有限预算、空手、地图、关节及碰撞前提。

## 当前 23 个任务能力（另有 4 个系统收尾能力）

| 能力 | 职责 |
| --- | --- |
| move_to_observe / return_to_initial_pose | 显式执行观测或初始姿态运动，实际关节反馈核验 |
| observe_scene | 采集、候选分割、原始视觉身份关联及数值测量；不隐式移动 |
| select_target | 本帧 Responses 的候选顺序与实体测量 | 领取一件当前可执行的目标 |
| identify_target | 绑定目标；当前数值支撑明确时直接采用，否则一次原始视觉选择 |
| identify_destination | 校验编译目的引用与当前身份，不再问语言许可 |
| choose_arm | 同一臂须覆盖目标和固定释放点。两臂都可达时按两点中点所在侧选臂 |
| build_scene | 按当前测量更新物体层和背景体素，发布全工作空间碰撞场景 |
| generate_grasps | 已知 CAD 展开并配准公共离线指端抓姿。无 CAD 时用有效深度最多的一路掩码点云生成 400 个候选，换算共同指端，沿局部 +Z 伸入并核对实测指垫开口 |
| filter_grasp_poses | 按所选执行臂对两种来源统一筛选指端 +X、+Z，保留顺序和候选索引 |
| plan_grasp / execute_grasp | cuRoboV2-Fast 三段规划并执行接近、抓取与 Lift |
| verify_grasp | 抬升后的 Base 开度，小于 300 时加执行腕 RGB | 按开度或腕图验收，沿用动作链目标 ID |
| perceive_placement_zone | 数值解析控制台固定区域与编译许可，不搜索 XY、不再运行时解释语言 |
| plan_place / execute_place | approach/place/retreat 三段；place 后松爪、detach，再撤离 |
| verify_release | 绑定执行臂、实测开度与动作回执 | 记录物理释放，投盒交付另外核对同次开爪位置 |
| verify_placement | 释放后当前原件、支撑、标注区域或相对物体 | 按编译条件逐项验收 |
| prepare_unpack / vla_unpack | 显式准备并执行配置化加工；仿真效果不作为视觉证据 |
| verify_unpack | 原始前后图像判断加工结果，登记独立产物与谱系 |
| verify_task_completion | 已核验任务回执、数量/顺序/谱系和实际关节；只额外判断来源余物及明确额外视觉要求 |

## Decisions 的输入与结果

普通抓放只有抓后开度小于 300 时调用 Decisions 一次，输入为执行臂本次腕部曝光的全图和夹爪区域，判断是否持物。Responses 负责跨相机和跨时刻的实例关联。登记后的框和掩码在回放中标注实际身份来源。

入盒在绑定释放位姿实测张开夹爪时登记；盒外还须视觉找回原 ID。入盒以绑定放置位姿与实测全开确认释放。记录入盒回执和测量时间，之后持续保留该 ID 的交付记录，跳过盒内已投放物体的框选和实例关联。


二值取概率较大项，多选取最大项；没有 0.8 接受或缓存门槛。confidence 只记录。多选平分取服务明确选择的并列最大项，拒答记为调用失败。有效 no/unknown 不重发同一问题直到变 yes。

## 数据与物理边界

时间记忆数据库保存实例、原始身份参考、观测、操作和加工谱系；空间记忆保存碰撞几何与来源、版本及有效性。任务单按原件记录本次要处理谁、从哪里取、已经完成哪一次搬运及其目标。Graph 接收 GraphSkillResult，Decisions 接收单题 DecisionQuery；不直接访问其他层可变存储。

身份接受后再执行机器人/桌面数值过滤、FoundationPose、OBB 拟合或匿名环境建图。原始身份 mask 与几何 mask 分开保存。三维点云、标定、FK、桌面 cuboid、CAD、TSDF 和碰撞检查继续用于实际机器人计算；没有将这些计算包装成视觉模型前置判定。

桌面位置 A 使用基座固定 XY，入盒释放使用已配准盒子的内底面中心，实测支撑几何用于点位准入与碰撞检查，桌面释放保持抓取朝向，入盒释放使用任务设置中的 TCP 下倾角。夹爪指端 TCP 的释放 Z 等于实测桌面 Z 或盒口最高点 Z，加上抓取前测得的目标物体竖直高度，再加控制台冗余（默认 20 mm）。选臂与放置规划使用同一释放点。规划与执行按实际抓姿检查夹爪、持物和环境碰撞，目标或轨迹碰撞则停止。开爪时核对实测指端 TCP 与绑定的目标 XYZ，三维位置容差为 5 mm。

批处理每件交付后用释放帧更新地图并回观测位姿，再按需观测下一件。all 以当前来源无剩余输入验收，count 按已核验数量。完成验收不因空队列或历史图像宣称当前成功。最终姿态用关节反馈。

实测来源在抓取前保存；搬运记录引用同一次取件、执行臂、开爪动作和目的。单件验收核对这些事实与编译条件，整项验收再核对数量或完整来源清空与终态。

采样抓姿须先选执行臂，转换到该臂的指端 TCP 后检查指垫带里的实测点和开口范围。接近与下探完成后，通过 Base 闭爪，从实测关节起点重新校验抬升。开爪后也从实测关节校验撤退。

## 历史记录（非当前指令）

以下内容保留历史方案与实验上下文；其中投影、裁剪、概率门槛及运行时语言判断均已被当前方案替换。

### 放置模式和视觉输入（2026-11-06）

execute_grasp 和 execute_place 均下发三段时间序列。放置在 place 段末尾松爪，随后执行张开、已 detach 的 retreat。

Decisions 只为当前视觉问题选择已声明分支。初始 prompt 保存已验证的通用编排经验，区分规划失败与部分执行后的不同前提，不保存固定任务图。
## 观测后的抓取前提（2026-11-07）

永久物体 ID 与当前抓取依据分开。`identify_target` 提供 `source_support_current`；`observe_scene` 更新采集后使该前提失效；`plan_grasp` 要求它成立。再次操作同一目标前，需使用当前观测重新绑定目标、目的地和场景。当前任务要求的关系使用同次几何证据。该变更只纠正证据时效，不修改规划算法、技能运动步骤、阈值。

观测结果由执行层在数据库提交后更新两个记忆版本；几何变化意味着场景待发布，观测本身不能替代 `build_scene`。未见不删除实例，只有明确消耗或移除证据才退役。


## 抓取与执行边界核对（2026-11-07）


抓取与放置计划携带 MotionPlanBinding，执行前检查目标、目的地、执行臂、generation、observation_id、scene_token 和参数哈希。抓取搜索使用冻结的观测与场景副本。Graph 与 Decisions 收到逐轮候选失败阶段及接触/碰撞摘要。

Responses 按当前三图、任务角色、历史参考和动作回执分组、绑定 ID 和排序。世界命名空间由仿真场景实例持有，同一场景的控制器重建继续使用其标识。

Responses 按当前三图、任务角色、历史参考和动作回执分组、绑定 ID 和排序。数据绑定当前采集与代次。登记后的掩码参考进入首个 observe_scene，完整观测通过原有记忆事务持久化。

抓取第二段及闭合的接触许可限定为当前目标与执行臂两侧 Link3、Link4 的配对，球索引从当前机器人配置读取。Link2 全部球参与目标碰撞检查。这些链接与其他环境物体、另一臂、其余部件与目标及自碰撞继续使用原数值检查。夹爪内侧与虎口按 URDF 几何拟合，整机 438 球，A/B 离线工作空间与当前球模型指纹一致。

未知物体抓取端点使用完整实测点云检查张开接触垫碰撞网格凸包的进入间隙，应用配置的测量不确定性和碰撞余量。绑定模型、点云及当前场景的有限负间隙允许继续既定有界候选搜索。限幅闭合预测采用轨迹端点 FK。夹爪越界失败包含实际角度、命令、限位与稳定窗口统计。

Responses 按当前三图、任务角色、历史参考和动作回执分组、绑定 ID 和排序。单候选和明确顺序直接处理，后续规划继续验证数值可行性。

choose_arm 使用明确指定的臂与当前数值可行域筛选，优先选择没有同目标失败记录的臂，再按当前 TCP 到目标的距离排序，记录各臂代价。姿态 IK 与路径碰撞继续由规划检查。

## 动态批处理与 Decisions 边界（2026-11-08）

all/count 任务采用共享处理子图。每件交付后显式回配置观测位姿，再调用 fresh observe_scene 和 select_target。初始 target_refs 保存初始候选，新观测登记的匹配实例可以进入同一循环。all 以当前来源盒确认清空结束本批，count 按请求数量验收。循环预算独立于初始数量，预算耗尽返回失败。

Responses 按当前三图、任务角色、历史参考和动作回执分组、绑定 ID 和排序。同帧多相机分组使用标定 RGBD。 选臂、运动规划、碰撞及执行反馈由程序核对。命名位置 A 由程序核对承托或包含关系，关联 Responses 同时判断已编号候选是否占到 A 区，包括压线或跨线，程序核对见证相机、原 ID、区域版本和开爪回执。

时间记忆保存入盒回执、永久 ID 和历史测量。确认入盒后清除目标旧位置的独立碰撞层，并标记目标及容器区域待更新。graph 重新观测后，以实际测量更新可见内容物和背景。被遮挡的历史占用继续保留，个体最终位姿仍需测量。

完全相同的路由声明按 source、outcome、target、max_traversals 合并，次数保持原声明值。不同目标或不同次数仍返回冲突。verify_release 显式声明释放模式，工作区轻放的地图失效前提继续传递，普通盒上释放采用独立的条件性占据发布结果。

association_scope 由任务历史投影。已完成入盒的物体凭入盒回执永久退出实例关联。待处理输入和容器继续关联。容器内几何通过局部匿名 TSDF 更新，单件身份与最终位姿保持各自证据状态。

切换本轮输入时，执行上下文保留与已发布空间记忆绑定的 scene_observation。建图范围判断按可选历史观测处理缺失值。新目标的操作计划及放置绑定继续重新建立。

后续拆包核验用已交付黑件的实测位置或入盒历史限定身份排除区域。容器边界仅用于该身份范围，具名实例的碰撞几何使用 CAD 或实测 OBB。当前目标几何仍由当前采集建立。


程序按指定实例核对当帧三维关系。桌面或物体上要求底部与实测表面在高度和水平范围内接触。盒内要求目标进入盒内体积，允许盒内堆叠和高出盒沿。证据不足时返回 unknown，由 graph 有限补观测。

## 授权观测与连续执行

采集权限由技能契约 captures_observation 声明。observe_scene、verify_grasp、verify_release、verify_unpack 和 verify_task_completion 可采集。初始任务 bootstrap 采集冻结的 Responses 输入。运动、规划和 router 使用已有证据。网页相机面板显示最近一次授权观测。


放置规划使用当前几何和配置的释放点。attachment 球参与环境、自碰撞和轨迹检查。入盒任务凭绑定释放位姿和全开反馈登记交付。盒外放置须视觉找回原 ID 并核对指定落点。

plan_grasp 在候选筛选中预检完整 lift 路径及夹爪允许行程，和 execute_grasp 的执行前检查保持一致。lift 夹爪采样步长为 0.0005 rad，采样间使用保守世界碰撞包络，环境间隙和自碰撞要求继续保留。

execute_grasp 和 execute_place 均下发三段时间序列。放置在 place 段末尾松爪，随后执行张开、已 detach 的 retreat。

入盒在绑定释放位姿实测张开夹爪时登记；盒外还须视觉找回原 ID。入盒以绑定放置位姿与实测全开确认释放。记录入盒回执和测量时间，之后持续保留该 ID 的交付记录，跳过盒内已投放物体的框选和实例关联。

choose_arm 查询同一臂对物体实测中心和释放指端点的离线位置工作空间。filter_grasp_poses 筛选该臂的抓取朝向，plan_grasp 验证具体抓姿和轨迹。

释放后的实例关联保留开爪时实际 TCP、持物几何参考位置和此前视觉夹持核验的采集来源。旧位置早于已执行的放置动作时，当前比较使用开爪位置的运动假设与当前 RGBD，移除搬运前表面在原位置投影的重叠比较。放置视觉 unknown 继续保留，实例接受仍由当前对应判断决定。

单个身份谓词的历史参考图只标注正在比较的永久实例，并提供该实例的掩码特写。当前候选特写使用当前 SAM3 主体掩码。三路完整当前 RGB 保留周围物体和支撑上下文，已接受的当前身份继续作为图像锚点。

放置核验按参考采集编号区分历史特写和当前已确认身份。当前同采集且 RGB 一致的目标掩码可显示永久 ID。优先展示区域投影完整落在画面内的视角，保留全部三视角。支撑问题接收同一释放动作已确认的带日期视觉支撑记忆，结合当前图像继续判断；区域问题使用本次区域证据。

显式 observe_scene 的算法调用在感知前核对共享 GPU 显存。可用显存低于 8 GiB 时，cuRobo 在请求锁内销毁空闲求解器并释放缓存分配，保留场景与持物数据。下一次数值请求按相同配置延迟重建。观测结果记录回收前后显存和场景 token。阈值依据本次 FoundationPose 黑件注册峰值约 11.3 GiB、常驻约 5 GiB 设置。

入盒在绑定释放位姿实测张开夹爪时登记；盒外还须视觉找回原 ID。入盒以绑定放置位姿与实测全开确认释放。记录入盒回执和测量时间，之后持续保留该 ID 的交付记录，跳过盒内已投放物体的框选和实例关联。

## 2026-11-10 RGBD 操作证据


二值事实判断按较大概率输出结果，P(true)>0.5 为 true，P(true)<0.5 为 false。概率仅作为审计证据，二值平分且无显式选择、拒答或响应无效均记为调用失败。


任务技能首次返回 `failure` 或 `unknown` 即停止后续派发。结果和归档用 `failure_source` 标记来源。抓空、目标不明和规划失败记为 `task`，Base 通信、必需反馈和命令执行故障记为 `tianji_base`。保留原始错误与已执行动作的回执。

回放的时间记忆页签及元素名称与执行脚本、样式同步；实验列表必须在真实浏览器完成初始化验证。

回放默认优先完整执行图，其次完整 Responses 编排；历史失败回位图按原归档显示。固定模板名称和输入从当次归档原始声明读取，不使用当前模板库重建历史；“完整图”可展开全部子图及未执行的失败恢复节点，刷新保留展开状态。登记使用对应相机带框过滤 RGB 和明确描述，每个 ID 选项附物体描述，已有 ID 也须当前视觉确认。observe_scene 每题用 SAM3 框标明当前候选，主体相机优先并标明头部/左右腕；历史参考使用过滤 RGB、日期、实例框和物理历史，不混入其他当前候选或历史剪裁掩码。SAM3 掩码继续用于几何测量。程序边界及验证见 [Decisions 与数据库审计](decisions-database-audit-20261111.md)。

plan_grasp 对官方 goalset 实际选中的抓姿完成三段数值验证。确定拒绝后从冻结池移除该项，继续评估剩余项，未知或无效证据沿 graph 处理。

## 2026-11-12 association and planning update


For an unknown object, one generation node combines four native 100-candidate GraspGen batches on the same cloud, sorts all 400 by score, and filters the executing arm’s TCP axes and physical jaw opening before planning. Each cuRoboV2-Fast grasp request contains the configured grasp_goalset_size ranked candidates. Fully rejected candidates are removed, later batches remain available, and the first grasp that passes all numerical checks ends planning. After a confirmed table release, voxel geometry retains its occupied cells with stale provenance until graph-controlled RGBD remapping.

Command-validation profiling isolated 15-22 seconds in full closure-range lift sweeps after an early collision. Validation now stops on a proven invalid chunk and records partial evaluation. Successful paths still complete all checks. Coverage bounds use the same numerical inputs in bounded chunks, including each next endpoint.

Attachment follows completed Lift and Decisions holding presence and continuous execution identity inheritance. Planning and executing the entire grasp sequence use the detached robot and the official grasp-planning open-gripper model, with a separate closure check. The executing Link3/Link4 links retain the selected-target contact policy during grasp and Lift. Other robot/environment and self-collision checks remain active. Successful verification prepares carrying geometry for later transport and placement. The earlier pre-Lift virtual carrying and opening-range path sweep implementation has been removed.

Responses 每个任务只编排一次，解析或图校验失败立即结束编译。框与角色用声明列表下标引用原文，程序恢复完整引用、默认字段和原任务后验证整张图。固定模板由程序展开，逐物体子图的 completion_pose 在输出 schema 中限定为空，最终回位由根任务声明。执行采用三倍时间伸长和五次 Hermite 插值。MuJoCo 关节目标以 50 Hz 更新，物理积分与跟踪误差检查按原物理步运行。

## 编排边界与观测回放

Responses 编译在模板展开前校验实际输出 schema，展开后校验技能参数、字面实例引用、拓扑、前提、结果绑定、失败终止和完成事实。缺失的肯定前提按运行时的 false 默认值处理。compact 模式继续提供各注册技能的完整 SKILL.md，只压缩合同中的重复字段。固定库包含任务绑定、观测建图、正常回位、下一件建图和单臂搬运模板。单臂搬运接口声明 grasp_view_ready 和 needs_place，调用方必须建立这些事实。复杂批处理和加工流程通过受相同合同约束的显式子图组合。

plan_grasp 的 success_count 仅统计通过完整执行检查的轨迹，solver_success_count 单独记录 SDK 求解结果。request_index 表示实际请求次数，candidate_group_index 表示按 grasp_goalset_size 划分的候选组。已拒绝的候选从原组移除后再求解，首条完整通过的轨迹结束规划。

所有 RGBD、SAM3、Decisions、身份参考和建图使用完整相机视野；不投影工作空间像素掩码，不按可达包络裁碎物体。有效深度与机器人自身点云过滤保留；离线工作空间仅用于数值可达性。

实验观测页默认逐次展示实际 Decisions 请求、完整问题、回答和按发送顺序排列的输入图片。程序身份叠加位于折叠面板，完整传感器 RGBD 从观测 JSON 的 views 读取。历史旧归档保留 raw_views。

verify_grasp 在抬升后读取执行臂的 Base 实测开度。超过 10000 判空，300 至 10000（含边界）判持物，小于 300 调用一次执行臂腕图 Decisions。未持物或缺少必需证据时停止本次任务。确认持物后，程序核对连续抓取记录的目标、执行臂、运行、代次、来源观测、场景及动作版本，继承抓取前已确认目标的永久 ID，再建立 attachment。identity_binding 明确标记 continuous_grasp_execution 和 visual_identity_verified=false；这属于执行过程推定身份。执行记录不一致时保留持物结果与身份未确定状态，不建立 attachment。历史参考保留用于抓取前关联与放置核验，正常主线不再单独做抓后身份题。

实验回放按 graph、视频、decisions、数据库、碰撞场景、原始数据排列。decisions 页只展示实际请求图片，每排四张，按发送顺序读取归档，同时提供 state、图片元数据、questions 与回答。初始描述绑定携带描述相机与采集锚点。新实例确认记录实际比较是否执行，P 标签与永久 ID 显式映射。每张模型图片记录实际尺寸，CAD 预览使用独立静态参考角色。



未知物体按闭爪时的实测 TCP 变换 OBB 的八个角点，用分块外接球覆盖盒体，沿用本次抓取绑定的永久 ID。

GraspGen 使用共同的天机指端坐标系（安装端到指端 185 mm），沿局部 +Z 默认伸入 20 mm，并用实测表面检查张开指垫。前移 10 mm 时指端与 Robotiq 的 195 mm 接触点齐平。filter_grasp_poses 对 CAD 和 GraspGen 候选统一检查执行臂的指端轴向。默认左臂 TCP +X 距基座 −Y、右臂 +X 距 +Y 均在 30° 内。TCP +Z 距正前到正下这段扇区最多 30°，向本臂外侧偏出基座前后竖直平面最多 20°。合格抓姿保留原朝向和分数顺序。 同一物体从抓取前开爪到放置后撤退共用一次位置模式使能。放置下降期间维持原夹持命令，到达释放点后按实测关节角复核张开和撤退。CAD v2 按库顺序展开基本抓姿和局部 Z 轴 180° 变体，用实测物体位姿变换到基座后交给同一筛选技能。可行性由 cuRobo 的 IK、机器人自身及环境碰撞、实际 FK 与目标位姿误差检查决定。抓取 Lift 仍沿世界 +Z 150 mm，并用公开 FK 检查插值点的横向偏移和提升高度。Lift 完成并通过持物核验后建立 attachment。

Decisions 输入以实际发送图片的顺序编号，每张图标明相机角色、观测 ID、代次、时刻、CURRENT/历史/静态目录角色及归一化框坐标约定。当前图片与请求采集绑定检查通过后才发送。当前三图标注本帧框号，历史图标注永久 ID 和采样时刻。初始分组和 CAD 选项分别描述当前标签与目录标签。裁剪和单主体掩码元数据只列出本图主体。支撑或包含证明绑定当帧几何，放置核验读取本次执行绑定的目标和目的地，逐物体完成条件绑定对应目标及子任务。回放同时显示选项代码、完整选项概率分布及单独的 confidence 字段。

入盒绑定使用 destination_kind=container 与 release_mode=container_release，指端 TCP 的释放 Z 等于实测盒口 Z 加实测目标物高，再加控制台冗余。所有容器的 TCP +Z 从基座 +X 朝 −Z 按本次任务的控制台俯角旋转（默认 45°，范围 0° 至 90°），左臂 A 的 TCP +X 沿基座 −Y，右臂 B 的 TCP +X 沿基座 +Y。桌面区域绑定使用 support_region 与 surface_setdown，保持闭爪实测朝向。输出 schema、模板展开及运行时参数校验均拒绝交叉组合。当前能力不支持在容器底部轻放。

固定 single_arm_transfer_v1 在入口显式执行 observe_scene，capture_mode 为 reuse_current，由现有采集版本和关节反馈检查决定复用或新采集，然后进入 identify_target。模板入口要求空手且仍需交付。observed 与 grasp_view_ready 由入口观测建立，全部节点和失败边在展开 graph 中可见。

持物判断中，Decisions 根据当前指间图像和实测开度判断是否夹住材料，包含薄物、形变和深色物体。state 说明接近闭合时仍可持物、背景与遮挡的区别、深色材料及历史图片角色。抬升后先读执行臂的 Base 实测开度。超过 10000 判空，300 至 10000（含边界）判持物，小于 300 调用一次执行臂腕图 Decisions。指定盒位的实测全开回执可确认入盒。任务指定落点或支撑时，verify_placement 使用放后视觉证据。抓后身份从连续执行绑定继承，明确记录推定来源，不另发身份题。

候选沿 generate_grasps → filter_grasp_poses → plan_grasp 传递。

CAD 模型绑定采用 resources/cad_subject_policy.json 中的用户场景声明。已确认身份的 black/object 绑定黑色工件 CAD，blue/bin 绑定蓝盒 CAD，无 CAD 的物体使用已关联实测点云的 OBB。程序按该声明绑定模型并保留来源，FoundationPose 使用当前 SAM3 掩码和 RGBD 估计位姿。

持物和空爪题使用同次 TCP 与相机标定生成的 11 cm 夹持接触区 RGB，保留原始像素分辨率，不加入历史整幅腕图。当前图保持原始像素、不依赖 SAM3、不带物体标签；投影不可用时退回完整当前腕图。历史参考用于跨时刻实例关联。

夹爪通过 tianji_base 的 gripper-command 发送两个离散目标，闭合到 0，张开到 10050。实测开度来自同一会话、同一动作之后的 Base position_counts。抬升后先读执行臂的 Base 实测开度。超过 10000 判空，300 至 10000（含边界）判持物，小于 300 调用一次执行臂腕图 Decisions。闭爪命令的到位容差仍为 99 计数。设备或任务失败在当前节点停止，保留各自的回执。正常投盒后回观测位属于下一件的工作流程。

初始编排必须声明 support_table_refs，引用 task_selectors 中实际可见且参与支撑测量的 table；配置区域不是桌子实体。程序通过当前或缓存实测桌面多边形，唯一绑定控制台区域及支撑高度。Responses 保留方向、序号和用户原话。Responses 按当前三图、任务角色、历史参考和动作回执分组、绑定 ID 和排序。方向按头部画面左右和上下；前表示更近，后表示更远。证据不清时保持未知，特定目标绑定后可跨位置沿用。

### 已交付物体的观测与建图

单臂搬运模板以 verify_release 核实开爪。盒外落点由 verify_placement 验收。正常回位模板复用释放帧建立局部避障图并回观测位。不限数量的任务在回位后采集新三图检查来源。仍有目标时复用该帧建全局图。普通入盒保留永久 ID、盒 ID 和开爪回执。每次建图明确记录 global 或 local、选择理由及父图。局部图继承已有障碍，未赋予实例 ID 的有效深度正常进入匿名 TSDF，再生成 ESDF。遮挡本身不会生成障碍。

回位前的局部图按数据库移动记录和显式失效记录更新实例层。其余已建模物体按 ID 沿用父图，匿名障碍由当帧头部深度更新。静态桌面沿用已发布 cuboid；只有目视核验桌面落点才需要当前桌面测量。该测量不触发桌面碰撞层失效。
