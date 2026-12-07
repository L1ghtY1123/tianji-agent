# Agent 开发约束

Responses 按当前三图、任务角色、历史参考和动作回执分组、绑定 ID 和排序。每个视角保留 RGB 掩码，独立达到 30 个有效点且深度覆盖至少 50% 的视角提供点云。同一帧同一类别复用框，空框表示这一路没有候选。已在指定盒位实测开爪的物体在数据库登记完成，永久退出实例关联。确认投盒的该件退出后续身份匹配；盒外放置在释放后找回原 ID 并核对编译条件。

每件释放后先用释放帧建立避障局部图，再核对观测位。双臂静止且所有关节偏差均在 3° 以内时直接记录到位，超出范围时规划并执行回位。Base 确认回位动作完成后即可使用该视角；随后若发生新动作则需要重新取得有效观测。局部更新按已记录移动或显式失效的 ID 替换实例碰撞层，静态桌面和其余有效实例沿用父图。落点视觉测量不触发静态桌面碰撞层更新。逐个清台在每次交付回位后采集新三图。同一次 Responses 返回各实例的三路框、相关历史 ID、来源覆盖和余件顺序。来源完整可见且没有余件时结束循环。

匿名层只融合头部深度。全局和局部图在合并当前及历史 TSDF 后按实测模型剔除体素，再重算 ESDF。实心 OBB、cuboid 的每面沿自身轴向外扩 0.02 m；实心 CAD 剔除网格实体和真实三角面外 0.02 m 的距离带，敞口盒沿实际盒壁和盒底剔除。敞口盒保留离开盒底和盒壁的独立障碍。

从盒子取物时，identify_target 在当前 CAD 盒体坐标系内核对目标水平范围、盒底和盒口；抓取高度取目标下方的实测倾斜盒底。入盒释放使用当前配准的盒底中心和盒口实测高度。

「放进右侧盒子里」绑定目标盒的永久 ID，释放 XY 取实测 CAD 内底面多边形顶点在基座 XY 的平均值。实测在绑定位姿全开即登记入盒，撤退单独验收。三台相机均看不到物体时保留身份、目标盒和释放回执，实际落点记为未测量。桌面位置 A 使用基座固定 XY，释放后的同步 RGBD 核对桌面承托，同帧关联 Responses 判断原件是否占到投影的 A 区，包括压线。

普通新任务用一次 Responses 输出 graph、初始三图框、同物分组和角色顺序。有活动历史 ID 时独立比对编号图和历史参考，初始按数量原地结束时独立核验计数。后续有新定位需求的帧在一次请求中输出框和归属。对给定的首帧候选框逐一分组、拒绝或暂缓。后续新帧直接按物理实例返回每路可见框。每组至多包含每路相机的一个框，再匹配一个活动 ID、声明新物体或暂不绑定。一个历史 ID 在一帧内只能使用一次。放后观测可以参考已执行的开爪记录，实际落点由当帧证据确认。必要证据不足时，graph 结束并保留诊断。

普通轨迹到位容差为逐关节 1°。逐关节实测漂移在 1° 以内（含边界）时，轨迹派发和静止观测复用视作同一关节位姿。真机和仿真均以本次同步采集的双臂实测关节为全局建图参考。各相机曝光和发布时逐关节与采集的偏差最多 1°（含边界）。初始化建全局图。逐个清台在每次交付回位后采集新三图。同一次 Responses 返回各实例的三路框、相关历史 ID、来源覆盖和余件顺序。来源完整可见且没有余件时结束循环。最后一件回位后结束。局部更新关联同一实验的上一版地图。局部图补入当前可见的障碍和空间体素。跨控制代次，只有核对本次实验的停止回执、物理世界和父图身份后，才可复用历史几何。新代次的运动仍需重新发布地图和规划。未见且无移动记录的物体沿用原碰撞层。操作或观测已使位置失效的物体保留旧障碍并等待重测。首次建图必须发布全局底图。超差或缺少关节反馈时报告采样环节、机械臂和关节。

开爪与闭爪均读取同一 Base 动作的实测反馈。闭爪后抬升、开爪后撤退分别从当时的实测关节准备命令，碰撞检查覆盖实际派发的路径。任务图内的加工技能须被当前作用域的 TaskSpec.processing 声明。

本文仅描述当前合同；历史实验不是开发指令。修改前阅读 README，并以当前代码和运行合同为准。开发任务可使用 `writing-clear-code`，并遵循本项目当前的架构与接口约定。用户最新明确要求优先。

## 工作边界

- 通过 SSH 在 Ubuntu 的 `/home/guangyu/projects/tianji-agent` 工作；独立 CAD 库 `/home/guangyu/projects/CAD` 与统一算法库 `/home/guangyu/projects/tianji-algorithms` 已获本任务维护授权。不要创建平行项目或工作树，不使用 sub-agent，不修改其他用户服务。
- 目录边界（2026-11-17 最新用户确认）：Agent 只通过 HTTP/RPC 调用算法，不安装或导入算法 SDK。官方源码、通用服务、FoundationPose 跟踪/缓存及注册数据在算法仓库。双臂 SDK 计算在算法仓库 curobov2fast/robot_service，不能反向导入或挂载 Agent。Agent 的 integrations 只保留 CPU 数据合同和业务逻辑；通用客户端通过 dependencies/algorithm-clients 的已发布 wheel 安装。Agent Compose 只含 web；算法在自己的项目独立启停。
- 官方 SDK、安装包与参考工程只读；算法只通过匹配固定版本的公开接口调用。所有涉及 cuRoboV2-Fast 的技能统一使用 cuRoboV2-Fast v0.9.0，规划工厂启用 官方默认求解器配置。源码基线由算法服务发布，Agent 不读取算法仓库文件。不能修改 SDK 或省略碰撞检查来提速。
- Agent 与独立算法项目合计最多 4 逻辑核：web 1.5、cuRoboV2-Fast 1、SAM3/GraspGen/FoundationPose 各 0.5。OMP/MKL/OpenBLAS 单线程，web 软件渲染最多 2 线程。本地重检查串行。可增加本项目 RAM/VRAM，以实测收益与不 OOM 为准。
- 替换功能时同步删除旧入口、实现、专属配置、无效依赖和专属测试；当前仓库按用户要求不保留 `tests/`、`web/tests/` 和测试专属依赖；用静态检查、构建、实际入口及按需完整仿真验证。检查动态注册、前端、部署副本，远端同步包括删除。历史实验留在 data，不能靠历史兼容分支延长旧框架寿命。

## Base 接入边界

- 机器人、夹爪、RGBD 与加工均通过 WebSocket 访问所选 tianji_base；Agent 不导入 MuJoCo、不直连控制器。手工仿真场景和 CAD 选择完全归 Agent，独立场景适配器只调用所选 Base 的场景接口。Base 校验模式和设备身份后转发通用网格/配置，Simulation 保存并执行物理场景。Base 仅展示机器人实测模型。真机/未知模式禁止物理场景写入，任务算法不接收配置接口或物体真值。启动顺序为真机/Simulation、Base、Agent，三者必须在各自项目手动分别启动，不提供联合启动入口；Agent 从所配置 Base 地址的运行身份自动识别模式。
- 数值 FK 与机器人自身深度剔除通过 HTTP 调用 cuRoboV2-Fast 服务，由服务使用公开 Kinematics/RobotSegmenter。Agent 嵌入 Base 实测 Viewer，录像由 Agent 归档与编码。
- Agent 只有一个 HTML 工作台，任务、仿真场景、碰撞球、工作空间、回放与嵌入 Base 控制台用 hash 面板切换。功能不得新开页面；面板 DOM/CSS 隔离并在隐藏时暂停预览。碰撞球显示的本体和球必须使用相同关节与开夹爪配置，Base 的只读模型求值仅用于显示。Simulation 启动 observe、Base 内置 observe 与 Agent 观测目标保持一致。
- 场景感知、建图和拆包对照使用具备标定和曝光时刻实测反馈的三路 RGBD。仿真核验同一物理帧。真机须在双臂静止、图像稳定时按同一采集时钟配对，全部 RGB 与深度曝光时差不超过 20 ms。诊断预览仅用于显示。
- Runtime 依赖 `robot_interface.py` 的 Gateway/Geometry 接口；具体 Base WebSocket 与算法客户端仅由 app 组合入口注入。仿真录像通过 Gateway 向 Base 请求同一物理帧的四个 RGB 视角，由 Agent 归档。
- 环境与物体状态仅来自 RGBD 感知；Agent 孪生只接收机器人实测姿态并叠加感知点云/碰撞场景，禁止加载仿真物体真值。夹爪状态来自 Base；删除本地宽度预测和旧放置配置筛查，保留关节轨迹的 cuRoboV2-Fast FK/碰撞校验。
- Base 保留彩色模型；Simulation/Agent 显示灰白机器人及立柱、黑色夹爪/相机。显示配色不修改模型几何或标定。
- 算法镜像不加版本、日期或用户后缀；Docker 隐式使用 latest，精确版本和 ID 记录在清单。共享算法为 `tianji-algorithm-<算法>`，不带用户后缀；guangyu 的真机和仿真 Base 使用 `jodell-console:0.2.0-guangyu`，其他实例按各自配置启动。SAM6D 不部署。镜像 ID 和历史来源见 `deploy/runtime-images.json`；挂载代码变化不新建镜像，不清理其他用户或仍被容器引用的资源。
- 本次跨仓维护已获用户授权，包括 Ubuntu 的 `/home/guangyu/projects/tianji_base` 和 `/home/guangyu/projects/tianji-simulation`。运行说明与验证边界见 docs/base-integration.md。
- 日常入口保持稳定：当前 guangyu 仿真三个项目都在各自目录使用 `bash start.sh` / `bash stop.sh`，不要把内部脚本或长 Compose 命令替代日常命令示例。每个脚本只管理自己的项目。Base 的根入口默认使用当前仿真配置，`real_web_dev.sh` 保持真机入口。镜像、IP、网络等配置留在各项目现有部署文件中。说明命令时区分模式、浏览器 SSH 转发与服务启动，维护 docs/base-integration.md 中的统一说明。
- 三个项目启动不等待其他项目在线，停止不改变其他项目生命周期。Base 与 Simulation 容器分别命名 `tianji-base-guangyu`、`tianji-simulation-guangyu`，不得加 Agent 前缀。Base 身份与设备就绪只作为 Agent 执行任务的门槛，不能阻止网页启动。
- guangyu 的项目源码、服务启动和运行验证都在 Ubuntu 通过 SSH 进行。Windows 使用系统 OpenSSH 转发网页，用浏览器访问本机回环地址。仿真 Base 用 8000，真机 Base 用 18000，Agent 用 8350。命令应可在 Windows 任意目录运行，只依赖 SSH 登录凭据。

## 模型与 graph

- 每次实验使用独立的 SQLite 实例库，第一个实例 ID 为 1。历史实验按运行 UUID 独立归档。时间记忆数据库保存实例集合、永久 ID、历史观测、操作记录和加工谱系，通过 `ObjectRecord/ObjectObservation/ObjectOperation` 更新。空间记忆就是碰撞场景，保存实际几何及其来源、版本、启用和有效性状态，通过 `CollisionUpdate/CollisionSnapshot` 管理。原始观测、`GeometryMeasurement/GeometryObservation` 测量缓存及配置区域归执行层。`PolicyTaskProgress` 只持有本次任务责任和回执。Graph 接收 `GraphSkillResult`，Decisions 接收单题 `DecisionQuery`。回放使用“时间记忆数据库”和“空间记忆”，时间记忆显示独立提交快照。禁止将任务状态写回实例数据库。

- 入口为初始 Responses（gpt-6.2-sol，low），输入自然语言、三相机初始 RGB、配置区域、CAD 目录、技能契约及 prompt，输出三路框、同物组、任务角色与顺序、目的地区域及策略图。操作员只输入任务。初始物体类别取自任务原文，三图用于定位和消歧。对任务原文提及并有实测依据的每个物理实例分配永久 ID，包括待逐件处理的实例和仅用作参照的物体。被提及的桌面以 RANSAC 拟合成 cuboid，其余具名物体有匹配的精确 CAD 就用配准网格，无 CAD 用实测 OBB。未提及的物体（包括未提及的桌面）的头部可见深度只进入匿名 TSDF/ESDF。来源、目的地和顺序保留在任务指令中。模型可声明单件或批次搬运根模板，或写出完整自定义图；程序统一展开为 `version=2` 图后校验。边采用 `sources/outcomes/target/max_traversals` 路由组声明，程序按源与结果的笛卡尔积展开并生成唯一边 ID。模型通过 on_failure/on_unknown 显式声明作用域公共失败去向，单独路由覆盖相应默认，router/end 继续显式声明。模型决定任务组合、自定义路由和次数；可显式引用 resources/policy/subgraphs.json 的固定模板并绑定输入，程序展开模板及依赖，再对全部节点和边执行相同完整校验。模板不得隐藏物理动作或替代最终任务验收。开局只调用一次 Responses。完整输出与校验错误归档。校验通过后执行，失败立即结束编译。Responses 按当前三图、任务角色、历史参考和动作回执分组、绑定 ID 和排序。新实例确认后由独立登记器分配永久 ID。
- 编排失败记忆由独立 CompilationMemory 保存到 data/runs/compilation-memory.sqlite3，按请求哈希去重并按当前可执行契约指纹提供历史约束与反例。新任务和任务重置保留记录。真实终止技能失败独立存入同库 execution_failures，按运行去重、按可执行契约筛选，提供有日期的失败证据。Responses 修订保留此前各轮错误，数据流与失败终止规则的错误同轮报告。实例记忆继续独立保存物理身份和操作历史。
- 实例集合属于可更新、可查询的时间记忆数据库。graph/subgraph 负责逐物体流程，允许共享子图使用 $selected 循环处理当前目标。独立 subgraph.task 为可选表达，执行账本在选中输入时登记处理责任。graph node ID 表示控制节点，不能当作物体 ID；CAD asset ID 表示可被多个物体实例共享的模型。
- Responses 编排任务主线。visual router 以当前图像判断已有条件。技能失败或结果未确认时，执行器记录证据并终止。
- 跨 skill 的观测、回位、选臂、建图和核验必须出现在模型 graph。skill 内允许固定算法步骤和真实前提。禁止隐藏流程、重播已完成物理效果、用空队列宣称完成。每个 subgraph 显式到达自己的 end。
- 批处理每件交付后，复用释放帧更新回位地图，双臂回到配置观测位姿。逐个清台在每次交付回位后采集新三图。同一次 Responses 返回各实例的三路框、相关历史 ID、来源覆盖和余件顺序。来源完整可见且没有余件时结束循环。最后一件回位后结束。all/count 使用共享子图，初始数量不限制运行时成员。最新观测确认来源盒已空即结束本批。最终双臂回位由实际关节反馈验收。VLA 起始姿态仍属于加工技能前提。
- 初始候选不是已确认事实；observe_scene、select_target、verify_task_completion 由 graph 安排。完成证明绑定动作 epoch 与物体记录版本。产物独立永久 ID，保留输入/产物谱系及加工回执。

## Decisions 与感知

- Decisions 仅在抬升后执行爪实测开度小于 300 时判断持物。当前身份、区域占用、显式视觉分支、额外视觉验收和拆包前后比较由 Responses 处理。本轮选物使用同帧 Responses 的排序，数值选臂、碰撞建图和动作回执由程序核对。
- 所有 RGBD、SAM3、Decisions、身份参考和建图使用完整相机视野；不投影工作空间像素掩码，不按可达包络裁碎物体。有效深度与机器人自身点云过滤保留；离线工作空间仅用于数值可达性。
首帧用 Responses 分相机框提示 SAM3。桌面仅在头部相机 3 取框及分割。每个视角保留 RGB 掩码，独立达到 30 个有效点且深度覆盖至少 50% 的视角提供点云。初始 Responses 直接在原始三图中建立同物框组。后续需要比对活动 ID 时使用原 graph 指定的角色和带时间的历史参考。抬升后先读执行臂的 Base 实测开度。超过 10000 判空，300 至 10000（含边界）判持物，小于 300 调用一次执行臂腕图 Decisions。其余技能复用已采帧，身份不明、采集无效或需要新地图而无当前帧时结束待确认。释放帧可同时核验空爪、落点和建图。后续新帧由同一次 Responses 返回当前框和历史归属。SAM3 只在同帧 Responses 框中取掩码。Responses 按当前三图、任务角色、历史参考和动作回执分组、绑定 ID 和排序。任意入盒任务按绑定释放位姿和全开反馈确认交付。投盒后保留交付回执，移除该件具名碰撞层。头部看到的内容物表面进入匿名 TSDF/ESDF，遮挡处保持原有观测状态。盒壁与盒底保留 CAD。其余放置按任务要求以新观测验收落点。已入盒物体保留原 ID、目的盒和到位开爪回执。 多物体和加工任务使用同一组逐相机框和实例绑定。Responses 按当前三图、任务角色、历史参考和动作回执分组、绑定 ID 和排序。当次 Responses 没有框的视角保留为空。Responses 按当前三图、任务角色、历史参考和动作回执分组、绑定 ID 和排序。不同实例的问题并行，争用同一 ID 的结果保留待确认。桌面、容器和非任务物体同样参与。同一采集的已提交掩码可直接读取。Responses 按当前三图、任务角色、历史参考和动作回执分组、绑定 ID 和排序。多个固定角色的组合能放入单题时，一次选择完整绑定。其余角色按引用依赖绑定，同一轮的独立问题可并行。已有历史身份时，两视角已匹配、第三视角归属待定且没有矛盾证据，可用已匹配的视角核对历史 ID。第三视角继续待确认。
- 数据库保存永久 ID、原始参考及操作历史。登记要求完整实例掩码上的有效测量，不要求所有像素可达。身份确认后才发布绑定永久 ID 的 CAD/OBB 几何；程序关联记录真实来源。未见对象保留历史，旧位置不冒充当前测量。
- 每个 Decisions HTTP 请求一个问题，复用同一冻结采集，保留原始请求、回答和转换原因。二值/多选按概率最大项，confidence 只归档，不设 0.8 等接受或缓存门槛。多选平分取服务明确选择的并列最大项，拒答记为调用失败。有效 no/unknown 不通过重复同一问题强行变成 yes。
抓取从目标沿末端 −Z 后退 150 mm 处接近，沿末端 +Z 进给，Lift 沿固定世界 +Z 提升 150 mm。放置从释放点正上方 150 mm 沿世界 −Z 下降，开爪后沿世界 +Z 上撤 150 mm。

verify_grasp 在抬升后读取执行臂的 Base 实测开度。超过 10000 判空，300 至 10000（含边界）判持物，小于 300 调用一次执行臂腕图 Decisions。确认持物后，将本次完成抓取的目标永久 ID 绑定到夹爪并建立 attachment。空抓终止任务。缺少设备反馈时报告 Base 来源并保留原始错误。
- 入盒在绑定释放位姿实测张开夹爪时登记；盒外还须视觉找回原 ID。入盒以绑定放置位姿与实测全开确认释放。记录入盒回执和测量时间，之后持续保留该 ID 的交付记录，跳过盒内已投放物体的框选和实例关联。
- TaskSpec.allowed_intermediate_refs、unsupported_placement_constraints、visual_completion_conditions 由初始 Responses 明确编译。固定目标能力之外的放置条款声明不支持；运行时不改 XY、重新解释许可或让模型放宽要求。标准交付、加工、数量/顺序与最终姿态使用已核验回执、谱系和实际关节反馈，只有额外视觉要求再次看图。
- 观测权限仍由 captures_observation 声明。只有 observe_scene、verify_grasp、verify_release、verify_unpack、verify_task_completion 和初始 bootstrap 可采集；规划、运动、router 不隐藏采集。仅对无有效回答的 HTTP 429/502/503/504 或网络故障最多三次重发同一冻结请求并独立归档，不重放技能。

## 几何、抓取与放置

- 所有 RGBD、SAM3、Decisions、身份参考和建图使用完整相机视野；不投影工作空间像素掩码，不按可达包络裁碎物体。有效深度与机器人自身点云过滤保留；离线工作空间仅用于数值可达性。
execute_grasp 和 execute_place 均下发三段时间序列。放置在 place 段末尾松爪，随后执行张开、已 detach 的 retreat。

- 已知 CAD 在有足够有效深度的一个视图运行 FoundationPose，优先头部。无 CAD 物体以同一观测、同一实例的掩码深度建模。每个视角保留 RGB 掩码，独立达到 30 个有效点且深度覆盖至少 50% 的视角提供点云。各有效视角的表面在世界系去重，只有一路有效时使用该路。OBB 的长宽高取实测可见范围，测量误差另记。GraspGen 只接收有效深度像素最多的合格视角点云。碰撞、attachment 和放置使用完整实测几何。
- `LUNA_CAD_ROOT` 指向独立 CAD 库；项目 resources/cad 是运行副本。蓝盒 1000 面、黑件 999 面，配准和碰撞使用相同表面，禁止恢复高面数双模型分支。保持坐标、A/B 离线抓姿及其哈希绑定一致。
- FoundationPose 输入当前 SAM3 掩码、RGBD、CAD 和对应标定；头部有效深度达门槛时使用头部，否则取有效深度支持最多的合格腕部，输出转换到世界坐标。采用来源和坐标绑定一致的配准位姿。敞口 CAD 盒用当帧已关联的各视角深度分别提取盒底和盒沿，按目录中的内高求共同朝向和底面高度。可见轮廓用于校正平面内位置与航向，校正需通过各参与视角的深度复核。无法测定位姿时报告该盒 ID。新观测更新位姿，不能把历史位姿当新测量。
- 物体记录永久 ID 绑定 CAD/OBB。每次发布全工作空间碰撞场景。后续更新绑定前一场景版本，保留未见障碍和未获新测量的历史背景体素，按新测量更新物体层。动作影响几何后由 graph 显式观测、更新并验证运动覆盖。
TCP 统一使用 gripper_front_A/B，实际机器人定义为安装端局部 +Z 185 mm。GraspGen 服务在边界将 Robotiq 模型的 base_frame 沿 +Z 195 mm 转为模型 TCP，应用与可视化消费末端位姿。训练模型的夹爪尺寸差异需保留在来源记录中。
- 三段抓取采用张开的夹爪。具名抓取目标保留在碰撞图，抓放阶段采用双方夹爪的 Link3/Link4 接触策略。执行前逐段核对环境、另一臂、非接触部件与目标接触条件。MotionPlanBinding 绑定目标、目的地、臂、采集、场景和参数，变化后重新规划。
- 抓取目标的 CAD、OBB 或体素层从选中到抓取期间保持启用。左右夹爪各自两指的 Link3、Link4 共八条活动连杆使用接触豁免。掌部、Link2 和其他连杆继续检查目标，环境与双臂避碰另行核验。这些链接与其他环境物体、另一臂、其余部件与目标及自碰撞继续使用原数值检查。未知物体端点按完整实测点云检查张开接触垫网格凸包间隙，计入配置的测量不确定性和碰撞余量。
- 工作空间使用已有离线包络；位置可达不代表姿态 IK 或路径无碰撞。两臂都能覆盖源点和释放点时，选两点中点所在侧的臂（基座 +Y 为 A，−Y 为 B，中线上选 A）。同一搬运期间锁定执行臂。通用任务不按颜色固定左右臂。
桌面位置 A 使用基座固定 XY，入盒释放使用已配准盒子的内底面中心，实测支撑几何用于点位准入与碰撞检查，桌面释放时保持闭爪实测朝向。容器释放时夹爪 TCP 的 +Z 从基座 +X 朝 −Z 下倾，控制台可设 0° 到 90°，默认 45°。入盒时左臂 A 的 TCP +X 沿基座 −Y，右臂 B 的 TCP +X 沿基座 +Y。任务启动时冻结设置。夹爪指端 TCP 的释放 Z 等于实测桌面 Z 或盒口最高点 Z，加上抓取前测得的目标物体竖直高度，再加控制台冗余（默认 20 mm）。选臂与放置规划使用同一释放点。规划与执行按实际抓姿检查夹爪、持物和环境碰撞，目标或轨迹碰撞则停止。开爪时核对实测指端 TCP 与绑定的目标 XYZ，三维位置容差为 5 mm。
- vla_unpack 的配置 XY、固定姿态和双臂起始状态是该 skill 前提，不是通用编排模板；prepare_unpack 显式执行并核验。仿真加工效果及产物随机位置只用于效果内部，视觉确认产物后再进入地图。

## 验证与文档

影响技能用途、前提、算法、结果、恢复或状态时，同步 contract/SKILL.md、docs/luna-skills-guide.md 与 README。报告真实实测，区分静态/构建检查、健康检查和完整仿真；保留失败证据，不把一次成功说成稳定成功率。桌面 A 与入盒两项单件任务以各自 90 秒为性能目标。从 run_start 计至验收、实测回位后的 run_end，包含编排与视觉调用。

完全相同的路由声明按 source、outcome、target、max_traversals 合并，次数保持原声明值。不同目标或不同次数仍返回冲突。verify_release 显式声明释放模式，工作区轻放的地图失效前提继续传递，普通盒上释放采用独立的条件性占据发布结果。

完全相同的完整子图定义合并为一个作用域，同 ID 不同定义继续拒绝。已完成的物理操作和加工谱系保留。

编排失败记忆按技能和具体前提保留不同错误实例，不能让同一错误码的两条示例覆盖其他前提失败。提示中的历史证据保留事实依赖，完整符号路径在原始实验中归档。



实验归档仅保留 graph、视频、观测图、时间记忆数据库、空间记忆及实际模型/算法原始输入输出。复用相同数组和图像，以引用连接记录；视频编码完成后清理中间文件。

二值事实判断按较大概率输出结果，P(true)>0.5 为 true，P(true)<0.5 为 false。多选取选项概率的最大项；有效响应未包含分布时使用服务合法选择。confidence 仅作审计，任何 Decisions 接受/缓存逻辑不得追加 0.8 等 confidence 门槛。多选平分使用服务显式选中的并列最大项，拒答记录为调用失败；协议错误明确记录。


任务技能首次返回 `failure` 或 `unknown` 即停止后续派发。结果和归档用 `failure_source` 标记来源。抓空、目标不明和规划失败记为 `task`，Base 通信、必需反馈和命令执行故障记为 `tianji_base`。保留原始错误与已执行动作的回执。

GraspGen uses 100 candidates per round with one graph-controlled additional round. plan_grasp submits the configured grasp_goalset_size ranked candidates per request and retains all numerical validation. Confirmed surface release invalidates voxel geometry pending explicit RGBD remapping.

Attachment follows completed Lift, confirmed holding and the target ID bound to this grasp. Pregrasp, approach and lift use the detached robot with the executing gripper fixed open. Base closes the gripper at the grasp waypoint and returns measured feedback. Keep the selected object enabled in the published collision scene. Both grippers use the Link3/Link4 finger exemption. All remaining links check the target. The independent environment and inter-arm checks use the measured world. Successful verification prepares carrying geometry for transport and placement using the actual gripper joint feedback at attachment time.

Responses 每个任务只编排一次，解析或图校验失败立即结束编译。固定模板由程序展开，逐物体子图的 completion_pose 在输出 schema 中限定为空，最终回位由根任务声明。执行采用三倍时间伸长和五次 Hermite 插值，轨迹仅通过 Base 下发。真机和仿真共用双臂位置点列的 `position_dispatch=sequential`，由 Base 按先 A 后 B 调用各臂 SDK。控制器更新、仿真物理积分和实测跟踪检查由 Base/Simulation 承担。

实验回放按 graph、视频、视觉证据、数据库、碰撞场景、原始数据排列。视觉证据页按观测列出 Responses、Decisions 的实际调用；从请求原图与响应坐标显示中途三相机框选，编排版本单独列出。模型输入每排四张，按发送顺序读取，同时提供 state、图片元数据、questions 与回答。初始描述绑定携带描述相机与采集锚点。新实例确认记录实际比较是否执行，P 标签与永久 ID 显式映射。每张模型图片记录实际尺寸，CAD 预览使用独立静态参考角色。

未知物体按闭爪时的实测 TCP 变换 OBB 的八个角点，用分块外接球覆盖盒体，沿用本次抓取绑定的永久 ID。

GraspGen 使用共同的天机指端坐标系（安装端到指端 185 mm），沿局部 +Z 默认伸入 20 mm，并用实测表面检查张开指垫。前移 10 mm 时指端与 Robotiq 的 195 mm 接触点齐平。filter_grasp_poses 对 CAD 和 GraspGen 候选统一检查执行臂的指端轴向。默认左臂 TCP +X 距基座 −Y、右臂 +X 距 +Y 均在 30° 内。TCP +Z 距正前到正下这段扇区最多 30°，向本臂外侧偏出基座前后竖直平面最多 20°。合格抓姿保留原朝向和分数顺序。CAD v2 按库顺序展开基本抓姿和局部 Z 轴 180° 变体，用实测物体位姿变换到基座后交给同一筛选技能。可行性由 cuRoboV2-Fast 的 IK、机器人自身及环境碰撞、实际 FK 与目标位姿误差检查决定。抓取 Lift 仍沿世界 +Z 150 mm，并用公开 FK 检查插值点的横向偏移和提升高度。Lift 完成并通过持物核验后建立 attachment。

Decisions 输入以实际发送图片的顺序编号，每张图标明相机角色、观测 ID、代次、时刻、CURRENT/历史/静态目录角色及归一化框坐标约定。当前图片与请求采集绑定检查通过后才发送。跨时刻身份选项给出当前与历史实例之间的一对一指派，同一帧约束一对一。裁剪和单主体掩码元数据只列出本图主体。支撑或包含证明绑定当帧几何，放置核验读取本次执行绑定的目标和目的地，逐物体完成条件绑定对应目标及子任务。回放同时显示选项代码、完整选项概率分布及单独的 confidence 字段。

固定 single_arm_transfer_v1 在入口显式执行 observe_scene，capture_mode 为 reuse_current，由现有采集版本和关节反馈检查决定复用或新采集，然后进入 identify_target。模板入口要求空手且仍需交付。observed 与 grasp_view_ready 由入口观测建立，全部节点和失败边在展开 graph 中可见。

持物判断中，Decisions 根据当前指间图像和实测开度判断是否夹住材料，包含薄物、形变和深色物体。state 说明接近闭合时仍可持物、背景与遮挡的区别、深色材料及历史图片角色。verify_grasp 仅在开度小于 300 时调用此视觉判断。verify_release 核对本次实测开爪。持物后沿用本次抓取的目标 ID。

两种来源只使用通过 filter_grasp_poses 的候选进行 IK 和完整碰撞检查。

CAD 模型绑定采用 resources/cad_subject_policy.json 中的用户场景声明。已确认身份的 black/object 绑定黑色工件 CAD，blue/bin 绑定蓝盒 CAD，其余身份使用已关联实测点云的 OBB。程序按该声明绑定模型并保留来源，FoundationPose 使用当前 SAM3 掩码和 RGBD 估计位姿。

持物和空爪题使用同次 TCP 与相机标定生成的 11 cm 夹持接触区 RGB，保留原始像素分辨率，不加入历史整幅腕图。当前图保持原始像素、不依赖 SAM3、不带物体标签；投影不可用时退回完整当前腕图。抬升后先读执行臂的 Base 实测开度。超过 10000 判空，300 至 10000（含边界）判持物，小于 300 调用一次执行臂腕图 Decisions。场景语义题始终包含三路当前全景。历史参考用于跨时刻实例关联。

夹爪通过 tianji_base 的 gripper-command 发送两个离散目标，闭合到 0，张开到 10050。实测开度来自同一会话、同一动作之后的 Base position_counts。抬升后先读执行臂的 Base 实测开度。超过 10000 判空，300 至 10000（含边界）判持物，小于 300 调用一次执行臂腕图 Decisions。闭爪命令的到位容差仍为 99 计数。设备或任务失败在当前节点停止，保留各自的回执。正常投盒后回观测位属于下一件的工作流程。

首帧用 Responses 分相机框提示 SAM3。桌面仅在头部相机 3 取框及分割。每个视角保留 RGB 掩码，独立达到 30 个有效点且深度覆盖至少 50% 的视角提供点云。初始 Responses 直接在原始三图中建立同物框组。后续需要比对活动 ID 时使用原 graph 指定的角色和带时间的历史参考。抬升后先读执行臂的 Base 实测开度。超过 10000 判空，300 至 10000（含边界）判持物，小于 300 调用一次执行臂腕图 Decisions。其余技能复用已采帧，身份不明、采集无效或需要新地图而无当前帧时结束待确认。释放帧可同时核验空爪、落点和建图。后续新帧由同一次 Responses 返回当前框和历史归属。SAM3 只在同帧 Responses 框中取掩码。Responses 按当前三图、任务角色、历史参考和动作回执分组、绑定 ID 和排序。任意入盒任务按绑定释放位姿和全开反馈确认交付。投盒后保留交付回执，移除该件具名碰撞层。头部看到的内容物表面进入匿名 TSDF/ESDF，遮挡处保持原有观测状态。盒壁与盒底保留 CAD。其余放置按任务要求以新观测验收落点。已入盒物体保留原 ID、目的盒和到位开爪回执。 多物体和加工任务使用同一组逐相机框和实例绑定。Responses 按当前三图、任务角色、历史参考和动作回执分组、绑定 ID 和排序。当次 Responses 没有框的视角保留为空。 已知 CAD 在有足够有效深度的一个视图运行 FoundationPose，优先头部。无 CAD 物体以同一观测、同一实例的掩码深度建模。每个视角保留 RGB 掩码，独立达到 30 个有效点且深度覆盖至少 50% 的视角提供点云。各有效视角的表面在世界系去重，只有一路有效时使用该路。OBB 的长宽高取实测可见范围，测量误差另记。GraspGen 只接收有效深度像素最多的合格视角点云。碰撞、attachment 和放置使用完整实测几何。

需要桌面引用时，support_table_refs 引用 task_selectors 中实际可见且参与支撑测量的 table；配置区域不是桌子实体。程序通过当前或缓存实测桌面多边形，唯一绑定控制台区域及支撑高度。Responses 保留方向、序号和用户原话。物体方向使用头部相机 3：按画面判断左右和上下，前更靠近镜头、后更远。抓取和碰撞规划仍使用标定的基座坐标。初始场景只提供识别范围与起始线索；后续位置、数量、支撑和交付使用当前证据。证据不清时保持未知，特定目标绑定后可跨位置沿用。

当前有限任务边界与证据实现见 [可靠性修正](docs/scoped-reliability-20261115.md)。点云抓姿从两夹爪重合的安装原点沿局部 +Z 应用 rag_mount_advance_m（默认 20 mm，可调 0–30 mm），再换算成执行臂 RAG 指端，在 IK 前用实测表面核对开口与指垫。所有 GraspGen 候选使用同一伸入值。当前只要求同臂覆盖来源与固定目的地、固定 CAD。物理记忆提交使用独立 PhysicalMemoryWriter，历史失败按实现/合同/子图/配置版本筛选，较早身份参考每实体最多 3 次采集。
