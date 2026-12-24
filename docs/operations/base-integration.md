# Agent 与 Tianji Base 接入

Agent 通过 Base 收发机器人指令和相机数据，并调用独立 VLA 服务。任务编排、技能判断、效果验收、失败恢复和记忆由 Agent 负责。仓库名为 `tianji-agent`，Agent 运行环境不安装 MuJoCo。算法服务独立运行。Agent 将控制器点列交给 cuRobo，在当前场景和夹爪状态下完成碰撞检查。单臂轨迹使用实测对臂位姿，双臂轨迹按同一时间轴检查。Agent 将 A、B 两组等长点列一起提交，指定 `position_dispatch=sequential`。Base 先提交 A，随后核对 B 的状态和起点并提交 B，无需等待 A 到位。Robot Bridge 核对会话、控制权、起点、设备限位与速度，再下发点列并返回实测到位回执。

```mermaid
flowchart LR
    A["tianji-agent<br/>任务、碰撞场景、cuRobo 规划、实验录像"]
    B["tianji_base<br/>Robot Bridge、设备驱动、真机标定"]
    R["真机<br/>机械臂、夹爪、三台相机"]
    S["tianji-simulation · Isaac Sim / MuJoCo<br/>独立 URDF、虚拟相机标定、物理场景"]
    C["cuRoboV2-Fast"]
    V["所选 Base 的独立 VLA Client"]
    A <-->|"HTTP · 拆包提示词、状态与停止"| V
    V <-->|"WebSocket · 观测与动作"| P["VLA 推理服务"]
    A <-->|"WebSocket · 任务场景与避障规划"| C
    B <-->|"WebSocket · 手动建图与外部规划"| C
    A <-->|"WebSocket · 轨迹、夹爪、状态、RGBD、仿真场景与录像帧"| B
    B <-->|"Marvin SDK / UDP · 控制与反馈<br/>末端 CAN · 夹爪；相机 SDK / USB · RGBD"| R
    B <-->|"同一 Marvin SDK / UDP · 控制与反馈<br/>HTTP · 物理场景、RGBD、四视角录像帧"| S
```

## 控制台与场景归属

日常使用 [Agent](http://127.0.0.1:8350/)：任务、graph、三相机、Decisions、记忆、点云诊断和录像都在这里。机器人显示内嵌 Base 的实测数字孪生，不需要另开 Base 标签页。实测 Viewer 仅发布机器人；Agent 可叠加实测 RGBD 点云和感知建立的碰撞场景，不加载手工场景物体真值。

[Agent 仿真场景面板](http://127.0.0.1:8350/#scene) 完全管理物理场景：常见形状、颜色、CAD、多个实例、位置姿态、质量、逐物体重力和固定状态。Agent 转换 CAD 为米制三角网格和凸分解件，通过所选 Base 的 Robot Bridge 提交。Base 校验实例和设备状态后转发，Simulation 校验、编译和保存。配置接口与 RobotGateway、任务 graph、感知及规划接口隔离。

Agent 只有一个 HTML 入口：`/#task`、`/#scene`、`/#spheres`、`/#workspaces`、`/#replay` 与 `/#base` 在同一工作台切换。切换保留任务状态、未提交的场景草稿和回放选择；隐藏的诊断视图停止刷新，视频暂停。Base 控制台在工作台内嵌入。回放深链接为 `/#replay?run=<id>&view=graph`，图片预览和全宽任务图也在当前页。

Base Viewer 显示实测机器人，仿真物理场景在 Agent 控制台编辑。Agent 的“重置任务”会停止当前任务。仿真模式同时恢复已应用的物体布局、双臂初始观测位与张开的夹爪，收到 Simulation 版本和 Base 关节反馈才确认完成。真机模式只停止并清理任务。物理场景应用会恢复各物体的配置位置并保留机器人关节状态，必须在仿真空闲、双臂取消使能时操作。自由物体关闭重力后仍能被推动；固定物体不能自由运动。

Base 保留彩色机器人。Simulation RGB 和 Agent 机器人显示为灰白机器人/立柱、黑色夹爪/相机。显示材质不改变几何、标定和 FK。真实相机中的颜色仍由实物决定。

### 算法连接与手动规划

Agent 在服务列表中为每个算法设置一个 WebSocket 地址，默认端口见[客户端清单](../../src/tianji_agent/algorithm_clients/README.md)。Agent 和 Base 分别从自己的后端网络发起连接。浏览器的 SSH 转发地址仅用于打开网页。

Base 在关节和笛卡尔规划页共用规划器选择。内部规划沿用原生关节与 MOVLA。外部规划只需 cuRobo 地址。仿真 Base 使用 `ws://curobov2fast:8310`，真机 Base 默认使用 `ws://127.0.0.1:8352`。开启头部深度并确保双臂、夹爪反馈可用后，点击 **TSDF/ESDF**。手动规划仅复用该次头部观测。Agent 任务的场景仍由任务流程管理。

## 仿真与真机启动

每个项目独立启动。Agent 后端通过 Base 获取运行身份、双臂反馈和三相机 RGBD。仿真场景编辑只在 Base 报告 simulation 时启用。

### 真机（Ubuntu / ThinLinc）

下面的机器人地址是当前 Marvin 配置的出厂地址，应与现场控制器地址一致。Base 默认端口为工作站回环 8000。相机由 Base 按实际设备选择 Orbbec / D405 或芯明 provider。

```bash
cd /home/guangyu/projects/tianji_base
bash scripts/real_web_dev.sh start --instance guangyu --image jodell-console:0.2.0-guangyu --dev --robot-ip 192.168.1.190

cd /home/guangyu/projects/tianji-algorithms
bash start.sh

cd /home/guangyu/projects/tianji-agent
bash start.sh real
```

在 Ubuntu 上，真机 Base 监听工作站回环 8000。`bash start.sh real` 为 Windows 浏览器使用本地 18000 嵌入 Base。如果直接在 ThinLinc 浏览器使用嵌入页，在 Agent 目录执行 `TIANJI_REAL_BASE_PUBLIC_URL=http://127.0.0.1:8000 bash start.sh real`。真实设备由操作员在 Base 准备。下面的只读接口返回 runtime_mode 和 robot_ip。

```bash
curl -fsS http://127.0.0.1:8000/api/extensions/jodell.robot-bridge/v1/state
```

使用完毕，在 Agent 目录执行 `bash stop.sh`，在 Base 目录执行 `bash scripts/real_web_dev.sh stop --instance guangyu`。共享算法可继续供其他客户端使用。

### 仿真（Ubuntu / ThinLinc）

```bash
cd /home/guangyu/projects/tianji-simulation
bash start.sh
cd /home/guangyu/projects/tianji_base
bash start.sh
cd /home/guangyu/projects/tianji-algorithms
bash start.sh
cd /home/guangyu/projects/tianji-agent
bash start.sh simulation
```

该仿真 Base 位于隔离网络 `172.29.79.2:8000`，Simulation 为 `172.29.79.3`。显式 `real` 选择宿主机 `127.0.0.1:8000`；无参数的 `bash start.sh` 沿用项目 .env。可以用 `TIANJI_REAL_BASE_URL`、`TIANJI_SIM_BASE_URL` 或对应的 `TIANJI_REAL_BASE_PUBLIC_URL`、`TIANJI_SIM_BASE_PUBLIC_URL` 分别指定 Agent 访问 Base 的地址和浏览器嵌入 Base 的地址。后端始终读取所连 Base 的运行身份。启动入口将目标地址发布给 Agent 后端，后端在任务和本进程实验写入均结束时重载；需要替换容器时会等待录像写入完成。

### Windows PowerShell 通过 SSH 打开网页

项目和服务都在 Ubuntu 运行。在 Windows 任意目录用系统自带的 `ssh.exe` 建立转发。以下命令使用这台电脑上已有的 SSH 私钥 `codex_tianji_audit`。

三个端口空闲时，在第一个 PowerShell 窗口执行一次。此命令只做端口转发，访问网页期间保持该窗口打开。三个转发可以同时存在。启动真机 Base 后，同一条连接即可访问真机。

```powershell
ssh.exe -N -T -o ExitOnForwardFailure=yes -o IdentitiesOnly=yes -i "$env:USERPROFILE\.ssh\codex_tianji_audit" -L 127.0.0.1:8000:172.29.79.2:8000 -L 127.0.0.1:18000:127.0.0.1:8000 -L 127.0.0.1:8350:127.0.0.1:8350 guangyu@192.168.3.4
```

在第二个 PowerShell 窗口中，按正在使用的模式打开网页。如果这三个 SSH 转发已经在运行，可以直接执行这一步。

```powershell
Start-Process 'http://127.0.0.1:8350/'   # Agent，仿真和真机共用
Start-Process 'http://127.0.0.1:8000/'   # 仿真 Base
Start-Process 'http://127.0.0.1:18000/'  # 真机 Base，仅在真机服务启动后打开
```

| 网页 | Windows 监听 | SSH 在 Ubuntu 上连接的地址 |
| --- | --- | --- |
| 仿真 Base | `127.0.0.1:8000` | `172.29.79.2:8000` |
| 真机 Base | `127.0.0.1:18000` | `127.0.0.1:8000` |
| Agent | `127.0.0.1:8350` | `127.0.0.1:8350` |

Agent 模式由 Ubuntu 上的 `bash start.sh simulation` 或 `bash start.sh real` 选择。SSH 转发和打开浏览器只负责访问网页。

## guangyu 的 Base 镜像

仿真 Base 和真机 guangyu 实例都使用 `jodell-console:0.2.0-guangyu`。该镜像的 Docker ID 为 `sha256:6c6fdda53f703008ccc6beaeb42c19f34bd1d8903901fc475caf7bd106e8325b`。仿真 Compose 和真机 `--dev` 都将 `/home/guangyu/projects/tianji_base` 挂载到 `/opt/jodell`。下面的命令显示正在使用的镜像标签和实际 ID。

```bash
docker inspect --format '{{.Name}} {{.Config.Image}} {{.Image}}' tianji-base-guangyu
# 已启动真机时
docker inspect --format '{{.Name}} {{.Config.Image}} {{.Image}}' jodell-real-singleton
```

## 接口、同步与模型

`app.py` 组合 BaseClient 与独立算法客户端并注入 RobotRuntime。运行层依赖 [机器人接口](../../src/tianji_agent/robot/interfaces.py) 的 RobotGateway/RobotGeometry，Agent 的服务端适配器通过 WebSocket（`/api/core/v1/ws`）调用 Base 并维护请求身份；独立 SimulationSceneClient 只服务场景管理面板，通过同一 Base 的 WebSocket 调用 Robot Bridge 的 `simulation-scene` 接口读写物理场景。录像通过同一连接调用 Robot Bridge 的 `recording-views`。

相机 1/2/3 对应右腕/左腕/头部，均为 640×480 RGBD；毫米 PNG 深度在 Agent 解码为米。Simulation 从同一冻结物理状态渲染三视角，绑定关节、夹爪、相机位姿、帧组与场景/标定版本。新场景尚未编译或渲染时拒绝旧帧。Base 孪生场景版本不参与物理 RGBD 版本。

真机任务从三台相机的新鲜 RGBD 缓存选取最新合格组合。六个 RGB 和深度采集时间戳须来自共同 SDK 时钟，最大时差为 20 ms。每个视角绑定当前序列号的标定和曝光附近的机器人反馈。双臂须无轨迹与故障，七个关节的实测速率均不超过 0.2°/s。每路图像稳定至少 0.75 秒，包含至少 5 个不同帧，32×24 灰度图平均绝对变化不超过 0.03。建图时保留各相机自己的曝光时间、标定和双臂关节反馈。算法服务复核六个时间戳、采集组身份和静止状态，各次曝光间同一关节的读数差须在 1° 以内（含边界）。仿真仍核验三路来自同一冻结物理帧。诊断预览仅用于显示。

FK 和机器人自身点云剔除使用固定 cuRoboV2-Fast v0.9.0 的公开 Kinematics/RobotSegmenter，SDK 源码只读，计算通过 WebSocket 请求独立算法服务。运行关节、夹爪与物体信息来自 Base 反馈和 RGBD。夹爪宽度预测与旧放置配置筛查已删除；计划终点检查使用 cuRobo FK 与碰撞验证，不使用模拟器特权信息。

仿真读取自身 resources/cameras/calibration.json 和 assets/marvin_urdf。模型/标定作为版本化数据发布并显式同步，不从 Base checkout 动态加载。跨服务校验版本身份，更新数据后只重启使用该数据的服务。

当前 383 个碰撞球、夹爪拟合误差及工作空间证据见 [模型审核](../reports/reference/luna-scene-ownership-audit.md)。离线工作空间仅作位置预筛选，不证明目标姿态、另一臂或环境无碰撞。执行仍需完整 cuRobo 检查。

碰撞球面板用同一份实测关节角计算 cuRobo 球和 Base 的只读显示模型，两者均按张开夹爪显示。Base 的 `scene/evaluate` 不改变实时模型或机器人状态；数值 FK 继续由 cuRobo 提供。默认球不透明度为 35%，机器人和球可以分别隐藏。当前修复与证据见 [工作台与 observe 验收](workbench-observe.md)。

## 录像、有限运动与任务边界

真机实验保存任务观测和执行记录，关闭全部录像。在 Agent 控制台勾选「录制四视角视频」后，MuJoCo 从同一物理帧渲染外部、头部、左腕、右腕四个视角，Agent 按同一时间轴编码四个 15 fps MP4。设备帧率低于 15 fps 时保持上一帧。取消勾选或选择「不保存」会关闭录像。任务仍按需采集三相机 RGBD。历史实验中已有的视频仍可播放。

Robot Bridge 不依赖 Action Stream。有限轨迹、关节和夹爪命令使用现有原生命令能力与所有权仲裁。动作响应丢失时按原请求 ID 查询，不重发运动；会话、停止代次、物理场景或标定变化使旧采集/命令失效。完成与夹爪回执必须来自 Base 实测。

仿真和真机在普通抓放开合与面板端点按钮上共用 Base 的 `run_preset`。Agent 仅在手动开合时发送布尔字段 `manual_button=true`。Base 和 Agent 的手动闭合按钮共用 0.5× 至 4.0× 设置，普通任务闭合固定 2.0×。张开仍共用 0.5× 至 2.0× 设置。默认设置均为 1.0×。4.0× 全程闭合的标称指令时长约 0.45 秒，实际到位取决于反馈。VLA 沿用独立控制。最终指令下发后，Base 只计入同一会话、同一指令且时间戳递增的反馈。连续 5 次读数中，后 4 次与首个读数之差均不超过 50 计数。超出时从新读数重计。闭合到 0 可在任意开度停稳，即使低于 300 也先抬升。张开到 10050 还要求这 5 次读数都在 10000 至 10050 之间。轨迹上传前复核同一指令和读数，若开度移出窗口就重新确认稳定并核对关节起点。超时只能报错。持物在抬升后另行验收。

Agent 用所选 Base 的 HTTP 地址访问 `/api/extensions/jodell.vla-client/v1`。先读 `status`，空闲后向 `start` 仅提交当次 `prompt`。到时或取消时核对 `stop_epoch`，请求 `stop`，核对工作线程和接管结束。原版位置控制允许停止后保持使能。Agent 以加工前后图像验收拆包。下一次运动前、任务结束、取消或故障时，Agent 单独核对接管代次和设备会话。仅在本次保留使能时才调用 `/api/extensions/jodell.vla-robot/v1/stop`，交接未确认时阻止后续运动。Robot Bridge 不依赖 VLA。Agent 不直连策略模型，不写 VLA 配置，不模拟物体替换。

guangyu 的真机和仿真分别在 Base 的「VLA 实时接管」中勾选 RTC 并点击「保存配置」。真机使用 `ws://192.168.3.4:8006`，仿真使用 `ws://172.29.79.1:8006` 转发至同一拆包服务。两个实例各自保存 `var/extensions/jodell.vla-client/config.json`。首次观测仍等待双臂停稳。已有动作块后，可在执行期间采图和重规划。

Base 故障停机时先推进 `stop_epoch`，完成清理后才公布 `last_error`。Agent 只读等待本次停机结果，最多使用原有的 20 秒停止等待预算。发现新接管时退出，保留会话变化提示。

VLA Client 没有调用者令牌。共用同一实例时需错开操作，避免检查状态后控制权发生变化。网络中断或 Agent 退出不能证明 VLA 已停止，应先在 Base 确认 VLA 状态和双臂下使能，再进行其他操作。

GraspGen 不限制工具 Z 朝向，IK、碰撞、目标位姿误差和竖直 Lift 检查仍保留。

旧版场景直连、独立启动与镜像来源的历史记录见 [场景通道验收](../reports/reference/direct-scene-acceptance.md)。模型审核见 [碰撞模型与镜像历史审核](../reports/reference/luna-scene-ownership-audit.md)。历史接入、录像和 Responses 框选证据保留于 `data/acceptance/base-boundary-20261116`、`decoupled-boundary-20261116`、`responses-rgbd-20261116` 与 `runtime-cleanup-model-audit`。历史验收不能替代当前完整任务验收；本次没有驱动真机，也未进行完整自然语言抓放/加工任务验收。
