# Agent 与 Tianji Base 接入

Agent 的机器人、夹爪、RGBD 和加工动作统一经过 Base。仓库名为 `tianji-agent`，Agent 运行环境不安装 MuJoCo。算法服务独立运行。

```mermaid
flowchart LR
    A["tianji-agent<br/>任务、碰撞场景、cuRobo 规划、实验录像"]
    B["tianji_base<br/>Robot Bridge、设备驱动、真机标定"]
    R["真机<br/>机械臂、夹爪、三台相机"]
    S["tianji-simulation · MuJoCo<br/>独立 URDF、虚拟相机标定、物理场景"]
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

## 仿真与真机启动

每个项目独立启动。Agent 后端通过 Base 获取运行身份、双臂反馈和三相机 RGBD。仿真场景编辑只在 Base 报告 simulation 时启用。

### 真机（Ubuntu / ThinLinc）

下面的机器人地址是当前 Marvin 配置的出厂地址，应与现场控制器地址一致。Base 默认端口为工作站回环 8000。相机由 Base 按实际设备选择 Orbbec / D405 或芯明 provider。

```bash
cd ~/projects/tianji_base
bash scripts/real_web_dev.sh start --dev --robot-ip 192.168.1.190

cd ~/projects/tianji-algorithms
bash start.sh

cd ~/projects/tianji-agent
bash start.sh real
```

在 Ubuntu 上，真机 Base 监听工作站回环 8000。`bash start.sh real` 为 Windows 浏览器使用本地 18000 嵌入 Base。如果直接在 ThinLinc 浏览器使用嵌入页，在 Agent 目录执行 `TIANJI_REAL_BASE_PUBLIC_URL=http://127.0.0.1:8000 bash start.sh real`。真实设备由操作员在 Base 准备。下面的只读接口返回 runtime_mode 和 robot_ip。

```bash
curl -fsS http://127.0.0.1:8000/api/extensions/jodell.robot-bridge/v1/state
```

使用完毕，在 Agent 目录执行 `bash stop.sh`，在 Base 目录执行 `bash scripts/real_web_dev.sh stop`。共享算法可继续供其他客户端使用。

### 仿真（Ubuntu / ThinLinc）

```bash
cd ~/projects/tianji-simulation
bash start.sh
cd ~/projects/tianji_base
bash start.sh
cd ~/projects/tianji-algorithms
bash start.sh
cd ~/projects/tianji-agent
bash start.sh simulation
```

该仿真 Base 位于隔离网络 `172.29.79.2:8000`，Simulation 为 `172.29.79.3`。显式 `real` 选择宿主机 `127.0.0.1:8000`；无参数的 `bash start.sh` 沿用项目 .env。可以用 `TIANJI_REAL_BASE_URL`、`TIANJI_SIM_BASE_URL` 或对应的 `TIANJI_REAL_BASE_PUBLIC_URL`、`TIANJI_SIM_BASE_PUBLIC_URL` 分别指定 Agent 访问 Base 的地址和浏览器嵌入 Base 的地址。后端始终读取所连 Base 的运行身份。切换目标涉及替换运行中的 Agent 容器时，启动入口会等当前任务和录像完成。

### Windows PowerShell

在 PowerShell 设置 `$env:TIANJI_SSH_TARGET` 为自己的 SSH 主机别名或 `用户名@主机`，并选择与 Ubuntu Agent 相同的模式。两个入口分别打开对应网页，并复用或建立 SSH 转发。

```powershell
# 仿真
& 'C:\project\tianji_base\open.cmd' simulation
& 'C:\project\tianji-agent\open.cmd' simulation

# 真机
& 'C:\project\tianji_base\open.cmd' real
& 'C:\project\tianji-agent\open.cmd' real
```

| 本地网页 | Windows 端口 | 从 Ubuntu 转发到 |
| --- | ---: | --- |
| 仿真 Base | 8000 | `172.29.79.2:8000` |
| 真机 Base | 18000 | `127.0.0.1:8000` |
| Agent（当前模式） | 8350 | `127.0.0.1:8350` |

也可以手动建立这三个 SSH 转发。在端口都空闲时运行以下命令，并保持这个 PowerShell 窗口打开。

```powershell
ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:8000:172.29.79.2:8000 -L 127.0.0.1:18000:127.0.0.1:8000 -L 127.0.0.1:8350:127.0.0.1:8350 $env:TIANJI_SSH_TARGET
```

在另一个 PowerShell 用 `Start-Process 'http://127.0.0.1:8350/'` 打开 Agent。仿真和真机 Base 分别打开 `http://127.0.0.1:8000/` 或 `http://127.0.0.1:18000/`。Agent 8350 一次连接一个 Base，真机和仿真 Base 的本地端口可以同时保留。Agent 在线、Base 反馈离线时，Agent 入口可打开实验回放。

## Base 镜像

仿真和真机默认使用共享的 `jodell-console:0.2.0`。仿真可通过 `JODELL_CONSOLE_IMAGE` 指定本地标签，真机可用 `--image` 或 `--tag`。Agent 只配置所选 Base 的地址。

## 接口、同步与模型

`app.py` 组合 BaseClient 与独立算法客户端并注入 RobotRuntime。运行层依赖 `robot_interface.py` 的 RobotGateway/RobotGeometry，Agent 的服务端适配器通过 WebSocket（`/api/core/v1/ws`）调用 Base 并维护请求身份；独立 SimulationSceneClient 只服务场景管理面板，通过同一 Base 的 WebSocket 调用 Robot Bridge 的 `simulation-scene` 接口读写物理场景。录像通过同一连接调用 Robot Bridge 的 `recording-views`。

相机 1/2/3 对应右腕/左腕/头部，均为 640×480 RGBD；毫米 PNG 深度在 Agent 解码为米。Simulation 从同一冻结物理状态渲染三视角，绑定关节、夹爪、相机位姿、帧组与场景/标定版本。新场景尚未编译或渲染时拒绝旧帧。每组 RGBD 使用渲染该帧的物理场景与标定版本。

真机任务从三台相机的新鲜 RGBD 缓存选取最新合格组合。六个 RGB 和深度采集时间戳须来自共同 SDK 时钟，最大时差为 20 ms。每个视角绑定当前序列号的标定和曝光附近的机器人反馈。双臂须无轨迹与故障，七个关节的实测速率均不超过 0.2°/s。每路图像稳定至少 0.75 秒，包含至少 5 个不同帧，32×24 灰度图平均绝对变化不超过 0.03。仿真仍核验三路来自同一冻结物理帧。诊断预览仅用于显示。

FK 和机器人自身点云剔除使用固定 cuRoboV2-Fast v0.9.0 的公开 Kinematics/RobotSegmenter，SDK 源码只读。运行关节、夹爪与物体信息来自 Base 反馈和 RGBD。夹爪宽度预测与旧放置配置筛查已删除；计划终点检查使用 cuRobo FK 与碰撞验证，不使用模拟器特权信息。

真机相机标定由 Base 保存。仿真相机按 Simulation 仓库的 `resources/rgbd/calibration.json` 生成。Base 从设备读取标定，并核对 RGBD 的标定版本。仿真和 Base 各自保存一致的机器人 URDF 与网格。仿真使用独立虚拟 SN 和理想针孔模型。

当前 383 个碰撞球、夹爪拟合误差及工作空间证据见 [模型审核](luna-scene-ownership-audit.md)。离线工作空间仅作位置预筛选，不证明目标姿态、另一臂或环境无碰撞。执行仍需完整 cuRobo 检查。

碰撞球面板用同一份实测关节角计算 cuRobo 球和 Base 的只读显示模型，两者均按张开夹爪显示。Base 的 `scene/evaluate` 不改变实时模型或机器人状态；数值 FK 继续由 cuRobo 提供。默认球不透明度为 35%，机器人和球可以分别隐藏。当前修复与证据见 [工作台与 observe 验收](workbench-observe.md)。

## 录像、有限运动与任务边界

真机实验保存任务观测和执行记录，关闭全部录像。在 Agent 控制台勾选「录制四视角视频」后，MuJoCo 从同一物理帧渲染外部、头部、左腕、右腕四个视角，Agent 按同一时间轴编码四个 15 fps MP4。设备帧率低于 15 fps 时保持上一帧。取消勾选或选择「不保存」会关闭录像。任务仍按需采集三相机 RGBD。历史实验中已有的视频仍可播放。

Robot Bridge 不依赖 Action Stream。有限轨迹、关节和夹爪命令使用现有原生命令能力与所有权仲裁。动作响应丢失时按原请求 ID 查询，不重发运动；会话、停止代次、物理场景或标定变化使旧采集/命令失效。完成与夹爪回执必须来自 Base 实测。

VLA 使用 Base 已有生命周期接口；无 Provider 时明确不可用。Agent 不模拟物体替换。GraspGen 不限制工具 Z 朝向，IK、碰撞、目标位姿误差和竖直 Lift 检查仍保留。

旧版场景直连、独立启动与镜像来源的历史记录见 [场景通道验收](direct-scene-acceptance.md)。模型审核见 [碰撞模型与镜像历史审核](luna-scene-ownership-audit.md)。历史接入、录像和 Responses 框选证据保留于 `data/acceptance/base-boundary-20261116`、`decoupled-boundary-20261116`、`responses-rgbd-20261116` 与 `runtime-cleanup-model-audit`。历史验收不能替代当前完整任务验收；本次没有驱动真机，也未进行完整自然语言抓放/加工任务验收。
