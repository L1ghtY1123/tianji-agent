# Request Place Poses（`perceive_placement_zone`）

区分历史目标位置与当前支撑面，异步候选绑定本件和相关参照物。

**前置条件**　目标和目的地已绑定，当前三图、本件和支撑面实测有效且未持物。无需抓取位姿。

**预期效果**　取得实测区域，并为普通任务启动本次位姿请求，或为演示绑定固定指端落点。

**成功返回**　`placement_zone`、`intent`、`semantic_scope`、`evidence`。

**触发条件**　目标、目的地、三图和当前支撑测量齐备，尚无本帧的放置请求或演示落点。

入盒时仅在规划阶段用原生 FoundationPose 位姿变换 CAD 局部盒底边界。该范围供选臂与放置使用，不反推、调整或重新验收配准位姿。

测量支撑面和边界。普通搬运的 `perceive_placement_zone` 在目标、目的地、同步三图和本帧支撑测量齐备后异步请求 Responses。输入包括同次采集的头部和双腕完整 RGB、可用掩码、实测 OBB 或配准 CAD、全开手指尺寸、支撑面、同帧其他实测物体的边界和任务引用。抓取规划与执行不等待候选。抬升并确认持物后立即建立挂载，无需等待放置候选。`plan_place` 核对目标、目的地、观测、代次、场景、抓姿与实际挂载。A 点仅限 task1 将左盒粉件送到桌面，包括拆包前搬运。task1 绑定 A 点 XY 和实测桌高加 105 至 140 mm 的 8 个高度，间隔 5 mm，保持抓取旋转，低位优先。

**完成判断**　区域绑定当前目标、目的地、帧、代次和参照物测量。所用的盒沿来自当前 CAD 实测，规划再核对发布几何与碰撞。普通任务的请求已经启动，演示的实测落点已确定。

Responses 在 `ready` 时返回 4 个物体在 Link_Base 下的绝对位姿，每个包含 `xyz_m` 和 `quaternion_xyzw`。证据不足或无解时返回空列表。普通任务收到结果后立即将每个物体候选沿世界 +Z 分别偏移 0、5、10、15、20、25、30、35 mm，保持原 XY 和旋转。4 个候选展开为 32 个，各自按 `T_world_object_release @ inv(T_world_object_pick) @ T_world_tcp_grasp` 反推指端并独立检查。仅入盒允许在盒口附近松爪，让物体落入盒内（drop）。以盒口为旋转后物体底面的高度参考，优先选择安全的低位，无需将夹爪深入盒底。验放仍须确认同一件物体位于指定盒内。实际张开的夹爪、容器深度、姿态、可达性和整段带载路径仍须通过数值校验。

入盒历史中，大幅改变偏航可能让夹爪姿态超限。优先在接近当前偏航的朝向下分散落点，空间允许时兼顾中心和靠近基座的一侧，任务的明确姿态要求优先。放置规划恢复时，仅将同一物体、同一目的地且有明确拒因的候选作为历史参考。未选中的候选和起点或整段路径失败不标作落点不可达。

只有 `task1` 子图绑定的 `placement_mode=pink_left_bin_to_a` 跳过放置位姿请求。指端 XY 取 A 点配置值，Z 取该点实测桌高加 105 至 140 mm，间隔 5 mm，8 个候选同批求解，低位优先。演示保持抓取时的指端旋转。

The executable parameter schema, facts, result bindings and outcomes come from the registered contract. See [current skill and model responsibilities](../../docs/operations/skill-boundaries.md).

首次放置请求与持物重规划均保留同一抓前采集的三路 RGB 及标定。某路没有物体标注时仍发送完整画面。
