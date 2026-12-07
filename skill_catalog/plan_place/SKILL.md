# plan_place

放置从释放点正上方 150 mm 沿世界 −Z 下降，开爪后沿世界 +Z 上撤 150 mm。

Plan approach and placement with official BatchMotionPlanner.plan_grasp using the attached object, then plan retreat with official plan_pose using open detached gripper geometry. Bind the fixed release goal to the orientation of its release mode. Apply the official solver defaults. Validate all three trajectories and the release pose. Return the bound three-stage plan for execute_place.

Use the shared cuRoboV2-Fast v0.9.0 service and its official solver defaults. Inputs, prerequisites, effects, capture permissions and outcomes are defined in `contract.json`.

桌面 A 的 XY 取控制台配置的基座固定点，入盒 XY 取当前配准的目标盒内底面中心，实测支撑几何用于点位准入与碰撞检查，桌面释放时保持闭爪实测朝向。容器释放时 TCP +Z 从基座 +X 朝 −Z 俯倾，采用任务启动时控制台的角度，默认 45°，可设 0° 至 90°。左臂 A 的 TCP +X 沿基座 −Y，右臂 B 的 TCP +X 沿基座 +Y。夹爪指端 TCP 的释放 Z 等于实测桌面 Z 或盒口最高点 Z，加上抓取前测得的目标物体竖直高度，再加控制台冗余（默认 20 mm）。选臂与放置规划使用同一释放点。规划与执行按实际抓姿检查夹爪、持物和环境碰撞，目标或轨迹碰撞则停止。开爪时核对实测指端 TCP 与绑定的目标 XYZ，三维位置容差为 5 mm。

未知物体的 attachment 使用抓取前已发布的同次多相机 单视角实测表面体素，将每个体素的八个角点按闭爪时实际 TCP 转到夹爪坐标，再生成覆盖全部体素的碰撞球。放置足迹沿用同一组体素角点。来源绑定采集、代次、永久 ID 和体素尺寸，缺失或过期时报告失败。已知 CAD attachment 使用已配准 CAD。Lift 后按 Base 开度核验持物，小于 300 时由执行臂腕图 Decisions 核验。持物通过后沿用本次抓取的身份建立 attachment。

释放朝向按桌面或容器两种放置方式绑定。规划器对每个候选执行持物碰撞与撤离检查。

接近和放置段使用持物时的实测夹爪关节及 attachment，撤退段使用张开的夹爪。按目的地的当前观测核对整爪张开行程与环境的净距。

已认证 CAD 工件的指尖全行程包络还须通过实际放置目的地的几何检查。桌面使用当前实测平面。投盒时先检查包络与盒沿的垂直净距，接近盒体时按绑定到当前盒姿态的网格检查净距。
