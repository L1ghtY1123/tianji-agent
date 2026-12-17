# Plan Grasp Path（`plan_grasp`）

**前置条件**　本件测量、来源、执行臂、筛选结果和碰撞场景一致。

**预期效果**　生成与本次输入绑定的抓取轨迹。

**成功返回**　`phases`、`input_binding`、`scene_token`、`command_checks`。

**触发条件**　已有可用抓姿但还没有当前计划。放置位姿请求可同时运行。

cuRoboV2-Fast 对保留的候选从当前实测关节独立规划预抓、进抓和抬升。预抓沿工具 −Z 后退 100 mm，沿工具 +Z 进抓，抬升沿基座 +Z 100 mm。抓取终点 FK 和闭爪前反馈均须通过本臂姿态限制和相应碰撞检查。规划时按已绑定的来源测量并记录支撑高度，供抓取后复用。逐点校验 SDK 与 URDF 关节限位和腕部耦合范围，越限时继续尝试剩余候选。规划后按抓取终点 FK 复核 CAD 指垫覆盖和桌面净距。优先增加指垫覆盖，达到半个指垫长度（21.25 mm）后不再加分。同等覆盖下优先竖直下抓和向前下方斜抓。首条轨迹通过完整检查后，最多再请求两次抓取规划，按进抓终点的实际 FK 比较合格解。


参数、前提、效果、绑定和结果以同目录 contract.json 为准。失败或结果未确认即结束本次任务。

Report success_count only after command validation. Record solver_success_count separately. request_index counts requests and candidate_group_index identifies the original ranked group across retries.

规划只接收 filter_grasp_poses 按所选执行臂筛过的 CAD 或 GraspGen 指端候选，保留原位姿、索引和分数。可行性由 cuRoboV2-Fast 的 IK、机器人自身及环境碰撞、实际 FK 与目标位姿误差检查决定。抓取 Lift 仍沿世界 +Z 100 mm，并用公开 FK 检查插值点的横向偏移和提升高度。Lift 完成并通过持物核验后建立 attachment。

Plan the frozen Tianji TCP poses supplied by filter_grasp_poses. Preserve the applied insertion and orientation. Keep the selected object enabled in the published collision scene. Approach, insertion and lift use the fully open model and omit only the executing gripper Link3/Link4 spheres. All remaining links check the target. The independent environment and inter-arm checks use the measured world.

抓姿候选、规划 FK 和闭爪前实测 TCP 共用执行臂的轴向限制。三段手臂轨迹使用张开夹爪。

无 CAD 物体使用同帧 OBB 中心，沿指端局部 Y 轴投影计算偏移。偏移在指垫半宽 8 mm 内的抓姿同级，超出时优先偏移小的抓姿。再计算两指垫之间的中线与实测 OBB 相交的长度，达到半个指垫长度 21.25 mm 后不再加分。该长度只估计可用的夹持深度，实际持物仍由抬升后反馈确认。无 CAD 时，中心横向偏移不超过 8 mm 且指垫中线覆盖至少 16 mm 的抓姿单独成组，优先求解。其他合格候选保留在后续组。实际 FK 选优时，无 CAD 先比较这两项，CAD 先比较指垫覆盖。指垫条件同级时，先比较抬升终点在到位容差采样中发生自碰撞的次数，再比较方向。

方向代价为指端 +Z 到竖直向下的夹角，加上它偏离基座正前到正下扇区的夹角。两项均用度数，代价越低越好。相同代价时优先抓姿分数高的解，再比较七轴总行程和原始索引。 仅在三段检查完整的解中比较。同一场景已有完整合格解时，补充批次仅用于选优。跨场景复用的求解器报告整批不可达时，只有尚无合格解才独立复核。场景过期、校验不完整或异常仍中止规划。记录每条合格解的候选编号、请求编号、倾角、扇区偏角、抓姿得分和关节总行程。

**完成判断**　三段轨迹与校验记录均绑定同一物体、执行臂、碰撞图和起始反馈。没有合格解时进入抓取规划失败处理。

同一轮规划按全部候选和允许的终点偏差建立一次非目标障碍索引。每个求解结果都按实际 FK 终点检查指端干涉，预抓、进抓、抬升各自校验轨迹。

对每个通过完整校验的抬升终点，cuRobo 批量计算本臂七轴各取正负到位容差的 128 个组合，保持同伴臂与夹爪模型一致。该统计仅用于选优，不下发采样点，不充当轨迹安全证明。实际碰撞检查和到位反馈仍然必需。
