"""One validated settings snapshot for the UI, both IK solvers, planning and execution."""
import hashlib
import json
import math
import warnings
from pathlib import Path
from typing import Literal


from pydantic import BaseModel, ConfigDict, Field, StrictFloat, model_validator

from ..robot.frames import ROBOTIQ_MOUNT_TO_CONTACT_M, TIANJI_MOUNT_TO_FRONT_M
from .observation_motion import observation_joint_limits, observation_poses
from ..robot.errors import JOINT_FEEDBACK_TOLERANCE_DEG

DEFAULT_CARRYING_SPHERES = 32
MAX_CARRYING_SPHERES = 64

CUROBOV2FAST_DEFAULTS = {
    'ik_num_seeds': 32, 'ik_seed_solver_num_seeds': 32,
    'ik_position_threshold_m': .005, 'ik_rotation_threshold_rad': .05,
    'random_seed': 123, 'self_collision_check': True,
    'trajectory_collision_clearance_m': 0., 'optimizer_collision_activation_distance_m': .01,
    'trajopt_num_seeds': 4, 'plan_max_attempts': 20, 'finetune_attempts': 1,
    'finetune_dt_scale': .6, 'freq_hz': 40,
}

# Offsets locate the pre-contact and retreat poses relative to the grasp/release goal.
TRANSFER_MOTION_POLICY = {
    'approach_axis': 'z', 'approach_offset_m': -.15, 'approach_in_tool_frame': True,
    'lift_axis': 'z', 'lift_offset_m': .15, 'lift_in_tool_frame': False,
    'place_approach_axis': 'z', 'place_approach_offset_m': .15, 'place_approach_in_tool_frame': False,
    'place_retreat_axis': 'z', 'place_retreat_offset_m': .15, 'place_retreat_in_tool_frame': False,
}

def setting(default, title, description, group, *, unit="", scale=1, step=1, **limits):
    return Field(default=default, title=title, description=description,
                 json_schema_extra={"group": group, "unit": unit, "display_scale": scale, "step": step},
                 **limits)


class PointcloudFilterSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    enabled: bool = setting(False, "启用可见点云过滤", "默认关闭；只过滤实测点，不保证识别密集浮岛。", "filter")
    method: Literal["statistical", "radius"] = setting("statistical", "点云过滤方法", "统计离群点过滤或半径邻居过滤，择一执行。", "filter")
    nb_neighbors: int = setting(20, "统计邻居数", "统计过滤使用的邻居数量。", "filter", ge=2, le=1000, strict=True)
    std_ratio: float = setting(2., "统计标准差倍率", "较小数值会剔除更多实测点；需检查薄壁及稀疏表面。", "filter", step=.1, gt=0, le=20)
    radius_m: float = setting(.01, "半径过滤邻域", "半径法使用的测量点邻域，须按实际点间距验证。", "filter", unit="mm", scale=1000, step=1, gt=0, le=.5)
    min_neighbors: int = setting(4, "半径过滤最少邻居", "半径法保留点所需的邻居数量。", "filter", ge=1, le=1000, strict=True)
    dbscan_preview: bool = setting(False, "DBSCAN 点簇诊断", "只提供点簇预览，不按点簇或桌面连通性删除障碍。", "filter")
    dbscan_eps_m: float = setting(.02, "DBSCAN 邻域", "仅用于点簇诊断。", "filter", unit="mm", scale=1000, step=1, gt=0, le=.5)
    dbscan_min_points: int = setting(10, "DBSCAN 最少点数", "仅用于点簇诊断。", "filter", ge=1, le=1000, strict=True)


class AttachmentSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    minimum_partition_size_m: float = setting(.01, "旧版分组尺寸（兼容）", "仅兼容历史配置。挂载球计算不使用此值。", "attachment", unit="mm", scale=1000, step=1, ge=.001, le=.05)
    margin_m: float = setting(.001, "建图范围余量", "用于感知请求的目标范围估计，不改变挂载球半径。", "attachment", unit="mm", scale=1000, step=1, ge=0, le=.03)
    sphere_budget: int = setting(DEFAULT_CARRYING_SPHERES, "每臂挂载球槽位",
        "每臂预留 1–64 个槽位，默认 32。OBB 按槽位分格，当前 CAD 需要 32 个槽位。修改后重建规划器。",
        "attachment", ge=1, le=MAX_CARRYING_SPHERES, strict=True)

    @model_validator(mode="before")
    @classmethod
    def migrate_partition_name(cls, values):
        if isinstance(values, dict) and "voxel_size_m" in values:
            values = dict(values)
            legacy = values.pop("voxel_size_m")
            if "minimum_partition_size_m" in values and values["minimum_partition_size_m"] != legacy:
                raise ValueError("conflicting attachment partition sizes")
            values["minimum_partition_size_m"] = legacy
        return values


JointPositions = tuple[StrictFloat, StrictFloat, StrictFloat, StrictFloat, StrictFloat, StrictFloat, StrictFloat]


def observation_joint_field(arm):
    fields = [{"type": "number", "title": f"{arm} 臂关节 {index}",
               "description": "双臂观测的关节目标；直接规划到该关节配置，保留碰撞检查。",
               "minimum": lower, "maximum": upper, "group": "observation",
               "unit": "°", "display_scale": 180 / math.pi, "step": .1}
              for index, (lower, upper) in enumerate(observation_joint_limits()[arm], start=1)]
    return Field(default_factory=lambda: tuple(observation_poses()[arm]), json_schema_extra={"prefixItems": fields})


class ObservationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    A: JointPositions = observation_joint_field("A")
    B: JointPositions = observation_joint_field("B")

    @model_validator(mode="after")
    def validate_robot_limits(self):
        observation_poses({"observation": {"A": self.A, "B": self.B}})
        return self


class PlanningSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    holding_position_tolerance_fraction: float = setting(.02, "夹爪稳定位置容差", "执行稳定窗口内允许的位置变化，占有效行程的比例。", "verification", ge=.001, le=.1, step=.005)
    gripper_timeout_s: float = setting(3., "夹爪到位超时", "独立开闭爪及抓取轨迹内开闭爪的反馈等待上限。Base 根据设备反馈判定动作完成。", "verification", unit="s", step=.1, ge=.5, le=15)
    motion_position_tolerance_rad: float = Field(
        default=math.radians(JOINT_FEEDBACK_TOLERANCE_DEG), title="普通轨迹关节到位容差",
        description="普通轨迹结束时，每个关节允许的最大位置偏差。",
        json_schema_extra={"group": "execution", "unit": "°", "display_scale": 180 / math.pi, "readOnly": True})
    motion_settle_timeout_s: float = setting(3., "运动到位超时", "轨迹结束后的最大等待时间；超时失败。", "execution", unit="s", step=.1, gt=0, le=15)
    grasp_goalset_size: int = setting(32, "抓取候选批大小", "每批独立规划的抓姿数上限。依次处理所有批次，每个抓姿只提交一次。", "grasp", ge=1, le=32, strict=True)
    grasp_tcp_limits_enabled: bool = setting(
        True, "普通任务姿态限制", "只控制普通任务抓取与放置的三项指端角度筛选。task 1 始终开启。", "shared", strict=True)
    grasp_tcp_roll_limit_deg: float = setting(
        45., "抓取/放置指端绕 +Z 最大滚转角", "以本臂朝内方向在指端 XY 平面的投影为零位，正反两个方向共用此上限。",
        "shared", unit="°", ge=0, le=90)
    grasp_tcp_z_sector_limit_deg: float = setting(
        45., "抓取/放置 TCP +Z 偏离前下扇区上限", "相对基座正前（+X）到正下（−Z）之间最近方向的最大夹角。",
        "shared", unit="°", ge=0, le=89)
    grasp_tcp_z_outward_limit_deg: float = setting(
        45., "抓取/放置 TCP +Z 最大外偏角", "相对基座前后竖直平面，限制左臂向左、右臂向右的外偏。",
        "shared", unit="°", ge=0, le=90)
    grasp_tcp_task1_roll_limit_deg: float = setting(
        15., "task 1 指端绕 +Z 最大滚转角", "相对本臂朝内方向的正反滚转上限。", "task1", unit="°", ge=0, le=90)
    grasp_tcp_task1_z_sector_limit_deg: float = setting(
        15., "task 1 TCP +Z 偏离前下扇区上限", "相对基座正前到正下扇区的最大夹角。", "task1", unit="°", ge=0, le=89)
    grasp_tcp_task1_z_outward_limit_deg: float = setting(
        15., "task 1 TCP +Z 最大外偏角", "限制左臂向左、右臂向右的外偏。", "task1", unit="°", ge=0, le=90)
    rag_mount_advance_m: float = setting(
        .020, "GraspGen 夹爪安装端总前移量", "沿指端局部 +Z 前移。前 10 mm 补偿天机指端与模型接触点的长度差。默认总前移 20 mm，指端比模型接触点深入 10 mm。",
        "grasp", unit="mm", scale=1000, step=1, ge=0, le=.030)

    ik_num_seeds: int = setting(32, "IK 优化 seeds", "单问题 IK 默认 32 个起点，批量抓取每个候选默认 16 个。",
                               "shared", ge=1, le=64, strict=True)
    ik_seed_solver_num_seeds: int = setting(32, "IK 初始解 seeds（LM）", "LM 初始解搜索数；官方默认 32。项目要求 ≥ IK seeds，避免 SDK 自动扩大搜索数。",
                                           "shared", ge=1, le=128, strict=True)
    ik_position_threshold_m: float = setting(.005, "IK 位置容差", "TCP 位置误差的成功阈值，越小越严格。",
                                             "shared", unit="mm", scale=1000, step=.1, ge=.0001, le=.02)
    ik_rotation_threshold_rad: float = setting(.05, "IK 方向容差", "TCP 方向误差的成功阈值；API 使用 rad。",
                                               "shared", unit="°", scale=180 / math.pi, step=.1, ge=.001, le=.35)
    random_seed: int = setting(123, "random seed", "两处 IK 和 TrajOpt 使用相同随机数种子；GPU 计算不保证逐位复现。",
                              "shared", ge=0, le=2147483647, strict=True)
    self_collision_check: bool = setting(True, "自碰撞检查", "启用机器人自身碰撞检查；关闭会降低规划约束。", "shared")
    trajectory_collision_clearance_m: float = setting(0., "碰撞间距（hard clearance）",
        "普通环境及非接触链接的硬净距。指腹目标接触及已测支撑接触单独处理；不是全局禁止接触距离。",
        "shared", unit="mm", scale=1000, ge=0, le=.5)

    optimizer_collision_activation_distance_m: float = setting(.01, "碰撞代价激活距离（soft activation）",
        "TrajOpt 在该距离内产生避障代价，不等于 hard clearance；必须不小于 hard clearance。",
        "planner", unit="mm", scale=1000, ge=0, le=.5)
    trajopt_num_seeds: int = setting(4, "TrajOpt seeds", "单问题轨迹优化默认 4 个起点，批量抓取每个候选默认 2 个。",
                                    "planner", ge=1, le=8, strict=True)
    plan_max_attempts: int = setting(20, "最大规划 attempts", "普通plan_pose/plan_cspace的公开尝试预算。plan_grasp内部阶段采用官方默认，公共接口未暴露此参数。",
                                     "planner", ge=1, le=100, strict=True)
    finetune_attempts: int = setting(1, "finetune attempts", "仅批量普通plan_pose公开支持；单臂plan_pose及plan_grasp内部阶段不覆盖。",
                                    "planner", ge=1, le=10, strict=True)
    finetune_dt_scale: float = setting(.6, "finetune dt scale", "仅批量普通plan_pose公开支持；plan_grasp内部用官方默认。独立于执行time_scale。",
                                       "planner", step=.05, gt=0, le=1)
    freq_hz: int = setting(40, "SDK 轨迹采样频率", "实际映射 cuRoboV2-Fast interpolation_dt=1/frequency；不是 MuJoCo 物理步频。",
                           "planner", unit="Hz", ge=20, le=100, strict=True)

    approach_axis: Literal["x", "y", "z"] = setting("z", "Approach 轴", "抓取沿末端 Z 轴接近。", "grasp")
    approach_offset_m: float = setting(TRANSFER_MOTION_POLICY["approach_offset_m"], "Approach 偏移", "预抓目标沿工具 −Z 距抓取点 150 mm。",
                                       "grasp", unit="mm", scale=1000, ge=-.5, le=.5)
    approach_in_tool_frame: bool = setting(True, "Approach 使用 tool frame", "抓取接近使用末端坐标系。", "grasp")
    lift_axis: Literal["x", "y", "z"] = setting("z", "Lift 轴", "抓取提升固定使用世界 Z 轴。", "grasp")
    lift_offset_m: float = setting(TRANSFER_MOTION_POLICY["lift_offset_m"], "Lift 偏移", "抓取后沿基座 +Z 提升 150 mm。",
                                   "grasp", unit="mm", scale=1000, gt=0, le=.5)
    lift_in_tool_frame: bool = setting(False, "Lift 使用 tool frame", "抓取提升使用世界坐标系。", "grasp")

    place_approach_axis: Literal['x', 'y', 'z'] = setting('z', '放置接近轴', '固定基座 Z 轴，从上方接近释放点。', 'place')
    place_approach_offset_m: float = setting(TRANSFER_MOTION_POLICY['place_approach_offset_m'], '放置接近偏移', '接近起点在释放点竖直上方 150 mm。', 'place', unit='mm', scale=1000)
    place_approach_in_tool_frame: bool = setting(False, '接近使用末端坐标', '放置接近使用固定基座坐标系。', 'place')
    place_retreat_axis: Literal['x', 'y', 'z'] = setting('z', '撤离轴', '释放后沿固定基座 +Z 撤离。', 'place')
    place_retreat_offset_m: float = setting(TRANSFER_MOTION_POLICY['place_retreat_offset_m'], '撤离偏移', '撤离终点在释放点竖直上方 150 mm。', 'place', unit='mm', scale=1000)
    place_retreat_in_tool_frame: bool = setting(False, '撤离使用末端坐标', '放置撤离使用固定基座坐标系。', 'place')

    # Both offset field names are part of the robot-service wire format and persisted console settings.
    container_release_bottom_clearance_m: float = setting(.02, "容器净距兼容字段", "保留已有规划服务参数格式。Responses 根据实测盒口和物体几何选择释放高度。", "place", unit="mm", scale=1000, step=1, ge=0, le=1)
    table_position_a_x_m: float = setting(.48, "桌面放置位置A · X", "A 区中心在基座坐标系中的 X 坐标。", "place", unit="mm", scale=1000, step=1, ge=-2, le=2)
    table_position_a_y_m: float = setting(.18, "桌面放置位置A · Y", "A 区中心在基座坐标系中的 Y 坐标。", "place", unit="mm", scale=1000, step=1, ge=-2, le=2)
    table_position_a_size_m: float = setting(.30, "桌面放置位置A · 边长", "以固定 XY 为中心、平行基座轴的验收正方形。", "place", unit="mm", scale=1000, step=1, ge=.02, le=1)
    place_bottom_clearance_m: float = setting(.02, "桌面净距兼容字段", "保留已有规划服务参数格式。放置规划失败时保持持物，不触发回位或开爪。",
                                       "place", unit="mm", scale=1000, step=1, ge=0, le=1)


    post_gripper_hold_s: float = setting(0., "夹爪到位后额外停留", "默认收到夹爪稳定回执即执行下一段。此设置仅增加实测完成后的停留。", "execution", unit="s", step=.05, ge=0, le=3)
    time_scale: float = setting(3., "五次 Hermite 补点倍率", "默认把每个 cuRobo 原始区间分为 3 段。补点数量与 Base 播放周期无关。",
                                "execution", unit="倍", step=.1, ge=1, le=10)
    pointcloud_filter: PointcloudFilterSettings = Field(default_factory=PointcloudFilterSettings)
    observation: ObservationSettings = Field(default_factory=ObservationSettings)
    attachment: AttachmentSettings = Field(default_factory=AttachmentSettings)

    @model_validator(mode="before")
    @classmethod
    def migrate_saved_settings(cls, values):
        if not isinstance(values, dict):
            return values
        migrated = dict(values)
        previous_batch = migrated.get('grasp_goalset_size')
        if type(previous_batch) is int and 32 < previous_batch <= 128:
            migrated['grasp_goalset_size'] = 32
        migrated.pop('pink_station_a_rotation_limit_deg', None)
        if 'grasp_tcp_x_inward_limit_deg' in migrated:
            previous_limit = migrated.pop('grasp_tcp_x_inward_limit_deg')
            migrated.setdefault('grasp_tcp_roll_limit_deg', previous_limit)
        # Arrival uses the fixed joint tolerance. Discard saved TCP thresholds.
        migrated.pop('motion_position_tolerance_rad', None)
        migrated.pop('motion_tcp_position_tolerance_m', None)
        if 'rag_grasp_insertion_m' in migrated:
            old_depth = migrated.pop('rag_grasp_insertion_m')
            if 'rag_mount_advance_m' not in migrated:
                if not isinstance(old_depth, (int, float, str)) or not 0 <= float(old_depth) <= .020:
                    raise ValueError('saved contact-relative insertion must be between 0 and 20 mm')
                length_difference = round(ROBOTIQ_MOUNT_TO_CONTACT_M - TIANJI_MOUNT_TO_FRONT_M, 6)
                migrated['rag_mount_advance_m'] = length_difference + float(old_depth)
        migrated.pop('grasp_insertion_m', None)
        migrated.pop('cad_grasp_insertion_m', None)
        migrated.pop('rag_bin_forward_min_insertion_m', None)
        old_transition = migrated.pop('gripper_transition_s', None)
        if old_transition is not None and old_transition != .4:
            migrated.setdefault('post_gripper_hold_s', old_transition)
        for retired in ('grasp_maximum_tilt_deg', 'grasp_require_away_from_robot',
                        'grasp_maximum_lateral_angle_deg'):
            migrated.pop(retired, None)
        # The fixed-open pregrasp place preflight was removed. Retire its
        # saved option instead of exposing an advanced setting with no effect.
        migrated.pop("place_max_candidates", None)
        migrated.pop("place_max_release_gap_m", None)
        for retired in ('dwell_approach_s', 'dwell_grasp_s', 'dwell_lift_s', 'dwell_place_approach_s',
                        'dwell_place_s', 'dwell_release_s', 'dwell_retreat_s'):
            migrated.pop(retired, None)
        for legacy_name in ("release_margin_m", "place_release_margin_m", "plan_timeout_s", "place_timeout_s"):
            migrated.pop(legacy_name, None)
        migrated.update(CUROBOV2FAST_DEFAULTS)
        migrated.update(TRANSFER_MOTION_POLICY)
        migrated.pop('container_release_region_size_m', None)
        migrated.pop('container_release_gap_m', None)
        migrated.pop('container_release_pitch_deg', None)
        for key in ('box_position_a_local_x_m', 'box_position_a_local_y_m', 'box_position_a_size_m'):
            migrated.pop(key, None)
        migrated.pop('place_release_height_m', None)
        migrated.pop('place_tcp_z_m', None)
        migrated.pop('container_release_tcp_z_m', None)
        # Retired setting names stay retired when reading old settings files.
        migrated.pop('place_tcp_height_m', None)
        migrated.pop('container_release_tcp_height_m', None)
        # Device settling belongs to Base; discard retired local-simulator controls.
        for retired in ('holding_stable_window_s', 'gripper_stable_velocity_rad_s',
                        'motion_stable_velocity_rad_s', 'motion_stable_window_s'):
            migrated.pop(retired, None)
        migrated.pop('vla_unpack', None)
        for axis in ('x', 'y'):
            migrated.pop('box_position_a_' + axis + '_m', None)
        for key in ('container_release_fixed_xy', 'container_release_x_m', 'container_release_y_m'):
            migrated.pop(key, None)
        return migrated

    @model_validator(mode="after")
    def validate_relationships(self):
        if self.trajopt_num_seeds > self.ik_num_seeds:
            raise ValueError("TrajOpt seeds 不能大于 IK 优化 seeds，否则 SDK 会增加内部 IK seeds")
        if self.ik_num_seeds > self.ik_seed_solver_num_seeds:
            raise ValueError("IK 优化 seeds 不能大于 LM seeds，否则 SDK 会增加实际 LM seeds")
        if self.optimizer_collision_activation_distance_m < self.trajectory_collision_clearance_m:
            raise ValueError("soft activation 必须不小于 hard clearance")
        if self.approach_offset_m == 0 or self.lift_offset_m == 0:
            raise ValueError("Approach / Lift 偏移不能为零")
        return self

    @classmethod
    def model_json_schema(cls, *args, **kwargs):
        schema = super().model_json_schema(*args, **kwargs)
        for name in CUROBOV2FAST_DEFAULTS:
            schema['properties'][name]['readOnly'] = True
            schema['properties'][name]['official_default'] = True
            schema['properties'][name]['description'] = 'cuRoboV2-Fast v0.9.0 official default'
        for name in (*TRANSFER_MOTION_POLICY, 'container_release_bottom_clearance_m', 'place_bottom_clearance_m'):
            schema['properties'][name]['readOnly'] = True
        return schema

    def revision(self):
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:16]

    def solver_payload(self):
        names = ("ik_num_seeds", "ik_seed_solver_num_seeds", "ik_position_threshold_m",
                 "ik_rotation_threshold_rad", "random_seed", "self_collision_check",
                 "trajectory_collision_clearance_m", "optimizer_collision_activation_distance_m",
                 "trajopt_num_seeds", "plan_max_attempts", "finetune_attempts", "finetune_dt_scale", "freq_hz")
        values = self.model_dump()
        return {name: values[name] for name in names} | {"sphere_budget": self.attachment.sphere_budget}


def load_settings(path: Path):
    if not path.exists():
        return PlanningSettings()
    values = json.loads(path.read_text(encoding="utf-8"))
    attachment = values.get("attachment", {}) if isinstance(values, dict) else {}
    budget = attachment.get("sphere_budget") if isinstance(attachment, dict) else None
    if type(budget) is int and MAX_CARRYING_SPHERES < budget <= 256:
        # Migrate saved configuration only; never silently change a live held
        # binding or accept an out-of-policy request from the settings API.
        warnings.warn(f"saved attachment sphere_budget {budget} exceeds {MAX_CARRYING_SPHERES}, using legacy budget 24",
                      UserWarning, stacklevel=2)
        values = {**values, "attachment": {**attachment, "sphere_budget": 24}}
    return PlanningSettings.model_validate(values)


def save_settings(path: Path, settings: PlanningSettings):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(settings.model_dump_json(indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
