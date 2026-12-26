"""Data accepted by object and spatial memory, independent of graph execution."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, model_validator

ObjectId = Annotated[str, StringConstraints(pattern=r'^[1-9][0-9]*$')]
Vector3 = tuple[float, float, float]


class MemoryData(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, allow_inf_nan=False)


class PositionMeasurement(MemoryData):
    observation_id: str = Field(min_length=1)
    capture_time_s: float | None = None
    position_world_m: Vector3
    visible_extent_world_m: Vector3 | None = None
    source: str = Field(min_length=1)


UNPACK_DURATION_S = 60


def valid_timed_unpack(receipt, *, archived=False):
    """A stopped policy is evidence of execution. Only post-stop vision proves the effect."""
    if not isinstance(receipt, dict):
        return False
    duration = receipt.get('duration_s')
    start = receipt.get('policy_started_mono_us')
    if not (receipt.get('ok') is True and receipt.get('completed') is True and receipt.get('run_id')
            and receipt.get('completion_method') == 'timed_unpack' and type(start) is int and start > 0):
        return False
    if archived and 'disabled_sample_mono_us' in receipt:
        # Earlier recordings used the disabled sample as their time boundary.
        sample = receipt['disabled_sample_mono_us']
        if (receipt.get('disable_confirmed') is not True or type(sample) is not int
                or duration not in (50, 60) or sample - start < duration * 1_000_000):
            return False
        if 'stop_requested_mono_us' in receipt:
            stop = receipt['stop_requested_mono_us']
            return type(stop) is int and stop - start >= duration * 1_000_000 and sample > stop
    else:
        sample = receipt.get('post_stop_sample_mono_us')
        if receipt.get('policy_stopped') is not True or type(sample) is not int:
            return False
    elapsed = receipt.get('elapsed_s')
    return (duration == UNPACK_DURATION_S and sample > start
            and type(elapsed) in (int, float) and duration <= elapsed < float('inf')
            and type(receipt.get('accepted_frames')) is int and receipt['accepted_frames'] > 0
            and type(receipt.get('stop_epoch')) is int and receipt['stop_epoch'] >= 0)


def valid_unpack_input(binding, target, generation, frame, *, archived=False):
    proof = binding.get('observed_input')
    if (not isinstance(proof, dict) or not frame or proof.get('status') != 'yes'
            or proof.get('target_id') != target or proof.get('generation') != generation
            or proof.get('observation_id') != frame or not proof.get('request_hash')):
        return False
    if 'table_release_feedback_id' in binding:
        return ((proof.get('source') == 'verify_placement' or archived and proof.get('source') == 'verify_unpack_input')
                and bool(binding['table_release_feedback_id'])
                and proof.get('release_feedback_id') == binding['table_release_feedback_id'])
    return (proof.get('source') == 'responses_visual_support' and proof.get('relation') == 'on'
            and proof.get('source_kind') == 'table' and bool(proof.get('source_id')))


def valid_product_creation(evidence, input_id, process_id, *, archived=False):
    if not isinstance(evidence, dict) or not input_id or not process_id:
        return False
    if (evidence.get('input_entity_id') != input_id or evidence.get('process_id') != process_id
            or not evidence.get('action_id')):
        return False
    if archived and evidence.get('verification_source') == 'openai_decisions':
        return bool(evidence.get('observation_id') and evidence.get('request_hash'))  # archived visual receipts
    receipt = evidence.get('timed_receipt') or {}
    source = evidence.get('verification_source')
    if source == 'openai_responses':
        if (evidence.get('verdict') != 'PASS' or not evidence.get('request_hash')
                or not evidence.get('observation_id') or not evidence.get('before_observation_id')
                or evidence['before_observation_id'] == evidence['observation_id']
                or not evidence.get('product_group') or not evidence.get('boxes')):
            return False
    elif not (archived and source == 'tianji_base_vla'):
        return False
    if not (archived and 'observed_input' not in evidence and evidence.get('table_release_feedback_id')):
        if not valid_unpack_input(evidence, input_id, evidence.get('generation'), evidence.get('before_observation_id'), archived=archived):
            return False
    return (evidence.get('processing_skill') == 'vla_unpack' and bool(evidence.get('owner_id'))
            and type(evidence.get('generation')) is int
            and evidence['action_id'] == receipt.get('run_id')
            and process_id == 'process-' + str(receipt.get('run_id')) and valid_timed_unpack(receipt, archived=archived))


class ObjectRetirement(MemoryData):
    entity_id: ObjectId
    reason: Literal['consumed', 'removed']
    source: Literal['openai_responses', 'openai_decisions', 'operator', 'tianji_base_vla']
    observation_id: str | None = Field(default=None, min_length=1)
    request_hash: str | None = Field(default=None, min_length=1)
    action_id: str | None = Field(default=None, min_length=1)

    @model_validator(mode='after')
    def bound_evidence(self):
        if self.source == 'tianji_base_vla':
            if self.reason != 'consumed' or not self.action_id:
                raise ValueError('retirement_requires_processing_action')
        elif not self.observation_id or not self.request_hash:
            raise ValueError('retirement_requires_observation_evidence')
        return self


class ObjectMotionReceipt(MemoryData):
    entity_id: ObjectId
    # holding_confirmed remains readable in historical receipts, not emitted by current execution.
    kind: Literal['lift_started', 'grasp_execution_unconfirmed', 'grasp_load_lost', 'gripper_load_feedback', 'release_opened', 'release_commanded', 'holding_confirmed']
    arm: Literal['A', 'B']
    generation: int
    feedback_time_s: float
    source: Literal['robot_feedback'] = 'robot_feedback'
    evidence: dict[str, JsonValue]


class ObjectRecord(MemoryData):
    """Physical instance memory. Task membership and current collision validity are separate."""
    id: ObjectId
    kind: Literal['table', 'bin', 'marker', 'cube', 'sphere', 'cylinder', 'object']
    color: str = 'unknown'
    description: str = ''
    status: Literal['active', 'consumed', 'removed', 'lost'] = 'active'
    tracking_loss: dict[str, JsonValue] | None = None
    last_visibility_evidence: dict[str, JsonValue] | None = None
    retirement: ObjectRetirement | None = None
    world_key: str | None = None
    roles: tuple[str, ...] = ()
    appearance_keywords: tuple[str, ...] = ()
    segmentation_query: dict[str, JsonValue] | None = None
    initial_parent_id: ObjectId | None = None
    initial_reference: dict[str, JsonValue] | None = None
    reference_camera_id: Literal['1', '2', '3'] | None = None
    reference_observation_id: str | None = None
    bbox: tuple[float, float, float, float] | None = None
    identity_source: str | None = None
    registration_basis: str | None = None
    identity_request_hash: str | None = None
    current_identity_proposal: dict[str, JsonValue] | None = None
    asset_id: str | None = None
    asset_source: str | None = None
    geometry_policy: dict[str, JsonValue] | None = None
    geometry_policy_instruction: str | None = None
    visibility: Literal['visible', 'unseen', 'unknown', 'occluded'] = 'unknown'
    visual_visibility: str | None = Field(default=None, exclude=True)  # Read older records; visibility carries the current state.
    observation_id: str | None = None
    last_position_measurement: PositionMeasurement | None = None
    geometry_reference: dict[str, JsonValue] | None = None
    observed_support: dict[str, JsonValue] | None = None
    observed_landing: dict[str, JsonValue] | None = None
    current_region: str | None = None
    confirmed_observation_id: str | None = None
    transport_status: str | None = None
    last_motion_receipt: ObjectMotionReceipt | None = None
    visual_release: dict[str, JsonValue] | None = None
    container_entry: dict[str, JsonValue] | None = None
    surface_release: dict[str, JsonValue] | None = None
    box_release_feedback: dict[str, JsonValue] | None = None
    surface_release_feedback: dict[str, JsonValue] | None = None
    transfers: tuple[dict[str, JsonValue], ...] = ()
    processing_history: tuple[str, ...] = ()
    input_entity_id: ObjectId | None = None
    output_entity_id: ObjectId | None = None
    processing_skill: str | None = None
    process_id: str | None = None
    creation_evidence: dict[str, JsonValue] | None = None

    @model_validator(mode='after')
    def valid_reference(self):
        if self.status == 'removed' and (self.retirement is None or self.retirement.reason != 'removed'):
            raise ValueError('removal_requires_confirmed_departure')
        if self.retirement is not None and (self.retirement.entity_id != self.id or self.retirement.reason != self.status):
            raise ValueError('retirement_instance_mismatch')
        if self.last_motion_receipt is not None and self.last_motion_receipt.entity_id != self.id:
            raise ValueError('motion_receipt_instance_mismatch')
        if self.bbox is not None:
            x1, y1, x2, y2 = self.bbox
            if not 0 <= x1 < x2 <= 1 or not 0 <= y1 < y2 <= 1:
                raise ValueError('invalid_object_reference_box')
        return self


class ObjectObservation(MemoryData):
    observation_id: str = Field(min_length=1)
    entities: tuple[ObjectRecord, ...]
    visible_ids: tuple[ObjectId, ...]
    searched_ids: tuple[ObjectId, ...] | None = None
    positions: dict[ObjectId, PositionMeasurement] = Field(default_factory=dict)

    @model_validator(mode='after')
    def coherent_observation(self):
        identifiers = [entity.id for entity in self.entities]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError('duplicate_observed_instance')
        if self.searched_ids is not None and not set(self.visible_ids) <= set(self.searched_ids) <= set(identifiers):
            raise ValueError('observation_scope_identity_mismatch')
        if not set(self.visible_ids) <= set(identifiers) or not set(self.positions) <= set(self.visible_ids):
            raise ValueError('measurement_without_observed_identity')
        if any(position.observation_id != self.observation_id for position in self.positions.values()):
            raise ValueError('measurement_observation_mismatch')
        return self


class ObjectOperation(MemoryData):
    """A dated physical receipt. Current task status cannot be submitted here."""
    entity_id: ObjectId
    event_key: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    observation_id: str | None = None
    current_region: str | None = None
    confirmed_observation_id: str | None = None
    transport_status: str | None = None
    last_motion_receipt: ObjectMotionReceipt | None = None
    visual_release: dict[str, JsonValue] | None = None
    container_entry: dict[str, JsonValue] | None = None
    surface_release: dict[str, JsonValue] | None = None
    box_release_feedback: dict[str, JsonValue] | None = None
    surface_release_feedback: dict[str, JsonValue] | None = None
    transfers: tuple[dict[str, JsonValue], ...] = ()
    observed_support: dict[str, JsonValue] | None = None
    observed_landing: dict[str, JsonValue] | None = None
    evidence: dict[str, JsonValue] = Field(default_factory=dict)


class ProductRegistration(MemoryData):
    """Confirmed product facts submitted by execution to the permanent-ID registry."""
    event_key: str = Field(min_length=1)
    attributes: dict[str, JsonValue]


class CollisionUpdate(MemoryData):
    requested_scope: Literal['global']
    strategy_source: str = Field(min_length=1)
    scope_reason: str = Field(min_length=1)

class CollisionLifecycle(MemoryData):
    required_entity_ids: tuple[ObjectId, ...] = ()
    invalidated_entity_ids: tuple[ObjectId, ...] = ()
    changed_by_operation_ids: tuple[ObjectId, ...] = ()
    retired_entity_ids: tuple[ObjectId, ...] = ()
    lost_entity_ids: tuple[ObjectId, ...] = ()
    requested_scope: Literal['global'] | None = None
    strategy_source: str | None = None
    scope_reason: str | None = None
    workspace_bounds: tuple[Vector3, Vector3] | None = None
    max_retained_voxel_bytes: int | None = Field(default=None, gt=0)


class CollisionSnapshot(MemoryData):
    """Detached collision evidence for a consumer; no memory service or raw RGBD."""
    scene: dict[str, JsonValue]
    observation: dict[str, JsonValue]
    refresh_required: bool


class GeometryMeasurement(MemoryData):
    observation_id: str = Field(min_length=1)
    geometry_status: Literal['measured', 'cached', 'missing']
    id: ObjectId | None = None
    kind: str | None = None
    color: str | None = None
    description: str | None = None
    position: Vector3 | None = None
    measurement_source: str | None = None
    measurement_scope: str | None = None
    surface_height_m: float | None = None
    inlier_count: int | None = Field(default=None, gt=0)
    camera_ids: tuple[Literal['1', '2', '3'], ...] = ()


class GeometryObservation(MemoryData):
    observation_id: str = Field(min_length=1)
    measurements: dict[str, GeometryMeasurement]

    @model_validator(mode='after')
    def same_capture(self):
        if any(row.observation_id != self.observation_id for row in self.measurements.values()):
            raise ValueError('geometry_measurement_capture_mismatch')
        if any(row.id is not None and row.id != identifier for identifier, row in self.measurements.items()):
            raise ValueError('geometry_measurement_instance_mismatch')
        return self
