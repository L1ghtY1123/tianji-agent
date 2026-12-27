"""Bind each skill name to its argument schema and only its own implementation."""
from functools import partial
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..planning.place import TASK1_POLICY
from ..task_graph.registry import NoArguments
from ..workcell.named_positions import TABLE_POSITION
from . import transfer_skills as transfer
from .placement_review import verify_placement
from .scene_publication import publish_scene
from .return_geometry import capture_return_rgbd
from .recovery_view import clear_obstructing_arm
from .unpack_review import verify_unpack


class TargetArguments(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    target_id: str


class PhaseArguments(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    phase: int = Field(ge=2)


class DestinationArguments(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    destination_id: str
    destination_kind: Literal['support_region', 'container']
    release_mode: Literal['surface_setdown', 'container_release'] = Field(description=(
        'Use surface_setdown for a support region and container_release for the selected bin.'))
    placement_mode: Literal['configured_xy', TASK1_POLICY] = Field(default='configured_xy', description=(
        'Use configured_xy to bind a region for object poses. The fixed task1 owns pink_left_bin_to_a.'))
    placement_preference: Literal['clearance', 'reach'] = Field(default='clearance', description=(
        'Record the placement preference for this transfer within its bound region.'))

    @model_validator(mode='after')
    def coherent_release_mode(self):
        if self.destination_id == TABLE_POSITION and self.placement_mode != TASK1_POLICY:
            raise ValueError('station_a_requires_task1')
        if self.placement_mode == TASK1_POLICY and (self.destination_id != TABLE_POSITION
                                                    or self.release_mode != 'surface_setdown'):
            raise ValueError('task1_requires_station_a')
        if self.release_mode == 'container_release' and self.destination_kind != 'container':
            raise ValueError('container_release_requires_container')
        if self.destination_kind == 'container' and self.release_mode != 'container_release':
            raise ValueError('container_requires_container_release')
        return self


class ArmArguments(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    arm: Literal['auto', 'A', 'B'] = 'auto'


class PrepareUnpackArguments(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    input_mode: Literal['observed', 'released'] = Field(default='released', description=(
        'observed requires current instance geometry and direct on-table evidence for the selected pink input. '
        'released checks the same input on the table after the requested transfer.'))


class VerifyReleaseArguments(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    release_mode: Literal['bound', 'surface_setdown', 'container_release'] = Field(default='bound', description=(
        'Declare the same mode as identify_destination and the executed transfer. surface_setdown '
        'and container_release both require a verified release. A new pickup needs fresh measurement. '
        'bound resolves the current transfer binding.'))


class SceneObserveArguments(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    capture_mode: Literal['reuse_current', 'fresh'] = Field(default='reuse_current', description=(
        'Use the latest three-camera capture when its action/scene/command versions and measured '
        'arm/gripper feedback still match. An identical completed scene measurement is reused even when fresh is repeated. '
        'Recovery and post-return surveys acquire their own evidence. With reuse_current, age alone and a '
        'failed decision do not force another capture. A changed viewpoint or scene requires acquisition. '
        'An identical failed analysis is not repeated. Reuse preserves the original observation ID/time.'))
    analysis_scope: Literal['scene', 'return_motion', 'next_input'] = 'scene'


class ObservationMotionArguments(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    viewpoint: Literal['configured'] = 'configured'


class UpdateSceneArguments(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    bind_target: bool = Field(default=False, description=(
        'True binds the pickup target in the full pick/place scene. False includes only tables and bins for empty-hand motion. Both use current head depth.'))


def register_skills(controller):
    bind = controller.registry.register
    bind('ground_task', NoArguments, controller._ground_task)
    bind('bind_next_transfer', PhaseArguments, controller._bind_next_transfer)
    bind('move_to_observe', ObservationMotionArguments, controller._move_to_observe)
    bind('capture_return_rgbd', NoArguments, partial(capture_return_rgbd, controller))
    bind('observe_scene', SceneObserveArguments, controller._observe_scene)
    bind('check_remaining_inputs', NoArguments, controller._remaining_inputs)
    bind('select_target', NoArguments, controller._select_target)
    bind('identify_target', TargetArguments, partial(transfer.identify_target, controller))
    bind('identify_destination', DestinationArguments, partial(transfer.identify_destination, controller))
    bind('choose_arm', ArmArguments, partial(transfer.choose_arm, controller))
    bind('update_scene', UpdateSceneArguments, partial(publish_scene, controller))
    bind('generate_grasps', NoArguments, partial(transfer.generate_grasps, controller))
    bind('filter_grasp_poses', NoArguments, partial(transfer.filter_grasp_poses, controller))
    bind('plan_grasp', NoArguments, partial(transfer.plan_grasp, controller))
    bind('execute_grasp', NoArguments, partial(transfer.execute_grasp, controller))
    bind('verify_grasp', NoArguments, partial(transfer.verify_grasp, controller))
    bind('perceive_placement_zone', NoArguments, partial(transfer.perceive_placement_zone, controller))
    bind('plan_place', NoArguments, partial(transfer.plan_place, controller))
    bind('execute_place', NoArguments, partial(transfer.execute_place, controller))
    bind('verify_release', VerifyReleaseArguments, controller.verify_release)
    bind('verify_placement', NoArguments, partial(verify_placement, controller))
    bind('prepare_unpack', PrepareUnpackArguments, controller._prepare_unpack)
    bind('vla_unpack', NoArguments, controller._vla_unpack)
    bind('verify_unpack', NoArguments, partial(verify_unpack, controller))
    bind('clear_obstructing_arm', NoArguments, partial(clear_obstructing_arm, controller))
    bind('verify_task_completion', NoArguments, controller._complete)
