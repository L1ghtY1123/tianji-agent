"""Measured motion operations; task compilation and graph policy live in runtime."""
import copy

import numpy as np

from ..planning.services import AlgorithmError
from ..planning.place import OBJECT_POLICY
from ..planning.grasp.sampling import (
    grasp_input_identity,
    round_evidence,
    validate_planning_exhaustion,
    validate_sampling_evaluation,
)
from .transfer_receipts import release_execution_context
from ..robot.transfer_receipts import valid_release_receipt
from ..robot.errors import joint_feedback_matches
from ..task_graph.evidence_versions import digest

from ..workcell.named_positions import TABLE_NAME, TABLE_POSITION as DESTINATION_ID, position_settings


def configured_destination(observation, region, *, identifier=DESTINATION_ID, support_id=None):
    """Bind operator XY intent to a currently measured support height."""
    from ..perception.geometry.measured_regions import region_contains_xy
    from ..perception.geometry.table_region import measured_table_region
    from ..workcell.named_positions import named_position_polygon

    center = np.asarray(region["center_world_xy_m"], dtype=float)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("invalid_configured_destination")

    named = region.get('name') == TABLE_NAME
    work_polygon = region.get('region_polygon_world_xy_m') if region.get('required_robot_configurations') else None
    support_points = np.vstack((center, work_polygon)) if work_polygon is not None else center[None, :]
    supports = []
    for table_id in observation.get('demo_tables', {}).get('tables', {}):
        if support_id is not None and table_id != support_id:
            continue
        measured = measured_table_region(observation, table_id)['placement_reference']
        if region_contains_xy(support_points, measured['region_polygon_world_xy_m']).all():
            supports.append((table_id, measured))
    if not supports and (not observation.get('demo_tables', {}).get('tables')
                         or support_id in observation['demo_tables'].get('measurement_errors', {})):
        raise ValueError('measured_table_region_requires_identified_rgbd_support:' + identifier)
    if len(supports) != 1:
        raise ValueError('configured_region_requires_unique_measured_table:' + identifier)
    support_id, measured = supports[0]
    from ..perception.geometry.surfaces import table_height_at
    floor = float(table_height_at(observation['demo_tables']['tables'][support_id], center))
    # The fixed center selects a table. The held object's projection is checked at release planning.
    if named:
        polygon = named_position_polygon(region)
    elif work_polygon is not None:
        polygon = work_polygon
    else:
        polygon = measured['region_polygon_world_xy_m']
    precise = {}
    if region.get('precise_xy'):
        tolerance = region.get('xy_tolerance_m')
        if type(tolerance) not in (int, float) or not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError('configured_precise_region_requires_xy_tolerance')
        precise = {'precise_xy': True, 'xy_tolerance_m': tolerance}
    constraints = {}
    if region.get('required_robot_configurations'):
        constraints['required_robot_configurations'] = copy.deepcopy(region['required_robot_configurations'])
    return {"id": identifier, "kind": "marker", "color": "unmarked",
        "source": "configured_demo_region", "position_source": "configured_xy_measured_support",
        "position": [*center.tolist(), floor], "visible_centroid_world": [*center.tolist(), floor],
        "roles": ["target_region"], "visual_membership": "excluded",
        "coverage": {"camera_ids": [], "configured_region": True},
        "placement_reference": {**({"named_position": region} if named else {}), **precise, **constraints, "floor_z_m": floor, "position_world_m": [*center.tolist(), floor],
            "fixed_xy": True, "region_polygon_world_xy_m": copy.deepcopy(polygon), "region_id": "region:" + identifier,
            "support_entity_id": support_id, "observation_id": observation["observation_id"],
            "support_measurement": copy.deepcopy(measured),
            "source": "configured_xy_measured_support"}}


class RobotOperations:

    def __init__(self, *args, region=None, **kwargs):
        super().__init__(*args, **kwargs)
        if region is None:
            from ..workcell.configuration import configured_region
            region = configured_region()
        self.region = copy.deepcopy(region)

    def bind_table_position(self, context):
        """Materialize A only when a source or destination uses its current support."""
        observation = context['observation']
        region = configured_destination(observation, position_settings(context['planning_settings'], TABLE_NAME),
                                        support_id=self.task_bindings.get('support_id'))
        observation['objects'] = [o for o in observation['objects'] if o['id'] != DESTINATION_ID] + [region]
        self.planning_regions[DESTINATION_ID] = copy.deepcopy(region)
        return region

    def require_grasp_view(self, context, observation=None):
        capture = observation if observation is not None else context.get('observation')
        current = self.simulation.joint_feedback(self.state['generation'])
        if (not capture or not capture.get('observation_id')
                or capture.get('generation') != self.state.get('generation')
                or current.get('generation') != self.state.get('generation')):
            raise ValueError('grasp_view_changed')
        for arm in ('A', 'B'):
            measured = capture.get('arms', {}).get(arm, {}).get('joints_rad')
            live = current.get('arms', {}).get(arm, {}).get('joints_rad')
            if not joint_feedback_matches(live, measured):
                raise ValueError('grasp_view_changed')

    @staticmethod
    def grasp_sampling_limit(context):
        pool = context.get('generated_grasps') or {}
        ordinary = (context.get('placement_zone') or {}).get('policy') == OBJECT_POLICY
        return 2 if ordinary and pool.get('graspgen_input_source') else 1

    def grasp_generation_input(self, context):
        observation = context['observation']
        return (self.state['target_id'], observation['generation'], observation['observation_id'],
                (context.get('_observation_analysis') or {}).get('key'),
                self.memory.geometry.revision, digest(context['planning_settings']))

    def grasp_filter_input(self, context):
        return (self.grasp_generation_input(context), self.state['arm'], self.state['destination_id'],
                context['generated_grasps']['sampling_round'], digest(self.transfer_settings(context)))

    @staticmethod
    def _grasp_generation_result(generated):
        return {key: generated[key] for key in ('target_id', 'observation_id', 'tcp_frame',
                'sampling_round', 'raw_candidate_count', 'candidate_count', 'candidate_preparation')}

    async def filter_bound_grasps(self, context, observation):
        binding = self.grasp_filter_input(context)
        generated = context['generated_grasps']
        if (generated['target_id'] != self.state['target_id'] or generated['observation_id'] != observation['observation_id']
                or generated['generation'] != observation['generation']):
            raise AlgorithmError('stale generated grasp pool', code='planning_stale_evaluation')
        grasps = await self.call_algorithm(self.algorithms.filter_grasp_poses,
            generated, self.state['arm'], self.transfer_settings(context), observation=observation)
        self.check_generation()
        if binding != self.grasp_filter_input(context):
            raise AlgorithmError('grasp filter inputs changed', code='planning_stale_evaluation')
        context['grasp_sampling_input'] = {'binding': binding, 'input': grasp_input_identity(grasps)}
        return grasps

    async def plan_grasp_candidates(self, snapshot, target, arm, context):
        """Evaluate only the pool supplied by the graph's filter_grasp_poses node."""
        sampling_input = context['grasp_sampling_input']
        grasps = context['grasps']
        scene = self.memory.collision.scene
        settings = self.transfer_settings(context)
        sampling_round = grasps['sampling_round']
        motion = self.motion_plan_binding(context, observation=snapshot)

        def check_current():
            self.check_generation()
            motion.require_current(self.motion_plan_binding(context))
            if sampling_input['binding'] != self.grasp_filter_input(context):
                raise AlgorithmError('grasp filter inputs changed', code='planning_stale_evaluation')
        check_current()
        if sampling_input['input'] != grasp_input_identity(grasps):
            raise AlgorithmError('grasp_pool_changed_or_already_spent', code='planning_stale_evaluation')
        if grasps['candidates']:
            evaluations = await self.evaluate_grasp_candidates(snapshot, target, arm, context)
            check_current()
            evaluation = evaluations.get(arm, {})
            if not isinstance(evaluation.get('valid_candidates'), list):
                raise AlgorithmError('source IK outcome is unknown', code='invalid_source_ik_evaluation')
            validate_sampling_evaluation(evaluation, snapshot, target, arm, scene, settings, grasps)
        else:
            evaluation = {'valid_candidates': [], 'tested_count': 0}
        record = round_evidence(grasps, evaluation, sampling_round)
        evidence = {'rounds': [record], 'maximum_sampling_rounds': self.grasp_sampling_limit(context), 'arm': arm,
                    'target_id': target, 'scene_token': scene['scene_token'],
                    'total_requested_candidate_count': record['requested_candidate_count'],
                    'total_tested_count': record['tested_count'],
                    'trajectory_attempt_count': int(bool(record['valid_count']))}
        context['sampling_evidence'] = evidence
        failure = None
        if evaluation['valid_candidates']:
            record['outcome'] = 'planning'
            evaluation['sampling_evidence'] = copy.deepcopy(evidence)
            try:
                result = await self.call_algorithm(self.algorithms.plan_grasp, snapshot, target, arm, evaluations,
                    scene, planning_settings=settings, report_progress=True)
            except AlgorithmError as error:
                check_current()
                if not validate_planning_exhaustion(error, evaluation):
                    raise
                failure = error
                code = error.code
                record.update(outcome='determinate_planner_failure', planner_failure=copy.deepcopy(error.details))
            else:
                check_current()
                record['outcome'] = 'planned'
                return result
        else:
            code = 'grasp_candidate_preconditions_rejected' if record['source_ik_success_count'] else 'no_collision_free_source_ik'
            record['outcome'] = 'no_eligible_source_ik'
        self.state['facts']['grasps_ready'] = False
        details = {**failure.details, 'sampling_evidence': evidence} if failure is not None else evidence
        raise AlgorithmError('no valid grasp in the current bounded candidate pool', code=code, details=details) from failure

    async def verify_release(self, context, *, release_mode):
        execution = release_execution_context(self.state, context, self.run_id)
        result = context.get('place_verification') or {}
        target, destination = self.state['target_id'], self.state['destination_id']
        record = self.task_progress.records[target]
        receipt = context.get('release_receipt') or {}
        mode = execution['place_plan']['placement_request']['release_mode']
        if release_mode not in ('bound', mode):
            raise ValueError('release_verification_mode_mismatch')
        if (not result.get('success') or result.get('execution_key') != context['release_execution_evidence']['sha256']
                or receipt.get('arm') != self.state['arm'] or receipt.get('generation') != self.state['generation']
                or receipt.get('binding_id') != context['release_binding']['binding_id']
                or not valid_release_receipt(receipt, target, destination, record.get('release_feedback_id'))):
            raise ValueError('delivery_receipt_binding_changed')
        return copy.deepcopy(result)
