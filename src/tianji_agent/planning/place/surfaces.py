"""Measured visible surfaces and placement references shared by pick and place."""
from ...perception.geometry.measured_regions import measured_mask_points
from ...perception.geometry.observation_geometry import observed_object
from ...perception.geometry.object_obb import box_corners, current_object_obb, require_published_obb
from copy import deepcopy

import numpy as np

from ..carrying import require_measured_carrying_provenance
from ...robot.frames import rigid_matrix

OBJECT_FIELDS = ("id", "kind", "color", "position", "visible_centroid_world",
                 "position_source", "confidence", "coverage", "coverage_fraction", "uncertainty_m",
                 "estimated", "source", "color_evidence")
PLACEMENT_REFERENCE_FIELDS = ("position_world_m", "floor_z_m", "region_polygon_world_xy_m", "source",
                              "measurement_sources", "observation_id", "generation", "observed_floor_hull_world_xy_m")
PUBLIC_COVERAGE_FIELDS = ("observed_surface_only", "camera_ids", "point_count", "limitations")
PUBLIC_SOURCE_FIELDS = ("camera_ids", "point_count", "source", "observation_id")


def measured_object_geometry(target, *, observation=None):
    """Reject archived inferred surfaces instead of silently reusing their binding."""
    completion = target.get('geometry_completion') or {}
    if (target.get('completed_geometry_points_world_m') is not None
            or target.get('dimension_prior') is not None
            or completion.get('source') == 'measured_surface_and_user_height_prior'
            or completion.get('synthetic_point_count', 0)):
        raise ValueError('synthetic_scene_geometry_unsupported:reobserve_required')
    if observation is not None and target.get('cad') is None:
        return measured_mask_points(observation, target)
    points = np.asarray(target['points_world_m'], dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('measured_object_geometry_required')
    return points


class PlacementError(ValueError):
    def __init__(self, code, details):
        super().__init__(code)
        self.code = code
        self.details = details


def _public_sources(sources):
    if isinstance(sources, dict):
        return {key: sources[key] for key in PUBLIC_SOURCE_FIELDS if key in sources}
    if isinstance(sources, list):
        return [{key: source[key] for key in (*PUBLIC_SOURCE_FIELDS, "camera_id") if key in source}
                for source in sources if isinstance(source, dict)]
    return {}


def public_observation(observation):
    """White-list perception products; pixels, clouds and hidden metadata stay internal."""
    if observation is None:
        return None
    if observation.get("source") != "rgbd":
        raise ValueError("observation_requires_rgbd_source")
    result = {key: observation[key] for key in
              ("observation_id", "generation", "time", "source") if key in observation}
    result["table"] = {key: observation.get("table", {})[key] for key in
                       ("position", "size", "surface_height_m", "uncertainty_m", "estimated", "source")
                       if key in observation.get("table", {})}
    result["objects"] = []
    for obj in observation.get("objects", []):
        visible = {key: obj[key] for key in OBJECT_FIELDS if key in obj}
        if isinstance(visible.get("coverage"), dict):
            visible["coverage"] = {key: visible["coverage"][key] for key in PUBLIC_COVERAGE_FIELDS
                                   if key in visible["coverage"]}
        if isinstance(visible.get("color_evidence"), dict):
            visible["color_evidence"] = {key: visible["color_evidence"][key] for key in (
                "median_rgb", "source", "heuristic_label", "semantic_source")
                                         if key in visible["color_evidence"]}
        if "measurement_sources" in obj:
            visible["measurement_sources"] = _public_sources(obj["measurement_sources"])
        if isinstance(obj.get("placement_reference"), dict):
            visible["placement_reference"] = {key: obj["placement_reference"][key]
                                               for key in PLACEMENT_REFERENCE_FIELDS
                                               if key in obj["placement_reference"]}
            if "measurement_sources" in visible["placement_reference"]:
                visible["placement_reference"]["measurement_sources"] = _public_sources(
                    visible["placement_reference"]["measurement_sources"])
        if isinstance(obj.get("visual_semantics"), dict):
            visible["visual_semantics"] = {key: deepcopy(value) for key, value in obj["visual_semantics"].items()
                if key in {"label", "kind", "color", "visibility", "ambiguous", "on_table", "inside_id",
                           "on_marker_id", "evidence", "source", "observation_id", "generation", "camera_ids"}}
        result["objects"].append(visible)
    return result


def visible_reference_tool_m(holding):
    """Frozen measured surface centroid, excluding any synthetic completion.

    This is an observable object reference, not an estimate of its hidden
    volume center. The rigid hold preserves it in the captured TCP frame.
    """
    require_measured_carrying_provenance(holding.get('measurement_provenance'))
    reference = (holding.get('measurement_provenance') or {}).get('measured_reference_tool_m')
    if reference is None:
        points = np.asarray(holding['points_tool_m'], dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
            raise ValueError('holding_requires_measured_visible_reference')
        reference = points.mean(axis=0)
    reference = np.asarray(reference, dtype=float)
    if reference.shape != (3,) or not np.isfinite(reference).all():
        raise ValueError('holding_requires_measured_visible_reference')
    return reference


def measured_grasp_support(observation, target_id, *, source_reference=None, scene_token=None):
    """Measure only the registered support selected in the current visual assignment."""
    from ...perception.geometry.support_geometry import bin_floor_coordinates, current_bin_interior, current_table_surface
    from ...perception.geometry.surfaces import table_height_at

    target = observed_object(observation, target_id)
    points = measured_object_geometry(target, observation=observation)
    entities = observation.get('object_memory_snapshot', {}).get('entities', {})
    proof = entities.get(target_id, {}).get('observed_support') or {}
    support_id = proof.get('support_entity_id')
    kind = proof.get('source_kind')
    request = observation.get('visual_identity', {}).get('evidence', {}).get('request_hash')
    if (not request or proof.get('request_hash') != request or proof.get('target_id') != target_id
            or any(proof.get(k) != observation.get(k) for k in ('observation_id', 'generation'))):
        raise ValueError('observed_support_unknown')
    unspecified = proof.get('source') == 'unconstrained_pickup' and proof.get('status') == 'unspecified'
    if not unspecified and (proof.get('source') != 'responses_visual_support' or proof.get('status') != 'yes'
            or not proof.get('measurement_digest') or not support_id or proof.get('source_id') != support_id
            or kind not in {'bin', 'table', 'object'} or proof.get('relation') != ('in' if kind == 'bin' else 'on')
            or observation.get('scene_entities', {}).get(support_id, {}).get('kind') != kind):
        raise ValueError('observed_support_unknown')
    container = support_id if kind == 'bin' else None
    if source_reference is not None:
        if (not isinstance(source_reference, dict) or source_reference.get('target_id') != target_id
                or any(source_reference.get(k) != observation.get(k) for k in ('observation_id', 'generation'))
                or not scene_token or source_reference.get('scene_token') != scene_token
                or source_reference.get('geometry_source') !=
                   'published_retained_cells_and_pregrasp_full_surface_sphere_fit'
                or source_reference.get('support_kind') != kind
                or source_reference.get('source_container_id') != container):
            raise PlacementError('source_support_evidence_invalid', {
                'target_id': target_id, 'confirmed_source_id': support_id, 'source_reference': deepcopy(source_reference)})

    if unspecified:
        floors = float(observation.get('table', {}).get('surface_height_m', np.nan))
        source = 'measured_workspace_reference_only'
    elif kind == 'table':
        table = current_table_surface(observation, support_id)
        if not table:
            raise ValueError('source_support_measurement_stale')
        floors = table_height_at(table, points[:, :2])
        source = 'rgbd_table_and_joint_feedback'
    else:
        support = observed_object(observation, support_id)
        if any(support.get('observation_provenance', {}).get(k) != observation[k]
               for k in ('observation_id', 'generation')):
            raise ValueError('source_support_measurement_stale')
        if kind == 'bin':
            interior = current_bin_interior(observation, support)
            if interior is not None:
                _, floors = bin_floor_coordinates(points, interior[0])
                source = 'registered_cad_floor_and_joint_feedback'
            else:
                reference = support.get('placement_reference') or {}
                if reference.get('observation_id') != observation['observation_id'] or 'floor_z_m' not in reference:
                    raise ValueError('source_support_measurement_stale')
                floors = float(reference['floor_z_m'])
                source = 'rgbd_measured_bin_floor_and_joint_feedback'
        else:
            from ...perception.geometry.measured_regions import measured_object_region
            floors = measured_object_region(observation, support_id)['placement_reference']['floor_z_m']
            source = 'measured_object_top_and_joint_feedback'
    height = float(np.median(floors))
    if not np.isfinite(height):
        raise ValueError('source_support_unobservable')
    return {'support_height_m': height, 'table_height_m': height, 'source': source,
            'support_container_id': container,
            **({'source_binding': deepcopy(source_reference)} if source_reference is not None else {}),
            'visible_source_lowest_z_m': float(points[:, 2].min()),
            'assumptions': ['container_floor_is_a_lift_reference' if container else 'measured_support_surface',
                            'visible_minimum_is_not_object_bottom']}


def grasp_support_reference(observation, target_id, tcp, *, source_reference=None, scene_token=None):
    support = measured_grasp_support(observation, target_id, source_reference=source_reference, scene_token=scene_token)
    return {**support, "T_world_tcp_at_grasp": rigid_matrix(tcp).tolist()}


def measured_object_height(observation, target_id, *, source_support=None):
    """Measure vertical extent in the robot base frame using the pre-grasp observation."""
    target = observed_object(observation, target_id)
    provenance = target.get('observation_provenance', {})
    if (not observation.get('observation_id') or observation.get('generation') is None
            or any(provenance.get(k) != observation[k] for k in ('observation_id', 'generation'))):
        raise ValueError('release_object_height_observation_mismatch')
    result = {'instance_id': target_id, 'observation_id': observation['observation_id'],
              'generation': observation['generation'], 'frame': 'world'}
    if target.get('cad') is not None:
        from ...perception.geometry.support_geometry import registered_cad_bounds

        model = registered_cad_bounds(target['cad'], target_id, observation)
        if not model:
            raise ValueError('release_object_height_requires_current_cad_bounds')
        lower, upper = model['bounds_world_m']
        bottom, top = lower[2], upper[2]
        result.update(source='registered_cad_world_z_extent', mesh_sha256=model['mesh_sha256'])
    else:
        box = current_object_obb(observation, target)
        corners = box_corners(box['T_world_obb'], box['dimensions_m'])
        bottom, top = float(corners[:, 2].min()), float(corners[:, 2].max())
        result['source'] = box['source']
    if not np.isfinite([bottom, top]).all() or top <= bottom:
        raise ValueError('release_object_height_unobservable')
    return {**result, 'bottom_z_m': float(bottom), 'top_z_m': float(top), 'height_m': float(top - bottom)}


def held_height_observation(observation, target_id):
    """Keep the bound target geometry needed by held_object_height through release."""
    return {'observation_id': observation['observation_id'], 'generation': observation['generation'],
            'objects': deepcopy([obj for obj in observation.get('objects', ()) if obj['id'] == target_id])}


def held_object_height(holding):
    observation = holding['observation']
    if any(observation.get(k) != holding.get(k) for k in ('observation_id', 'generation')):
        raise ValueError('release_object_height_observation_mismatch')
    return measured_object_height(observation, holding['instance_id'],
                                  source_support=holding['grasp_support_reference'])


def carrying_binding(observation, identifier, arm, scene, *, owner_id, grasp_tcp, candidate_index=None):
    target = observed_object(observation, identifier)
    if (scene.get('target_id') != identifier
            or any(scene.get(k) != observation[k] for k in ('observation_id', 'generation'))):
        raise ValueError('attachment_scene_binding_changed')
    measured = measured_object_geometry(target, observation=observation)
    if target.get('cad') is not None:
        points = measured
        if len(points) < 16:
            raise ValueError("holding_requires_observed_object_points")
    else:
        box = current_object_obb(observation, target)
        require_published_obb(scene, box)
        points = box_corners(box['T_world_obb'], box['dimensions_m'])
    tcp = rigid_matrix(grasp_tcp)
    inverse = np.linalg.inv(tcp)
    local = points @ inverse[:3, :3].T + inverse[:3, 3]
    provenance = {"source": "registered_rgbd_visible_surface",
                  "reference_observation_id": observation["observation_id"],
                  "instance_id": identifier, "point_count": len(local)}
    if candidate_index is not None:
        from ...robot.frames import TOOL_PROFILE

        if type(candidate_index) is not int or candidate_index < 0:
            raise ValueError('attachment_grasp_reference_mismatch')
        provenance['selected_grasp'] = {'arm': arm, 'candidate_index': candidate_index,
            'tool_profile_revision': TOOL_PROFILE['revision'], 'T_world_tcp_at_grasp': tcp.tolist()}
    if target.get('cad') is None:
        reference = local.mean(axis=0)
        provenance.update(source=box['source'], reference_generation=observation['generation'],
            reference_scene_token=scene['scene_token'], camera_id=box['camera_id'], camera_ids=box['camera_ids'],
            measured_point_count=box['surface_point_count'], measured_reference_tool_m=reference.tolist())
    result = {"arm": arm, "owner_id": owner_id, "observation_id": observation["observation_id"],
            "generation": observation["generation"], "scene_token": scene["scene_token"],
            "instance_id": identifier, "frame": "gripper_front", "state": "held",
            "points_tool_m": local.tolist(), "uncertainty_m": target.get("uncertainty_m", .005),
            "coverage": target.get("coverage_fraction"),
            "measurement_provenance": provenance}
    if target.get('cad') is not None:
        from ..carrying import cad_binding_in_tool

        result['cad_tool'] = cad_binding_in_tool(target, observation, tcp, local)
    return result


def restore_legacy_grasp_binding(holding, scene):
    """Reconstruct a saved pre-receipt hold from its original RGBD/CAD before attaching it again."""
    provenance = holding['measurement_provenance']
    if 'selected_grasp' in provenance:
        return
    ref = holding['grasp_support_reference']
    rebuilt = carrying_binding(holding['observation'], holding['instance_id'], holding['arm'], scene,
        owner_id=holding['owner_id'], grasp_tcp=ref['T_world_tcp_at_grasp'], candidate_index=ref['candidate_index'])
    points, original = np.asarray(rebuilt['points_tool_m']), np.asarray(holding['points_tool_m'])
    if (ref.get('arm') != holding['arm'] or original.shape != points.shape
            or not np.allclose(original, points, atol=1e-9, rtol=0) or rebuilt.get('cad_tool') != holding.get('cad_tool')
            or provenance != {k: v for k, v in rebuilt['measurement_provenance'].items() if k != 'selected_grasp'}):
        raise ValueError('attachment_grasp_reference_mismatch')
    holding['measurement_provenance'] = rebuilt['measurement_provenance']
    holding['attached'] = False
    holding.pop('attachment_evidence', None)
