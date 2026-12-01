"""Measured visible surfaces and placement references shared by pick and place."""
from copy import deepcopy
from itertools import product

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .carrying import require_measured_carrying_provenance
from .geometry import rigid_matrix
from .observation_geometry import MIN_SUPPORT_VOLUME_FRACTION, SOURCE_BIN_MIN_XY_FRACTION, above_support_floor

OBJECT_FIELDS = ("id", "kind", "color", "position", "visible_centroid_world",
                 "obb", "confidence", "coverage", "coverage_fraction", "uncertainty_m",
                 "estimated", "source", "color_evidence")
PLACEMENT_REFERENCE_FIELDS = ("position_world_m", "floor_z_m", "region_polygon_world_xy_m", "source",
                              "measurement_sources", "observation_id", "generation", "observed_floor_hull_world_xy_m")
PUBLIC_COVERAGE_FIELDS = ("observed_surface_only", "camera_ids", "point_count", "limitations")
PUBLIC_SOURCE_FIELDS = ("camera_ids", "point_count", "source", "observation_id")


def measured_object_geometry(target):
    """Reject archived inferred surfaces instead of silently reusing their binding."""
    completion = target.get('geometry_completion') or {}
    if (target.get('completed_geometry_points_world_m') is not None
            or target.get('dimension_prior') is not None
            or completion.get('source') == 'measured_surface_and_user_height_prior'
            or completion.get('synthetic_point_count', 0)):
        raise ValueError('synthetic_scene_geometry_unsupported:reobserve_required')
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


def public_relationships(relationships):
    return [{key: deepcopy(value) for key, value in item.items()
             if key in {"relation", "object_id", "visible_xy_fraction", "floor_z_m",
                        "visible_source_lowest_z_m", "visible_above_floor_fraction", "source", "complete_containment_verified"}}
            for item in relationships if isinstance(item, dict)]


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
        if "measured_relationships" in obj:
            visible["measured_relationships"] = public_relationships(obj["measured_relationships"])
        result["objects"].append(visible)
    return result


def box_corners(pose, size):
    transform = rigid_matrix(pose)
    dimensions = np.asarray(size, dtype=float)
    if dimensions.shape != (3,) or not np.isfinite(dimensions).all() or np.any(dimensions <= 0):
        raise ValueError("object_extent_requires_three_positive_dimensions")
    local = np.asarray(list(product((-.5, .5), repeat=3))) * dimensions
    return local @ transform[:3, :3].T + transform[:3, 3]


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


def observed_object(observation, identifier):
    matches = [obj for obj in observation.get("objects", []) if obj["id"] == identifier]
    if len(matches) != 1:
        raise ValueError("observed_instance_missing_or_ambiguous:" + str(identifier))
    return matches[0]


def _region_hull(polygon):
    points = np.asarray(polygon, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("placement_requires_measured_region_polygon")
    try:
        return ConvexHull(points)
    except QhullError as error:
        raise ValueError("placement_requires_measured_region_polygon") from error


def region_contains_xy(points, polygon):
    """Test measured XY references against a measured convex region, without pose inference."""
    hull = _region_hull(polygon)
    xy = np.asarray(points, dtype=float).reshape(-1, 2)
    return np.all(xy @ hull.equations[:, :2].T + hull.equations[:, 2] <= 1e-9, axis=1)


def measured_source_relationships(source, objects):
    """Partial geometric evidence for JEV/VLM, never a complete containment claim."""
    points = np.asarray(source.get("points_world_m"), dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        return []
    evidence_source = 'registered_rgbd_visible_samples'
    if source.get('obb') and not source.get('cad'):
        box = source['obb']
        points = box_corners(box['T_world_obb'], box['dimensions_m'])
        evidence_source = 'single_view_obb_footprint_and_height'
    lowest = float(np.min(points[:, 2]))
    relationships = []
    for obj in objects:
        reference = obj.get("placement_reference", {})
        polygon = reference.get('observed_floor_hull_world_xy_m', reference.get("region_polygon_world_xy_m"))
        if obj.get("kind") not in {"bin", "marker"} or polygon is None or "floor_z_m" not in reference:
            continue
        fraction = float(np.mean(region_contains_xy(points[:, :2], polygon)))
        above_fraction = float(np.mean(above_support_floor(points[:, 2], reference["floor_z_m"])))
        if fraction > 0 and above_fraction >= MIN_SUPPORT_VOLUME_FRACTION:
            relationships.append({"relation": "above_observed_bin_floor" if obj["kind"] == "bin" else "above_observed_marker",
                "object_id": obj["id"], "visible_xy_fraction": fraction, "floor_z_m": reference["floor_z_m"],
                "visible_source_lowest_z_m": lowest, "visible_above_floor_fraction": above_fraction,
                "source": evidence_source,
                'complete_containment_verified': False})
    return relationships


def measured_grasp_support(observation, target_id, *, source_reference=None, scene_token=None):
    """Identify the measured source support before the object leaves it."""
    target = observed_object(observation, target_id)
    points = np.asarray(target.get("points_world_m"), dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("source_support_unobservable")
    semantic = target.get("visual_semantics", {})
    inside_id = semantic.get("inside_id") if not semantic.get("ambiguous") else None
    bound_source = source_reference is not None
    entities = observation.get('object_memory_snapshot', {}).get('entities', {})
    record = entities.get(target_id, {})
    current_support = record.get('observed_support')
    confirmed_id = None
    if (current_support and current_support.get('source') == 'measured_rgbd_geometry' and current_support.get('status') == 'yes'
            and current_support.get('observation_id') == observation.get('observation_id')
            and current_support.get('generation') == observation.get('generation')
            and current_support.get('measurement_digest') and current_support.get('target_id') == target_id):
        confirmed_id = current_support.get('support_entity_id')
    confirmed_kind = entities.get(confirmed_id, {}).get('kind')
    direct_object = bool(confirmed_id and confirmed_kind != 'table'
                         and current_support.get('relation') == 'on')
    table_source = confirmed_kind == 'table'
    if table_source:
        inside_id = None
    elif confirmed_kind == 'bin' and current_support.get('relation') == 'in':
        inside_id = confirmed_id
    if bound_source:
        if (not isinstance(source_reference, dict)
                or source_reference.get('target_id') != target_id
                or any(source_reference.get(key) != observation.get(key)
                       for key in ('observation_id', 'generation'))
                or not source_reference.get('scene_token')
                or source_reference.get('scene_token') != scene_token
                or source_reference.get('geometry_source') !=
                   'published_retained_cells_and_pregrasp_full_surface_sphere_fit'
                or source_reference.get('support_kind') not in {'bin', 'table'}):
            raise PlacementError('source_support_evidence_invalid', {
                'target_id': target_id, 'observation_id': observation.get('observation_id'),
                'source_reference': deepcopy(source_reference)})
        table_source = source_reference['support_kind'] == 'table'
        inside_id = source_reference.get('source_container_id')
        if (table_source and inside_id is not None) or (not table_source and not inside_id):
            raise PlacementError('source_support_evidence_invalid', {'source_reference': deepcopy(source_reference)})
        if table_source and confirmed_kind == 'bin' and current_support.get('relation') == 'in':
            raise PlacementError('source_support_binding_unconfirmed', {
                'target_id': target_id, 'confirmed_source_id': confirmed_id, 'planned_support_kind': 'table'})
        if not table_source:
            # A lift planned through a box needs current containment, even when
            # the instruction gave no original source (or this is a later pickup).
            from .support_geometry import measured_relation
            bound_inside = confirmed_id == inside_id and current_support.get('relation') == 'in'
            if not bound_inside:
                containment = measured_relation(observation, target_id, inside_id, 'in')
                if containment['status'] != 'yes':
                    raise PlacementError('source_support_binding_unconfirmed', {
                        'target_id': target_id, 'planned_source_id': inside_id, 'measured_relation': containment})
    lowest = float(np.min(points[:, 2]))
    supports = []
    for obj in observation.get("objects", []):
        if table_source or obj.get("kind") != "bin" or (inside_id and obj["id"] != inside_id):
            continue
        reference = obj.get("placement_reference") or {}
        floor_source = 'rgbd_measured_bin_floor_and_joint_feedback'
        if inside_id and obj.get('cad'):
            from .support_geometry import bin_floor_coordinates, current_bin_interior

            interior = current_bin_interior(observation, obj)
        else:
            interior = None
        if interior is not None:
            frame, polygon, _ = interior
            local, floor_heights = bin_floor_coordinates(points, frame)
            xy = local[:, :2]
            height = float(np.median(floor_heights))
            fraction = float(np.mean(above_support_floor(local[:, 2], 0.)))
            floor_source = 'registered_cad_floor_and_joint_feedback'
        else:
            polygon = reference.get("region_polygon_world_xy_m")
            if polygon is None or "floor_z_m" not in reference:
                continue
            if bound_source and reference.get('observation_id') != observation.get('observation_id'):
                raise PlacementError('source_support_measurement_stale', {'support_id': obj['id'],
                    'observation_id': observation.get('observation_id'),
                    'measurement_observation_id': reference.get('observation_id')})
            xy, height = points[:, :2], float(reference['floor_z_m'])
            fraction = float(np.mean(above_support_floor(points[:, 2], height)))
            if reference.get('source') == 'validated_cad_support_plane':
                floor_source = 'registered_cad_floor_and_joint_feedback'
        if ((bound_source or np.mean(region_contains_xy(xy, polygon)) >= SOURCE_BIN_MIN_XY_FRACTION)
                and fraction >= MIN_SUPPORT_VOLUME_FRACTION):
            supports.append((obj['id'], height, floor_source, fraction))
    if len(supports) > 1:
        raise ValueError("source_support_ambiguous")
    if inside_id and not supports:
        raise ValueError("source_support_unobservable")
    above_fraction = None
    if direct_object:
        height = float(current_support['surface_height_m'])
        source = 'measured_object_top_and_joint_feedback'
    elif supports:
        _, height, source, above_fraction = supports[0]
    else:
        height = float(observation["table"]["surface_height_m"])
        table_cache = observation.get('demo_tables', {})
        table_id = confirmed_id if confirmed_kind == 'table' else table_cache.get('primary_table_id')
        if table_id is not None and (table_id in table_cache.get('tables', {}) or confirmed_kind == 'table'):
            from .robot_skills.placement_region import measured_table_region

            reference = measured_table_region(observation, table_id)['placement_reference']
            height = float(reference['floor_z_m'])
            if np.mean(region_contains_xy(points[:, :2], reference['region_polygon_world_xy_m'])) < SOURCE_BIN_MIN_XY_FRACTION:
                raise ValueError("source_support_unobservable")
        source = "rgbd_table_and_joint_feedback"
    if above_fraction is None:
        above_fraction = float(np.mean(above_support_floor(points[:, 2], height)))
    if not np.isfinite(height) or above_fraction < MIN_SUPPORT_VOLUME_FRACTION:
        raise ValueError("source_support_unobservable")
    return {"support_height_m": height,
            "table_height_m": height, "source": source,
            "support_container_id": supports[0][0] if supports else None,
            **({'source_binding': deepcopy(source_reference)} if bound_source else {}),
            "visible_source_lowest_z_m": lowest, "visible_above_floor_fraction": above_fraction,
            "assumptions": ["container_floor_is_a_lift_reference" if supports and not direct_object
                            else "measured_support_surface", "visible_minimum_is_not_object_bottom"]}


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
        from .support_geometry import registered_cad_bounds

        model = registered_cad_bounds(target['cad'], target_id, observation)
        if not model:
            raise ValueError('release_object_height_requires_current_cad_bounds')
        lower, upper = model['bounds_world_m']
        bottom, top = lower[2], upper[2]
        result.update(source='registered_cad_world_z_extent', mesh_sha256=model['mesh_sha256'])
    else:
        if target.get('obb') is not None:
            from .object_obb import current_object_obb

            box = current_object_obb(observation, target)
            corners = box_corners(box['T_world_obb'], box['dimensions_m'])
            bottom, top = corners[:, 2].min(), corners[:, 2].max()
            return {**result, 'source': box['source'], 'bottom_z_m': float(bottom),
                    'top_z_m': float(top), 'height_m': float(top - bottom)}
        points = measured_object_geometry(target)
        bottom, top = float(points[:, 2].min()), float(points[:, 2].max())
        result['source'] = 'measured_visible_depth_extent'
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


def carrying_binding(observation, identifier, arm, scene_token, *, owner_id, state="held"):
    from .object_obb import current_object_obb

    target = observed_object(observation, identifier)
    if target.get('cad') is not None:
        points = measured_object_geometry(target)
        if len(points) < 16:
            raise ValueError("holding_requires_observed_object_points")
    else:
        box = current_object_obb(observation, target)
        points = box_corners(box['T_world_obb'], box['dimensions_m'])
    tcp = rigid_matrix(observation["arms"][arm]["tcp"])
    inverse = np.linalg.inv(tcp)
    local = points @ inverse[:3, :3].T + inverse[:3, 3]
    provenance = {"source": "registered_rgbd_visible_surface",
                  "reference_observation_id": observation["observation_id"],
                  "instance_id": identifier, "point_count": len(local)}
    if target.get('cad') is None:
        reference = local.mean(axis=0)
        provenance.update(source=box['source'], reference_generation=observation['generation'],
            camera_id=box['camera_id'], camera_ids=box.get('camera_ids', [box['camera_id']]),
            measured_point_count=box['surface_point_count'],
            measured_reference_tool_m=reference.tolist())
    result = {"arm": arm, "owner_id": owner_id, "observation_id": observation["observation_id"],
            "generation": observation["generation"], "scene_token": scene_token,
            "instance_id": identifier, "frame": "gripper_front", "state": state,
            "points_tool_m": local.tolist(), "uncertainty_m": target.get("uncertainty_m", .005),
            "coverage": target.get("coverage_fraction"),
            "measurement_provenance": provenance}
    if target.get('cad') is not None:
        from .carrying import cad_binding_in_tool

        result['cad_tool'] = cad_binding_in_tool(target, observation, tcp, local)
    return result
