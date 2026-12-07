"""Bind CAD-library fingertip clearance to the currently measured support and arriving TCP."""
import numpy as np

from .algorithms import AlgorithmError
from .cad_grasps import CAD_FINGERTIP_METHOD, certified_support_clearance
from .geometry import rigid_matrix
from .observed_landing import current_table_surface
from .placement import measured_grasp_support, observed_object, region_contains_xy
from .support_geometry import current_bin_interior


def certified_pool(generated):
    rows = generated['candidates']
    certified = [row for row in rows if 'cad_fingertip_check' in row]
    if not certified:
        return False
    if (generated.get('source') != 'cad_offline_library' or len(certified) != len(rows)
            or any(row.get('source') != 'cad_offline_library'
                   or row['cad_fingertip_check'].get('method') != CAD_FINGERTIP_METHOD
                   or row['cad_fingertip_check'].get('cad_sha256') != generated.get('source_sha256') for row in rows)):
        raise AlgorithmError('CAD library and fingertip certificate differ', code='cad_grasp_fingertip_certificate_invalid')
    return True


def source_plane_scope(scene, observation, target_id, table_scope):
    def unavailable():
        return AlgorithmError('Current target support plane is unobserved', code='gripper_sweep_support_unobserved')

    target = observed_object(observation, target_id)
    cad = target.get('cad') or {}
    identity = {key: observation[key] for key in ('observation_id', 'generation')}
    if (cad.get('instance_id') != target_id or any(cad.get(k) != v or scene.get(k) != v for k, v in identity.items())
            or scene.get('scene_token') != table_scope['scene_token']):
        raise AlgorithmError('CAD registration is stale', code='planning_stale_scene')
    support = measured_grasp_support(observation, target_id)
    container = support['support_container_id']
    points_xy = np.asarray(target['points_world_m'], dtype=float)[:, :2]
    if support['source'] == 'measured_object_top_and_joint_feedback':
        from .robot_skills.placement_zone import measured_object_region

        support_id = observation['object_memory_snapshot']['entities'][target_id]['observed_support']['support_entity_id']
        plane = measured_object_region(observation, support_id)['placement_reference']
        if not region_contains_xy(points_xy.mean(axis=0), plane['region_polygon_world_xy_m'])[0]:
            raise unavailable()
    elif container:
        box = observed_object(observation, container)
        interior = current_bin_interior(observation, box)
        if interior is None:
            raise unavailable()
        frame, _, _ = interior
        normal = frame[:3, 2]
        plane = {'normal': normal.tolist(), 'plane_offset_m': -float(normal @ frame[:3, 3])}
        support_id = container
    elif 'anonymous_support' in table_scope:
        plane = table_scope['anonymous_support']
        if (plane.get('status') != 'measured' or any(plane.get(k) != v for k, v in identity.items())
                or not region_contains_xy(points_xy.mean(axis=0), plane['polygon_xy_m'])[0]):
            raise unavailable()
        support_id = None
    else:
        measured = []
        for table_id in observation.get('demo_tables', {}).get('tables', {}):
            table = current_table_surface(observation, table_id)
            if table and region_contains_xy(points_xy.mean(axis=0), table['surface_polygon_world_xy_m'])[0]:
                measured.append((table_id, table))
        if len(measured) != 1:
            raise unavailable()
        support_id, plane = measured[0]
    return {**identity, 'scene_token': scene['scene_token'], 'instance_id': target_id,
            'source_sha256': cad['source_sha256'], 'T_world_source': rigid_matrix(cad['T_world_source']).tolist(),
            'support_id': support_id, 'support_source': support['source'], 'normal': plane['normal'],
            'plane_offset_m': plane['plane_offset_m'], 'required_clearance_m': table_scope['required_clearance_m']}


def check_cad_pose(proof, nominal, actual, scope):
    if proof['cad_sha256'] != scope['source_sha256']:
        raise AlgorithmError('CAD certificate belongs to a different target', code='cad_grasp_fingertip_certificate_invalid')
    result = certified_support_clearance(proof, nominal, actual, scope['T_world_source'],
                                         scope['normal'], scope['plane_offset_m'])
    return {**result, 'accepted': result['accepted'] and result['clearance_m'] > scope['required_clearance_m'],
            'required_clearance_m': scope['required_clearance_m'], 'method': CAD_FINGERTIP_METHOD,
            'support_id': scope['support_id']}


def require_cad_pose(plan, actual, scope):
    if (plan.get('cad_support_scope') != scope or plan['cad_fingertip_check']['method'] != CAD_FINGERTIP_METHOD):
        raise AlgorithmError('Measured support or CAD grasp binding changed', code='planning_stale_scene')
    result = check_cad_pose(plan['cad_fingertip_check'], plan['nominal_T_world_tcp'], actual, scope)
    if not result['accepted']:
        raise AlgorithmError('CAD fingertip clearance at the arriving TCP is insufficient',
                             code='gripper_sweep_table_collision', details=result)
    return result


def certified_holding(holding):
    marker = holding.get('verified_cad_fingertip')
    if marker is None:
        return False
    cad = holding.get('cad_tool') or {}
    if (marker.get('method') != CAD_FINGERTIP_METHOD or not marker.get('source_sha256')
            or marker['source_sha256'] != cad.get('source_sha256') or marker['instance_id'] != holding['instance_id']
            or marker['generation'] != holding['generation'] or marker['instance_id'] != cad.get('instance_id')
            or marker['observation_id'] != cad.get('reference_observation_id')):
        raise AlgorithmError('Verified grasp does not match held CAD object', code='cad_grasp_fingertip_certificate_invalid')
    return True

def destination_fingertip_clearance(scene, observation, goal, holding, actual_tcp, margin):
    """Certify the moving fingertips at release against this destination's current geometry."""
    from .cad_grasps import fingertip_plane_clearance
    from .robot_skills.container_geometry import container_occupied_bounds

    identifier = goal['destination_id']
    ref = goal['release_reference']
    if (ref['object_id'] != holding['instance_id']
            or any(observation[k] != scene[k] for k in ('observation_id', 'generation'))):
        raise AlgorithmError('Release geometry does not belong to this plan', code='planning_stale_scene')
    certificate = holding['verified_cad_fingertip']
    if ('support_geometry_sha256' not in certificate or certificate.get('cad_sha256') != holding['cad_tool']['source_sha256']):
        raise AlgorithmError('Release geometry certificate missing', code='cad_grasp_fingertip_certificate_invalid')
    regions = observation.get('scene_entities', {})
    objects = [row for row in observation['objects'] if row['id'] == identifier]
    # A measured region can be bound after the original freeze; it must still belong to its capture.
    dest = objects[0] if len(objects) == 1 else regions.get(identifier, {})
    placement = dest.get('placement_reference') or {}
    if (dest.get('id') != identifier or placement.get('observation_id') != observation['observation_id']
            or placement.get('region_id') != ref['region_id']):
        raise AlgorithmError('Current destination support is unobserved', code='gripper_sweep_support_unobserved')
    if ref['release_mode'] == 'container_release':
        from .cad_release_envelope import container_fingertip_clearance
        bounds = container_occupied_bounds(dest, scene, observation)
        if bounds != ref['rim_provenance'] or ref['rim_z_m'] != bounds['maximum_world_m'][2]:
            raise AlgorithmError('Release container geometry changed', code='planning_stale_scene')
        result = container_fingertip_clearance(certificate, actual_tcp, dest, observation, bounds, margin)
        support_id = identifier
    elif ref['release_mode'] == 'surface_setdown':
        support_id = placement['support_entity_id']
        if support_id in observation.get('demo_tables', {}).get('tables', {}):
            surface = current_table_surface(observation, support_id)
            polygon = surface.get('surface_polygon_world_xy_m')
        else:
            from .robot_skills.placement_zone import measured_object_region
            surface = measured_object_region(observation, support_id)['placement_reference']
            polygon = surface['region_polygon_world_xy_m']
        if polygon is None or not region_contains_xy(rigid_matrix(actual_tcp)[:2, 3], polygon)[0]:
            raise AlgorithmError('Destination support footprint is unobserved', code='gripper_sweep_support_unobserved')
        gap = fingertip_plane_clearance(certificate, actual_tcp, surface['normal'], surface['plane_offset_m'])
        result = {'accepted': gap > margin, 'clearance_m': gap, 'method': 'measured_destination_surface_plane'}
    else:
        raise ValueError('placement_release_mode_required')
    result = {**result, 'required_clearance_m': margin, 'support_id': support_id, 'destination_id': identifier,
              **{k: scene[k] for k in ('observation_id', 'generation', 'scene_token')}}
    if not result['accepted']:
        raise AlgorithmError('Finger opening reaches the bound release support', code='gripper_sweep_table_collision', details=result)
    return result
