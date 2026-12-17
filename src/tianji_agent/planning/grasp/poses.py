"""Prepare finger-front grasp poses and check the open finger geometry."""
from ...paths import PROJECT_ROOT
import xml.etree.ElementTree as ET
from functools import lru_cache

import numpy as np

from ...robot.frames import front_tcp_pose, jaw_roll_variants, rigid_matrix
from ...robot.kinematics import link_poses, zero_configuration
from ..settings import PlanningSettings

MEASUREMENT_RESERVE_M = .005
GEOMETRY_PADDING_M = .000001


# Open Link3 inner surfaces in the RAG100-050 front TCP frame, metres.
# The left/right meshes are slightly asymmetric. Both arms use this pair.
RAG_PAD_X = (-.050105, .049481)
RAG_PAD_HALF_Y = .008
RAG_PAD_Z = (-.0466, -.0041)


# Horizontal and axial offsets from the driver pivot to Link3, from the
# RAG100 URDF (Joint2 + Joint3), in the same right/left order as RAG_PAD_X.
RAG_PAD_PIVOTS_M = np.array([[.054434, .0437389], [.054571, .0441124]])
PAD_SAMPLE_M = .001
MIN_CAD_ENGAGEMENT_M = 2 * RAG_PAD_HALF_Y


def obb_pad_alignment(tcp, box, half_size):
    """Estimate available pad depth, not actual contact, from the measured OBB."""
    tcp = np.asarray(tcp)
    delta = tcp[:3, 3] - box[:3, 3]
    # Y is the narrow axis of the two pads. Clip their midline along Z to the box.
    offset = abs(float(delta @ tcp[:3, 1]))
    origin = delta @ box[:3, :3]
    direction = tcp[:3, 2] @ box[:3, :3]
    lo, hi = RAG_PAD_Z
    for x, slope, radius in zip(origin, direction, half_size):
        if abs(slope) < 1.e-12:
            if abs(x) > radius:
                return {'pad_center_offset_m': offset, 'pad_overlap_m': 0.}
            continue
        entry, exit_at = sorted(((-radius - x) / slope, (radius - x) / slope))
        lo, hi = max(lo, entry), min(hi, exit_at)
    return {'pad_center_offset_m': offset, 'pad_overlap_m': max(0., float(hi - lo))}


def cad_pad_engagement(mesh, object_from_tcp, tip_limit_m):
    """Bound opposing pad engagement on real CAD sections, including the forward closing arc."""
    axis = object_from_tcp[:3, 0]
    z = np.arange(RAG_PAD_Z[0], tip_limit_m, PAD_SAMPLE_M) + PAD_SAMPLE_M / 2
    rows = np.repeat(z, 3)
    origins = np.column_stack((np.full(len(rows), RAG_PAD_X[0] - mesh.scale),
                               np.tile([-RAG_PAD_HALF_Y / 2, 0., RAG_PAD_HALF_Y / 2], len(z)), rows))
    origins = origins @ object_from_tcp[:3, :3].T + object_from_tcp[:3, 3]
    hits, rays, _ = mesh.ray.intersects_location(origins, np.tile(axis, (len(rows), 1)))
    if not len(hits):
        return 0.
    x = (hits - object_from_tcp[:3, 3]) @ axis
    sides = np.full((len(rows), 2), -np.inf)
    np.maximum.at(sides, rays, np.column_stack((-x, x)))
    spans = np.all(sides > 0, axis=1)
    travel = np.abs(RAG_PAD_X) - np.where(spans[:, None], sides, 0.)
    if np.any(spans & (rows >= RAG_PAD_Z[0]) & (rows <= RAG_PAD_Z[1]) & (travel.min(axis=1) < 0)):
        return 0.
    # The two Link3 pads remain parallel. At each surface sample, compute
    # how far forward each pad has moved when it reaches that sample's X.
    horizontal, axial = RAG_PAD_PIVOTS_M.T
    advance = np.sqrt(np.maximum(0., axial**2 + travel * (2 * horizontal - travel))) - axial
    relative = rows[:, None] - advance
    fits = spans & np.all((travel >= 0) & (relative >= RAG_PAD_Z[0]) & (relative <= RAG_PAD_Z[1]), axis=1)
    if not fits.any():
        return 0.
    # A narrow projection behind an outside edge cannot extend the contact patch.
    contact = fits & np.all(travel <= travel[fits].min(axis=0) + MEASUREMENT_RESERVE_M, axis=1)
    supported = contact.reshape(-1, 3).sum(axis=1) >= 2
    breaks = np.flatnonzero(~np.r_[False, supported, False])
    return float((np.diff(breaks).max() - 1) * PAD_SAMPLE_M)


def cad_contact(mesh, target, candidate, tcp, observation):
    from ...cad.grasps import CadGraspError, INVALID_CERTIFICATE, certified_support_clearance
    from ...perception.geometry.support_geometry import current_table_surface

    cad = target['cad']
    certificate = candidate.get('cad_fingertip_check')
    if not certificate:
        raise CadGraspError(INVALID_CERTIFICATE)
    nominal = candidate.get('nominal_T_world_tcp', candidate['T_world_tcp'])
    support = observation['object_memory_snapshot']['entities'][target['id']].get('observed_support') or {}
    result = {'minimum_engagement_m': MIN_CAD_ENGAGEMENT_M}
    if support.get('source_kind') == 'table':
        table = current_table_surface(observation, support['support_entity_id'])
        if not table:
            raise ValueError('source_support_measurement_stale')
        clearance = certified_support_clearance(certificate, nominal, tcp, cad['T_world_source'],
                                                 table['normal'], table['plane_offset_m'])
        result['sweep_clearance_m'] = clearance['clearance_m']
        if clearance['clearance_m'] <= MEASUREMENT_RESERVE_M:
            return {**result, 'accepted': False, 'reason': 'gripper_sweep_table_collision'}
    local = np.linalg.solve(rigid_matrix(cad['T_world_object']), tcp)
    depth = cad_pad_engagement(mesh, local, certificate['tip_max_z_m'])
    accepted = depth >= MIN_CAD_ENGAGEMENT_M
    return {**result, 'accepted': accepted, 'engagement_m': depth,
            'reason': 'cad_pad_engagement' if accepted else 'cad_pad_engagement_insufficient'}


def rag_contact_geometry(pose, points, uncertainty_m):
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    band = ((np.abs(local[:, 1]) <= RAG_PAD_HALF_Y + uncertainty_m)
            & (local[:, 2] >= RAG_PAD_Z[0] - uncertainty_m)
            & (local[:, 2] <= RAG_PAD_Z[1] + uncertainty_m))
    faces = local[band, 0]
    opening = {'gripper': 'tianji_rag100_050', 'open_pad_inner_x_m': list(RAG_PAD_X),
               'maximum_opening_m': RAG_PAD_X[1] - RAG_PAD_X[0]}
    if not len(local):
        raise ValueError('rag_contact_requires_current_target_surface')
    measured = {**opening, 'pad_band_points': len(faces), 'measurement_uncertainty_m': uncertainty_m,
                'projected_span_m': float(np.ptp(local[:, 0]))}
    if not len(faces):
        return {**measured, 'accepted': False, 'reason': 'rag_contact_slice_unobserved',
                'width_source': None, 'opening_margin_m': None, 'pad_span_m': None}
    lo, hi = float(faces.min()), float(faces.max())
    margin = min(lo - RAG_PAD_X[0], RAG_PAD_X[1] - hi)
    return {**measured, 'accepted': margin >= 0, 'reason': 'pad_span_fit' if margin >= 0 else 'rag_opening_exceeded',
            'width_source': 'pad_band', 'opening_margin_m': margin, 'pad_span_m': hi - lo}


def prepare_graspgen_candidates(candidates, *, target_surface, uncertainty_m, planning_settings=None):
    """Build both jaw rolls from each unmodified model prediction before arm selection."""
    if target_surface is None or not len(target_surface) or not uncertainty_m or uncertainty_m <= 0:
        raise ValueError('rag_contact_requires_current_target_surface')
    advance_m = PlanningSettings.model_validate(planning_settings or {}).rag_mount_advance_m
    prepared = []
    for candidate in candidates:
        front = rigid_matrix(candidate['T_world_tcp_before_insertion'])
        advance = advance_m * front[:3, 2]
        for roll, before in jaw_roll_variants(front):
            pose = before.copy()
            pose[:3, 3] += advance
            prepared.append({**candidate, 'index': 2 * candidate['index'] + roll // 180,
                             'graspgen_index': candidate['index'], 'roll_variant_deg': roll,
                             'T_world_tcp_before_insertion': before.tolist(), 'T_world_tcp': pose.tolist(),
                             'insertion_reference': 'aligned_mount', 'insertion_applied': bool(advance_m),
                             'insertion_m': advance_m, 'insertion_offset_world_m': advance.tolist(),
                             'execution_gripper': 'tianji_rag100_050'})
    return prepared, {
        'insertion_reference': 'aligned_mount', 'insertion_m': advance_m, 'rejected_candidates': [],
        'candidate_order': 'generator_order_then_roll', 'roll_variants_deg': [0, 180],
        'measurement_uncertainty_m': uncertainty_m, 'execution_gripper': 'tianji_rag100_050',
        'operation_order': ['convert_to_common_front_tcp', 'expand_local_z_roll_variants', 'advance_local_z'],
        'input_count': len(candidates), 'prepared_count': len(prepared)}


def screen_pad_opening(candidates, points, uncertainty_m):
    """Test the actual open pad limits in the chosen roll, including their small asymmetry."""
    accepted, rejected = [], []
    for candidate in candidates:
        contact = rag_contact_geometry(rigid_matrix(candidate['T_world_tcp']), points, uncertainty_m)
        if contact['accepted']:
            accepted.append({**candidate, 'rag_contact': contact})
        else:
            rejected.append({'index': candidate['index'], 'graspgen_index': candidate['graspgen_index'],
                             'roll_variant_deg': candidate['roll_variant_deg'], **contact})
    return accepted, rejected


@lru_cache(maxsize=2)
def open_finger_geometry(arm):
    """Static Link3/4 solids in the fully open finger-front frame, from the installed URDF."""
    import trimesh
    from scipy.spatial.transform import Rotation

    side = {'A': 'L', 'B': 'R'}[arm]
    root = PROJECT_ROOT / 'assets' / 'marvin_urdf'
    robot = ET.parse(root / 'marvin_with_grippers.urdf').getroot()
    driver = robot.find(f"joint[@name='grip{side}_finger_joint']/limit")
    names = [f'grip{side}_Link{i}_{pad}' for i in (3, 4) for pad in 'LR']
    mount = f'TCP_Link_{side}'
    links = link_poses(zero_configuration({arm: float(driver.get('lower'))}), [mount, *names])
    to_front = np.linalg.inv(front_tcp_pose(links[mount], arm))
    solids = {}
    for name in names:
        collision = robot.find(f"link[@name='{name}']/collision")
        shape = collision.find('geometry/mesh')
        mesh = trimesh.load(root / shape.get('filename'), force='mesh')
        mesh.apply_scale(np.fromstring(shape.get('scale', '1 1 1'), sep=' '))
        origin = collision.find('origin')
        offset = np.eye(4)
        if origin is not None:
            offset[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
            offset[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
        mesh.apply_transform(to_front @ links[name] @ offset)
        grid = mesh.voxelized(MEASUREMENT_RESERVE_M / 2).fill()
        # Enclose each open finger individually. The grid remains the exact contact test.
        centre = grid.bounds.mean(axis=0)
        radius = np.linalg.norm(grid.bounds[1] - centre) + grid.pitch[0]
        solids[name] = (grid, centre, radius)
    radius = max(np.linalg.norm(np.abs(grid.bounds).max(axis=0)) for grid, _, _ in solids.values())
    return solids, radius


def open_finger_dimensions():
    """Cover either fully open gripper before the grasp and arm are selected."""
    bounds = np.array([grid.bounds for arm in ('A', 'B') for grid, _, _ in open_finger_geometry(arm)[0].values()])
    spans = bounds[:, 1].max(axis=0) - bounds[:, 0].min(axis=0)
    return {'inner_gap_m': RAG_PAD_X[1] - RAG_PAD_X[0],
            'outer_span_m': float(spans[0]), 'width_m': float(spans[1]), 'length_m': float(spans[2])}


def measured_finger_obstacles(observation, target_id, arm, poses, *, endpoint_tolerance=0.):
    from scipy.spatial import cKDTree
    from ...perception.geometry.cameras import deproject_view

    _, radius = open_finger_geometry(arm)
    radius += endpoint_tolerance + GEOMETRY_PADDING_M
    centers = np.asarray(poses)[:, :3, 3]
    lower, upper = centers.min(axis=0) - radius, centers.max(axis=0) + radius
    obstacles = []

    def add(identifier, points):
        if points is None:
            return
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        nearby = points[np.all((points >= lower) & (points <= upper), axis=1)]
        if len(nearby):
            obstacles.append((identifier, nearby, cKDTree(nearby)))

    for item in observation['objects']:
        if item['id'] != target_id and item.get('kind') in ('object', 'bin'):
            add(item['id'], item.get('points_world_m', []))
    for camera, view in observation['views'].items():
        masks = view.get('instance_masks', {})
        if (target_id not in masks or view.get('robot_mask') is None
                or view.get('frame_id') != observation['observation_id']
                or view.get('robot_generation') != observation['generation']):
            continue
        unassigned = ~np.asarray(view['robot_mask'], dtype=bool)
        for mask in masks.values():
            unassigned &= ~np.asarray(mask, dtype=bool)
        add('unassigned_depth:' + camera, deproject_view(view, unassigned))
    return obstacles


def open_finger_contact(pose, arm, obstacles):
    """Check only the grasp endpoint against independently measured non-target surfaces."""
    solids, _ = open_finger_geometry(arm)
    origin, rotation = pose[:3, 3], pose[:3, :3]
    centres = np.array([centre for _, centre, _ in solids.values()]) @ rotation.T + origin
    radii = [radius for _, _, radius in solids.values()]
    for identifier, points, tree in obstacles:
        nearby = tree.query_ball_point(centres, radii, return_sorted=False)
        for (name, (grid, _, _)), near in zip(solids.items(), nearby):
            if not near:
                continue
            local = (points[near] - origin) @ rotation
            hits = np.flatnonzero(grid.is_filled(local))
            if hits.size:
                return {'link': name, 'obstacle_id': identifier, 'point_count': int(hits.size),
                        'point_world_m': points[near[hits[0]]].tolist(),
                        'voxel_size_m': float(grid.pitch[0])}
    return None
