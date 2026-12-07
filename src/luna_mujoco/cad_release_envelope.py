"""Clearance of an opening finger envelope against the current registered receiving bin."""
from functools import lru_cache

import numpy as np

from .cad_grasps import CAD_FINGERTIP_METHOD, CAD_FINGERTIP_PROFILE, _sweep_geometry
from .geometry import rigid_matrix
from .support_geometry import current_bin_interior, registered_cad_bounds


@lru_cache(maxsize=16)
def _container_triangles(asset, mesh_key, mesh_digest, root):
    from .cad_perception import CadCatalog

    catalog = CadCatalog.from_file(root / 'cad_catalog.json')
    record = catalog.record(asset)
    mesh = catalog.geometry(mesh_key)
    if record['mesh_key'] != mesh_key or mesh['mesh_sha256'] != mesh_digest:
        raise ValueError('container mesh registration differs')
    return np.asarray(mesh['vertices_m'])[np.asarray(mesh['faces'])]


def container_fingertip_clearance(certificate, pose, destination, observation, bounds, margin):
    """Check the complete precomputed motion of both finger pads at one fixed release TCP."""
    if (certificate.get('method') != CAD_FINGERTIP_METHOD
            or certificate.get('gripper_profile_sha256') != CAD_FINGERTIP_PROFILE):
        raise ValueError('unbound release fingertip geometry')
    cad = destination.get('cad') or {}
    model = registered_cad_bounds(cad, destination['id'], observation)
    if (not model or destination.get('kind') != 'bin' or bounds.get('geometry_source') != 'registered_cad'
            or bounds.get('entity_id') != destination['id'] or not bounds.get('scene_token')
            or any(bounds.get(k) != observation[k] for k in ('generation', 'observation_id'))
            or bounds.get('geometry_observation_id') != cad['observation_id']
            or any(bounds.get(k) != cad.get(k) for k in ('asset_id', 'mesh_sha256', 'source_sha256'))
            or not np.allclose([bounds['minimum_world_m'], bounds['maximum_world_m']],
                               model['bounds_world_m'], atol=1e-6, rtol=0)
            or not np.isfinite(margin) or margin < 0.):
        raise ValueError('stale or unbound release container geometry')

    tcp = rigid_matrix(pose)
    fingers, _, pad = _sweep_geometry(certificate)
    world_z = np.einsum('ij,j->i', fingers, tcp[2, :3]) + tcp[2, 3]
    top = max(bounds['maximum_world_m'][2], model['bounds_world_m'][1][2])
    gap = float(world_z.min() - pad - top)
    if gap > margin:
        return {'accepted': True, 'clearance_m': gap, 'method': 'above_registered_container_bounds'}

    from .cad_paths import cad_resource_root
    from .placement import region_contains_xy

    interior = current_bin_interior(observation, destination)
    if interior is None:
        raise ValueError('current container interior is unobserved')
    world_from_floor, polygon, _ = interior
    local_tcp = (tcp[:3, 3] - world_from_floor[:3, 3]) @ world_from_floor[:3, :3]
    if not region_contains_xy(local_tcp[:2], polygon)[0]:
        return {'accepted': False, 'clearance_m': gap, 'method': 'outside_registered_container_interior'}

    mesh = _container_triangles(cad['asset_id'], cad['mesh_key'], cad['mesh_sha256'], cad_resource_root())
    world_from_object = rigid_matrix(cad['T_world_object'])
    object_from_tcp = np.linalg.solve(world_from_object, tcp)
    tip_object = fingers @ object_from_tcp[:3, :3].T + object_from_tcp[:3, 3]
    # A positive interval gap along any unit vector lower-bounds triangle-to-envelope distance.
    # Extend the envelope vertically to open air. A shape buried inside a solid wall cannot pass
    # by being disjoint from its boundary at the one release height.
    axes = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, -1, 0],
                     [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1],
                     [1, 1, 1], [1, -1, 1], [1, 1, -1], [1, -1, -1]], dtype=float)
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    span = max(0., top + margin + pad - float(world_z.min()))
    up = world_from_object[2, :3] * span
    points = np.einsum('ij,kj->ik', tip_object, axes)
    delta = axes @ up
    lower = points.min(axis=0) + np.minimum(delta, 0.) - pad
    upper = points.max(axis=0) + np.maximum(delta, 0.) + pad
    triangles = np.einsum('ijk,lk->ijl', mesh, axes)
    separation = np.maximum(triangles.min(axis=1) - upper, lower - triangles.max(axis=1))
    # Nonpositive bounds are inconclusive and safely reject an overlapping or ambiguous grasp.
    gap = float(separation.max(axis=1).min())
    return {'accepted': gap > margin, 'clearance_m': gap, 'method': 'registered_container_triangle_separation'}
