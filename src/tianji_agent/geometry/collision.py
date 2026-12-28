"""Pure geometry checks shared by collision publication and payload attachment."""
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from ..robot.frames import rigid_matrix


def box_corners(pose, size):
    transform = rigid_matrix(pose)
    dimensions = np.asarray(size, dtype=float)
    if dimensions.shape != (3,) or not np.isfinite(dimensions).all() or np.any(dimensions <= 0):
        raise ValueError("object_extent_requires_three_positive_dimensions")
    local = np.asarray(list(product((-.5, .5), repeat=3))) * dimensions
    return local @ transform[:3, :3].T + transform[:3, 3]


def matches_geometry(layer, reference):
    """Check the published primitive itself, including retained obstacle poses."""
    if any(layer.get(k) != reference[k] for k in ('observation_id', 'generation', 'camera_id', 'capture_time_s')):
        return False
    pose = np.asarray(layer.get('pose_wxyz'), dtype=float)
    if (pose.shape != (7,) or not np.isfinite(pose).all()
            or not np.isclose(np.linalg.norm(pose[3:]), 1., rtol=0, atol=1e-6)):
        return False
    axes = Rotation.from_quat(pose[3:], scalar_first=True).as_matrix()
    cad = reference.get('cad')
    if cad:
        if (layer.get('kind') != 'mesh' or layer.get('geometry_source') != 'registered_cad'
                or any(layer.get(k) != cad[k] for k in ('asset_id', 'source_sha256', 'mesh_sha256'))):
            return False
        expected = cad['T_world_object']
    else:
        dims = np.asarray(layer.get('dims_m'), dtype=float)
        if layer.get('kind') != 'cuboid' or dims.shape != (3,) or not np.isfinite(dims).all() or np.any(dims <= 0):
            return False
        if 'table' in reference:
            # The service aligns the fitted footprint to the measured plane.
            table = reference['table']
            normal = np.asarray(table['normal'])
            center = pose[:3] + axes[:, 2] * dims[2] / 2
            model = table['model']
            edges = np.diag(model['dims'][:2])
            tangents = np.column_stack((edges, -(edges @ normal[:2]) / normal[2]))
            extent = np.abs(tangents @ axes[:, :2]).sum(axis=0)
            return (np.allclose(axes[:, 2], normal, rtol=0, atol=1e-6)
                    and np.allclose(center[:2], model['pose'][:2], rtol=0, atol=1e-6)
                    and abs(center @ normal + table['plane_offset_m']) <= 1e-6
                    and np.allclose(dims, [*extent, model['dims'][2]], rtol=0, atol=1e-6))
        box = reference['obb']
        if (layer.get('geometry_source') != box['source'] or layer.get('camera_ids') != box['camera_ids']
                or not np.allclose(dims, box['dimensions_m'], rtol=0, atol=1e-6)):
            return False
        if box['source'] == 'container_occupancy' and (
                layer.get('object_pose_measured') is not False
                or any(layer.get(k) != box[k] for k in ('container_id', 'entry_receipt_id', 'release_binding_id'))):
            return False
        expected = box['T_world_obb']
    return np.allclose(np.column_stack((axes, pose[:3])), np.asarray(expected)[:3], rtol=0, atol=1e-6)


def require_published_obb(scene, box):
    """Verify the collision layer associated with this measured box before reuse."""
    bounds = scene.get('collision_layer_bounds') or {}
    identifier = box['instance_id']
    layer = (bounds.get('layers') or {}).get('semantic_instance::' + identifier) or {}
    corners = box_corners(box['T_world_obb'], box['dimensions_m'])
    if (not scene.get('scene_token') or bounds.get('scene_token') != scene['scene_token']
            or any(scene.get(k) != box[k] or bounds.get(k) != box[k] or layer.get(k) != box[k]
                   for k in ('observation_id', 'generation'))
            or layer.get('instance_id') != identifier or layer.get('enabled') is not True
            or layer.get('kind') != 'cuboid' or layer.get('source') != 'published_cuboid_bounds'
            or layer.get('geometry_source') != box['source'] or layer.get('camera_ids') != box['camera_ids']):
        raise ValueError('object_obb_layer_unavailable:' + identifier)
    for key, edge in (('minimum_world_m', corners.min(0)), ('maximum_world_m', corners.max(0))):
        published = np.asarray(layer.get(key), dtype=float)
        if published.shape != (3,) or not np.allclose(published, edge, rtol=0, atol=1e-6):
            raise ValueError('object_obb_layer_unavailable:' + identifier)
