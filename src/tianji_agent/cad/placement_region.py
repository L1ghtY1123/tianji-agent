"""Static container geometry in the CAD frame, independent of camera observations."""
from functools import lru_cache

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, QhullError


def _catalog_plane(spec):
    anchor = np.asarray(spec['point_canonical_m'], dtype=float)
    normal = np.asarray(spec['normal_canonical'], dtype=float)
    if (anchor.shape != (3,) or normal.shape != (3,) or not np.isfinite([anchor, normal]).all()
            or not np.isclose(np.linalg.norm(normal), 1., atol=1e-9, rtol=0)):
        raise ValueError('cad_catalog_support_plane_invalid')
    return anchor, normal


def _support_facet(geometry, anchor, normal, floor_from_object):
    """Find the convex catalog floor and express its boundary in the requested frame."""
    mesh = trimesh.Trimesh(vertices=geometry['vertices_m'], faces=geometry['faces'], process=True)
    candidates = []
    for index in np.flatnonzero(mesh.facets_normal @ normal > 1. - 1e-6):
        faces = mesh.facets[index]
        vertices = mesh.vertices[np.unique(mesh.faces[faces])]
        if np.max(np.abs((vertices - anchor) @ normal)) > 1e-6:
            continue
        xy = vertices @ floor_from_object[:2, :3].T + floor_from_object[:2, 3]
        try:
            hull = ConvexHull(xy)
        except QhullError:
            continue
        if (not np.isclose(hull.volume, mesh.facets_area[index], rtol=1e-5, atol=1e-9)
                or np.any(hull.equations[:, 2] > 1e-8)):
            continue
        candidates.append((hull.volume, xy[hull.vertices]))
    return max(candidates, key=lambda row: row[0])[1] if candidates else None


@lru_cache(maxsize=32)
def catalog_bin_interior(root, asset_id, mesh_key, mesh_sha256):
    """Static floor footprint and opening height in a CAD-local, floor-aligned frame."""
    from .catalog import CadCatalog

    catalog = CadCatalog.from_file(root / 'cad_catalog.json')
    record = catalog.record(asset_id)
    spec = record.get('placement_support') or {}
    if spec.get('kind') != 'interior_floor':
        return None
    if record['mesh_key'] != mesh_key or spec['mesh_sha256'] != mesh_sha256:
        raise ValueError('cad_interior_mesh_binding_mismatch')
    geometry = catalog.geometry(mesh_key)
    if geometry['mesh_sha256'] != mesh_sha256:
        raise ValueError('cad_interior_mesh_binding_mismatch')
    anchor, normal = _catalog_plane(spec)
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    tangent = axis - np.dot(axis, normal) * normal
    tangent /= np.linalg.norm(tangent)
    object_from_floor = np.eye(4)
    object_from_floor[:3, :3] = np.column_stack((tangent, np.cross(normal, tangent), normal))
    object_from_floor[:3, 3] = anchor
    facet = _support_facet(geometry, anchor, normal, np.linalg.inv(object_from_floor))
    if facet is None:
        return None
    rim = float(np.max((geometry['vertices_m'] - anchor) @ normal))
    if not np.isfinite(rim) or rim <= 0:
        raise ValueError('invalid_box_height')
    return object_from_floor, facet, rim
