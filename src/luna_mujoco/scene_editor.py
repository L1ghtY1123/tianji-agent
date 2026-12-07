"""Luna-owned CAD selection for manual simulation setup, never task evidence."""
import hashlib
import json

import numpy as np
import trimesh

from .cad_perception import CadCatalog


SCENE_ONLY_PACKAGE = 'pink_wrapped'


def triangles(mesh):
    return {'vertices': mesh.vertices.tolist(), 'faces': mesh.faces.tolist()}


def package_resource(asset, root):
    """Use the original flat-bottom STL, including its side tab, only for physics and rendering."""
    source = asset['source']
    library = root.parent.parent if source.get('library_path') else root
    path = (library / (source.get('library_path') or source['path'])).resolve()
    if (source['units'] != 'mm' or not path.is_relative_to(library.resolve())
            or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != source['sha256']):
        raise ValueError('scene_package_source_hash_or_units_mismatch')
    mesh = trimesh.load(path, force='mesh', process=False)
    mesh.merge_vertices()
    mesh.vertices = (mesh.vertices - np.asarray(source['aabb_center_mm'])) * .001
    # Convexify each height band, including intersections where a triangle
    # crosses an entire band. The open source surface stays intact for RGBD.
    heights = np.linspace(*mesh.bounds[:, 2], 9)
    sections = [trimesh.intersections.mesh_plane(mesh, [0, 0, 1], [0, 0, z]).reshape(-1, 3)
                for z in heights]
    z = mesh.vertices[:, 2]
    parts = []
    for i, (low, high) in enumerate(zip(heights[:-1], heights[1:], strict=True)):
        points = np.vstack((mesh.vertices[(z >= low) & (z <= high)], sections[i], sections[i + 1]))
        parts.append(triangles(trimesh.convex.convex_hull(points)))
    return {'geometry': triangles(mesh), 'collision_parts': parts}


class SimulationSceneEditor:
    def __init__(self, gateway, *, catalog=None):
        self.gateway = gateway
        self._catalog = catalog

    @property
    def catalog(self):
        if self._catalog is None:
            self._catalog = CadCatalog.from_file()
        return self._catalog

    def assets(self):
        return [{'id': record['asset_id'], 'label': record.get('display_name', record.get('label', record['asset_id']))}
                for record in self.catalog.records.values()] + [
                    {'id': SCENE_ONLY_PACKAGE, 'label': '粉色包裹（仅仿真外形）'}]

    def import_mesh(self, asset_id):
        root = self.catalog.resource_root / 'cad'
        assets = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))['assets']
        if asset_id == SCENE_ONLY_PACKAGE:
            asset = assets[asset_id]
            resource = package_resource(asset, root)
            label, mass = asset['label'], asset['demo_mass_kg']
        else:
            record = self.catalog.record(asset_id)
            asset = assets[record['mesh_key']]
            geometry = self.catalog.geometry(record['mesh_key'])
            resource = self._cad_resource(geometry, asset, root)
            label, mass = record.get('display_name', record.get('label', asset_id)), .2
        identifier = self.gateway.register_mesh(resource)
        vertices = np.asarray(resource['geometry']['vertices'])
        colors = {'blue': [.05, .28, .8, 1.], 'black': [.03, .03, .03, 1.], 'pink': [.9, .3, .55, 1.]}
        return {'shape': 'mesh', 'asset_id': identifier, 'size_m': np.ptp(vertices, axis=0).tolist(),
                'color_rgba': colors.get(asset.get('default_color'), [.6, .6, .6, 1.]),
                'label': label, 'fixed': False, 'mass_kg': mass, 'gravity_enabled': True,
                'pose_wxyz': [.5, 0., .7, 1., 0., 0., 0.]}

    @staticmethod
    def _cad_resource(geometry, asset, root):
        parts = []
        for part in asset['collision']:
            path = (root / part['path']).resolve()
            if not path.is_relative_to(root.resolve()) or not path.is_file():
                raise ValueError('cad_collision_path_invalid')
            if hashlib.sha256(path.read_bytes()).hexdigest() != part['sha256']:
                raise ValueError('cad_collision_hash_mismatch')
            mesh = trimesh.load(path, force='mesh', process=False)
            parts.append(triangles(mesh))
        return {'geometry': {'vertices': geometry['vertices_m'].tolist(), 'faces': geometry['faces'].tolist()},
                'collision_parts': parts}
