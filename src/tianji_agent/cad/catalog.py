"""Read asset identities, calibrated geometry and previews from the CAD catalog."""
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from ..paths import PROJECT_ROOT
from .paths import cad_resource_root

PORTABLE_CAD_ROOT = PROJECT_ROOT / 'assets/cad-library'


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _scoped_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError('cad_asset_path_invalid')
    return path


class CadCatalog:
    """Static asset geometry only; simulator poses and physics are never read."""

    def __init__(self, records, resource_root=PORTABLE_CAD_ROOT):
        self.resource_root = Path(resource_root).resolve()
        self.records = {}
        mesh_keys = set()
        for record in records:
            if (record.get('geometry') != 'rigid_reference' or not record.get('asset_id')
                    or record['asset_id'] in self.records or record.get('mesh_key') in mesh_keys):
                raise ValueError('cad_catalog_invalid')
            self.records[record['asset_id']] = deepcopy(record)
            mesh_keys.add(record['mesh_key'])

    @classmethod
    def from_file(cls, path=None):
        path = Path(path) if path else cad_resource_root() / 'cad_catalog.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        if data.get('version') != 1:
            raise ValueError('cad_catalog_version')
        return cls(data['assets'], resource_root=path.parent)

    def record(self, asset_id):
        if asset_id not in self.records:
            aliases = [key for key, row in self.records.items() if row.get('source_asset_id') == asset_id]
            if len(aliases) != 1:
                raise ValueError('cad_asset_unknown')
            asset_id = aliases[0]
        return deepcopy(self.records[asset_id])

    def geometry(self, mesh_key):
        records = [record for record in self.records.values() if record['mesh_key'] == mesh_key]
        if len(records) != 1:
            raise ValueError('cad_mesh_key_unknown')
        record = records[0]
        root = self.resource_root / 'cad'
        manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
        asset = manifest['assets'][mesh_key]
        source = asset['source']
        if (manifest['units'] != 'm' or source['units'] != 'mm'
                or source['sha256'] != record['source_sha256']
                or _hash(_scoped_path(self.resource_root.parent, source['library_path'])
                         if source.get('library_path') else _scoped_path(root, source['path'])) != record['source_sha256']):
            raise ValueError('cad_source_hash_or_units_mismatch')
        path = _scoped_path(root, asset['visual']['path'])
        if _hash(path) != asset['visual']['sha256']:
            raise ValueError('cad_mesh_hash_mismatch')
        mesh = trimesh.load(path, force='mesh', process=False)
        center = np.asarray(source['aabb_center_mm'], dtype=float) * .001
        source_bounds = np.asarray(source['bounds_mm'], dtype=float) * .001
        if (not isinstance(mesh, trimesh.Trimesh) or not np.isfinite(mesh.vertices).all()
                or not len(mesh.faces) or not np.allclose(mesh.bounds, source_bounds - center, atol=1e-6)):
            raise ValueError('cad_mesh_frame_mismatch')
        transform = np.eye(4)
        transform[:3, 3] = center
        return {'asset_id': record['asset_id'], 'vertices_m': np.asarray(mesh.vertices).copy(),
                'faces': np.asarray(mesh.faces).copy(), 'T_source_canonical_m': transform,
                'mesh_sha256': asset['visual']['sha256'], 'source_sha256': record['source_sha256'],
                'path': str(path)}

    def preview(self, record):
        # A configured but not yet rendered preview is explicitly absent.
        if not record.get('preview_sha256'):
            return None
        path = _scoped_path(self.resource_root, record['preview_path'])
        if _hash(path) != record['preview_sha256']:
            raise ValueError('cad_preview_hash_mismatch')
        with Image.open(path) as image:
            return np.asarray(image.convert('RGB')).copy()
