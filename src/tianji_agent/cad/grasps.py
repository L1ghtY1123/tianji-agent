"""Read indexed Tianji CAD grasps without inference or scene-dependent filtering."""
from ..paths import PROJECT_ROOT
import hashlib
import io
import os
from functools import lru_cache
import json
import re
from copy import deepcopy
from pathlib import Path, PureWindowsPath

import numpy as np
from scipy.spatial.transform import Rotation

from ..robot.frames import jaw_roll_variants, rigid_matrix
from ..robot.gripper_geometry import MIN_CAD_ENGAGEMENT_M, MIN_CAD_INSERTION_M, PAD_SAMPLE_M, RAG_PAD_HALF_Y


class CadGraspError(ValueError):
    def __init__(self, code, message=""):
        self.code = code
        super().__init__(code + (": " + message if message else ""))


def _require(condition, code="cad_grasp_invalid_contract"):
    if not condition:
        raise CadGraspError(code)


def _sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


CAD_FINGERTIP_METHOD = 'rag100_cad_support_sweep_v1'
# The offline profile binds the RAG100 visual meshes, driver URDF and calibrated 185 mm front TCP.
CAD_FINGERTIP_PROFILE = '5f4f9d6e59fed5abe94e3d30de7c54d15ac8775ece44b88d19493e996baadc59'
INVALID_CERTIFICATE = 'cad_grasp_fingertip_certificate_invalid'


# A plan or audit record only needs the digest; the verified geometry is shared by the entire pool.
_geometry_locations = {}


@lru_cache(maxsize=16)
def _read_sweep_geometry(directory, digest):
    _require(_sha256(digest), INVALID_CERTIFICATE)
    path = directory / 'grasps/sweep_geometry' / (digest + '.npz')
    try:
        data = path.read_bytes()
        _require(hashlib.sha256(data).hexdigest() == digest, INVALID_CERTIFICATE)
        with np.load(io.BytesIO(data), allow_pickle=False) as bundle:
            fingers, workpiece = (bundle[key] for key in ('fingertips_tcp_m', 'workpiece_source_m'))
            pad = float(bundle['interpolation_bound_m'])
            cad, profile = (str(bundle[key]) for key in ('cad_sha256', 'gripper_profile_sha256'))
        _require(all(v.ndim == 2 and v.shape[1] == 3 and len(v) >= 4 and np.isfinite(v).all()
                     for v in (fingers, workpiece)) and np.isfinite(pad) and pad >= 0., INVALID_CERTIFICATE)
        return fingers, workpiece, pad, cad, profile
    except (OSError, ValueError, KeyError) as error:
        raise CadGraspError(INVALID_CERTIFICATE) from error


def _sweep_geometry(cert):
    digest = cert['support_geometry_sha256']
    root = _geometry_locations.get(digest)
    if root is None:
        root = Path(os.environ.get('LUNA_CAD_ROOT', PROJECT_ROOT.parent / 'CAD'))
    fingers, workpiece, pad, cad, profile = _read_sweep_geometry(root, digest)
    _require(cad == cert['cad_sha256'] and profile == CAD_FINGERTIP_PROFILE, INVALID_CERTIFICATE)
    return fingers, workpiece, pad


def fingertip_plane_clearance(certificate, world_tcp, normal, offset):
    """Signed lower bound of the full physical finger stroke above a measured world plane."""
    if certificate.get('method') != CAD_FINGERTIP_METHOD or certificate.get('gripper_profile_sha256') != CAD_FINGERTIP_PROFILE:
        raise CadGraspError(INVALID_CERTIFICATE)
    pose = rigid_matrix(world_tcp)
    normal = np.asarray(normal, dtype=float)
    length = np.linalg.norm(normal)
    _require(normal.shape == (3,) and np.isfinite(length) and length > 1e-12 and np.isfinite(offset), INVALID_CERTIFICATE)
    direction = normal / length
    fingers, _, pad = _sweep_geometry(certificate)
    return float(np.einsum('ij,j->i', fingers, pose[:3, :3].T @ direction).min() - pad
                 + pose[:3, 3] @ direction + offset / length)


def certified_support_clearance(certificate, nominal_world_tcp, actual_world_tcp, world_from_source,
                                plane_normal_world, plane_offset_m):
    """Lower-bound the physical fingertip sweep in metres for n.world_point + offset = 0."""
    try:
        c = certificate
        _require(c['method'] == CAD_FINGERTIP_METHOD and c['gripper_profile_sha256'] == CAD_FINGERTIP_PROFILE
                 and _sha256(c['cad_sha256']), INVALID_CERTIFICATE)
        nominal, actual = rigid_matrix(nominal_world_tcp), rigid_matrix(actual_world_tcp)
        source = np.asarray(world_from_source)
        normal = np.asarray(plane_normal_world, dtype=float)
        length = np.linalg.norm(normal)
        _require(normal.shape == (3,) and np.isfinite(length) and length > 1e-12
                 and np.isfinite(plane_offset_m), INVALID_CERTIFICATE)
        normal = normal / length
        nominal_local = np.linalg.solve(source, nominal)
        quat = np.asarray(c['source_tcp_quaternion_xyzw'], dtype=float)
        pos = np.asarray(c['source_tcp_position_m'], dtype=float)
        _require(quat.shape == (4,) and np.isclose(quat @ quat, 1., atol=1e-6, rtol=0)
                 and pos.shape == (3,) and np.allclose(nominal_local[:3, 3], pos, atol=1e-6, rtol=0),
                 INVALID_CERTIFICATE)
        base = Rotation.from_quat(quat).as_matrix()
        _require(any(np.allclose(nominal_local[:3, :3], R, atol=1e-5, rtol=0)
                     for R in (base, base * [-1, -1, 1])), INVALID_CERTIFICATE)
        faces = c['support_faces']
        normals = np.asarray([row['normal_cad_xyz'] for row in faces], dtype=float)
        _require(len(faces) > 0 and len({row['face_id'] for row in faces}) == len(faces)
                 and normals.shape == (len(faces), 3)
                 and np.allclose(np.linalg.norm(normals, axis=1), 1., atol=1e-8, rtol=0), INVALID_CERTIFICATE)
        world_normals = normals @ source[:3, :3].T
        index = int(np.argmax(world_normals @ normal))
        face = faces[index]
        projection = float(face['min_tip_from_tcp_m'])
        radius = float(c['sweep_radius_m'])
        gap = float(face['clearance_m'])
        axial = float(c['clearance_m'])
        _require(np.isfinite([projection, radius, gap, axial]).all() and radius > 0
                 and abs(projection) <= radius + 1e-7 and axial >= 0 and type(face['accepted']) is bool
                 and face['accepted'] == (gap >= 0)
                 and np.isclose(gap, pos @ normals[index] + projection - float(face['object_plane_offset_m']),
                                atol=1e-8, rtol=0), INVALID_CERTIFICATE)
        # Project the complete, offline-built continuous-motion envelope in the measured direction.
        # einsum avoids multi-threaded BLAS dispatch for this short matrix-vector reduction.
        fingers, workpiece, pad = _sweep_geometry(c)
        actual_normal = actual[:3, :3].T @ normal
        cad_normal = source[:3, :3].T @ normal
        tip_min = float(np.einsum('ij,j->i', fingers, actual_normal).min() - pad)
        surface_min = float(np.einsum('ij,j->i', workpiece, cad_normal).min())
        lowest_tip_world = normal @ actual[:3, 3] + tip_min
        table_gap = float(lowest_tip_world + plane_offset_m / length)
        cad_gap = float(lowest_tip_world - (normal @ source[:3, 3] + surface_min))
        gap_lower = min(table_gap, cad_gap)
        return {'accepted': gap_lower >= 0., 'clearance_m': gap_lower, 'face_id': face['face_id'],
                'measured_plane_clearance_m': table_gap, 'cad_support_clearance_m': cad_gap,
                'normal_error_deg': float(np.rad2deg(np.arccos(np.clip(world_normals[index] @ normal, -1., 1.))))}
    except (KeyError, TypeError, ValueError, IndexError, np.linalg.LinAlgError) as error:
        raise CadGraspError(INVALID_CERTIFICATE) from error


class CadGraspLibrary:
    """Project-side reader; the asset repository and its reader remain read-only.

    The caller binds asset_id/source_sha256 to the identified model and supplies
    its current original-CAD pose in metres. Freshness and objects identity
    belong to the caller; a rigid matrix alone cannot establish either fact.
    """

    def __init__(self, cad_root):
        self.root = Path(cad_root).resolve()

    def _path(self, parent, value):
        _require(isinstance(value, str) and bool(value), "cad_grasp_invalid_path")
        windows = PureWindowsPath(value)
        _require(not windows.drive and not windows.root and not Path(value).is_absolute(),
                 "cad_grasp_invalid_path")
        path = (parent / value).resolve()
        _require(path.is_relative_to(self.root), "cad_grasp_invalid_path")
        return path

    @staticmethod
    def _read(path, expected_hash=None):
        try:
            contents = path.read_bytes()
        except OSError as error:
            raise CadGraspError("cad_grasp_library_unavailable", str(path)) from error
        if expected_hash is not None:
            _require(_sha256(expected_hash) and hashlib.sha256(contents).hexdigest() == expected_hash,
                     "cad_grasp_hash_mismatch")
        return contents

    def _json(self, path, expected_hash=None):
        result = json.loads(self._read(path, expected_hash))
        _require(isinstance(result, dict))
        return result

    def _load(self, asset_id, source_sha256):
        catalog_path = self._path(self.root, "grasps/index.json")
        catalog = self._json(catalog_path)
        _require(catalog["schema_version"] == 1 and isinstance(catalog["libraries"], list))
        matches = [item for item in catalog["libraries"]
                   if item["asset_id"] == asset_id and item["gripper_profile"] == "tianji"]
        _require(bool(matches), "cad_grasp_library_unavailable")
        _require(len(matches) == 1)
        index_path = self._path(catalog_path.parent, matches[0]["path"])
        index = self._json(index_path)
        _require(index["schema_version"] == 2 and index["asset_id"] == asset_id
                 and index["gripper_profile"] == "tianji"
                 and isinstance(index["library_id"], str) and bool(index["library_id"]))

        cad_path = self._path(self.root, "cad/index.json")
        cad_catalog = self._json(cad_path)
        _require(cad_catalog["schema_version"] == 1 and isinstance(cad_catalog["assets"], list))
        sources = [item["source"] for item in cad_catalog["assets"] if item["asset_id"] == asset_id]
        _require(len(sources) == 1, "cad_grasp_source_mismatch")
        source = sources[0]
        bound_source = index["cad_source"]
        _require(source["sha256"] == bound_source["sha256"] == source_sha256
                 and source["units"] == bound_source["units"] and source["units"] in ("mm", "m"),
                 "cad_grasp_source_mismatch")
        source_path = self._path(cad_path.parent, source["path"])
        _require(source_path == self._path(index_path.parent, bound_source["path"]),
                 "cad_grasp_source_mismatch")
        self._read(source_path, source_sha256)

        contract = index["grasps"]
        _require(_sha256(contract["sha256"]), "cad_grasp_hash_mismatch")
        _require(contract["reference_frame"] == "original_CAD" and contract["position_unit"] == "m"
                 and contract["quaternion_order"] == "xyzw"
                 and contract["eef_frame"] == "gripper_front"
                 and index["runtime_candidate_policy"]["prefilter_by_valid_table_placements"] is False)
        poses = self._json(self._path(index_path.parent, contract["path"]), contract["sha256"])
        _require(poses["schema"] == "cad_grasps_v2" and poses["eef_frame"] == "gripper_front"
                 and poses["gripper_profile"] == "tianji" and poses["cad_sha256"] == source_sha256
                 and poses["runtime_candidate_policy"]["prefilter_by_valid_table_placements"] is False)
        rows = poses["grasps"]
        count = contract["base_count"]
        _require(type(count) is int and count > 0 and isinstance(rows, list)
                 and len(rows) == poses["base_count"] == count
                 and contract["expanded_candidate_count"] == poses["expanded_candidate_count"] == 2 * count)
        _require(len({row["grasp_id"] for row in rows}) == count)
        check = poses.get('offline_fingertip_check')
        _require(index.get('offline_fingertip_check') == check, INVALID_CERTIFICATE)
        if check is not None:
            _require(check.get('method') == CAD_FINGERTIP_METHOD
                     and check.get('gripper_profile_sha256') == CAD_FINGERTIP_PROFILE
                     and check.get('cad_sha256') == source_sha256, INVALID_CERTIFICATE)
            digest = index.get('support_geometry_sha256')
            _, _, _, mesh_sha, profile_sha = _read_sweep_geometry(self.root, digest)
            _require(mesh_sha == source_sha256 and profile_sha == CAD_FINGERTIP_PROFILE, INVALID_CERTIFICATE)
            _geometry_locations[digest] = self.root
            indices = [row.get('source_library_index') for row in rows]
            _require(all(type(i) is int and 0 <= i < check['source_base_count'] for i in indices)
                     and indices == sorted(set(indices)), INVALID_CERTIFICATE)
            for row in rows:
                c = row.get('cad_fingertip_check', {})
                c['support_geometry_sha256'] = digest
                for roll in ('pad_contact', 'flipped_pad_contact'):
                    contact = c.get(roll, {})
                    _require(contact.get('accepted') is True and contact.get('tip_inside') is True
                             and contact.get('tip_checked_width_m') == 2 * RAG_PAD_HALF_Y
                             and contact.get('tip_sample_step_m') == PAD_SAMPLE_M
                             and contact.get('insertion_m', 0.) > MIN_CAD_INSERTION_M
                             and contact.get('engagement_m', 0.) >= MIN_CAD_ENGAGEMENT_M, INVALID_CERTIFICATE)
                _require(all(c.get(k) == check[k] for k in ('method', 'cad_sha256', 'gripper_profile_sha256', 'tip_max_z_m'))
                         and c.get('base_grasp_id') == row['grasp_id']
                         and c.get('source_tcp_position_m') == row['eef_position_m']
                         and c.get('source_tcp_quaternion_xyzw') == row['eef_quaternion_xyzw']
                         and np.isfinite(c['clearance_m']) and c['clearance_m'] >= 0
                         and np.isfinite(c['nominal_support_clearance_m']) and c['nominal_support_clearance_m'] >= 0,
                         INVALID_CERTIFICATE)
        else:
            _require(all('cad_fingertip_check' not in row and 'source_library_index' not in row for row in rows),
                     INVALID_CERTIFICATE)
        return index, rows

    @staticmethod
    def _source_pose(row):
        position = np.asarray(row["eef_position_m"], dtype=float)
        quaternion = np.asarray(row["eef_quaternion_xyzw"], dtype=float)
        _require(position.shape == (3,) and np.isfinite(position).all()
                 and quaternion.shape == (4,) and np.isfinite(quaternion).all()
                 and np.isclose(quaternion @ quaternion, 1., atol=1e-6, rtol=0))
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(quaternion, scalar_first=False).as_matrix()
        pose[:3, 3] = position
        return pose

    def generate(self, *, asset_id, source_sha256, T_world_source, source_asset_id=None):
        """Expand the CAD-local jaw rolls in library order and register each front TCP in world."""
        _require(isinstance(asset_id, str) and bool(asset_id) and _sha256(source_sha256),
                 "cad_grasp_source_mismatch")
        world_pose = np.asarray(T_world_source)
        try:
            index, rows = self._load(source_asset_id or asset_id, source_sha256)
            candidates = []
            for release_index, row in enumerate(rows):
                source_index = row.get("source_library_index", release_index)
                base_id = row["grasp_id"]
                _require("arm" not in row and row["eef_frame"] == "gripper_front"
                         and isinstance(base_id, str) and bool(base_id)
                         and row["reference_frame"] == "original_CAD" and row["position_unit"] == "m"
                         and type(row["source_score"]) in (int, float) and np.isfinite(row["source_score"]))
                base_pose = self._source_pose(row)
                for roll, pose in jaw_roll_variants(base_pose):
                    variant = deepcopy(row)
                    if roll == 180:
                        x, y, z, w = row["eef_quaternion_xyzw"]
                        variant["eef_quaternion_xyzw"] = [y, -x, w, -z]
                    candidates.append({**variant, "grasp_id": f"{base_id}_R{roll:03}",
                        "base_grasp_id": base_id, "roll_variant_deg": roll, "runtime_validation_required": True,
                        "index": 2 * source_index + roll // 180, "source_batch": 1, "source_index": source_index,
                        "score": float(row["source_score"]), "source": "cad_offline_library",
                        "T_source_front": pose.tolist(), "T_world_tcp": (world_pose @ pose).tolist()})
        except CadGraspError:
            raise
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise CadGraspError("cad_grasp_invalid_contract") from error
        return {"source": "cad_offline_library", "asset_id": asset_id,
                "source_asset_id": source_asset_id or asset_id,
                "source_sha256": source_sha256, "source_unit": index["cad_source"]["units"],
                "library_id": index["library_id"], "library_sha256": index["grasps"]["sha256"],
                "reference_frame": "original_CAD", "position_unit": "m", "quaternion_order": "xyzw",
                "tcp_frame": "gripper_front", "T_world_source": world_pose.tolist(),
                "candidate_count": len(candidates), "candidates": candidates}
