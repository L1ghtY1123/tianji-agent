"""Measured/hypothetical robot geometry through the pinned cuRoboV2-Fast service."""
import base64
import io
import os
from functools import lru_cache

import httpx
import numpy as np
from PIL import Image


def encode_png(pixels):
    output = io.BytesIO()
    Image.fromarray(np.asarray(pixels)).save(output, format='PNG')
    return base64.b64encode(output.getvalue()).decode('ascii')


def validate_calibration(intrinsics, camera_pose):
    K, T = np.asarray(intrinsics, dtype=float), np.asarray(camera_pose, dtype=float)
    if (K.shape != (3, 3) or T.shape != (4, 4) or not np.isfinite(K).all() or not np.isfinite(T).all()
            or K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(K[2], [0., 0., 1.])
            or not np.allclose(T[3], [0., 0., 0., 1.])
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(T[:3, :3]), 1., atol=1e-5)):
        raise ValueError('invalid_segmentation_calibration')
    return K, T


class RobotGeometryClient:
    def __init__(self, url=None, *, request=None):
        self.url = (url or os.environ.get('LUNA_CUROBOV2FAST_URL', 'http://127.0.0.1:8310')).rstrip('/')
        self.request = request
        self.client = httpx.Client(timeout=60., trust_env=False) if request is None else None

    def query(self, arms, *, links=None, spheres=False, views=None):
        payload = {
            'joint_positions_deg': {arm: np.rad2deg(arms[arm]['joints_rad']).tolist() for arm in ('A', 'B')},
            'gripper_positions_rad': {arm: float(arms[arm]['gripper_position_rad']) for arm in ('A', 'B')},
            'links': links, 'spheres': spheres,
        }
        if views is not None:
            payload['views'] = {name: {
                'depth_png_b64': encode_png(np.where(view['valid_depth'],
                    np.clip(np.rint(view['depth_m'] * 1000), 0, 65535), 0).astype(np.uint16)),
                'intrinsics': [[view['intrinsics']['fx'], 0., view['intrinsics']['cx']],
                               [0., view['intrinsics']['fy'], view['intrinsics']['cy']], [0., 0., 1.]],
                'T_world_camera': np.asarray(view['T_world_camera']).tolist(),
                'joint_positions_deg': {arm: np.rad2deg(view['arms'][arm]['joints_rad']).tolist() for arm in ('A', 'B')},
                'gripper_positions_rad': {arm: float(view['arms'][arm]['gripper_position_rad']) for arm in ('A', 'B')},
                'sequence': view['sequence'],
            } for name, view in views.items()}
        if self.request is None:
            response = self.client.post(self.url + '/tools/robot_geometry', json=payload)
            response.raise_for_status()
            result = response.json()
        else:
            result = self.request('/tools/robot_geometry', payload)
        if result.get('ok') is not True or result.get('source') != 'curobov2fast_v2_fast_0.9.0':
            raise ValueError('curobov2fast_robot_geometry_unavailable')
        if views is not None:
            for name, view in views.items():
                item = result['views'][name]
                if item['sequence'] != view['sequence']:
                    raise ValueError('robot_mask_capture_mismatch')
                with Image.open(io.BytesIO(base64.b64decode(item['robot_mask_png_b64'], validate=True))) as image:
                    mask = np.asarray(image).astype(bool)
                if mask.shape != view['depth_m'].shape:
                    raise ValueError('robot_mask_resolution_mismatch')
                item['robot_mask'] = mask
        return result


@lru_cache(maxsize=1)
def robot_geometry_client():
    return RobotGeometryClient()


