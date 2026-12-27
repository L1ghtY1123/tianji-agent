"""Own-model collision spheres evaluated from explicit joint configurations."""
from ..paths import PROJECT_ROOT
import xml.etree.ElementTree as ET
from functools import lru_cache

import numpy as np
import yaml

from .gripper_geometry import configure_gripper_feedback
from .kinematics import link_poses


def configuration_spheres(query, configuration):
    """Own calibrated robot collision spheres; no scene assets or simulator state."""
    if not isinstance(configuration, dict):
        raise TypeError('robot_configuration_requires_complete_robot_configuration')
    arms = set(configuration.get('joints_deg', {}))
    partial = configuration.get('scope') == 'specified_arms'
    if (not configuration.get('id') or not arms or not arms <= {'A', 'B'}
            or (not partial and arms != {'A', 'B'})
            or set(configuration.get('gripper_positions_rad', {})) != arms):
        raise ValueError('robot_configuration_requires_complete_robot_configuration')
    # Unspecified chains only initialize FK; their dependent bodies are removed
    # below and never become predicted robot occupancy or a motion certificate.
    joints = np.asarray([configuration['joints_deg'].get(arm, [0.] * 7) for arm in ('A', 'B')], float)
    grippers = np.asarray([configuration['gripper_positions_rad'].get(arm, 0.) for arm in ('A', 'B')], float)
    if (joints.shape != (2, 7) or grippers.shape != (2,)
            or not np.isfinite(joints).all() or not np.isfinite(grippers).all()):
        raise ValueError('robot_configuration_requires_finite_robot_configuration')
    spheres, links = _configuration_spheres(query, tuple(joints.reshape(-1)), tuple(grippers), tuple(sorted(arms)))
    return np.asarray(spheres), links


@lru_cache(maxsize=16)
def _configuration_spheres(query, joints_deg, grippers_rad, required_arms):
    root = PROJECT_ROOT
    urdf = root / 'assets/marvin_urdf/marvin_with_grippers.urdf'
    config = yaml.safe_load((root / 'config/robot/collision.yml').read_text(encoding='utf-8'))
    config = configure_gripper_feedback(config, dict(zip(('A', 'B'), grippers_rad)), urdf)
    kin = config['robot_cfg']['kinematics']
    arms = {arm: {'joints_rad': np.deg2rad(joints_deg[i * 7:(i + 1) * 7]).tolist(),
                  'gripper_position_rad': grippers_rad[i]} for i, arm in enumerate(('A', 'B'))}
    poses = link_poses(query, arms, kin['collision_link_names'])
    parents = {joint.find('child').get('link'): (joint.find('parent').get('link'), joint.get('name'))
               for joint in ET.parse(urdf).getroot().findall('joint')}
    excluded_joints = {'Joint1_L' if arm == 'A' else 'Joint1_R' for arm in ('A', 'B') if arm not in required_arms}
    spheres, links = [], []
    for link in kin['collision_link_names']:
        ancestor = link
        excluded = False
        while ancestor in parents:
            ancestor, joint = parents[ancestor]
            if joint in excluded_joints:
                excluded = True
                break
        if excluded:
            continue
        rotation = poses[link][:3, :3]
        for sphere in kin['collision_spheres'][link]:
            center = poses[link][:3, 3] + rotation @ np.asarray(sphere['center'])
            buffer = kin['collision_sphere_buffer']
            if isinstance(buffer, dict):
                buffer = buffer.get(link, 0.)
            radius = float(sphere['radius']) + buffer
            if radius > 0:
                spheres.append((*center.tolist(), radius))
                links.append(link)
    return tuple(spheres), tuple(links)


def grasp_obstruction(query, arms, arm, candidates, peer_goal, clearance):
    """Diagnose endpoint interference only. A return still needs a full collision-checked path."""
    from scipy.spatial.distance import cdist
    from .kinematics import robot_tcp

    peer = 'B' if arm == 'A' else 'A'
    side, other = ('L', 'R') if arm == 'A' else ('R', 'L')
    joints = {a: np.rad2deg(arms[a]['joints_rad']).tolist() for a in ('A', 'B')}
    opened = {a: {'joints_rad': arms[a]['joints_rad'], 'gripper_position_rad': 0.} for a in joints}
    model = {'id': 'grasp_obstruction', 'gripper_positions_rad': dict.fromkeys(joints, 0.)}
    current, links = configuration_spheres(query, {**model, 'joints_deg': joints})
    projected, _ = configuration_spheres(query,
        {**model, 'joints_deg': {**joints, peer: np.rad2deg(peer_goal).tolist()}})

    def hand(link, suffix):
        return (link == 'TCP_Link_' + suffix or link.startswith('grip' + suffix + '_')
                and '_Link3_' not in link and '_Link4_' not in link)

    tool = current[[hand(link, side) for link in links]]
    peer_links = [i for i, link in enumerate(links) if hand(link, other) or
                  link.startswith('Link') and link.endswith('_' + other)]
    tcp = robot_tcp(query, opened, arm)
    local = (tool[:, :3] - tcp[:3, 3]) @ tcp[:3, :3]
    radii = tool[:, 3, None] + current[peer_links, 3]
    clear = []
    for item in candidates:
        pose = np.asarray(item['T_world_tcp'])
        world = local @ pose[:3, :3].T + pose[:3, 3]
        gaps = cdist(world, current[peer_links, :3]) - radii
        if gaps.min() >= 0:
            return None  # The peer does not explain failure of the whole pool.
        after = (cdist(world, projected[peer_links, :3]) - radii).min()
        if after >= clearance:
            link = peer_links[np.unravel_index(gaps.argmin(), gaps.shape)[1]]
            clear.append({'candidate_index': item['index'], 'link': links[link],
                          'gap_m': float(gaps.min()), 'projected_gap_m': float(after)})
    if clear:
        return {'blocking_arm': peer, 'stationary_arm': arm, 'blocked_count': len(candidates),
                'cleared_endpoints': clear, 'stationary_joints_rad': list(arms[arm]['joints_rad'])}
