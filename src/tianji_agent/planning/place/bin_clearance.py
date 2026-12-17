"""Minimum vertical shift to clear RGBD surfaces near the selected bin at release."""
import numpy as np
from scipy.spatial import cKDTree

from ...perception.geometry.cameras import deproject_view


class BinDepthClearance:
    def __init__(self, observation, zone, rim, reach):
        view = observation['views']['3']
        if view['frame_id'] != observation['observation_id'] or view['robot_generation'] != observation['generation']:
            raise ValueError('placement_support_observation_changed')
        points = deproject_view(view, ~np.asarray(view['robot_mask'], bool))
        polygon = np.asarray(zone['polygon_world_xy_m'])
        within = ((points[:, :2] >= polygon.min(0)-reach) & (points[:, :2] <= polygon.max(0)+reach)).all(axis=1)
        self.points = points[within & (points[:, 2] <= rim + reach)]
        self.tree = cKDTree(self.points[:, :2])
        self.highest_z = float(np.max(self.points[:, 2], initial=-np.inf))

    def shift_to_clear(self, centers, radii, margin, *, minimum=0.):
        """Height where each enlarged sphere first clears the measured surface from above."""
        clearance = radii + margin
        # Even a depth point directly below a sphere cannot require more than this bound.
        possible = self.highest_z + clearance - centers[:, 2] > minimum
        centers, clearance = centers[possible], clearance[possible]
        groups = self.tree.query_ball_point(centers[:, :2], clearance, return_sorted=False)
        shift = minimum
        for center, radius, indices in zip(centers, clearance, groups):
            if len(indices):
                points = self.points[indices]
                delta = points[:, :2] - center[:2]
                vertical = np.sqrt(np.maximum(0., radius**2 - np.einsum('ij,ij->i', delta, delta)))
                shift = max(shift, float(np.max(points[:, 2] + vertical - center[2])))
        return shift

