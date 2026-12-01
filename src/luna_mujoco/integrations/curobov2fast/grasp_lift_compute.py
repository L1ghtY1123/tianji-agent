"""GPU carried-object checks through public cuRoboV2-Fast configuration/checker APIs.

The Tianji runtime owns the lock and the published world. Its SDK and original
robot YAML stay unchanged; a dedicated checker owns the extra fixed object link.
"""


import numpy as np

from .support_contact import SUPPORT_NAME


def collision_verdict(world_cost, self_cost, bound_cost, count):
    valid = np.ones(count, dtype=bool)
    for values in (world_cost, self_cost, bound_cost):
        values = np.asarray(values)
        if (
            values.ndim < 2
            or values.shape[:2] != (1, count)
            or values.size == 0
            or not np.isfinite(values).all()
            or np.any(values < 0)
        ):
            raise ValueError("collision costs must be finite nonnegative [1, samples, ...] values")
        valid &= np.all(values.reshape(count, -1) == 0, axis=1)
    return valid.tolist()


def spheres_inside_volume(spheres, bounds):
    centers = np.asarray(bounds.get("center_m"), dtype=np.float64)
    extent = np.asarray(bounds.get("extent_m"), dtype=np.float64)
    spheres = np.asarray(spheres)
    if (
        centers.shape != (3,)
        or extent.shape != (3,)
        or not np.isfinite(centers).all()
        or not np.isfinite(extent).all()
        or np.any(extent <= 0)
        or spheres.ndim != 4
        or spheres.shape[0] != 1
        or spheres.shape[-1] != 4
        or not np.isfinite(spheres).all()
        or np.any(spheres[..., 3] <= 0)
    ):
        raise ValueError("published ESDF bounds and carried spheres must be finite")
    distance = np.abs(spheres[0, ..., :3] - centers) + spheres[0, ..., 3, None]
    return np.all(distance <= extent / 2, axis=(1, 2)).tolist()


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


def world_collision_valid(
    checker, scene_checker, spheres, carried_indices, exemptions, *, to_numpy=_numpy
):
    """Query disjoint geometries, never subtract support from an aggregate cost."""
    count = spheres.shape[1]
    carried_set = {int(index) for index in carried_indices}
    robot_indices = [index for index in range(spheres.shape[2]) if index not in carried_set]
    zeros = np.zeros((1, count, 1))
    # Full world remains enabled for the original robot in every sample.
    robot_cost = to_numpy(checker.get_collision_distance(spheres[:, :, robot_indices, :])).copy()
    valid = np.asarray(collision_verdict(robot_cost, zeros, zeros, count))
    for exempt in (False, True):
        indices = [index for index, value in enumerate(exemptions) if value == exempt]
        if not indices:
            continue
        try:
            if exempt:
                scene_checker.enable_obstacle(SUPPORT_NAME, enable=False)
            cost = to_numpy(
                checker.get_collision_distance(
                    spheres[:, indices, :, :][:, :, sorted(carried_set), :]
                )
            ).copy()
            empty = np.zeros((1, len(indices), 1))
            valid[indices] &= collision_verdict(cost, empty, empty, len(indices))
        finally:
            if exempt:
                scene_checker.enable_obstacle(SUPPORT_NAME, enable=True)
    return valid.tolist()


