"""Application-owned immutable observation data and completeness errors."""
import copy
import math
import numpy as np

from .errors import BaseFeedbackError, BaseTimeout

WRIST_CAMERAS = {'A': '2', 'B': '1'}
CAMERA_ROLES = {"1": "right_wrist", "2": "left_wrist", "3": "head"}


def verified_timestamp_group(sync, readiness):
    spread = sync.get('spread_ms')
    return (sync.get('method') == 'stationary_timestamp_match' and sync.get('matched') is True
            and sync.get('stationary') is True and isinstance(sync.get('clock_domain_id'), str)
            and bool(sync['clock_domain_id']) and type(spread) in (int, float)
            and math.isfinite(spread) and 0 <= spread <= 20 and readiness.get('stable') is True)


def stationary_mapping_capture(capture):
    sync = capture.get('synchronization') or {}
    if sync.get('method') != 'stationary_timestamp_match':
        return None
    if not verified_timestamp_group(sync, capture.get('readiness') or {}):
        raise ValueError('mapping_timestamp_group_unverified')
    cameras = {}
    for camera, view in capture['views'].items():
        source = view['source_metadata']
        cameras[camera] = {key: source[key] for key in
                           ('sequence', 'timestamp_source', 'rgb_capture_us', 'depth_capture_us', 'capture_us')}
        cameras[camera].update(observation_id=view['frame_id'], generation=view['robot_generation'],
                               session_id=view['capture_context']['session_id'], calibration_id=view['calibration_id'])
    return {'method': sync['method'], 'clock_domain_id': sync['clock_domain_id'], 'stationary': sync['stationary'],
            'matched': sync['matched'], 'image_stable': capture['readiness']['stable'],
            'observation_id': capture['observation_id'], 'generation': capture['generation'],
            'session_id': capture['session_id'], 'cameras': cameras}


class RGBDCaptureIncomplete(BaseFeedbackError):
    def __init__(self, errors, *, readiness=None, synchronization=None):
        self.errors = copy.deepcopy(errors)
        self.details = {'camera_errors': self.errors, 'readiness': copy.deepcopy(readiness or {}),
                        'synchronization': copy.deepcopy(synchronization or {})}
        self.codes = tuple(str(error.get("error", "unknown")) for error in self.errors)
        super().__init__("rgbd_capture_incomplete:" + ",".join(self.codes))


class RGBDCaptureTimeout(BaseTimeout):
    def __init__(self, last_error, attempts):
        super().__init__('rgbd_capture_timeout:' + str(last_error))
        self.details = {**last_error.details, 'attempts': attempts, 'message': str(self)}


class RobotFeedbackUnavailable(BaseFeedbackError):
    def __init__(self, generation, snapshot, read_error=None):
        super().__init__('robot_feedback_unavailable')
        self.details = {key: snapshot.get(key) for key in
                        ('connected', 'feedback_id', 'session_id', 'available', 'error', 'readiness_errors')}
        self.details.update(generation=generation, telemetry_refresh_attempted=True)
        if read_error is not None:
            self.details['refresh_error'] = type(read_error).__name__ + ': ' + str(read_error)[:240]


def immutable(array):
    result = np.ascontiguousarray(array).copy()
    result.flags.writeable = False
    return result



def detached_capture(capture):
    """Give each consumer its own containers and read-only sensor arrays."""
    result = copy.deepcopy(capture)
    if result is not None:
        for view in result.get('views', {}).values():
            for name in ('rgb', 'depth_m', 'valid_depth'):
                if name in view:
                    view[name].setflags(write=False)
    return result

