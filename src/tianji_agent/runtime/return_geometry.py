"""Freeze synchronized RGBD for post-action return without measuring objects."""

import hashlib

import numpy as np

from ..perception.geometry.cameras import validate_capture
from ..robot.contracts import stationary_mapping_capture
from ..robot.errors import DiagnosticError
from .release import require_release_frame


async def capture_return_rgbd(controller, context):
    """Freeze a post-action triplet for collision planning. Never register it as object evidence."""
    previous = context['latest_capture']
    processing = controller.state['facts'].get('unpack_pending')
    if processing:
        action, _, _ = controller._stopped_unpack(context)
        receipt = action['provenance']
        after = receipt['post_stop_sample_mono_us'] / 1e6
        session = receipt['expected_session_id']
        binding = {'process_id': action['process_id'], 'target_id': action['target_id']}
    else:
        retreat = context['place_retreat_feedback']
        after, session = retreat['time'], retreat['session_id']
    capture = await controller.capture_observation(context, after_time=after)
    validate_capture(capture)
    frame = capture['observation_id']
    views = capture['views']
    world = {k: capture[k] for k in ('session_id', 'bridge_instance_id', 'geometry_revision')}
    if (frame == previous['observation_id'] or session != world['session_id']
            or any(not v or previous.get(k) != v for k, v in world.items())
            or capture['generation'] != controller.state['generation']
            or any(v['capture_time'] <= after for v in views.values())
            or controller._scene_capture_rejection(context, capture)):
        raise DiagnosticError('return_survey_binding_unavailable', {'observation_id': frame})
    if not processing:
        capture['release_sample_id'] = context['release_receipt']['observation_id']
        receipt = require_release_frame(controller, context, capture)
        binding = {'receipt_id': receipt['receipt_id'], 'target_id': receipt['target_id']}
    stationary = stationary_mapping_capture(capture)
    if stationary and any(min(v['rgb_capture_us'], v['depth_capture_us']) / 1e6 <= after
                          for v in stationary['cameras'].values()):
        raise DiagnosticError('return_survey_binding_unavailable', {'observation_id': frame})
    head = views['3']
    if not np.any(head['valid_depth'] & np.isfinite(head['depth_m']) & (head['depth_m'] > 0)):
        raise DiagnosticError('return_geometry_unconfirmed', {'observation_id': frame})
    controller.record_observation(capture, 'return_motion')
    digest = hashlib.sha256(frame.encode())
    digest.update(head['calibration_id'].encode())
    digest.update(np.ascontiguousarray(head['depth_m']))
    proof = {**binding, 'source': 'synchronized_rgbd', 'observation_id': frame,
             'generation': capture['generation'], 'camera_ids': sorted(views), 'depth_camera_id': '3',
             'capture_hash': digest.hexdigest(), 'after_time': after}
    context['return_rgbd'] = {
        **{k: capture[k] for k in ('observation_id', 'generation', 'time', 'source', 'arms', 'views')},
        'mapping_world': {**world, 'run_id': controller.run_id}, 'stationary_capture': stationary,
        'objects': [], 'demo_mapping': True, 'capture_only': True, 'mapping_request_hash': proof['capture_hash'],
        'return_motion': proof, 'checkpoint': 'return_motion'}
    controller.emit('return_geometry_scope', '回位采集同步三图，仅用头部深度建图', proof)
    return proof
