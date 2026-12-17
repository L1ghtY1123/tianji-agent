"""WebSocket transport for the independently deployed cuRoboV2-Fast service."""
import json
import logging
import time
from urllib.request import Request

from ..websocket import opener, service_url
from ..errors import AlgorithmError


def solver_payload(body):
    if not body or 'planning_settings' not in body:
        return body
    # Jaw insertion is encoded in the TCP goal. Base applies the post-gripper dwell.
    settings = {k: v for k, v in body['planning_settings'].items()
                if not k.startswith(('table_position_', 'box_position_', 'grasp_tcp_'))
                and k not in {'rag_mount_advance_m', 'rag_grasp_insertion_m', 'post_gripper_hold_s',
                              'motion_tcp_position_tolerance_m', 'pink_station_a_rotation_limit_deg'}}
    return {**body, 'planning_settings': settings}


class CuRoboV2FastClient:
    def __init__(self, url=None, *, timeout=600):
        self.url = (url or service_url('curobov2fast')).rstrip('/')
        self.timeout = timeout
        self.open = opener('curobov2fast', url)

    def request(self, path, body=None):
        started = time.perf_counter()
        data = (None if body is None else json.dumps(solver_payload(body), allow_nan=False,
                ensure_ascii=False, separators=(',', ':')).encode())
        try:
            with self.open(Request(self.url + path, data=data), timeout=self.timeout) as response:
                raw = response.read()
            received = time.perf_counter()
        except TimeoutError as error:
            raise AlgorithmError(f"cuRoboV2-Fast {path}: request timed out ({type(error).__name__})",
                                 code="algorithm_request_timeout") from error
        except OSError as error:
            raise AlgorithmError(f"cuRoboV2-Fast {path}: service unavailable ({error})",
                                 code="algorithm_service_unavailable") from error
        try:
            result = json.loads(raw)
        except ValueError as error:
            raise AlgorithmError(f"cuRoboV2-Fast {path}: response is not valid JSON",
                                 code="algorithm_invalid_response") from error
        if not isinstance(result, dict):
            raise AlgorithmError(f"cuRoboV2-Fast {path}: expected a JSON object",
                                 code="algorithm_invalid_response")
        result['transport_timings'] = {
            'request_encode_websocket_roundtrip_s': received - started,
            'response_decode_s': time.perf_counter() - received,
            'response_bytes': len(raw),
            'server_timing': response.headers.get('Server-Timing'),
        }
        logging.getLogger(__name__).info('cuRoboV2-Fast request path=%s transport=%s service=%s',
            path, result['transport_timings'], result.get('request_timings'))
        if response.status >= 400 or result.get("ok") is False:
            error = result.get("error")
            if isinstance(error, dict):
                code = self._service_error_code(error)
                details = error.get("details")
                if code in {"CUROBOV2FAST_TRAJOPT_FAILED", "CUROBOV2FAST_CUDA_CONTEXT_LOST",
                            "CUROBOV2FAST_WORKSPACE_BLOCK_COORDINATES_INVALID"}:
                    details = dict(details) if isinstance(details, dict) else {}
                    details.update(endpoint=path, http_status=response.status)
                    details.setdefault("message", error.get("message", "service error"))
                raise AlgorithmError(f"cuRoboV2-Fast {path}: {error.get('message', 'service error')}",
                                     code=code, details=details)
            raise AlgorithmError(f"cuRoboV2-Fast {path}: {error or f'status {response.status}'}")
        return result

    @staticmethod
    def _service_error_code(error):
        code = error.get("code")
        message = error.get("message")
        if code == "ValueError" and isinstance(message, str) and message.isascii() and message.isidentifier():
            return message
        return code or "algorithm_error"
