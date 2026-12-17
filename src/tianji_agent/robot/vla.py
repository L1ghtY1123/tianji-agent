"""Task-side caller of the selected Base's standalone VLA extensions."""
import threading
import time
from uuid import uuid4

import httpx

from ..memory.contracts import UNPACK_DURATION_S
from .errors import BaseStateError, BaseTimeout, base_response_errors


UNPACK_START_TIMEOUT_S = 60
VLA_STOP_TIMEOUT_S = 20


class VlaClient:
    """Borrow the configured policy for one prompt. Never change its saved configuration."""

    def __init__(self, origin):
        self._http = httpx.Client(base_url=origin + '/api/extensions/', trust_env=False,
                                  timeout=httpx.Timeout(10., connect=2.))
        self._lifecycle = threading.Lock()
        self._epoch = None
        self._hold_epoch = None

    @property
    def release_pending(self):
        return self._hold_epoch is not None

    @property
    def active(self):
        return self._epoch is not None

    @base_response_errors()
    def _request(self, method, path, **kwargs):
        response = self._http.request(method, path, **kwargs)
        result = response.json()
        if result.get('ok') is not True:
            error = BaseStateError(result.get('error') or 'vla_request_failed')
            error.vla_receipt = result
            raise error
        response.raise_for_status()
        return result

    def _status(self):
        return self._request('GET', 'jodell.vla-client/v1/status')

    def _early_stop_error(self, status, epoch, cancelled):
        # Base invalidates the epoch before publishing the cause of a failed run.
        with self._lifecycle:
            if self._epoch == epoch and (status['robot']['stop_epoch'] != epoch or not status['running']):
                self._epoch = None  # No further stop request belongs to us.
        deadline = time.monotonic() + VLA_STOP_TIMEOUT_S
        while not cancelled.is_set():
            robot = status['robot']
            if robot['stop_epoch'] not in (epoch, epoch + 1):
                break
            if robot['stop_epoch'] != epoch and robot['active'] and not robot['cleanup_pending']:
                break  # A later takeover is active.
            if status.get('last_error') or not status['running']:
                failure = status.get('last_error') or {'error': 'vla_stopped_early'}
                error = BaseStateError(failure['error'])
                error.vla_receipt = failure
                return error
            if robot['stop_epoch'] == epoch:
                break
            if time.monotonic() >= deadline:
                return BaseStateError('vla_stop_unconfirmed')
            if not cancelled.wait(.05):
                status = self._status()
        return BaseStateError('vla_cancelled' if cancelled.is_set() else 'vla_session_changed')

    def run(self, prompt, cancelled):
        with self._lifecycle:
            status = self._status()
            robot = status['robot']
            if (self.active or self.release_pending or status['running']
                    or robot['active'] or robot['cleanup_pending']):
                raise BaseStateError('vla_busy')
            epoch = robot['stop_epoch']
            if type(epoch) is not int or epoch < 0:
                raise BaseStateError('vla_status_invalid')
            if cancelled.is_set():
                raise BaseStateError('vla_cancelled')
            reply = self._request('POST', 'jodell.vla-client/v1/start', json={'prompt': prompt})
            if reply.get('started') is not True:
                raise BaseStateError('vla_start_unconfirmed')
            self._epoch = epoch

        try:
            deadline = time.monotonic() + UNPACK_START_TIMEOUT_S
            started = None
            while not cancelled.is_set():
                status = self._status()
                if self._epoch != epoch:
                    raise BaseStateError('vla_cancelled' if cancelled.is_set() else 'vla_session_changed')
                if (status['robot']['stop_epoch'] != epoch or not status['running']
                        or status.get('last_error')):
                    raise self._early_stop_error(status, epoch, cancelled)
                progress = status['progress']
                now = time.monotonic()
                if started is None and progress.get('last_inference_mono_us'):
                    first_inference = progress['last_inference_mono_us']
                    started = now
                    deadline = now + UNPACK_DURATION_S
                if now >= deadline:
                    if started is None:
                        raise BaseTimeout('vla_start_timeout')
                    if not status['robot']['active'] or not progress['accepted_frames']:
                        raise BaseStateError('vla_execution_unconfirmed')
                    receipt = {'run_id': uuid4().hex, 'stop_epoch': epoch, 'completion_method': 'timed_unpack',
                               'duration_s': UNPACK_DURATION_S, 'policy_started_mono_us': first_inference,
                               'elapsed_s': now - started, 'accepted_frames': progress['accepted_frames']}
                    break
                cancelled.wait(min(.05, deadline - now))
            else:
                raise BaseStateError('vla_cancelled')
        finally:
            stopped = self.stop() if self._epoch == epoch else False
        if cancelled.is_set():
            raise BaseStateError('vla_cancelled')
        if not stopped:
            raise self._early_stop_error(self._status(), epoch, cancelled)
        return {**receipt, 'policy_stopped': True}

    def stop(self):
        with self._lifecycle:
            if not self.active:
                return False
            status = self._status()
            if status['robot']['stop_epoch'] != self._epoch or not status['running']:
                # An outside stop invalidates our right to stop any later takeover.
                self._epoch = None
                return False
            # Native Client stop ends the policy. Position hold can remain enabled.
            self._request('POST', 'jodell.vla-client/v1/stop', json={}, timeout=VLA_STOP_TIMEOUT_S)
            status = self._status()
            robot = status['robot']
            if (status['running'] or status.get('last_error') or robot['active'] or robot['cleanup_pending']
                    or robot['stop_epoch'] != self._epoch + 1):
                raise BaseStateError('vla_stop_unconfirmed')
            self._hold_epoch = robot['stop_epoch']
            self._epoch = None
            return True

    def release(self, *, already_disabled):
        """End this Agent's retained hold only at a control handoff."""
        with self._lifecycle:
            epoch = self._hold_epoch
            if epoch is None:
                return
            status = self._status()
            robot = status['robot']
            if status['running'] or robot['active'] or robot['cleanup_pending'] or robot['stop_epoch'] != epoch:
                self._hold_epoch = None
                raise BaseStateError('vla_handoff_changed')
            if not already_disabled:
                result = self._request('POST', 'jodell.vla-robot/v1/stop',
                                       json={'expected_stop_epoch': epoch, 'keep_enabled': False})
                if result.get('stopped') is not True:
                    raise BaseStateError('vla_handoff_unconfirmed')
            self._hold_epoch = None

    def close(self):
        self._http.close()
