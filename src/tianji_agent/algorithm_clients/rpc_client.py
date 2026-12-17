"""Tianji algorithm RPC v2 CPU client. One in-flight request per service."""
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit
from uuid import uuid4

import msgpack
from websockets.exceptions import WebSocketException
from websockets.protocol import State
from websockets.sync.client import connect

PROTOCOL = "tianji-algorithm.v2"


def endpoint(value):
    url = urlsplit(value.strip())
    if (url.scheme not in {"ws", "wss"} or not url.hostname or url.username is not None
            or url.query or url.fragment or url.port == 0 or any(c.isspace() for c in value.strip())):
        raise ValueError("请输入 ws:// 或 wss:// 服务地址")
    return url.geturl().rstrip("/")


class RpcClient:
    def __init__(self, url):
        self.url = endpoint(url)
        self._lock = Lock()
        self._socket = None

    def _disconnect(self):
        socket, self._socket = self._socket, None
        if socket is not None:
            socket.close()

    def close(self):
        with self._lock:
            self._disconnect()

    def call(self, method, params, *, timeout, progress=None):
        request_id = uuid4().hex
        data = msgpack.packb({"request_id": request_id, "method": method, "params": params}, use_bin_type=True)
        with self._lock:
            try:
                if self._socket is None or self._socket.state is not State.OPEN:
                    self._disconnect()
                    self._socket = connect(self.url, subprotocols=[PROTOCOL], compression=None, proxy=None,
                                           max_size=128 * 1024 * 1024, open_timeout=min(2, timeout),
                                           close_timeout=2)
                    if self._socket.subprotocol != PROTOCOL:
                        raise OSError("服务未协商 " + PROTOCOL)
                deadline = monotonic() + timeout
                self._socket.send(data)
                while True:
                    raw = self._socket.recv(timeout=max(0, deadline - monotonic()))
                    if not isinstance(raw, bytes):
                        raise ValueError("expected binary RPC response")
                    reply = msgpack.unpackb(raw, raw=False)
                    if not isinstance(reply, dict) or reply.get("request_id") != request_id:
                        raise ValueError("algorithm request_id mismatch")
                    if reply.get("type") == "progress":
                        if progress is not None:
                            progress(reply)
                        continue
                    if (reply.get("type") not in {"result", "error"} or type(reply.get("status")) is not int
                            or not isinstance(reply.get("result"), dict)):
                        raise ValueError("invalid algorithm RPC response")
                    return reply
            except (WebSocketException, OSError, ValueError) as error:
                # Never replay a possibly accepted request. The next call may reconnect.
                self._disconnect()
                if isinstance(error, WebSocketException):
                    raise OSError(f"WebSocket 服务不可用 ({error})") from error
                raise
