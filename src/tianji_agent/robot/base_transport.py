"""Transport for the public, versioned Base WebSocket API."""
from threading import Lock
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import httpx
import msgpack
from websockets.exceptions import WebSocketException
from websockets.protocol import State
from websockets.sync.client import connect


SUBPROTOCOL = "tianji-base.v1"
SOCKET_PATH = "/api/core/v1/ws"
MAX_BODY = 64 * 1024 * 1024
MAX_FRAME = MAX_BODY + 16 * 1024


def base_origin(address):
    """Keep one stable HTTP origin for asset identities, recordings and browser links."""
    url = urlsplit(address)
    schemes = {"http": "http", "https": "https", "ws": "http", "wss": "https"}
    if (url.scheme not in schemes or not url.hostname or url.username is not None
            or url.password is not None or url.query or url.fragment or url.path.rstrip("/") not in ("", SOCKET_PATH)):
        raise ValueError("Expected a Base origin or its /api/core/v1/ws endpoint")
    return urlunsplit((schemes[url.scheme], url.netloc, "", "", ""))


class BaseWebSocketTransport(httpx.BaseTransport):
    """Reuse sockets. Concurrent heartbeats never wait for a capture or a trajectory reply."""
    def __init__(self, origin):
        self.origin = httpx.URL(origin)
        scheme = "wss" if self.origin.scheme == "https" else "ws"
        self.url = str(self.origin.copy_with(scheme=scheme, path=SOCKET_PATH))
        self._lock = Lock()
        self._idle = []
        self._open = set()
        self._closed = False

    def _acquire(self, timeout):
        with self._lock:
            if self._closed:
                raise httpx.CloseError("Base connection is closed")
            while self._idle:
                socket = self._idle.pop()
                if socket.state is State.OPEN:
                    return socket
                self._open.discard(socket)
        socket = connect(self.url, subprotocols=[SUBPROTOCOL], proxy=None, compression=None,
                         open_timeout=timeout, close_timeout=1, max_size=MAX_FRAME)
        if socket.subprotocol != SUBPROTOCOL:
            socket.close()
            raise httpx.RemoteProtocolError("Base did not negotiate " + SUBPROTOCOL)
        with self._lock:
            if not self._closed:
                self._open.add(socket)
                return socket
        socket.close()
        raise httpx.CloseError("Base connection is closed")

    def _release(self, socket, reusable):
        with self._lock:
            if reusable and not self._closed and socket.state is State.OPEN and len(self._idle) < 4:
                self._idle.append(socket)
                return
            self._open.discard(socket)
        socket.close()

    def handle_request(self, request):
        url = request.url
        if (url.scheme, url.host, url.port) != (self.origin.scheme, self.origin.host, self.origin.port):
            raise httpx.UnsupportedProtocol("Base operation points outside its configured origin", request=request)
        request_id = uuid4().hex
        body = request.read()
        if len(body) > MAX_BODY:
            raise ValueError("Base WebSocket request body exceeds 64 MiB")
        packet = msgpack.packb({"id": request_id, "method": request.method,
                                "path": url.raw_path.decode("ascii"), "body": body}, use_bin_type=True)
        timeout = request.extensions.get("timeout", {})
        socket = None
        reusable = False
        try:
            socket = self._acquire(timeout.get("connect", 2))
            # An interrupted command may already have reached the controller. Its caller
            # resolves the existing request identity. Never resend the frame here.
            socket.send(packet)
            raw = socket.recv(timeout=timeout.get("read", 10))
            if not isinstance(raw, bytes):
                raise httpx.RemoteProtocolError("Expected a binary Base response", request=request)
            reply = msgpack.unpackb(raw, raw=False, max_map_len=4, max_str_len=8192,
                                    max_bin_len=MAX_BODY, max_array_len=0, max_ext_len=0)
            if (not isinstance(reply, dict) or reply.get("id") != request_id
                    or type(reply.get("status")) is not int or not 100 <= reply["status"] <= 599
                    or not isinstance(reply.get("content_type"), str) or not isinstance(reply.get("body"), bytes)):
                raise httpx.RemoteProtocolError("Invalid Base response envelope", request=request)
            result = httpx.Response(reply["status"], headers={"Content-Type": reply["content_type"]},
                                    content=reply["body"], request=request)
            reusable = True
            return result
        except TimeoutError as error:
            kind = httpx.ConnectTimeout if socket is None else httpx.ReadTimeout
            raise kind("Base WebSocket timed out", request=request) from error
        except (OSError, WebSocketException) as error:
            kind = httpx.ConnectError if socket is None else httpx.NetworkError
            raise kind(f"Base WebSocket unavailable: {error}", request=request) from error
        except (ValueError, msgpack.UnpackException) as error:
            raise httpx.RemoteProtocolError("Malformed Base response", request=request) from error
        finally:
            if socket is not None:
                self._release(socket, reusable)

    def close(self):
        with self._lock:
            self._closed = True
            sockets = tuple(self._open)
            self._idle.clear()
            self._open.clear()
        for socket in sockets:
            socket.close()


def base_client(origin, prefix):
    return httpx.Client(base_url=origin + prefix, transport=BaseWebSocketTransport(origin),
                        timeout=httpx.Timeout(10., connect=2.), trust_env=False)
