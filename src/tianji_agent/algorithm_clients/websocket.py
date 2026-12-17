"""Endpoint settings and adapters for the published CPU client codecs."""
from email.message import Message
from functools import partial
from io import BytesIO
import json
import os
from threading import RLock
from urllib.response import addinfourl

import msgpack

from .rpc_client import RpcClient, endpoint

_PORTS = {'curobov2fast': 8352, 'sam3': 8362, 'graspgen': 8363, 'foundationpose': 8365}
_clients = {}
_overrides = {}
_lock = RLock()


def service_url(name):
    url = os.getenv(f'LUNA_{name.upper()}_URL', f'ws://127.0.0.1:{_PORTS[name]}').rstrip('/')
    return url.replace('https://', 'wss://', 1).replace('http://', 'ws://', 1)


def addresses():
    return {key: _overrides.get(key, service_url(key)) for key in _PORTS}


def configure(path, name=None, url=None):
    with _lock:
        if name is None:
            _overrides.clear()
            if path.is_file():
                _overrides.update(json.loads(path.read_text()))
            return
        if name not in _PORTS:
            raise ValueError('未知算法服务')
        values = {**_overrides, name: endpoint(url)}
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(values, indent=2))
        temp.replace(path)
        _overrides.update(values)
        previous = _clients.pop(name, None)
    if previous:
        previous.close()


def close_connections():
    with _lock:
        clients = list(_clients.values())
        _clients.clear()
    for client in clients:
        client.close()


def opener(name, url=None):
    base = (url or service_url(name)).rstrip('/')
    return partial(_request, name if url is None else base, base)


def _request(key, base, request, *, timeout):
    with _lock:
        if key not in _clients:
            _clients[key] = RpcClient(_overrides.get(key, base).replace('https://', 'wss://', 1).replace('http://', 'ws://', 1))
        client = _clients[key]
    content_type = request.get_header('Content-type', 'application/json')
    binary = content_type == 'application/msgpack'
    if binary:
        data = msgpack.unpackb(request.data, raw=False)
        method, params = data['operation'], data['payload']
    else:
        method = request.full_url.removeprefix(base)
        params = json.loads(request.data) if request.data else None
    response = client.call(method, params, timeout=timeout)
    result = response['result']
    body = msgpack.packb(result, use_bin_type=True) if binary else json.dumps(result).encode()
    headers = Message()
    headers['Content-Type'] = content_type
    headers['Content-Length'] = str(len(body))
    if response.get('server_timing'):
        headers['Server-Timing'] = response['server_timing']
    return addinfourl(BytesIO(body), headers, request.full_url, code=response['status'])
