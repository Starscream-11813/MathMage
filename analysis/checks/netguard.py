"""Block every outbound network connection in this process (offline analysis only).

Loopback addresses stay allowed (local IPC); anything else raises before a byte is sent.
"""
import socket

_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex


def _allowed(address):
    try:
        host = address[0] if isinstance(address, tuple) else address
    except Exception:
        return False
    return isinstance(host, str) and (host.startswith("127.") or host in ("localhost", "::1"))


def _guard_connect(self, address):
    if self.family in (socket.AF_INET, socket.AF_INET6) and not _allowed(address):
        raise RuntimeError(f"network blocked by netguard: {address!r}")
    return _real_connect(self, address)


def _guard_connect_ex(self, address):
    if self.family in (socket.AF_INET, socket.AF_INET6) and not _allowed(address):
        raise RuntimeError(f"network blocked by netguard: {address!r}")
    return _real_connect_ex(self, address)


socket.socket.connect = _guard_connect
socket.socket.connect_ex = _guard_connect_ex
_real_getaddrinfo = socket.getaddrinfo


def _guard_getaddrinfo(host, *a, **k):
    if host not in (None, "localhost", "127.0.0.1", "::1"):
        raise RuntimeError(f"DNS blocked by netguard: {host!r}")
    return _real_getaddrinfo(host, *a, **k)


socket.getaddrinfo = _guard_getaddrinfo
