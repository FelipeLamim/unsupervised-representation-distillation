"""Process-wide guard that refuses outbound IP connections.

The scientific pipeline is offline once inputs are staged. Enabling this guard
turns any accidental network access by a dependency into an immediate error.
Unix-domain sockets (used by DataLoader workers) are unaffected.
"""
from __future__ import annotations

import socket

_ENABLED = False


class NetworkDisabledError(RuntimeError):
    pass


def enable() -> None:
    global _ENABLED
    if _ENABLED:
        return
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex

    def _blocked(self, address):  # type: ignore[no-untyped-def]
        if self.family in (socket.AF_INET, socket.AF_INET6):
            raise NetworkDisabledError("network access is disabled in the offline pipeline (address %r)" % (address,))
        return original_connect(self, address)

    def _blocked_ex(self, address):  # type: ignore[no-untyped-def]
        if self.family in (socket.AF_INET, socket.AF_INET6):
            raise NetworkDisabledError("network access is disabled in the offline pipeline (address %r)" % (address,))
        return original_connect_ex(self, address)

    def _no_dns(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise NetworkDisabledError("DNS resolution is disabled in the offline pipeline")

    socket.socket.connect = _blocked  # type: ignore[assignment]
    socket.socket.connect_ex = _blocked_ex  # type: ignore[assignment]
    socket.getaddrinfo = _no_dns  # type: ignore[assignment]
    _ENABLED = True


def is_enabled() -> bool:
    return _ENABLED
