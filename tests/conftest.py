"""Test-suite guards: tests marked `data` skip without the data/ cache, and every other test is cut off from the network.

The guard matters because gridfc downloads any month missing from data/ (GRIDFC_OFFLINE does not stop that), so an
unmarked test that touches the cache would otherwise start a multi-gigabyte download instead of failing."""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Iterator
from pathlib import Path

import pytest

from tools.replay import BOOTSTRAP_DIRS

DATA = Path(__file__).resolve().parents[1] / "data"
NO_DATA = [d for d in BOOTSTRAP_DIRS if not (DATA / d).is_dir()]
ONLINE_MARKERS = ("data", "network")

_connect, _connect_ex, _getaddrinfo = socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo
_online = False  # True only while a test marked `data` or `network` runs


def _blocked(what: str) -> None:
    # pytest.fail raises a BaseException, so it gets through the `except Exception` / RequestException retry loops of
    # gridfc.data instead of being retried with sleeps.
    pytest.fail(
        f"network access blocked: {what}. Only tests marked {' or '.join(ONLINE_MARKERS)} may reach the network; "
        "mark the test (`@pytest.mark.data` if it reads data/) or keep it hermetic.",
        pytrace=False,
    )


def _local(host: object) -> bool:
    if isinstance(host, bytes):
        host = host.decode()
    if host is None or host in ("", "localhost"):
        return True
    try:
        return ipaddress.ip_address(str(host).split("%")[0]).is_loopback
    except ValueError:
        return False


def _guarded_getaddrinfo(host, *args, **kwargs):
    if not _online and not _local(host):
        _blocked(f"name lookup of {host!r}")
    return _getaddrinfo(host, *args, **kwargs)


def _check(sock: socket.socket, address) -> None:
    if not _online and sock.family in (socket.AF_INET, socket.AF_INET6) and not _local(address[0]):
        _blocked(f"connection to {address!r}")


def _guarded_connect(self, address):
    _check(self, address)
    return _connect(self, address)


def _guarded_connect_ex(self, address):
    _check(self, address)
    return _connect_ex(self, address)


def pytest_configure(config: pytest.Config) -> None:
    # installed before collection, so module-level code of test files is guarded too
    socket.getaddrinfo = _guarded_getaddrinfo
    socket.socket.connect = _guarded_connect
    socket.socket.connect_ex = _guarded_connect_ex


def pytest_unconfigure(config: pytest.Config) -> None:
    socket.getaddrinfo = _getaddrinfo
    socket.socket.connect = _connect
    socket.socket.connect_ex = _connect_ex


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if not NO_DATA:
        return
    skip = pytest.mark.skip(
        reason=f"no usable data/ cache (missing {', '.join(f'data/{d}' for d in NO_DATA)}): "
        "run `uv run python -m tools.replay bootstrap`"
    )
    for item in items:
        if item.get_closest_marker("data"):
            item.add_marker(skip)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: pytest.Item | None) -> Iterator[None]:
    global _online
    _online = any(item.get_closest_marker(m) for m in ONLINE_MARKERS)
    try:
        return (yield)
    finally:
        _online = False
