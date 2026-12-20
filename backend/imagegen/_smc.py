"""Read-only Apple Silicon GPU temperature via the AppleSMC IOKit user client."""

import ctypes as ct
import struct
from contextlib import contextmanager
from functools import cache


class _KeyData(ct.Structure):
    # AppleSMC's 80-byte native ABI. Version and power-limit fields are unused.
    _fields_ = [
        ("key", ct.c_uint32),
        ("reserved", ct.c_uint8 * 24),
        ("size", ct.c_uint32),
        ("type", ct.c_uint32),
        ("attributes", ct.c_uint8),
        ("padding", ct.c_uint8 * 3),
        ("result", ct.c_uint8),
        ("status", ct.c_uint8),
        ("command", ct.c_uint8),
        ("index", ct.c_uint32),
        ("value", ct.c_uint8 * 32),
    ]


_READ_KEY = 5
_KEY_BY_INDEX = 8
_KEY_INFO = 9
_HANDLE_SMC_EVENT = 2
_KEY_COUNT = int.from_bytes(b"#KEY", "big")
_GPU_PREFIX = int.from_bytes(b"Tg", "big")
_FLOAT_TYPE = int.from_bytes(b"flt ", "big")


@cache
def _iokit():
    io = ct.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
    port = ct.c_uint32
    io.IOServiceNameMatching.argtypes = [ct.c_char_p]
    io.IOServiceNameMatching.restype = ct.c_void_p
    io.IOServiceMatching.argtypes = [ct.c_char_p]
    io.IOServiceMatching.restype = ct.c_void_p
    io.IOServiceGetMatchingService.argtypes = [port, ct.c_void_p]
    io.IOServiceGetMatchingService.restype = port
    io.IOServiceOpen.argtypes = [port, port, ct.c_uint32, ct.POINTER(port)]
    io.IOObjectRelease.argtypes = [port]
    io.IOServiceClose.argtypes = [port]
    io.IOConnectCallStructMethod.argtypes = [
        port, ct.c_uint32, ct.POINTER(_KeyData), ct.c_size_t,
        ct.POINTER(_KeyData), ct.POINTER(ct.c_size_t),
    ]
    return io


@contextmanager
def _connection():
    io = _iokit()
    service = io.IOServiceGetMatchingService(0, io.IOServiceNameMatching(b"AppleSMCKeysEndpoint"))
    if not service:
        service = io.IOServiceGetMatchingService(0, io.IOServiceMatching(b"AppleSMC"))
    if not service:
        raise OSError("AppleSMC service not found")

    conn = ct.c_uint32()
    try:
        task = ct.c_uint32.in_dll(ct.CDLL(None), "mach_task_self_")
        if io.IOServiceOpen(service, task, 0, ct.byref(conn)) != 0:
            raise OSError("Could not open AppleSMC service")
    finally:
        io.IOObjectRelease(service)

    try:
        yield conn
    finally:
        io.IOServiceClose(conn)


def _call(conn, request: _KeyData) -> _KeyData | None:
    response = _KeyData()
    size = ct.c_size_t(ct.sizeof(response))
    status = _iokit().IOConnectCallStructMethod(
        conn, _HANDLE_SMC_EVENT, ct.byref(request), ct.sizeof(request), ct.byref(response), ct.byref(size)
    )
    if status == 0 and size.value == ct.sizeof(response) and response.result == 0:
        return response
    return None


@cache
def _gpu_keys() -> tuple[int, ...]:
    # Discover once rather than hard-coding the sensor IDs for each M-series chip.
    with _connection() as conn:
        count = _call(conn, _KeyData(key=_KEY_COUNT, size=4, command=_READ_KEY))
        if count is None:
            raise OSError("AppleSMC key count unavailable")
        total = int.from_bytes(count.value[:4], "big")
        if not 0 < total <= 16_384:
            return ()
        keys = []
        for index in range(total):
            entry = _call(conn, _KeyData(command=_KEY_BY_INDEX, index=index))
            if entry is None or entry.key >> 16 != _GPU_PREFIX:
                continue
            info = _call(conn, _KeyData(key=entry.key, command=_KEY_INFO))
            if info is not None and info.type == _FLOAT_TYPE and info.size == 4:
                keys.append(entry.key)
        return tuple(keys)


def gpu_temperature_c() -> float | None:
    """Return the hottest readable GPU sensor, not a CPU or SoC estimate."""
    try:
        keys = _gpu_keys()
        if not keys:
            return None
        hottest = None
        with _connection() as conn:
            for key in keys:
                reading = _call(conn, _KeyData(key=key, size=4, command=_READ_KEY))
                if reading is None:
                    continue
                value, = struct.unpack_from("<f", reading.value)
                if 0 < value < 150 and (hottest is None or value > hottest):
                    hottest = value
        return hottest
    except (OSError, AttributeError, ValueError):
        return None
