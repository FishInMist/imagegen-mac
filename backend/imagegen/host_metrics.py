"""Host telemetry for the standalone web UI; no model or privileged tools needed."""

import plistlib
import re
import subprocess
import sys
from dataclasses import dataclass
from xml.parsers.expat import ExpatError

from imagegen._smc import gpu_temperature_c


@dataclass(frozen=True)
class HostMetrics:
    memory: tuple[int, int] | None = None  # used, total bytes
    memory_pressure: str | None = None
    gpu_utilization: float | None = None
    gpu_temperature: float | None = None
    swap: tuple[int, int] | None = None  # used, allocated bytes


def _run(*args: str) -> bytes:
    try:
        # sysctl can report other requested values even if one name is unavailable.
        return subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=1).stdout
    except (OSError, subprocess.TimeoutExpired):
        return b""


def _memory_usage(output: bytes, total: bytes) -> tuple[int, int] | None:
    page_size = re.search(rb"page size of (\d+) bytes", output)
    if not total.isdigit() or not page_size:
        return None
    pages = dict(re.findall(rb"^([^:\n]+):\s*(\d+)\.", output, re.MULTILINE))
    try:
        # Count physical compressor pages and exclude reclaimable file cache and purgeable pages.
        used = (int(pages[b"Anonymous pages"]) + int(pages[b"Pages wired down"])
                + int(pages[b"Pages occupied by compressor"]) - int(pages[b"Pages purgeable"]))
    except KeyError:
        return None
    return used * int(page_size[1]), int(total)


def _swap_usage(output: bytes) -> tuple[int, int] | None:
    units = {b"K": 2**10, b"M": 2**20, b"G": 2**30, b"T": 2**40}
    values = {
        field: round(float(value) * units[unit])
        for field, value, unit in re.findall(rb"\b(total|used)\s*=\s*(\d+(?:\.\d+)?)([KMGT])", output)
    }
    if b"used" in values and b"total" in values:
        return values[b"used"], values[b"total"]
    return None


def _gpu_utilization(output: bytes) -> float | None:
    try:
        devices = plistlib.loads(output)
    except (plistlib.InvalidFileException, ExpatError, ValueError):
        return None
    for device in devices:
        value = device.get("PerformanceStatistics", {}).get("Device Utilization %")
        if isinstance(value, (int, float)) and 0 <= value <= 100:
            return value
    return None


def read_host_metrics() -> HostMetrics:
    if sys.platform != "darwin":
        return HostMetrics()
    sysctl = dict(
        (name, value.strip())
        for name, sep, value in (line.partition(b":") for line in _run(
            "/usr/sbin/sysctl", "hw.memsize", "kern.memorystatus_vm_pressure_level", "vm.swapusage"
        ).splitlines()) if sep
    )
    pressure = {b"1": "Normal", b"2": "Warning", b"4": "Critical"}
    return HostMetrics(
        memory=_memory_usage(_run("/usr/bin/vm_stat"), sysctl.get(b"hw.memsize", b"")),
        memory_pressure=pressure.get(sysctl.get(b"kern.memorystatus_vm_pressure_level")),
        gpu_utilization=_gpu_utilization(_run("/usr/sbin/ioreg", "-a", "-r", "-c", "IOAccelerator", "-d", "1")),
        gpu_temperature=gpu_temperature_c(),
        swap=_swap_usage(sysctl.get(b"vm.swapusage", b"")),
    )
