"""Host telemetry regression checks that do not require Apple hardware."""

import plistlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from imagegen import host_metrics


class HostMetricsTest(unittest.TestCase):
    def test_reads_16k_pages_and_fractional_swap(self):
        outputs = {
            "/usr/sbin/sysctl": b"""hw.memsize: 68719476736
kern.memorystatus_vm_pressure_level: 2
vm.swapusage: total = 1024.00M  used = 0.25M  free = 1023.75M  (encrypted)
""",
            "/usr/bin/vm_stat": b"""Mach Virtual Memory Statistics: (page size of 16384 bytes)
Anonymous pages: 200.
Pages wired down: 100.
Pages purgeable: 20.
Pages stored in compressor: 300.
Pages occupied by compressor: 30.
File-backed pages: 1000.
""",
            "/usr/sbin/ioreg": plistlib.dumps([{"PerformanceStatistics": {"Device Utilization %": 73}}]),
        }
        with (patch.object(host_metrics, "sys", SimpleNamespace(platform="darwin")),
              patch.object(host_metrics, "_run", side_effect=lambda command, *_: outputs[command]),
              patch.object(host_metrics, "gpu_temperature_c", return_value=48.5)):
            metrics = host_metrics.read_host_metrics()

        self.assertEqual(metrics.memory, (310 * 16_384, 64 * 2**30))
        self.assertEqual(metrics.memory_pressure, "Warning")
        self.assertEqual(metrics.swap, (2**18, 2**30))
        self.assertEqual(metrics.gpu_utilization, 73)
        self.assertEqual(metrics.gpu_temperature, 48.5)

    def test_missing_counters_do_not_hide_readable_zero_swap(self):
        with (patch.object(host_metrics, "sys", SimpleNamespace(platform="darwin")),
              patch.object(host_metrics, "_run", side_effect=[b"vm.swapusage: total = 0.00M  used = 0.00M", b"", b""]),
              patch.object(host_metrics, "gpu_temperature_c", return_value=None)):
            metrics = host_metrics.read_host_metrics()

        self.assertEqual(metrics, host_metrics.HostMetrics(swap=(0, 0)))
