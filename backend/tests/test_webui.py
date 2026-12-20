"""UI regression checks; no model download or GPU required.

Run: cd backend && .venv/bin/python -m unittest discover -s tests
"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest
from PIL import Image
from imagegen import settings
from imagegen.downloader import DownloadState
from imagegen.host_metrics import HostMetrics


class FakeEngine:
    def __init__(self):
        self.model_id = "qwen-image-2.1"
        self.status = "ready"
        self.submissions = []
        self.items = []
        self.current = None

    def public(self):
        return {"model_id": self.model_id, "status": self.status}

    def jobs(self):
        return [self.current.public()] if self.current else []

    def job(self, job_id):
        return self.current

    def submit(self, params, source):
        self.submissions.append((params, source))
        self.current = SimpleNamespace(id="test-job")
        self.current.public = lambda: dict(id="test-job", status="running", step=1,
                                          total_steps=40, stage="Generating")
        return self.current

    def cancel(self, job_id):
        self.current.public = lambda: dict(id=job_id, status="cancelled", error=None)

    def history(self, limit):
        return self.items


class WebUITest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.engine = FakeEngine()
        self.metrics = HostMetrics()
        for target, value in [
            ("imagegen.engine.Engine", lambda: self.engine),
            ("imagegen.engine.max_resolution", lambda: 2048),
            ("imagegen.host_metrics.read_host_metrics", lambda: self.metrics),
            ("imagegen.downloader.is_installed", lambda spec: False),
            ("imagegen.downloader.Downloader.state", lambda *args: DownloadState(
                model_id="qwen-image-2.1", status="downloading", bytes_done=25, bytes_total=100)),
            ("imagegen.settings.HOME", Path(self.temp.name)),
            ("imagegen.settings.OUTPUT_DIR", Path(self.temp.name)),
        ]:
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        import streamlit as st
        st.cache_resource.clear()
        st.cache_data.clear()
        self.addCleanup(st.cache_resource.clear)
        self.addCleanup(st.cache_data.clear)
        self.app = AppTest.from_file(str(Path(__file__).parents[1] / "imagegen/webui.py"))

    def button(self, label):
        return next(button for button in self.app.button if button.label == label)

    def test_live_host_status_distinguishes_zero_from_unavailable(self):
        self.metrics = HostMetrics(memory=(16 * 2**30, 64 * 2**30), memory_pressure="Warning",
                                   gpu_utilization=0, swap=(0, 0))
        self.app.run()
        self.assertFalse(self.app.exception)
        captions = {caption.value for caption in self.app.sidebar.caption}
        self.assertIn("System memory: 16.0 / 64.0 GiB used", captions)
        self.assertIn("Memory pressure: Warning", captions)
        self.assertIn("GPU usage: 0%", captions)
        self.assertIn("GPU temperature: Unavailable", captions)
        self.assertIn("Disk swap: 0 MiB used (none allocated)", captions)

    def test_submit_progress_and_cancel(self):
        self.app.run()
        self.assertFalse(self.app.exception)
        self.app.text_area(key="prompt").input("A lighthouse")
        self.app.slider(key="cfg_scale").set_value(7.0)
        self.button("Generate").click().run()
        self.assertFalse(self.app.exception)
        params, source = self.engine.submissions[0]
        self.assertEqual((params.prompt, params.cfg_scale, source), ("A lighthouse", 1.0, "webui"))
        self.assertIn("1/40 steps", [progress.proto.text for progress in self.app.get("progress")])
        self.app.button(key="cancel-job-test-job").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.engine.current.public()["status"], "cancelled")

    def test_switching_to_turbo_uses_fixed_steps(self):
        self.app.run()
        self.app.number_input(key="steps").set_value(20).run()
        self.engine.model_id = "qwen-image-2.1-turbo"
        self.app.run()
        steps = next(widget for widget in self.app.number_input if widget.label == "Steps")
        self.assertEqual(steps.value, 8)
        self.assertTrue(steps.proto.disabled)
        self.app.text_area(key="prompt").input("A lighthouse")
        self.button("Generate").click().run()
        self.assertFalse(self.app.exception)
        params, _ = self.engine.submissions[0]
        self.assertEqual(params.steps, 8)

    def test_empty_prompt_and_reuse(self):
        image = Path(self.temp.name) / "old.png"
        Image.new("RGB", (32, 32)).save(image)
        self.engine.items = [dict(name="old.png", path=str(image), prompt="Reused prompt",
                                 negative_prompt=None, seed=123, steps=20, resolution=512)]
        self.app.run()
        self.button("Generate").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(len(self.engine.submissions), 0)
        self.button("Reuse").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.text_area(key="prompt").value, "Reused prompt")
        self.assertEqual(self.app.number_input(key="seed").value, 123)
        self.assertEqual(self.app.selectbox(key="quality").value, "draft")


if __name__ == "__main__":
    unittest.main()
