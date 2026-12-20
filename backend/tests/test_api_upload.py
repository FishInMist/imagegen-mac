"""Exercise REST uploads, the real job queue, and PNG downloads without a model."""

import asyncio
import json
import os
import sys
import tempfile
import threading
import unittest
import uuid
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from imagegen import _api_service, app
from imagegen._api_outputs import RUN_OPTION


def image_bytes(color, format="PNG"):
    data = BytesIO()
    Image.new("RGB", (8, 8), color).save(data, format=format)
    return data.getvalue()


class APIUploadTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.uploads = root / "uploads"
        self.uploads.mkdir()
        self.output = root / "output"
        self.output.mkdir()
        self.client = TestClient(app.api)
        self.addCleanup(self.client.close)
        self.enterContext(patch.object(app.settings, "OUTPUT_DIR", self.output))
        self.enterContext(patch.object(app, "TemporaryDirectory", side_effect=lambda **kwargs:
                                tempfile.TemporaryDirectory(dir=self.uploads, **kwargs)))
        self.enterContext(patch.multiple(app.engine, model_id="qwen-image-2.1", status="ready", _pipe=self.pipeline))
        self.enterContext(patch("imagegen.engine.empty_cache"))
        self.enterContext(patch("imagegen.engine.memory_pressure_critical", return_value=False))
        self.running = threading.Event()
        self.release = threading.Event()
        self.jobs = []
        self.addCleanup(self.finish_jobs)
        self.files = [("images", ("input.png", image_bytes("red"), "image/png"))]

    def finish_jobs(self):
        self.release.set()
        for job in self.jobs:
            self.assertTrue(job.wait(5))

    def pipeline(self, *, prompt, image, callback_on_step_end, **kwargs):
        if prompt == "fail generation":
            raise RuntimeError("generation failed")
        callback_on_step_end(self.pipeline, 0, None, {})
        if prompt == "edit references":
            self.running.set()
            if not self.release.wait(5):
                raise RuntimeError("test did not release generation")
        output = Image.new("RGB", (len(image), 1))
        output.putdata([reference.getpixel((0, 0)) for reference in image])
        return SimpleNamespace(images=[output])

    def upload(self, prompt, *, files=None, **fields):
        response = self.client.post("/api/generate/upload", data={"prompt": prompt, **fields},
                                    files=files if files is not None else self.files)
        if response.status_code == 202:
            self.jobs.append(app.engine.job(response.json()["id"]))
        return response

    def poll(self, job_id):
        response = self.client.get(f"/api/jobs/{job_id}")
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_upload_poll_cancel_queued_and_download_png(self):
        files = [*self.files, ("images", ("input.jpg", image_bytes("blue", "JPEG"), "image/jpeg"))]
        accepted = self.upload("edit references", files=files, steps="3", aspect_ratio="4:3")
        self.assertEqual(accepted.status_code, 202, accepted.text)
        job_id = accepted.json()["id"]
        self.assertTrue(self.running.wait(5))
        running = self.poll(job_id)
        self.assertEqual((running["status"], running["step"], running["total_steps"], running["image"]),
                         ("running", 1, 3, None))

        second = self.upload("cancel this job")
        self.assertEqual(second.status_code, 202, second.text)
        queued_id = second.json()["id"]
        queued = self.poll(queued_id)
        self.assertEqual((queued["status"], queued["image"]), ("queued", None))
        self.assertEqual(len(list(self.uploads.iterdir())), 2)
        self.assertEqual(self.client.post(f"/api/jobs/{queued_id}/cancel").json(), {"ok": True})
        self.assertEqual(self.poll(queued_id)["status"], "cancelled")
        self.assertEqual(len(list(self.uploads.iterdir())), 1)

        self.release.set()
        self.assertTrue(self.jobs[0].wait(5))
        finished = self.poll(job_id)
        self.assertEqual(finished["status"], "done", finished)
        self.assertEqual(finished["params"]["aspect_ratio"], "4:3")
        result = self.client.get(f"/api/images/{finished['image']['name']}")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.headers["content-type"], "image/png")
        with Image.open(BytesIO(result.content)) as edited:
            self.assertEqual(edited.getpixel((0, 0)), (255, 0, 0))
            self.assertGreater(edited.getpixel((1, 0))[2], 240)
        self.assertEqual(list(self.uploads.iterdir()), [])

    def test_stop_only_removes_completed_downloads_from_managed_run(self):
        run_id = uuid.uuid4().hex
        home = self.output.parent
        state = home / "api-server.json"
        state.write_text(json.dumps(dict(pid=os.getpid(), token=run_id, host="127.0.0.1", port=7860,
                                         output_dir=str(self.output))))
        previous_run = self.output / f"20260101-120000-123456789abc-{uuid.uuid4().hex}.png"
        previous_run.write_bytes(image_bytes("blue"))
        previous_run.with_suffix(".json").write_text("{}")
        files = []
        with patch.object(app.settings, "HOME", home), patch.dict(sys._xoptions, {RUN_OPTION: run_id}):
            for prompt in ("full download", "partial download", "never downloaded"):
                response = self.upload(prompt)
                self.assertEqual(response.status_code, 202, response.text)
                job = self.jobs[-1]
                self.assertTrue(job.wait(5))
                result = self.poll(job.id)
                self.assertEqual(result["status"], "done", result)
                files.append(self.output / result["image"]["name"])

            full, partial, _ = files
            for image, headers, expected in (
                (full, {}, 200), (partial, {"Range": "bytes=0-7"}, 206), (previous_run, {}, 200)
            ):
                self.assertEqual(self.client.get(f"/api/images/{image.name}", headers=headers).status_code, expected)
                self.assertTrue(image.is_file())

            # Stop may be invoked without the custom IMAGEGEN_OUTPUT_DIR set at start.
            with (patch.object(app.settings, "OUTPUT_DIR", home), patch.object(_api_service, "_STATE", state)):
                _api_service._stop()

        self.assertFalse(state.exists())
        self.assertFalse(full.exists())
        self.assertFalse(full.with_suffix(".json").exists())
        for image in (*files[1:], previous_run):
            self.assertTrue(image.is_file())
            self.assertTrue(image.with_suffix(".json").is_file())

    def test_generation_error_preserves_job_and_cleans_uploads(self):
        with self.assertLogs("imagegen.engine", level="ERROR"):
            response = self.upload("fail generation")
            self.assertEqual(response.status_code, 202, response.text)
            self.assertTrue(self.jobs[0].wait(5))
        failed = self.poll(response.json()["id"])
        self.assertEqual((failed["status"], failed["error"], failed["image"]), ("error", "generation failed", None))
        self.assertEqual(list(self.uploads.iterdir()), [])

    def test_rejects_bad_images_options_and_unloaded_model(self):
        for files, fields, status in [
            ([("images", ("fake.png", b"not an image", "image/png"))], {}, 400),
            (self.files * 11, {}, 400),
            (self.files, {"steps": "not a number"}, 422),
        ]:
            with self.subTest(status=status, files=len(files), fields=fields):
                self.assertEqual(self.upload("edit", files=files, **fields).status_code, status)
        with patch.object(app.engine, "status", "unloaded"):
            self.assertEqual(self.upload("edit").status_code, 409)
        self.assertEqual(list(self.uploads.iterdir()), [])

    def test_rejects_large_pixels_and_streamed_body(self):
        with patch.object(app, "_MAX_IMAGE_PIXELS", 63):
            self.assertEqual(self.upload("edit").status_code, 413)

        request = self.client.build_request("POST", "/api/generate/upload", data={"prompt": "edit"}, files=self.files)
        body = request.read()

        async def chunks():
            yield body[:-1]
            yield body[-1:]

        async def send():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app.api),
                                         base_url="http://testserver") as client:
                return await client.post(request.url.path, content=chunks(),
                                         headers={"content-type": request.headers["content-type"]})

        with patch.object(app, "_MAX_UPLOAD_BYTES", len(body) - 1):
            self.assertEqual(asyncio.run(send()).status_code, 413)
        self.assertEqual(list(self.uploads.iterdir()), [])

    def test_json_generation_still_accepts_server_paths(self):
        (self.output / "existing.png").write_bytes(image_bytes("lime"))
        response = self.client.post("/api/generate", json={"prompt": "edit", "reference_images": ["existing.png"]})
        self.assertEqual(response.status_code, 200, response.text)
        job = app.engine.job(response.json()["id"])
        self.jobs.append(job)
        self.assertTrue(job.wait(5))
        finished = self.poll(job.id)
        self.assertEqual(finished["status"], "done", finished)
        self.assertTrue((self.output / "existing.png").exists())
