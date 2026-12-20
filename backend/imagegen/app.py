"""HTTP server: REST API for the Mac app plus the MCP endpoint at /mcp."""

import contextlib
import shutil
from collections.abc import AsyncIterator
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel, Field, ValidationError
from starlette.background import BackgroundTask
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from . import __version__, catalog, downloader, settings
from ._api_outputs import download_log_for, record_download
from .engine import Engine, GenerateParams, Job
from .mcp_server import build_mcp

engine = Engine()
downloads = downloader.Downloader()
mcp = build_mcp(engine)
mcp_app = mcp.streamable_http_app(streamable_http_path="/mcp", host=settings.HOST)


@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI):
    async with mcp.session_manager.run():
        yield


api = FastAPI(title="ImageGen", version=__version__, lifespan=lifespan)


class _GenerateOptions(BaseModel):
    prompt: str
    negative_prompt: str | None = None
    aspect_ratio: str = "1:1"
    resolution: int = 1024
    width: int | None = None
    height: int | None = None
    steps: int | None = None
    seed: int | None = None
    cfg_scale: float = 1.0
    transparent: bool = False


class GenerateRequest(_GenerateOptions):
    reference_images: list[str] = Field(default_factory=list)


_MAX_UPLOAD_IMAGES = max(spec.max_reference_images for spec in catalog.MODELS.values())
_MAX_UPLOAD_BYTES = 64 * 2**20
_MAX_IMAGE_PIXELS = 16_000_000
_MULTIPART_SCHEMA = _GenerateOptions.model_json_schema()
_MULTIPART_SCHEMA["properties"]["images"] = {
    "type": "array",
    "items": {"type": "string", "format": "binary"},
    "minItems": 1,
    "maxItems": _MAX_UPLOAD_IMAGES,
}
_MULTIPART_SCHEMA["required"].append("images")


class _UploadTooLarge(MultiPartException):
    pass


async def _bounded_upload_body(request: Request) -> AsyncIterator[bytes]:
    remaining = _MAX_UPLOAD_BYTES
    async for chunk in request.stream():
        remaining -= len(chunk)
        if remaining < 0:
            raise _UploadTooLarge(f"Multipart request exceeds {_MAX_UPLOAD_BYTES // 2**20} MiB")
        yield chunk


def _save_uploads_and_submit(options: _GenerateOptions, images: list[UploadFile]) -> Job:
    with contextlib.ExitStack() as cleanup:
        directory = TemporaryDirectory(prefix="imagegen-input-")
        cleanup.callback(directory.cleanup)
        names = []
        for index, upload in enumerate(images, start=1):
            try:
                with Image.open(upload.file, formats=("PNG", "JPEG")) as image:
                    if image.width * image.height > _MAX_IMAGE_PIXELS:
                        raise _UploadTooLarge(f"Image {index} exceeds {_MAX_IMAGE_PIXELS:,} pixels")
                    suffix = "png" if image.format == "PNG" else "jpg"
                    image.verify()
            except (_UploadTooLarge, Image.DecompressionBombError) as exc:
                raise HTTPException(413, f"Image {index} exceeds {_MAX_IMAGE_PIXELS:,} pixels") from exc
            except (OSError, SyntaxError, ValueError) as exc:
                raise HTTPException(400, f"Image {index} must be a valid PNG or JPEG") from exc

            name = f"reference-{index}.{suffix}"
            upload.file.seek(0)
            with (Path(directory.name) / name).open("wb") as destination:
                shutil.copyfileobj(upload.file, destination)
            names.append(name)

        params = GenerateParams(**options.model_dump(), reference_images=names)
        job = _submit_job(params, source="api", upload_dir=directory)
        cleanup.pop_all()  # The engine now owns these files until the job finishes.
        return job


def _model_info(spec: catalog.ModelSpec) -> dict:
    state = downloads.state(spec.id)
    return {
        "id": spec.id,
        "name": spec.name,
        "repo": spec.repo,
        "url": spec.hf_url,
        "description": spec.description,
        "license": spec.license,
        "size_gb": spec.size_gb,
        "recommended_memory_gb": spec.recommended_memory_gb,
        "capabilities": list(spec.capabilities),
        "default_steps": spec.default_steps,
        "fixed_steps": spec.fixed_steps,
        "max_reference_images": spec.max_reference_images,
        "aspect_ratios": list(spec.aspect_ratios),
        "installed": downloader.is_installed(spec),
        "local_path": str(spec.local_dir),
        "download": state.public() if state else None,
    }


def _spec(model_id: str) -> catalog.ModelSpec:
    try:
        return catalog.get(model_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from None


@api.get("/api/health")
def health():
    return {"ok": True, "version": __version__}


@api.get("/api/status")
def status():
    return {
        "engine": engine.public(),
        "jobs": engine.jobs()[:20],
        "mcp_url": f"http://{settings.HOST}:{settings.PORT}/mcp",
        "output_dir": str(settings.OUTPUT_DIR),
        "free_disk_gb": round(shutil.disk_usage(settings.MODELS_DIR).free / 1e9, 1),
    }


@api.get("/api/models")
def models():
    return [_model_info(spec) for spec in catalog.MODELS.values()]


@api.post("/api/models/{model_id}/download")
def download(model_id: str):
    spec = _spec(model_id)
    downloads.start(spec)
    return _model_info(spec)


@api.post("/api/models/{model_id}/cancel-download")
def cancel_download(model_id: str):
    downloads.cancel(_spec(model_id).id)
    return {"ok": True}


@api.delete("/api/models/{model_id}")
def delete_model(model_id: str):
    spec = _spec(model_id)
    if engine.model_id == spec.id:
        engine.unload()
    downloads.cancel(spec.id)
    shutil.rmtree(spec.local_dir, ignore_errors=True)
    return _model_info(spec)


@api.post("/api/models/{model_id}/load")
def load(model_id: str):
    try:
        engine.load(_spec(model_id).id)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from None
    return engine.public()


@api.post("/api/unload")
def unload():
    engine.unload()
    return engine.public()


def _submit_job(params: GenerateParams, *, source: str, upload_dir: TemporaryDirectory | None = None) -> Job:
    try:
        return engine.submit(params, source=source, upload_dir=upload_dir)
    except (ValueError, KeyError) as exc:
        raise HTTPException(400, str(exc)) from None
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from None


@api.post("/api/generate")
def generate(req: GenerateRequest):
    return _submit_job(GenerateParams(**req.model_dump()), source="ui").public()


@api.post(
    "/api/generate/upload",
    status_code=202,
    openapi_extra={"requestBody": {"required": True, "content": {
        "multipart/form-data": {"schema": _MULTIPART_SCHEMA},
    }}},
)
async def generate_upload(request: Request):
    """Queue a prompt and one or more uploaded PNG or JPEG references."""
    content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if content_type != "multipart/form-data":
        raise HTTPException(415, "Expected multipart/form-data")

    parser = MultiPartParser(
        request.headers, _bounded_upload_body(request),
        max_files=_MAX_UPLOAD_IMAGES, max_fields=len(_GenerateOptions.model_fields),
    )
    try:
        form = await parser.parse()
    except _UploadTooLarge as exc:
        raise HTTPException(413, exc.message) from exc
    except MultiPartException as exc:
        raise HTTPException(400, exc.message) from exc

    try:
        options = {}
        images = []
        for name, value in form.multi_items():
            if name == "images" and isinstance(value, UploadFile):
                images.append(value)
            elif name in _GenerateOptions.model_fields and name not in options and isinstance(value, str):
                options[name] = value
            else:
                raise HTTPException(400, f"Unexpected or repeated form field: {name}")
        if not images:
            raise HTTPException(400, "Upload at least one image in the images field")
        try:
            generation = _GenerateOptions.model_validate(options)
        except ValidationError as exc:
            errors = [dict(error, loc=("body", *error["loc"])) for error in exc.errors()]
            raise RequestValidationError(errors) from exc
        job = await run_in_threadpool(_save_uploads_and_submit, generation, images)
        return job.public()
    finally:
        await form.close()


@api.get("/api/jobs")
def jobs():
    return engine.jobs()


@api.get("/api/jobs/{job_id}")
def job(job_id: str):
    j = engine.job(job_id)
    if not j:
        raise HTTPException(404, "Job not found")
    return j.public()


@api.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    return {"ok": engine.cancel(job_id)}


@api.get("/api/history")
def history(limit: int = 200):
    return engine.history(limit)


@api.get("/api/images/{name}")
def image(name: str, request: Request):
    path = settings.OUTPUT_DIR / name
    if path.name != name or not path.exists():
        raise HTTPException(404, "Image not found")
    download_log = download_log_for(name) if "range" not in request.headers else None
    background = BackgroundTask(record_download, download_log, name) if download_log is not None else None
    return FileResponse(path, background=background)


@api.delete("/api/images/{name}")
def delete_image(name: str):
    if not engine.delete_image(name):
        raise HTTPException(404, "Image not found")
    return {"ok": True}


# Everything not matched above (i.e. /mcp) goes to the MCP app.
api.mount("/", mcp_app)
