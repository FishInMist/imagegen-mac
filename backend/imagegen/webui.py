"""Streamlit web UI for ImageGen.

Run from the ``backend/`` directory:

    uv run python -m streamlit run imagegen/webui.py --server.address 0.0.0.0 --server.port 7861

The UI talks directly to the shared ``Engine`` (same class the FastAPI REST API and
MCP server use), so generation, model loading, downloads and memory guards all behave
identically to the native macOS app.
"""

import shutil
import uuid
from pathlib import Path

# Ensure ``imagegen`` is importable when launched with the documented Streamlit command.
import streamlit as st
from PIL import Image

from imagegen.catalog import MODELS, get
from imagegen.downloader import Downloader, is_installed
from imagegen.engine import Engine, GenerateParams, max_resolution
from imagegen.host_metrics import HostMetrics, read_host_metrics
from imagegen import settings

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------

st.set_page_config(page_title="ImageGen Web UI", layout="wide")

# Keep the result visible on short screens as well as narrow windows. Scope the
# rule to the result container so gallery thumbnails retain their own layout.
st.html("""
<style>
.st-key-generated_preview [data-testid="stImage"] img {
    max-height: min(60vh, 560px);
    max-width: 100%;
    width: auto;
    object-fit: contain;
}
</style>
""")

# ---------------------------------------------------------------------------
# Share one engine and downloader across browser sessions and reruns. Creating an
# engine per session leaks worker threads and duplicates model weights in memory.
# ---------------------------------------------------------------------------

@st.cache_resource
def resources():
    return Engine(), Downloader()


engine, downloads = resources()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

QUALITY_RES: dict[str, int] = {"draft": 512, "standard": 1024, "high": 2048}


def quality_resolution(quality: str) -> int:
    base = QUALITY_RES.get(quality, 1024)
    return min(base, max_resolution())


def aspect_ratios_for_model(model_id: str) -> list[str]:
    try:
        return list(get(model_id).aspect_ratios.keys())
    except KeyError:
        return ["1:1"]


# ---------------------------------------------------------------------------
# Sidebar: model picker + engine status
# ---------------------------------------------------------------------------

@st.fragment(run_every="1s")
def render_sidebar():
    st.header("Models", divider=True)

    for spec in MODELS.values():
        installed = is_installed(spec)
        dl_state = downloads.state(spec.id)

        with st.expander(spec.name, expanded=not installed):
            st.caption(f"{spec.size_gb:.1f} GB · {spec.recommended_memory_gb} GB+ RAM")
            st.caption(spec.repo)

            if installed:
                st.success("Downloaded", icon="✅")
            elif dl_state and dl_state.status == "downloading":
                frac = min(1.0, max(0.0, dl_state.bytes_done / dl_state.bytes_total)) if dl_state.bytes_total else 0.0
                st.progress(frac, text=f"Downloading {dl_state.current_file or ''}")
                done_mb = dl_state.bytes_done / 1e6
                total_mb = dl_state.bytes_total / 1e6
                speed_mbps = dl_state.speed_bps / 1e6
                st.caption(f"{done_mb:.0f} / {total_mb:.0f} MB  ({speed_mbps:.1f} MB/s)")
                if st.button("Cancel", key=f"cancel-dl-{spec.id}", width="stretch"):
                    downloads.cancel(spec.id)
                    st.rerun()
            elif dl_state and dl_state.status == "error" and dl_state.error:
                st.error(f"Download failed: {dl_state.error}", icon="⚠️")

            if not installed and not (dl_state and dl_state.status == "downloading"):
                if st.button("Download", key=f"dl-{spec.id}", width="stretch"):
                    downloads.start(spec)
                    st.rerun()

            loaded = engine.model_id == spec.id and engine.status == "ready"
            if loaded:
                if st.button("Unload", key=f"unload-{spec.id}", width="stretch",
                             disabled=any(j["status"] in ("queued", "running") for j in engine.jobs())):
                    engine.unload()
                    st.rerun()
            elif engine.status == "loading":
                st.caption("Loading model…")
            elif not installed:
                st.button("Load", disabled=True, key=f"load-{spec.id}", width="stretch")
            else:
                if st.button("Load", key=f"load-{spec.id}", width="stretch"):
                    engine.load(spec.id)
                    st.rerun()

            if st.button("Delete", key=f"del-{spec.id}", width="stretch",
                         disabled=engine.status == "loading" or any(j["status"] in ("queued", "running") for j in engine.jobs())
                         or bool(dl_state and dl_state.status == "downloading")):
                if engine.model_id == spec.id:
                    engine.unload()
                downloads.cancel(spec.id)
                try:
                    if spec.local_dir.exists():
                        shutil.rmtree(spec.local_dir)
                except OSError as exc:
                    st.error(str(exc))
                    st.stop()
                st.rerun()

    st.divider()

    st.header("Engine", divider=True)
    pub = engine.public()
    st.caption(f"Model: {pub.get('model_id') or 'none'}")
    st.caption(f"Status: {pub.get('status')}")
    st.caption(pub.get("message", ""))
    st.caption(f"Device: {pub.get('device') or 'n/a'}")
    gpu = pub.get("gpu_memory_gb")
    if gpu is not None:
        st.caption(f"GPU memory: {gpu:.1f} / {pub.get('gpu_memory_limit_gb', 0):.1f} GB")
    st.caption(f"Max resolution: {pub.get('max_resolution')}")


@st.cache_data(ttl=5, show_spinner=False)
def host_metrics() -> HostMetrics:
    return read_host_metrics()


def format_swap_bytes(size: int) -> str:
    if size >= 2**30:
        return f"{size / 2**30:.2f} GiB"
    return f"{size / 2**20:.2f} MiB"


@st.fragment(run_every="5s")
def render_host_status():
    st.header("Server Mac", divider=True)
    metrics = host_metrics()

    if metrics.memory is None:
        st.caption("System memory: Unavailable")
    else:
        used, total = metrics.memory
        st.caption(f"System memory: {used / 2**30:.1f} / {total / 2**30:.1f} GiB used")
    if metrics.memory_pressure is not None:
        st.caption(f"Memory pressure: {metrics.memory_pressure}")

    gpu = metrics.gpu_utilization
    st.caption(f"GPU usage: {gpu:.0f}%" if gpu is not None else "GPU usage: Unavailable")
    temperature = metrics.gpu_temperature
    st.caption(f"GPU temperature: {temperature:.1f} °C" if temperature is not None else "GPU temperature: Unavailable")

    if metrics.swap is None:
        st.caption("Disk swap: Unavailable")
    elif metrics.swap == (0, 0):
        st.caption("Disk swap: 0 MiB used (none allocated)")
    else:
        used, allocated = metrics.swap
        st.caption(f"Disk swap: {format_swap_bytes(used)} used / {format_swap_bytes(allocated)} allocated")


with st.sidebar:
    render_sidebar()
    render_host_status()
    st.markdown("[Generation](#generation) · [History](#history) · [Settings](#settings)")


# ---------------------------------------------------------------------------
# Main: generation form
# ---------------------------------------------------------------------------

st.header("Generation")

# Apply history settings before creating widgets on the next rerun.
pending = st.session_state.pop("reuse_settings", {})
for key, value in pending.items():
    st.session_state[key] = value

model_spec = get(engine.model_id) if engine.model_id else next(iter(MODELS.values()))
form_defaults = {
    "prompt": "", "negative_prompt": "", "aspect_ratio": "1:1",
    "quality": "standard", "steps": model_spec.default_steps, "seed": -1,
    "cfg_scale": 1.0, "transparent": False,
}
for key, value in form_defaults.items():
    st.session_state.setdefault(key, value)

model_id = engine.model_id
aspects = aspect_ratios_for_model(model_spec.id)
if st.session_state.aspect_ratio not in aspects:
    st.session_state.aspect_ratio = aspects[0]

with st.form("generate"):
    st.text_area("Prompt", key="prompt", height=80, placeholder="Describe the image you want...")
    col1, col2 = st.columns(2)
    with col1:
        st.text_area("Negative prompt", key="negative_prompt", height=60,
                     placeholder="Things to avoid (optional)")
        st.selectbox("Aspect ratio", options=aspects, key="aspect_ratio")
    with col2:
        st.selectbox("Quality", options=["draft", "standard", "high"], key="quality")
        if model_spec.fixed_steps:
            st.number_input("Steps", value=model_spec.default_steps, disabled=True)
        else:
            st.number_input("Steps", min_value=1, max_value=100, key="steps")
    col3, col4 = st.columns(2)
    with col3:
        st.number_input("Seed", min_value=-1, key="seed",
                        help="-1 = random")
        st.slider("CFG scale", min_value=1.0, max_value=10.0,
                  step=0.1, key="cfg_scale")
    with col4:
        st.checkbox("Transparent (RGBA)", key="transparent")
        st.file_uploader(f"Reference images (optional, max {model_spec.max_reference_images})",
                         type=["png", "jpg", "jpeg"], accept_multiple_files=True,
                         key="refs",
                         help="Images are saved to the output folder and passed as references.")

    submitted = st.form_submit_button("Generate", width="stretch")

if submitted:
    saved_refs = []
    try:
        if not st.session_state.prompt.strip():
            raise ValueError("Enter a prompt.")
        if engine.status not in ("ready", "loading"):
            raise ValueError("Load a model before generating.")
        uploads = st.session_state.refs or []
        if len(uploads) > model_spec.max_reference_images:
            raise ValueError(f"This model accepts at most {model_spec.max_reference_images} reference images.")
        for upload in uploads:
            # Decode before writing; never trust a client-provided filename.
            with Image.open(upload) as image:
                image.load()
                path = settings.OUTPUT_DIR / f"reference-{uuid.uuid4().hex}.png"
                saved_refs.append(path)
                image.save(path, format="PNG")
        params = GenerateParams(
            prompt=st.session_state.prompt.strip(),
            negative_prompt=st.session_state.negative_prompt.strip() or None,
            aspect_ratio=st.session_state.aspect_ratio,
            resolution=quality_resolution(st.session_state.quality),
            steps=model_spec.default_steps if model_spec.fixed_steps else int(st.session_state.steps),
            seed=int(st.session_state.seed),
            cfg_scale=float(st.session_state.cfg_scale) if st.session_state.negative_prompt.strip() else 1.0,
            transparent=st.session_state.transparent,
            reference_images=[str(path.resolve()) for path in saved_refs],
        )
        job = engine.submit(params, source="webui")
        st.session_state.active_job_id = job.id
    except (ValueError, RuntimeError, OSError) as exc:
        for path in saved_refs:
            path.unlink(missing_ok=True)
        st.error(str(exc))


@st.fragment(run_every="1s")
def render_jobs():
    active_job_id = st.session_state.get("active_job_id")
    job = engine.job(active_job_id) if active_job_id else None
    if job:
        snapshot = job.public()
        if snapshot["status"] == "done" and snapshot["image"]:
            img = snapshot["image"]
            if Path(img["path"]).is_file():
                # Bound both dimensions; stretching to the wide page makes
                # portrait results particularly tall. Preserve original files.
                scale = min(1.0, 720 / img["width"], 560 / img["height"])
                with st.container(key="generated_preview"):
                    st.image(img["path"], caption=f"{img['width']} × {img['height']} · {img['duration_s']}s · Seed {img['seed']} · {img['steps']} steps",
                             width=max(1, round(img["width"] * scale)))
        elif snapshot["status"] == "error":
            st.error(snapshot["error"] or "Generation failed")
        elif snapshot["status"] == "cancelled":
            st.info("Generation cancelled")
    active_queue = [j for j in engine.jobs() if j["status"] in ("queued", "running")]
    if active_queue:
        st.subheader("Queue")
        for j in active_queue:
            st.caption(f"Job {j['id']} — {j['stage']}")
            fraction = j["step"] / j["total_steps"] if j["total_steps"] else 0.0
            st.progress(min(1.0, max(0.0, fraction)), text=f"{j['step']}/{j['total_steps']} steps")
            if st.button("Cancel", key=f"cancel-job-{j['id']}"):
                engine.cancel(j["id"])
                st.rerun()


render_jobs()

# ---------------------------------------------------------------------------
# History & gallery
# ---------------------------------------------------------------------------

@st.fragment(run_every="5s")
def render_history():
    st.header("History")

    # Persist gallery state
    if "gallery_page" not in st.session_state:
        st.session_state.gallery_page = 0

    history = engine.history(limit=200)
    gallery_page = min(st.session_state.gallery_page, max(0, (len(history) - 1) // 20))
    st.session_state.gallery_page = gallery_page
    items_per_page = 20
    start = gallery_page * items_per_page
    end = start + items_per_page
    page_items = history[start:end]

    if page_items:
        cols = st.columns(4)
        for idx, meta in enumerate(page_items):
            with cols[idx % 4]:
                path = meta.get("path", "")
                if Path(path).is_file():
                    st.image(path, width="stretch")
                    st.caption(f"Seed: {meta.get('seed')}")
                    st.caption(f"{meta.get('width')}×{meta.get('height')} · {meta.get('duration_s')}s")
                    col_del, col_use = st.columns(2)
                    with col_del:
                        if st.button("Delete", key=f"del-img-{meta['name']}", width="stretch"):
                            engine.delete_image(meta["name"])
                            st.rerun()
                    with col_use:
                        if st.button("Reuse", key=f"use-img-{meta['name']}", width="stretch"):
                            st.session_state.reuse_settings = {
                                "prompt": meta.get("prompt", ""),
                                "negative_prompt": meta.get("negative_prompt") or "",
                                "aspect_ratio": meta.get("aspect_ratio", "1:1"),
                                "transparent": meta.get("transparent", False),
                                "seed": meta.get("seed") if meta.get("seed") is not None else -1,
                                "steps": max(1, min(100, meta.get("steps") or model_spec.default_steps)),
                                "cfg_scale": max(1.0, min(10.0, float(meta.get("cfg_scale", 1.0)))),
                                "quality": "draft" if meta.get("resolution", 1024) <= 512 else "standard" if meta.get("resolution", 1024) <= 1024 else "high",
                            }
                            st.rerun()
    else:
        st.caption("No images yet. Generate one to see it here.")

    if history:
        total_pages = (len(history) + items_per_page - 1) // items_per_page
        if total_pages > 1:
            col_prev, col_next = st.columns(2)
            with col_prev:
                if st.button("← Previous", disabled=gallery_page == 0, width="stretch"):
                    st.session_state.gallery_page -= 1
                    st.rerun()
            with col_next:
                if st.button("Next →", disabled=gallery_page >= total_pages - 1, width="stretch"):
                    st.session_state.gallery_page += 1
                    st.rerun()


render_history()

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

st.header("Settings")

col_a, col_b = st.columns(2)
with col_a:
    st.caption(f"Engine host: {settings.HOST}")
    st.caption(f"Engine port: {settings.PORT}")
    st.caption(f"Streamlit port: {st.get_option('server.port')}")

with col_b:
    st.caption(f"Output dir: {settings.OUTPUT_DIR}")
    st.caption(f"Models dir: {settings.MODELS_DIR}")

st.caption("Storage paths refer to the machine running ImageGen.")

# HF token
st.caption(f"HF token set: {'yes' if settings.HF_TOKEN else 'no'}")
st.caption("The Hugging Face token is read from the HF_TOKEN environment variable. "
           "Set it before starting the engine (e.g. ``export HF_TOKEN=your-token``). "
           "It is not stored persistently in the web UI.")

# Engine memory limits
st.caption(f"GPU memory limit: {settings.GPU_MEMORY_LIMIT_GB or 'default (total - 30%, 12 GB free)'}")
st.caption(f"Max resolution (memory-capped): {max_resolution()}")

# Engine log tail
st.caption("Engine log: {}".format(settings.HOME / "engine.log"))
if st.button("Refresh log", width="stretch"):
    st.rerun()

log_path = settings.HOME / "engine.log"
try:
    if log_path.exists():
        lines = log_path.read_text().splitlines()[-50:]
        st.text_area("Engine log (last 50 lines)", value="\n".join(lines), height=200,
                     disabled=True)
except OSError:
    st.caption("Could not read engine log.")
