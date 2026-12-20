# ImageGen Web UI — Design

## Goal

A browser-accessible web UI for ImageGen's Qwen-Image 2.1 engine, reachable on `0.0.0.0` so the model can be used from any machine on the network (e.g. a PC). The UI mirrors the native macOS app's core workflow.

## Decision: standalone Streamlit server

A standalone Streamlit app (`backend/imagegen/webui.py`) that imports the existing `Engine` class directly, rather than mounting inside the FastAPI process via `stlit`.

**Rationale:**
- The `Engine` class is synchronous and threaded (background worker + daemon load thread). Streamlit re-runs the script on interaction but keeps the process alive, so persisting one process-wide `Engine` with `st.cache_resource` across reruns and browser sessions works cleanly with no async scaffolding.
- `stlit` (Streamlit inside FastAPI) is newer and couples Streamlit's aggressive re-run semantics to FastAPI's lifespan. If the FastAPI process restarts, both the REST API and the web UI go down.
- Standalone = process isolation: a web UI restart stops its own engine and jobs but leaves the separate REST/MCP process running. Running both processes with loaded models duplicates model memory.

## Architecture

```
backend/imagegen/
├── webui.py              ← new: Streamlit Web UI
├── app.py                ← existing: FastAPI REST + MCP (0.0.0.0:7860)
├── engine.py             ← shared: Engine class (threaded worker)
├── catalog.py            ← shared: ModelSpec + MODELS
├── downloader.py         ← shared: Downloader (resumable HF downloads)
├── settings.py           ← shared: HOST (0.0.0.0), PORT, OUTPUT_DIR, MODELS_DIR
└── mcp_server.py         ← existing: MCP tools
```

**Network layout:**

| Server | Port | Binding | Purpose |
| --- | --- | --- | --- |
| FastAPI engine (`app.py`) | 7860 | `0.0.0.0` (default) | REST API + MCP for native app & agents |
| Streamlit web UI (`webui.py`) | 7861 | `0.0.0.0` (flag) | Browser-based image generation UI |

Both bind `0.0.0.0` by default. The Streamlit port is controlled by `--server.port` (or `STREAMLIT_SERVER_PORT`).

## Web UI feature scope

Mirrors the native app via the same `Engine` methods:

### 1. Model picker
- List models from `catalog.MODELS` (currently `qwen-image-2.1`).
- Show download state via `downloader.Downloader.state(spec.id)` (progress fraction, speed, error).
- **Install** → `downloads.start(spec)` (resumable, background thread).
- **Cancel download** → `downloads.cancel(spec.id)`.
- **Delete model** → remove `spec.local_dir` only when no download, load, or generation is active. The downloader has no remove method.
- **Load** → `engine.load(model_id)` (non-blocking, background thread).
- **Unload** → `engine.unload()`.
- Show engine status: `engine.public()` → model id, status, message, device, gpu memory, max resolution.

### 2. Generation form
Inputs mapped to `GenerateParams`:
- `prompt` (required)
- `negative_prompt` (optional)
- `aspect_ratio` — from `spec.aspect_ratios` keys (1:1, 4:3, 3:4, 3:2, 2:3, 16:9, 9:16)
- `resolution` — quality preset: `draft` 512, `standard` 1024, `high` min(2048, `max_resolution()`)
- `steps` — custom override (model default otherwise, capped at 100)
- `seed` — optional, random if empty/negative
- `cfg_scale` — only meaningful with negative prompt (native app uses 1.0 when no negative prompt)
- `transparent` (bool) — adds RGBA prefix/suffix to prompt

Reference images:
- `st.file_uploader` (multiple) → save to `settings.OUTPUT_DIR` → pass resolved paths to engine.
- Limit: `spec.max_reference_images` (10 for Qwen-Image 2.1).

Submit → `engine.submit(params, source="webui")` → returns `Job`.

### 3. Job queue & progress
- Poll jobs in a timed `st.fragment(run_every="1s")`; downloads and model status refresh in a separate fragment.
- Render progress and cancellation controls on each refresh without blocking script execution.
- Cancel → `engine.cancel(job.id)`.
- On done: show `st.image(job.image["path"])` with metadata (seed, steps, duration, resolution).

### 4. History & gallery
- `Engine.history(limit=200)` — scans `settings.OUTPUT_DIR/*.json`, newest first.
- Display thumbnails via `st.image(path)`.
- Delete → `Engine.delete_image(name)` (PNG + JSON).
- Reuse settings → populate form fields from metadata (prompt, negative prompt, aspect ratio, transparent, seed, steps, resolution).

### 5. Settings
- **Port** — displayed (Engine port; Streamlit port is separate via `--server.port`).
- **HF token** — stored via `Keychain` in the native app; the web UI has no Keychain. Store in a session-level setting or env var `HF_TOKEN`. For the web UI, read `HF_TOKEN` from env and display it (masked). Note: the web UI's `downloader` uses `settings.HF_TOKEN` which reads from env, so setting `HF_TOKEN` in the environment is sufficient.
- **Storage paths** — display `OUTPUT_DIR` and `MODELS_DIR` on the server. Browsers on remote machines cannot open these server directories.
- **Engine log** — tail `settings.HOME / "engine.log"` (the file the engine writes to).
- **Memory info** — display `total_memory_gb`, `gpu_memory_limit_gb`, `max_resolution`.

## Technical considerations

### Thread safety
- `Engine` has an internal `threading.RLock`. The engine and downloader are created once per process with `st.cache_resource` and shared across sessions. Background daemon threads (worker + load) persist across Streamlit reruns.
- `downloader.Downloader` uses its own threads for downloads; state is read during fragment refreshes. Downloader state is mutable, so progress is clamped when displayed.

### Streaming progress
- Use timed fragments (Streamlit 1.37+) for progress and history. A sleep loop blocks script execution and prevents controls below it from rendering.

### Image display
- `st.image(path)` loads local files by path (works with absolute paths).

### File uploads
- `st.file_uploader(..., type=["png", "jpg", "jpeg"], accept_multiple=True)` → `st.session_state` holds `UploadedFile` objects; write to `settings.OUTPUT_DIR` with timestamped names; pass resolved paths to `GenerateParams.reference_images`.

### Memory guards
- All inherited from `Engine`: GPU memory cap (`IMAGEGEN_GPU_MEMORY_LIMIT_GB`), size cap (`max_resolution()`), and macOS memory-pressure check (`memory_pressure_critical()`). No additional changes needed.

## Runbook

```bash
cd backend
uv sync                               # install locked dependencies
uv run python -m streamlit run imagegen/webui.py \
  --server.address 0.0.0.0 \
  --server.port 7861
```

The FastAPI engine can run separately (or alongside via `uv run python -m imagegen --port 7860`). Both bind `0.0.0.0`.

## Out of scope (not touched)
- `app/` (SwiftUI native app) — left as-is; its `127.0.0.1` client binding is local IPC and unaffected.
- `README.md` — left as-is.
- MCP server — unchanged; continues serving agents on `0.0.0.0:7860/mcp`.
