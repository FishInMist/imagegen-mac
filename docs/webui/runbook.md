# Web UI runbook

## Start the app

Run this command from the repository root. You need `uv` and a Python version supported by the backend (3.12 or 3.13); `uv` can provision Python during setup.

```bash
./scripts/start_web_ui.sh
```

The script installs missing dependencies from the lockfile, switches to `backend`, and starts Streamlit in the foreground. You can also invoke the script by its absolute path from any directory.

To use a different port or bind only to localhost:

```bash
STREAMLIT_SERVER_ADDRESS=127.0.0.1 STREAMLIT_SERVER_PORT=7862 ./scripts/start_web_ui.sh
```

Additional Streamlit arguments can be passed after the script name, for example `./scripts/start_web_ui.sh --server.headless true`.

File watching is disabled in `backend/.streamlit/config.toml` to avoid Streamlit probing Transformers lazy imports. Restart the server after editing code. If launching from a different directory, pass `--server.fileWatcherType none` explicitly.

Keep this terminal running. Open **http://localhost:7861** on the host Mac. From another machine on the same network, open **http://<mac-lan-ip>:7861**, replacing `<mac-lan-ip>` with the Mac's local IP address from System Settings → Network → your connection → Details.

The explicit address and port flags matter: Streamlit's defaults are separate from the engine's settings. `0.0.0.0` is a listening address, not the address to enter in a browser.

To allow access only from the host Mac, set `STREAMLIT_SERVER_ADDRESS=127.0.0.1`. The app has no login; use the network binding only on a trusted network.

## Generate your first image

1. In the Models sidebar, click **Download** for Qwen-Image 2.1. Progress refreshes automatically. The model download is approximately 33 GB; the catalog recommends at least 48 GB RAM.
2. When the download finishes, click **Load**. Wait for the engine status to become `ready`.
3. Enter a prompt, choose an aspect ratio and quality, and click **Generate**. Start with **draft** to check that the workflow works.
4. Watch the Queue for progress. Click the job's **Cancel** button to stop it.
5. The completed image appears above History. History refreshes automatically; **Reuse** copies saved generation settings into the form, and **Delete** removes the image and its metadata.

A seed of `-1` requests a random seed. Reference images are optional (up to 10 for Qwen-Image 2.1). The UI saves uploaded references in the output directory. CFG scale is applied when a negative prompt is present; otherwise it uses `1.0`.

## Monitor the server Mac

The **Server Mac** sidebar refreshes every five seconds, including during generation. It shows unified memory used and total, macOS memory pressure, GPU utilization, the hottest readable GPU temperature sensor, and disk swap used versus currently allocated. These readings describe the host, not the browser or just ImageGen. GPU utilization is separate from the engine's GPU memory reading.

No `sudo` or extra packages are needed. Sensors vary by macOS version and Mac model; a missing reading shows **Unavailable** rather than zero.

## Configuration

Set environment variables in the terminal **before** starting Streamlit. For example:

```bash
export IMAGEGEN_HOME="$HOME/Library/Application Support/ImageGen"
export IMAGEGEN_MODELS_DIR="$IMAGEGEN_HOME/models"
export IMAGEGEN_OUTPUT_DIR="$HOME/Pictures/ImageGen"
```

| Setting | Default / behavior |
| --- | --- |
| `IMAGEGEN_HOME` | `~/Library/Application Support/ImageGen` |
| `IMAGEGEN_MODELS_DIR` | `$IMAGEGEN_HOME/models` |
| `IMAGEGEN_OUTPUT_DIR` | `~/Pictures/ImageGen`; generated PNGs, JSON metadata, and uploaded references |
| `HF_TOKEN` | Optional Hugging Face token, read at startup |
| `HF_ENDPOINT` | `https://huggingface.co` |
| `IMAGEGEN_GPU_MEMORY_LIMIT_GB` | Optional GPU memory cap in GB; leave unset for automatic limits |
| `STREAMLIT_SERVER_ADDRESS` | Alternative to `--server.address` |
| `STREAMLIT_SERVER_PORT` | Alternative to `--server.port` |

If a download requires authentication, set `HF_TOKEN` privately in the launch environment and restart the app. The Settings section reports whether a token is set without displaying it.

Storage paths shown in Settings belong to the server Mac. Remote browsers cannot open those directories on their own machines.

## Stop and restart

Press **Ctrl+C** in the terminal running Streamlit. Restart with the same launch command.

Stopping the server stops its engine and in-memory job queue. Saved images and model downloads remain on disk. Interrupted model downloads can be resumed with **Download** after restarting; load the model again before generating.

All browser sessions connected to this Streamlit process share one model engine and queue. Closing a browser tab does not stop the server.

## Running alongside the native app or REST API

The web UI creates its own engine directly; it does **not** require the FastAPI server. To run REST/MCP separately, use these commands from the repo root:

```bash
./scripts/start_api.sh
./scripts/stop_api.sh
```

The start script runs the API in the background, loads the already-downloaded Qwen-Image 2.1 model, and returns when it is ready. It does not download the weights. If the weights are missing, download them from the web UI without loading the model there, then retry. API logs are in `$IMAGEGEN_HOME/api-server.log`.

The stop script unloads the model and stops only the API process managed by these scripts. It does not wait for generation jobs to finish. After stopping, it removes the PNGs and metadata for images that this API run generated and served in a full download. Images that were not downloaded, were requested only with byte ranges, or came from another run or the web or native UI are kept. If you set `IMAGEGEN_HOME` for startup, use the same value when stopping.

The two processes have separate model state and queues. Loading a model in both consumes memory twice, so avoid doing so unless the machine has sufficient memory. They use the same storage paths by default. Restarting the web UI leaves the separate REST/MCP process running.

The API defaults to `0.0.0.0:7860`. Use `IMAGEGEN_HOST=127.0.0.1 ./scripts/start_api.sh` to keep it local, or set `IMAGEGEN_PORT` to choose a port. These variables don't configure Streamlit. Only expose the API to a trusted network.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| `uv` is unavailable | Install `uv`, reopen the terminal, and retry setup. |
| Dependency or download request fails | Check internet access and available disk space. For Hugging Face authentication errors, check `HF_TOKEN` and repository access. |
| Port 7861 is already in use | Stop the existing server or launch with `--server.port 7862`, then open that port in the browser. |
| Another machine cannot connect | Confirm both machines can reach each other, use the Mac's LAN IP and correct port, and check the macOS firewall permits the server connection. |
| Generate reports no model loaded | Download and load the model in this web UI; a model loaded in the native app belongs to a separate engine. |
| `Qwen3VLVideoProcessor requires the Torchvision library` | Stop Streamlit, run `uv sync --locked` in `backend`, and restart. Torchvision is a required backend dependency. |
| Repeated `Examining the path of transformers...` tracebacks | Launch from `backend` so the checked-in Streamlit configuration is read, or add `--server.fileWatcherType none`. |
| Loading or generation fails | Read the Engine message or job error and the launch terminal. Try draft quality, stop other model processes, and check available memory. |
| Model Delete is disabled | Wait for loading, downloading, and queued/running generation work to finish. Cancel downloads or jobs where appropriate. |
| The Settings log is empty or missing | Check the launch terminal. The standalone UI does not configure its own `engine.log` file; the displayed file may come from another launcher. |
