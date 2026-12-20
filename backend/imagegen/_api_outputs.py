"""Track fully served outputs from an API process managed by the launch scripts."""

import logging
import re
import sys
from pathlib import Path

from . import settings

RUN_OPTION = "imagegen_api_server"
_RUN_ID = re.compile(r"[0-9a-f]{32}")
log = logging.getLogger(__name__)


def _run_id() -> str | None:
    value = sys._xoptions.get(RUN_OPTION)
    return value if isinstance(value, str) and _RUN_ID.fullmatch(value) else None


def _owns(name: str, run_id: str) -> bool:
    return re.fullmatch(rf"[0-9]{{8}}-[0-9]{{6}}-[0-9a-f]{{12}}-{run_id}\.png", name) is not None


def _download_log(run_id: str) -> Path:
    return settings.HOME / f"api-downloads-{run_id}.txt"


def tag_output(stem: str) -> str:
    run_id = _run_id()
    return f"{stem}-{run_id}" if run_id else stem


def download_log_for(name: str) -> Path | None:
    run_id = _run_id()
    return _download_log(run_id) if run_id and _owns(name, run_id) else None


def record_download(download_log: Path, name: str) -> None:
    try:
        with download_log.open("ab", buffering=0) as stream:
            stream.write(f"{name}\n".encode("ascii"))
    except OSError:
        log.exception("Could not record completed download of %s; keeping the output", name)


def clean_downloaded(output_dir: Path, run_id: str) -> int:
    if not _RUN_ID.fullmatch(run_id):
        return 0
    download_log = _download_log(run_id)
    try:
        names = set(download_log.read_text().splitlines())
    except FileNotFoundError:
        return 0

    removed = 0
    for name in names:
        if not _owns(name, run_id):
            continue
        image = output_dir / name
        try:
            image.unlink()
        except FileNotFoundError:
            pass
        else:
            removed += 1
        image.with_suffix(".json").unlink(missing_ok=True)
    download_log.unlink()
    return removed
