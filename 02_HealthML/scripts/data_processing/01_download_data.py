# ==============================================================================
# FILE: scripts/data_processing/01_download_data.py
# PURPOSE: Phase-aware clinical dataset downloader with SHA-256 provenance:
#          - Phase 1: 70,000-patient Cardiovascular Clinical Exam (OpenML 45547)
#          - Phase 2: 253,680-record CDC BRFSS Health Indicators (UCI ID 891)
# ==============================================================================

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TransferSpeedColumn,
)
from sklearn.datasets import fetch_openml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    CLINICAL_DISCLAIMER,
    HTTP_MAX_RETRIES,
    HTTP_RETRY_BACKOFF_SECONDS,
    HTTP_TIMEOUT_SECONDS,
    HTTP_USER_AGENT,
    PHASE_CONFIG,
    PROVENANCE_MANIFEST_PATH,
    RAW_FILE_PATH,
    ensure_project_dirs,
)
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_openml_phase1(dest: Path, data_id: int, logger: Any) -> tuple[int, float]:
    """Fetch OpenML dataset by numeric ID via scikit-learn and persist as raw CSV."""
    t0 = time.perf_counter()
    with Progress(
        SpinnerColumn(),
        TextColumn("[cyan]{task.description}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        progress.add_task(f"Fetching OpenML Dataset ID {data_id} (70,000 exam records)...", total=None)
        bunch: Any = fetch_openml(data_id=data_id, as_frame=True, parser="auto")

    frame: pd.DataFrame
    if bunch.frame is not None:
        frame = bunch.frame.copy()
    else:
        frame = pd.concat([bunch.data, bunch.target], axis=1)

    dest.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(dest, index=False)
    elapsed = time.perf_counter() - t0
    size_bytes = dest.stat().st_size
    logger.info(
        "DOWNLOADED | source=openml | data_id=%d | rows=%d | cols=%d | bytes=%d | elapsed=%.2fs",
        data_id,
        len(frame),
        frame.shape[1],
        size_bytes,
        elapsed,
    )
    return size_bytes, elapsed


def _download_http_csv_phase2(
    url: str,
    fallback_zip_url: str | None,
    dest: Path,
    logger: Any,
) -> tuple[int, float, str]:
    """Stream-download UCI CSV with live byte progress bar and optional ZIP fallback."""
    session = requests.Session()
    session.headers.update({"User-Agent": HTTP_USER_AGENT})
    dest.parent.mkdir(parents=True, exist_ok=True)

    last_error = "unknown error"
    for attempt in range(1, HTTP_MAX_RETRIES + 1):
        t0 = time.perf_counter()
        try:
            with session.get(url, stream=True, timeout=HTTP_TIMEOUT_SECONDS) as resp:
                resp.raise_for_status()
                total_bytes = int(resp.headers.get("Content-Length", "0") or 0)
                with Progress(
                    SpinnerColumn(),
                    TextColumn("[cyan]{task.description}"),
                    BarColumn(bar_width=30),
                    TaskProgressColumn(),
                    DownloadColumn(),
                    TransferSpeedColumn(),
                    TimeElapsedColumn(),
                    console=console,
                ) as progress:
                    task_id = progress.add_task(
                        "Downloading UCI CDC Health Indicators CSV",
                        total=total_bytes if total_bytes > 0 else None,
                    )
                    with dest.open("wb") as fh:
                        for chunk in resp.iter_content(chunk_size=65536):
                            if chunk:
                                fh.write(chunk)
                                progress.advance(task_id, len(chunk))

            size_bytes = dest.stat().st_size
            if size_bytes < 10_000:
                raise ValueError(f"Downloaded file unexpectedly small ({size_bytes} bytes)")
            elapsed = time.perf_counter() - t0
            logger.info(
                "DOWNLOADED | source=uci_csv | url=%s | bytes=%d | elapsed=%.2fs",
                url,
                size_bytes,
                elapsed,
            )
            return size_bytes, elapsed, url
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            logger.warning("RETRY (%d/%d) | url=%s | error=%s", attempt, HTTP_MAX_RETRIES, url, last_error)
            if attempt < HTTP_MAX_RETRIES:
                console.print(f"  [yellow]↻ RETRY ({attempt}/{HTTP_MAX_RETRIES})[/yellow] {last_error}")
                time.sleep(HTTP_RETRY_BACKOFF_SECONDS * attempt)

    if fallback_zip_url:
        console.print(f"  [yellow]↻ Trying UCI ZIP fallback:[/yellow] {fallback_zip_url}")
        t0 = time.perf_counter()
        resp = session.get(fallback_zip_url, timeout=HTTP_TIMEOUT_SECONDS * 2)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            csv_members = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_members:
                raise ValueError(f"No CSV file found inside fallback ZIP: {fallback_zip_url}")
            with zf.open(csv_members[0]) as src, dest.open("wb") as out:
                out.write(src.read())
        elapsed = time.perf_counter() - t0
        size_bytes = dest.stat().st_size
        logger.info(
            "DOWNLOADED | source=uci_zip_fallback | url=%s | bytes=%d | elapsed=%.2fs",
            fallback_zip_url,
            size_bytes,
            elapsed,
        )
        return size_bytes, elapsed, fallback_zip_url

    raise RuntimeError(f"Failed to download Phase 2 dataset: {last_error}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download raw clinical dataset for the active 02_HealthML phase."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download raw dataset even if already cached locally.",
    )
    args = parser.parse_args()

    ensure_project_dirs()
    logger = get_file_logger("01_download_data", f"01_download_data_phase{ACTIVE_PHASE}")
    t_start = time.perf_counter()

    print_banner(
        f"01_download_data — {PHASE_CONFIG['name']}",
        [
            f"[cyan]Dataset:[/cyan] {PHASE_CONFIG['dataset_name']}",
            f"[cyan]Expected Scale:[/cyan] {int(PHASE_CONFIG['expected_rows']):,} records",
            f"[cyan]License:[/cyan] {PHASE_CONFIG['license']}",
            f"[cyan]Target:[/cyan] {PHASE_CONFIG['raw_target_col']} — {PHASE_CONFIG['target_description']}",
            f"[dim]{CLINICAL_DISCLAIMER}[/dim]",
        ],
        border_style="bright_cyan",
    )

    source_used = str(PHASE_CONFIG["source_url"])
    if RAW_FILE_PATH.exists() and RAW_FILE_PATH.stat().st_size > 10_000 and not args.force:
        status = "SKIPPED"
        size_bytes = RAW_FILE_PATH.stat().st_size
        elapsed = 0.0
        console.print(
            f"  [blue]↷ SKIPPED[/blue] Cached raw file found ({size_bytes / (1024 * 1024):.2f} MB): "
            f"{RAW_FILE_PATH.relative_to(PROJECT_ROOT)}"
        )
        logger.info("SKIPPED | path=%s | bytes=%d", RAW_FILE_PATH, size_bytes)
    else:
        status = "DOWNLOADED"
        if PHASE_CONFIG["source_type"] == "openml":
            size_bytes, elapsed = _download_openml_phase1(
                dest=RAW_FILE_PATH,
                data_id=int(PHASE_CONFIG["openml_data_id"]),
                logger=logger,
            )
        else:
            size_bytes, elapsed, source_used = _download_http_csv_phase2(
                url=str(PHASE_CONFIG["source_url"]),
                fallback_zip_url=str(PHASE_CONFIG.get("fallback_zip_url", "")) or None,
                dest=RAW_FILE_PATH,
                logger=logger,
            )
        console.print(
            f"  [green]✔ DOWNLOADED[/green] {RAW_FILE_PATH.name} "
            f"({size_bytes / (1024 * 1024):.2f} MB in {elapsed:.2f}s)"
        )

    sha256 = _sha256_file(RAW_FILE_PATH)
    manifest = {
        "project": "02_HealthML",
        "phase": ACTIVE_PHASE,
        "phase_name": PHASE_CONFIG["name"],
        "dataset": PHASE_CONFIG["dataset_name"],
        "license": PHASE_CONFIG["license"],
        "source_url": source_used,
        "local_path": str(RAW_FILE_PATH.relative_to(PROJECT_ROOT)),
        "status": status,
        "size_bytes": size_bytes,
        "sha256": sha256,
        "disclaimer": CLINICAL_DISCLAIMER,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    PROVENANCE_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    total_elapsed = time.perf_counter() - t_start
    table = make_table(
        f"Phase {ACTIVE_PHASE} Download Summary ({total_elapsed:.2f}s)",
        [
            ("Phase", "center", "bold cyan"),
            ("Dataset File", "left", "white"),
            ("Status", "center", "green" if status == "DOWNLOADED" else "blue"),
            ("Size", "right", "bold white"),
            ("SHA-256 (prefix)", "left", "dim"),
        ],
    )
    table.add_row(
        f"Phase {ACTIVE_PHASE}",
        RAW_FILE_PATH.name,
        status,
        f"{size_bytes / (1024 * 1024):.2f} MB",
        sha256[:16] + "…",
    )

    console.print()
    console.print(table)
    console.print(f"[dim]Provenance manifest -> {PROVENANCE_MANIFEST_PATH}[/dim]")
    console.print(
        f"[dim]Full detailed log   -> {PROJECT_ROOT / 'logs' / f'01_download_data_phase{ACTIVE_PHASE}.log'}[/dim]"
    )


if __name__ == "__main__":
    main()
