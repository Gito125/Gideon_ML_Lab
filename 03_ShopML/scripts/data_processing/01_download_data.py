# ==============================================================================
# FILE: scripts/data_processing/01_download_data.py
# PURPOSE: Automated HTTPS dataset retrieval and SHA-256 provenance manifest
#          generation for Phase 1 (UCI Online Retail II) and Phase 2 (UCSD Amazon 2023)
# ==============================================================================

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    PHASE_CONFIG,
    PROVENANCE_MANIFEST_PATH,
    RAW_PHASE_DIR,
    ensure_project_dirs,
    phase_log_stem,
)
from scripts.utils.terminal_ui import (
    console,
    get_file_logger,
    make_progress,
    make_table,
    print_banner,
)


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 digest of a file on disk."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def download_file_with_retries(
    url: str,
    dest_path: Path,
    logger: Any,
    max_retries: int = 3,
    timeout_sec: int = 120,
) -> int:
    """Stream an HTTPS file to disk with Rich byte progress and automatic retries."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    headers = {
        "User-Agent": "Gideon-ML-Lab-03-ShopML/1.0 (Educational Recommendation Research)"
    }

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout_sec, headers=headers) as resp:
                resp.raise_for_status()
                total_bytes = int(resp.headers.get("Content-Length", 0))
                written = 0
                with make_progress() as progress:
                    task_id = progress.add_task(
                        f"Downloading {dest_path.name[:24]}",
                        total=total_bytes if total_bytes > 0 else None,
                    )
                    with tmp_path.open("wb") as out_fh:
                        for chunk in resp.iter_content(chunk_size=1024 * 512):
                            if chunk:
                                out_fh.write(chunk)
                                written += len(chunk)
                                if total_bytes > 0:
                                    progress.update(task_id, completed=written)
                tmp_path.replace(dest_path)
                logger.info(
                    "Downloaded %s from %s (%d bytes) on attempt %d",
                    dest_path.name,
                    url,
                    written,
                    attempt,
                )
                return written
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            logger.warning("Attempt %d/%d failed for %s: %s", attempt, max_retries, url, exc)
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            time.sleep(2.0 * attempt)

    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts: {last_err}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download raw public dataset files for the active SHOP_PHASE."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even when cached raw files already exist.",
    )
    return parser.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    ensure_project_dirs()
    logger = get_file_logger("01_download_data", phase_log_stem("01_download_data"))

    source_urls: dict[str, str] = dict(PHASE_CONFIG["source_urls"])
    print_banner(
        "03_ShopML: Raw Data Retrieval & Provenance Audit",
        [
            f"Active Phase : {PHASE_CONFIG['name']}",
            f"License      : {PHASE_CONFIG['license']}",
            f"Destination  : {RAW_PHASE_DIR}",
        ],
    )

    records: list[dict[str, Any]] = []
    for filename, url in source_urls.items():
        dest_path = RAW_PHASE_DIR / filename
        cached = dest_path.exists() and dest_path.stat().st_size > 0 and not args.force
        if cached:
            size_bytes = int(dest_path.stat().st_size)
            status = "Cached"
            logger.info("Using cached raw file %s (%d bytes)", dest_path, size_bytes)
        else:
            size_bytes = download_file_with_retries(url, dest_path, logger=logger)
            status = "Downloaded"

        sha256_hex = compute_sha256(dest_path)
        records.append(
            {
                "filename": filename,
                "source_url": url,
                "local_path": str(dest_path.relative_to(PROJECT_ROOT)),
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / (1024 * 1024), 2),
                "sha256": sha256_hex,
                "status": status,
            }
        )

    manifest = {
        "project": "03_ShopML",
        "phase": ACTIVE_PHASE,
        "phase_name": PHASE_CONFIG["name"],
        "dataset_name": PHASE_CONFIG["dataset_name"],
        "license": PHASE_CONFIG["license"],
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "files": records,
    }
    PROVENANCE_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Wrote provenance manifest to %s", PROVENANCE_MANIFEST_PATH)

    table = make_table(
        f"Raw Dataset Provenance Summary (Phase {ACTIVE_PHASE})",
        [
            ("File", "left", "bold white"),
            ("Status", "center", "cyan"),
            ("Size (MB)", "right", "green"),
            ("SHA-256 Prefix", "left", "yellow"),
        ],
    )
    for rec in records:
        table.add_row(
            rec["filename"],
            rec["status"],
            f"{rec['size_mb']:.2f}",
            rec["sha256"][:20] + "...",
        )
    console.print(table)
    console.print(
        f"[dim]Provenance manifest saved to {PROVENANCE_MANIFEST_PATH.relative_to(PROJECT_ROOT)} "
        f"in {time.perf_counter() - t0:.1f}s.[/dim]"
    )


if __name__ == "__main__":
    main()
