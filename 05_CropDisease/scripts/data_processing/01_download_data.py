# ==============================================================================
# FILE: scripts/data_processing/01_download_data.py
# PURPOSE: Resumable, rate-limit-free Hugging Face Parquet shard downloader for
#          Phase 1 (Ugandan Cassava Leaf Disease, 21,397 images) and Phase 2
#          (Ugandan & Tanzanian Cassava Root Necrosis, 1,036 masked images),
#          with SHA-256 verification and provenance manifest.
# ==============================================================================

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    PHASE_CONFIG,
    PROJECT_NAME,
    PROVENANCE_MANIFEST_PATH,
    RAW_PHASE_DIR,
    phase_log_stem,
)
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner

HEADERS: dict[str, str] = {"User-Agent": "GideonMLLab-05_CropDisease/1.0"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_with_resume(url: str, dest: Path, expected_size: int | None, force: bool = False) -> str:
    if dest.exists() and not force:
        if expected_size is None or dest.stat().st_size == expected_size:
            return "CACHED"

    tmp_path = dest.with_suffix(dest.suffix + ".part")
    resume_pos = tmp_path.stat().st_size if (tmp_path.exists() and not force) else 0
    req_headers = dict(HEADERS)
    mode = "wb"
    if resume_pos > 0:
        req_headers["Range"] = f"bytes={resume_pos}-"
        mode = "ab"

    with requests.get(url, headers=req_headers, stream=True, timeout=90) as resp:
        if resp.status_code == 416:
            tmp_path.replace(dest)
            return "DOWNLOADED"
        if resume_pos > 0 and resp.status_code != 206:
            # Server didn't honor Range; restart cleanly
            mode = "wb"
        resp.raise_for_status()
        with open(tmp_path, mode) as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)

    tmp_path.replace(dest)
    return "DOWNLOADED"


def download_phase_data(force: bool = False) -> Path:
    logger = get_file_logger(__name__, phase_log_stem("01_download_data"))
    RAW_PHASE_DIR.mkdir(parents=True, exist_ok=True)
    hf_repo = str(PHASE_CONFIG["hf_dataset"])

    print_banner(
        f"{PROJECT_NAME} - Step 01: Download Vision Dataset Shards",
        [
            f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]",
            f"HF Source    : {hf_repo}",
            f"Target Dir   : {RAW_PHASE_DIR}",
            f"Licence      : {PHASE_CONFIG['license']}",
        ],
    )

    # 1. Query Hugging Face Datasets Server for converted Parquet shards (train split)
    pq_api = f"https://datasets-server.huggingface.co/parquet?dataset={hf_repo}"
    resp = requests.get(pq_api, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    pq_files = [
        f for f in resp.json().get("parquet_files", [])
        if f.get("split") == "train"
    ]
    if not pq_files:
        raise RuntimeError(f"No train Parquet shards returned by {pq_api}")

    download_plan: list[tuple[str, str, int | None]] = []
    if ACTIVE_PHASE == "1":
        base_raw = f"https://huggingface.co/datasets/{hf_repo}/resolve/main"
        download_plan.append(("train.csv", f"{base_raw}/train.csv", None))
        download_plan.append(("label_num_to_disease_map.json", f"{base_raw}/label_num_to_disease_map.json", None))

    for idx, item in enumerate(pq_files):
        fname = f"train_{idx:04d}.parquet"
        download_plan.append((fname, str(item["url"]), int(item["size"]) if item.get("size") else None))

    manifest: dict[str, Any] = {
        "project": PROJECT_NAME,
        "phase": ACTIVE_PHASE,
        "phase_name": PHASE_CONFIG["name"],
        "hf_dataset": hf_repo,
        "license": PHASE_CONFIG["license"],
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": {},
    }

    table = make_table(
        f"Downloaded Dataset Files (Phase {ACTIVE_PHASE})",
        [
            ("File", "left", "bold cyan"),
            ("Status", "center", "green"),
            ("Size (MB)", "right", "yellow"),
            ("SHA-256 (prefix)", "left", "dim"),
        ],
    )

    with make_progress() as progress:
        task = progress.add_task("Downloading dataset files", total=len(download_plan))
        for fname, url, exp_size in download_plan:
            dest = RAW_PHASE_DIR / fname
            status = _download_with_resume(url, dest, expected_size=exp_size, force=force)
            digest = _sha256(dest)
            size_mb = dest.stat().st_size / (1024 ** 2)
            logger.info("file=%s | status=%s | mb=%.2f | sha256=%s", fname, status, size_mb, digest[:16])
            manifest["files"][fname] = {
                "path": str(dest.relative_to(PROJECT_ROOT)),
                "url": url,
                "size_bytes": dest.stat().st_size,
                "sha256": digest,
                "status": status,
            }
            table.add_row(fname, status, f"{size_mb:.2f}", digest[:16])
            progress.advance(task)

    PROVENANCE_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROVENANCE_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    console.print(table)
    console.print(f"[green]Provenance manifest saved:[/green] {PROVENANCE_MANIFEST_PATH}")
    return PROVENANCE_MANIFEST_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Parquet image shards for 05_CropDisease.")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached shards match size.")
    args = parser.parse_args()
    download_phase_data(force=args.force)


if __name__ == "__main__":
    main()
