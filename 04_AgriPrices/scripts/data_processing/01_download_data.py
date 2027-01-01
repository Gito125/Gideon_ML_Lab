# ==============================================================================
# FILE: scripts/data_processing/01_download_data.py
# PURPOSE: Download WFP HDX food price datasets for the active phase with
#          SHA-256 verification and JSON provenance manifest.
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
    WFP_COUNTRY_SPECS,
    phase_log_stem,
)
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner

HEADERS: dict[str, str] = {"User-Agent": "GideonMLLab-04_AgriPrices/1.0"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_hdx_csv_url(package_id: str, fallback_url: str) -> tuple[str, dict[str, Any]]:
    api_url = f"https://data.humdata.org/api/3/action/package_show?id={package_id}"
    try:
        resp = requests.get(api_url, headers=HEADERS, timeout=25)
        resp.raise_for_status()
        meta = resp.json()["result"]
        resources = meta.get("resources", [])
        csv_res = [
            r for r in resources
            if str(r.get("format", "")).lower() == "csv"
            and "food_prices" in str(r.get("name", "")).lower()
        ]
        chosen = csv_res[0] if csv_res else resources[0]
        return str(chosen["url"]), {
            "hdx_package_id": package_id,
            "license_title": meta.get("license_title", "CC BY-IGO"),
            "dataset_date": meta.get("dataset_date"),
            "last_modified": chosen.get("last_modified"),
            "resource_name": chosen.get("name"),
        }
    except Exception:
        return fallback_url, {
            "hdx_package_id": package_id,
            "license_title": "CC BY-IGO",
            "fallback_used": True,
        }


def download_phase_datasets(force: bool = False) -> Path:
    logger = get_file_logger(__name__, phase_log_stem("01_download_data"))
    RAW_PHASE_DIR.mkdir(parents=True, exist_ok=True)
    countries: list[str] = list(PHASE_CONFIG["countries"])

    print_banner(
        f"{PROJECT_NAME} - Step 01: Download WFP HDX Datasets",
        [
            f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]",
            f"Countries    : {', '.join(countries)}",
            f"Target Dir   : {RAW_PHASE_DIR}",
            f"Licence      : {PHASE_CONFIG['license']}",
        ],
    )

    manifest: dict[str, Any] = {
        "project": PROJECT_NAME,
        "phase": ACTIVE_PHASE,
        "phase_name": PHASE_CONFIG["name"],
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "license": PHASE_CONFIG["license"],
        "files": {},
    }

    table = make_table(
        f"Download Summary (Phase {ACTIVE_PHASE})",
        [
            ("Country", "left", "bold cyan"),
            ("File", "left", "white"),
            ("Status", "center", "green"),
            ("Size (MB)", "right", "yellow"),
            ("SHA-256 (prefix)", "left", "dim"),
        ],
    )

    with make_progress() as progress:
        task = progress.add_task("Downloading WFP HDX CSVs", total=len(countries))
        for iso in countries:
            spec = WFP_COUNTRY_SPECS[iso]
            dest = RAW_PHASE_DIR / f"wfp_food_prices_{iso.lower()}.csv"
            url, meta = _resolve_hdx_csv_url(spec["hdx_package_id"], spec["fallback_url"])

            if dest.exists() and dest.stat().st_size > 0 and not force:
                status = "CACHED"
                logger.info("country=%s | status=cached | path=%s", iso, dest)
            else:
                logger.info("country=%s | downloading url=%s", iso, url)
                resp = requests.get(url, headers=HEADERS, timeout=60, stream=True)
                resp.raise_for_status()
                tmp_path = dest.with_suffix(".csv.tmp")
                with open(tmp_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1 << 18):
                        if chunk:
                            f.write(chunk)
                tmp_path.replace(dest)
                status = "DOWNLOADED"
                logger.info("country=%s | status=downloaded | bytes=%d", iso, dest.stat().st_size)

            digest = _sha256(dest)
            size_mb = dest.stat().st_size / (1024 ** 2)
            manifest["files"][iso] = {
                "country_name": spec["name"],
                "currency": spec["currency"],
                "path": str(dest.relative_to(PROJECT_ROOT)),
                "url": url,
                "size_bytes": dest.stat().st_size,
                "sha256": digest,
                "status": status,
                **meta,
            }
            table.add_row(spec["name"], dest.name, status, f"{size_mb:.2f}", digest[:16])
            progress.advance(task)

    PROVENANCE_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROVENANCE_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    console.print(table)
    console.print(f"[green]Provenance manifest saved:[/green] {PROVENANCE_MANIFEST_PATH}")
    return PROVENANCE_MANIFEST_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="Download WFP HDX datasets for 04_AgriPrices.")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached CSVs exist.")
    args = parser.parse_args()
    download_phase_datasets(force=args.force)


if __name__ == "__main__":
    main()
