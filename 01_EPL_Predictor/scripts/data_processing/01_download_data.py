# ==============================================================================
# FILE: scripts/data_processing/01_download_data.py
# PURPOSE: Download raw Phase 1 datasets (2021-22 to 2025-26) with live colored
#          stage feedback, progress percentages, retries, and provenance logging
# ==============================================================================

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import (
    CLUBELO_TEAM_URL_TEMPLATE,
    DATA_RAW_DIR,
    FOOTBALL_DATA_URL_TEMPLATE,
    LOGS_DIR,
    MAPPING_FOOTBALL_DATA_SEASON_CODES,
    OPENFOOTBALL_URL_TEMPLATE,
    PHASE_1_SEASONS,
    RAW_CLUBELO_DIR,
    RAW_FOOTBALL_DATA_DIR,
    RAW_OPENFOOTBALL_DIR,
    RAW_UNDERSTAT_DIR,
    UNDERSTAT_LEAGUE_IDENTIFIER,
)
from scripts.utils.logging_setup import get_logger

MANIFEST_PATH = DATA_RAW_DIR / "provenance_manifest.json"
console = Console()

STAGE_COLORS = {
    "OpenFootball": "cyan",
    "Football-Data": "blue",
    "ClubElo": "magenta",
    "Understat": "yellow",
}

CLUBELO_CLUB_NAMES = (
    "Arsenal",
    "AstonVilla",
    "Bournemouth",
    "Brentford",
    "Brighton",
    "Burnley",
    "Chelsea",
    "CrystalPalace",
    "Everton",
    "Fulham",
    "Ipswich",
    "Leeds",
    "Leicester",
    "Liverpool",
    "Luton",
    "ManCity",
    "ManUnited",
    "Newcastle",
    "Norwich",
    "Forest",
    "SheffieldUnited",
    "Southampton",
    "Sunderland",
    "Tottenham",
    "Watford",
    "WestHam",
    "Wolves",
)


def _setup_file_only_logger() -> logging.Logger:
    """Keep full structured logs in logs/01_download_data.log while Rich drives terminal UI."""
    logger = get_logger("01_download_data", "01_download_data")
    for handler in list(logger.handlers):
        if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
            logger.removeHandler(handler)
    return logger


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def add_record(source, season, url, path, licence_note, records):
    records.append({
        "source": source,
        "season": str(season),
        "url": url,
        "local_path": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "downloaded_utc": utc_now(),
        "sha256": sha256(path),
        "size_bytes": path.stat().st_size,
        "licence_note": licence_note,
    })


def request_bytes(
    session: requests.Session,
    logger: logging.Logger,
    progress: Progress,
    stage: str,
    label: str,
    url: str,
    timeout=(10, 20),
    max_retries: int = 3,
):
    color = STAGE_COLORS.get(stage, "white")
    for attempt in range(1, max_retries + 1):
        started = time.monotonic()
        try:
            response = session.get(url, timeout=timeout)
            elapsed = time.monotonic() - started
            size_kb = len(response.content) / 1024
            logger.info(
                "%s | item=%s | url=%s | status=%s | size=%.2f KB | elapsed=%.2fs",
                stage, label, url, response.status_code, size_kb, elapsed,
            )
            response.raise_for_status()
            return response.content, size_kb, elapsed
        except requests.Timeout:
            logger.warning("TIMEOUT (%d/%d) | %s | %s | %s", attempt, max_retries, stage, label, url)
            if attempt < max_retries:
                progress.console.print(
                    f"  [yellow]↻ RETRY ({attempt}/{max_retries})[/yellow] [{color}]{stage}[/{color}] "
                    f"{label} — timed out, retrying..."
                )
        except requests.RequestException as exc:
            logger.warning("HTTP ERROR (%d/%d) | %s | %s | %s | %s",
                           attempt, max_retries, stage, label, url, exc)
            if attempt < max_retries:
                progress.console.print(
                    f"  [yellow]↻ RETRY ({attempt}/{max_retries})[/yellow] [{color}]{stage}[/{color}] "
                    f"{label} — {exc}"
                )
        if attempt < max_retries:
            time.sleep(1.5 * attempt)

    logger.error("FAILED AFTER %d ATTEMPTS | %s | %s | %s", max_retries, stage, label, url)
    return None, 0.0, 0.0


def download_file(
    session,
    logger,
    progress: Progress,
    stage: str,
    label: str,
    url: str,
    destination: Path,
    force: bool,
    licence_note: str,
    records: list,
    validate=None,
    timeout=(10, 20),
    max_retries: int = 3,
) -> str:
    color = STAGE_COLORS.get(stage, "white")

    if destination.exists() and not force:
        if validate is None or validate(destination.read_bytes()):
            size_kb = destination.stat().st_size / 1024
            logger.info("Skipping valid existing file | %s | %s | %s", stage, label, destination)
            progress.console.print(
                f"  [dim cyan]↷ SKIPPED   [/dim cyan] [{color}]{stage:<13}[/{color}] "
                f"{label:<22} [dim]({size_kb:.1f} KB, valid)[/dim]"
            )
            add_record(stage, label, url, destination, licence_note, records)
            return "skipped"
        logger.warning("Invalid existing file — redownloading | %s | %s | %s", stage, label, destination)
        progress.console.print(
            f"  [yellow]↻ INVALID   [/yellow] [{color}]{stage:<13}[/{color}] "
            f"{label:<22} [yellow]existing file failed check — redownloading[/yellow]"
        )

    content, size_kb, elapsed = request_bytes(
        session, logger, progress, stage, label, url, timeout=timeout, max_retries=max_retries
    )
    if content is None:
        progress.console.print(
            f"  [bold red]✖ FAILED    [/bold red] [{color}]{stage:<13}[/{color}] "
            f"{label:<22} [red]request failed ({url})[/red]"
        )
        return "failed"

    if validate is not None:
        try:
            if not validate(content):
                logger.warning("Validation failed | %s | %s | %s", stage, label, url)
                progress.console.print(
                    f"  [bold red]✖ INVALID   [/bold red] [{color}]{stage:<13}[/{color}] "
                    f"{label:<22} [red]downloaded content failed schema check[/red]"
                )
                return "failed"
        except Exception as exc:
            logger.warning("Validation error | %s | %s | %s | %s", stage, label, url, exc)
            progress.console.print(
                f"  [bold red]✖ INVALID   [/bold red] [{color}]{stage:<13}[/{color}] "
                f"{label:<22} [red]{exc}[/red]"
            )
            return "failed"

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(content)
    logger.info("Downloaded | %s | %s | %s", stage, label, destination)
    progress.console.print(
        f"  [bold green]✔ DOWNLOADED[/bold green] [{color}]{stage:<13}[/{color}] "
        f"{label:<22} [green]{size_kb:6.1f} KB[/green] [dim]in {elapsed:.2f}s[/dim]"
    )
    add_record(stage, label, url, destination, licence_note, records)
    return "downloaded"


def valid_openfootball(content: bytes) -> bool:
    data = json.loads(content.decode("utf-8"))
    return isinstance(data, dict) and "matches" in data and len(data["matches"]) > 0


def make_valid_football_data(expected_div: str):
    def _validate(content: bytes) -> bool:
        text = content.decode("utf-8-sig", errors="replace").strip()
        lines = [line for line in text.splitlines() if line.strip()]
        if len(lines) < 2:
            return False
        header = [col.strip() for col in lines[0].split(",")]
        if "Div" not in header or "HomeTeam" not in header or "AwayTeam" not in header:
            return False
        div_idx = header.index("Div")
        return lines[1].split(",")[div_idx].strip() == expected_div

    return _validate


def valid_clubelo(content: bytes) -> bool:
    text = content.decode("utf-8-sig", errors="replace").strip()
    if not text:
        return False
    first_line = text.splitlines()[0]
    header = first_line.split(";") if ";" in first_line else first_line.split(",")
    required = {"Rank", "Club", "Country", "Level", "Elo", "From", "To"}
    return required.issubset({part.strip() for part in header})


def _bump(stage_stats: dict, stage: str, result: str) -> None:
    stage_stats.setdefault(stage, {"downloaded": 0, "skipped": 0, "failed": 0})
    stage_stats[stage][result] = stage_stats[stage].get(result, 0) + 1


def download_understat(
    logger: logging.Logger,
    progress: Progress,
    overall_task,
    force: bool,
    records: list,
    stage_stats: dict,
    delay: float,
) -> None:
    stage = "Understat"
    color = STAGE_COLORS[stage]
    stage_task = progress.add_task(f"[{color}]Stage 4/4 • Understat xG[/{color}]", total=len(PHASE_1_SEASONS))
    os.environ.setdefault("SOCCERDATA_DIR", str(LOGS_DIR / "soccerdata_cache"))

    try:
        import soccerdata as sd
    except Exception as exc:
        logger.error("UNDERSTAT IMPORT FAILED | error=%s", exc)
        progress.console.print(f"  [bold red]✖ FAILED    [/bold red] [{color}]{stage:<13}[/{color}] import error: {exc}")
        for _ in PHASE_1_SEASONS:
            _bump(stage_stats, stage, "failed")
            progress.advance(stage_task)
            progress.advance(overall_task)
        return

    consecutive_failures = 0
    circuit_breaker_limit = 3
    for idx, season in enumerate(PHASE_1_SEASONS):
        if consecutive_failures >= circuit_breaker_limit:
            remaining = len(PHASE_1_SEASONS) - idx
            logger.warning(
                "Understat circuit breaker tripped after %d consecutive failures; skipping %d remaining seasons.",
                circuit_breaker_limit, remaining,
            )
            progress.console.print(
                f"  [bold yellow]⚡ CIRCUIT BREAKER[/bold yellow] [{color}]{stage}[/{color}] — "
                f"3 consecutive failures; skipping remaining {remaining} seasons (optional source)."
            )
            for _ in range(remaining):
                _bump(stage_stats, stage, "failed")
            progress.advance(stage_task, remaining)
            progress.advance(overall_task, remaining)
            break

        path = RAW_UNDERSTAT_DIR / f"matches_{season}.csv"
        source_url = f"soccerdata://Understat/{UNDERSTAT_LEAGUE_IDENTIFIER}/{season}"
        if path.exists() and not force and path.stat().st_size > 0:
            size_kb = path.stat().st_size / 1024
            logger.info("Skipping existing file | Understat | %s | %s", season, path)
            progress.console.print(
                f"  [dim cyan]↷ SKIPPED   [/dim cyan] [{color}]{stage:<13}[/{color}] "
                f"{season:<22} [dim]({size_kb:.1f} KB, valid)[/dim]"
            )
            add_record(stage, season, source_url, path,
                       "Understat data via soccerdata; check Understat terms", records)
            _bump(stage_stats, stage, "skipped")
            progress.advance(stage_task)
            progress.advance(overall_task)
            continue

        started = time.monotonic()
        try:
            understat = sd.Understat(leagues=UNDERSTAT_LEAGUE_IDENTIFIER, seasons=[season])
            frame = (
                understat.read_team_match_stats()
                if hasattr(understat, "read_team_match_stats")
                else understat.read_schedule()
            )
            if frame is None or frame.empty:
                raise ValueError("Understat returned an empty DataFrame")

            frame = frame.reset_index()
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(path, index=False)
            elapsed = time.monotonic() - started
            size_kb = path.stat().st_size / 1024
            add_record(stage, season, source_url, path,
                       "Understat data via soccerdata; check Understat terms", records)
            logger.info("Downloaded | Understat | season=%s | rows=%d | path=%s", season, len(frame), path)
            progress.console.print(
                f"  [bold green]✔ DOWNLOADED[/bold green] [{color}]{stage:<13}[/{color}] "
                f"{season:<22} [green]{size_kb:6.1f} KB[/green] [dim]({len(frame)} rows in {elapsed:.2f}s)[/dim]"
            )
            _bump(stage_stats, stage, "downloaded")
            consecutive_failures = 0
        except Exception as exc:
            logger.error("UNDERSTAT ERROR | season=%s | error=%s", season, exc)
            progress.console.print(
                f"  [bold red]✖ FAILED    [/bold red] [{color}]{stage:<13}[/{color}] "
                f"{season:<22} [red]{exc}[/red]"
            )
            _bump(stage_stats, stage, "failed")
            consecutive_failures += 1

        progress.advance(stage_task)
        progress.advance(overall_task)
        time.sleep(delay)


def render_summary_table(stage_stats: dict, elapsed_total: float, active_phase: int = 1) -> None:
    table = Table(
        title=f"Phase {active_phase} Download Summary ({elapsed_total:.1f}s)",
        show_header=True,
        header_style="bold white",
        border_style="bright_black",
    )
    table.add_column("Stage / Source", style="bold")
    table.add_column("Downloaded", justify="right", style="green")
    table.add_column("Skipped", justify="right", style="cyan")
    table.add_column("Failed", justify="right", style="red")
    table.add_column("Total", justify="right", style="bold white")

    totals = {"downloaded": 0, "skipped": 0, "failed": 0}
    for stage in ("OpenFootball", "Football-Data", "ClubElo", "Understat"):
        stats = stage_stats.get(stage, {"downloaded": 0, "skipped": 0, "failed": 0})
        color = STAGE_COLORS[stage]
        row_total = sum(stats.values())
        table.add_row(
            f"[{color}]{stage}[/{color}]",
            str(stats["downloaded"]),
            str(stats["skipped"]),
            str(stats["failed"]),
            str(row_total),
        )
        for key in totals:
            totals[key] += stats[key]

    table.add_section()
    table.add_row(
        "TOTAL",
        str(totals["downloaded"]),
        str(totals["skipped"]),
        str(totals["failed"]),
        str(sum(totals.values())),
    )
    console.print()
    console.print(table)
    console.print(f"[dim]Provenance manifest saved -> {MANIFEST_PATH}[/dim]")
    console.print(f"[dim]Full detailed log         -> {LOGS_DIR / '01_download_data.log'}[/dim]\n")


def main():
    parser = argparse.ArgumentParser(description="Download Phase 1 EPL raw datasets")
    parser.add_argument("--force", action="store_true", help="Redownload existing files")
    parser.add_argument("--skip-clubelo", action="store_true", help="Skip ClubElo API")
    parser.add_argument("--skip-understat", action="store_true", help="Skip Understat download")
    args = parser.parse_args()

    run_started = time.monotonic()
    logger = _setup_file_only_logger()
    logger.info("Starting download run | seasons=%s", ", ".join(PHASE_1_SEASONS))

    for directory in (
        RAW_OPENFOOTBALL_DIR,
        RAW_FOOTBALL_DATA_DIR,
        RAW_CLUBELO_DIR,
        RAW_UNDERSTAT_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    # Plan total items for accurate overall % progress
    prior_seasons = [
        (season, code)
        for season, code in MAPPING_FOOTBALL_DATA_SEASON_CODES.items()
        if season not in PHASE_1_SEASONS
    ]
    fd_items = [(s, MAPPING_FOOTBALL_DATA_SEASON_CODES[s], div) for s in PHASE_1_SEASONS for div in ("E0", "E1")]
    fd_items += [(f"{s} (prior)", code, "E1") for s, code in prior_seasons]

    from scripts.config import ACTIVE_PHASE

    of_seasons = [s for s in PHASE_1_SEASONS if s >= "2010-11"]
    total_items = (
        len(of_seasons)
        + len(fd_items)
        + (0 if args.skip_clubelo else len(CLUBELO_CLUB_NAMES))
        + (0 if args.skip_understat else len(PHASE_1_SEASONS))
    )

    console.print(
        Panel.fit(
            f"[bold white]01_EPL_Predictor — Phase {ACTIVE_PHASE} Data Downloader[/bold white]\n"
            f"[cyan]Seasons:[/cyan] {', '.join(PHASE_1_SEASONS)}\n"
            f"[cyan]Planned items:[/cyan] {total_items} files across up to 4 sources",
            border_style="bright_blue",
        )
    )

    session = requests.Session()
    session.headers.update({
        "User-Agent": "Gideon-ML-Lab/1.0 (educational research)",
        "Accept": "*/*",
    })

    stage_stats: dict = {}
    records: list = []
    delay = 0.6

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description:<36}"),
        BarColumn(bar_width=32),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        overall_task = progress.add_task("[bold white]Overall Progress[/bold white]", total=total_items)

        # Stage 1: OpenFootball JSON (upstream repo begins at 2010-11; 2006-07..2009-10 covered by Football-Data E0)
        of_color = STAGE_COLORS["OpenFootball"]
        of_task = progress.add_task(f"[{of_color}]Stage 1/4 • OpenFootball JSON[/{of_color}]", total=len(of_seasons))
        pre_2010 = [s for s in PHASE_1_SEASONS if s < "2010-11"]
        if pre_2010:
            progress.console.print(
                f"  [dim cyan]↷ INFO      [/dim cyan] [{of_color}]OpenFootball [/{of_color}] "
                f"{pre_2010[0]}..{pre_2010[-1]} covered by Football-Data E0 (OpenFootball repo starts 2010-11)"
            )
        for season in of_seasons:
            url = OPENFOOTBALL_URL_TEMPLATE.format(season=season)
            path = RAW_OPENFOOTBALL_DIR / f"{season}_en.1.json"
            result = download_file(
                session, logger, progress, "OpenFootball", season, url, path,
                args.force, "OpenFootball / football.json (public domain / CC0)",
                records, validate=valid_openfootball,
            )
            _bump(stage_stats, "OpenFootball", result)
            progress.advance(of_task)
            progress.advance(overall_task)
            if result == "downloaded":
                time.sleep(delay)

        # Stage 2: Football-Data.co.uk (E0 + E1)
        fd_color = STAGE_COLORS["Football-Data"]
        fd_task = progress.add_task(f"[{fd_color}]Stage 2/4 • Football-Data CSVs[/{fd_color}]", total=len(fd_items))
        for label_season, code, division in fd_items:
            url = FOOTBALL_DATA_URL_TEMPLATE.format(code=code, division=division)
            path = RAW_FOOTBALL_DATA_DIR / f"{code}_{division}.csv"
            label = f"{label_season} [{division}]"
            result = download_file(
                session, logger, progress, "Football-Data", label, url, path,
                args.force, "Football-Data.co.uk; verify current website terms",
                records, validate=make_valid_football_data(division),
            )
            _bump(stage_stats, "Football-Data", result)
            progress.advance(fd_task)
            progress.advance(overall_task)
            if result == "downloaded":
                time.sleep(delay)

        # Stage 3: ClubElo API (with circuit breaker)
        if not args.skip_clubelo:
            elo_color = STAGE_COLORS["ClubElo"]
            elo_task = progress.add_task(
                f"[{elo_color}]Stage 3/4 • ClubElo API[/{elo_color}]", total=len(CLUBELO_CLUB_NAMES)
            )
            consecutive_failures = 0
            circuit_breaker_limit = 3
            for idx, club in enumerate(CLUBELO_CLUB_NAMES):
                if consecutive_failures >= circuit_breaker_limit:
                    remaining = len(CLUBELO_CLUB_NAMES) - idx
                    logger.warning(
                        "ClubElo circuit breaker tripped after %d consecutive failures; skipping %d remaining clubs.",
                        circuit_breaker_limit, remaining,
                    )
                    progress.console.print(
                        f"  [bold yellow]⚡ CIRCUIT BREAKER[/bold yellow] [{elo_color}]ClubElo[/{elo_color}] — "
                        f"3 consecutive failures; skipping remaining {remaining} clubs (custom Elo will cover ratings)."
                    )
                    progress.advance(elo_task, remaining)
                    progress.advance(overall_task, remaining)
                    break

                url = CLUBELO_TEAM_URL_TEMPLATE.format(team_name=club)
                path = RAW_CLUBELO_DIR / f"{club}.csv"
                result = download_file(
                    session, logger, progress, "ClubElo", club, url, path,
                    args.force, "ClubElo API; check ClubElo terms",
                    records, validate=valid_clubelo, timeout=(6, 12), max_retries=2,
                )
                _bump(stage_stats, "ClubElo", result)
                consecutive_failures = consecutive_failures + 1 if result == "failed" else 0
                progress.advance(elo_task)
                progress.advance(overall_task)
                if result == "downloaded":
                    time.sleep(delay)

        # Stage 4: Understat via soccerdata
        if not args.skip_understat:
            download_understat(logger, progress, overall_task, args.force, records, stage_stats, delay)

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(records, indent=2), encoding="utf-8")

    elapsed_total = time.monotonic() - run_started
    logger.info("Download finished in %.2fs | stats=%s", elapsed_total, stage_stats)
    render_summary_table(stage_stats, elapsed_total, active_phase=ACTIVE_PHASE)
    # Restore standard streams if wrapped by third-party soccerdata Rich FileProxy before interpreter shutdown
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__


if __name__ == "__main__":
    main()
