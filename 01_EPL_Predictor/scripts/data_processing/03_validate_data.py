# ==============================================================================
# FILE: scripts/data_processing/03_validate_data.py
# PURPOSE: Run strict data-quality audits BEFORE cleaning or modeling
# ==============================================================================

import importlib.util
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import ACTIVE_PHASE, LOGS_DIR, PHASE_1_SEASONS, REPORTS_DIR, TEAM_NAME_MAP

OPENFOOTBALL_MIN_SEASON = "2010-11"
from scripts.utils.logging_setup import get_logger
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner


def _import_sibling(module_filename: str):
    module_path = Path(__file__).resolve().parent / module_filename
    spec = importlib.util.spec_from_file_location(module_path.stem, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record(results: list, logger, status: str, check: str, detail: str) -> None:
    results.append({"status": status, "check": check, "detail": detail})
    log_fn = {"PASS": logger.info, "WARN": logger.warning, "FAIL": logger.error}[status]
    log_fn("[%s] %s — %s", status, check, detail)


def _map_team(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().map(TEAM_NAME_MAP)


def _season_year_bounds(season: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    start_year = int(season.split("-")[0])
    # 2019-20 Premier League Project Restart (COVID-19) played official fixtures through July 26, 2020
    end_cutoff = f"{start_year + 1}-08-05" if season == "2019-20" else f"{start_year + 1}-06-15"
    return pd.Timestamp(f"{start_year}-07-15"), pd.Timestamp(end_cutoff)


def validate_match_source(
    df: pd.DataFrame,
    source_name: str,
    home_goal_col: str,
    away_goal_col: str,
    results: list,
    logger,
) -> None:
    if df.empty:
        _record(results, logger, "FAIL", f"{source_name}: loaded", "DataFrame is empty")
        return

    raw_teams = set(df["home_team_raw"].dropna().astype(str).str.strip()) | set(
        df["away_team_raw"].dropna().astype(str).str.strip()
    )
    unmapped = sorted(t for t in raw_teams if t not in TEAM_NAME_MAP)
    if unmapped:
        _record(results, logger, "FAIL", f"{source_name}: team mapping",
                f"{len(unmapped)} unmapped teams: {unmapped}")
    else:
        _record(results, logger, "PASS", f"{source_name}: team mapping",
                f"All {len(raw_teams)} raw team names map cleanly")

    work = df.copy()
    work["home_team"] = _map_team(work["home_team_raw"])
    work["away_team"] = _map_team(work["away_team_raw"])

    expected_seasons = (
        [s for s in PHASE_1_SEASONS if s >= OPENFOOTBALL_MIN_SEASON]
        if source_name == "OpenFootball"
        else list(PHASE_1_SEASONS)
    )
    skipped_pre2010 = [s for s in PHASE_1_SEASONS if s not in expected_seasons]
    if skipped_pre2010:
        _record(
            results, logger, "PASS",
            f"{source_name}: pre-2010 coverage handoff",
            f"Seasons {skipped_pre2010[0]}..{skipped_pre2010[-1]} covered by Football-Data E0 (OpenFootball repo starts 2010-11)",
        )

    for season in expected_seasons:
        sub = work[work["season"] == season]
        n_matches = len(sub)
        n_home = sub["home_team"].nunique(dropna=True)
        n_away = sub["away_team"].nunique(dropna=True)
        if n_matches == 380 and n_home == 20 and n_away == 20:
            balanced = (sub["home_team"].value_counts() == 19).all() and (sub["away_team"].value_counts() == 19).all()
            _record(
                results, logger,
                "PASS" if balanced else "FAIL",
                f"{source_name}: completeness ({season})",
                "380 matches, 20 teams, 19H/19A each" if balanced else "Unbalanced home/away counts",
            )
        else:
            _record(
                results, logger, "FAIL", f"{source_name}: completeness ({season})",
                f"matches={n_matches} (expected 380), home_teams={n_home}, away_teams={n_away}",
            )

    dup_count = int(work.duplicated(subset=["season", "home_team", "away_team"]).sum())
    self_matches = int((work["home_team"] == work["away_team"]).sum())
    _record(
        results, logger,
        "PASS" if (dup_count == 0 and self_matches == 0) else "FAIL",
        f"{source_name}: duplicates",
        f"duplicates={dup_count}, self_matches={self_matches}",
    )

    null_dates = int(work["date"].isna().sum())
    out_of_range = 0
    for season, sub in work.groupby("season"):
        low, high = _season_year_bounds(season)
        out_of_range += int(((sub["date"] < low) | (sub["date"] > high)).sum())
    _record(
        results, logger,
        "PASS" if (null_dates == 0 and out_of_range == 0) else "FAIL",
        f"{source_name}: dates",
        f"Valid ({work['date'].min().date()}..{work['date'].max().date()})"
        if (null_dates == 0 and out_of_range == 0)
        else f"null_dates={null_dates}, out_of_season_bounds={out_of_range}",
    )

    null_scores = int(work[[home_goal_col, away_goal_col]].isna().any(axis=1).sum())
    neg_scores = int(((work[home_goal_col] < 0) | (work[away_goal_col] < 0)).fillna(False).sum())
    _record(
        results, logger,
        "PASS" if (null_scores == 0 and neg_scores == 0) else "FAIL",
        f"{source_name}: scores",
        "All scores present and non-negative"
        if (null_scores == 0 and neg_scores == 0)
        else f"null_scores={null_scores}, negative_scores={neg_scores}",
    )


def validate_all(logger=None, show_ui: bool = False) -> list[dict]:
    started = time.monotonic()
    logger = logger or (get_file_logger("03_validate_data", "03_validate_data") if show_ui
                        else get_logger("03_validate_data", "03_validate_data"))
    loader = _import_sibling("02_load_data.py")

    if show_ui:
        print_banner(
            f"03_validate_data — Phase {ACTIVE_PHASE} Data Quality Gatekeeper",
            [f"[cyan]Auditing seasons:[/cyan] {', '.join(PHASE_1_SEASONS)}"],
            border_style="green",
        )

    results = []
    steps_total = 6

    def _run_checks(progress=None, task=None):
        of_df = loader.load_openfootball_matches(logger)
        fd_e0 = loader.load_football_data_matches("E0", logger=logger)
        fd_e1 = loader.load_football_data_matches("E1", logger=logger)
        elo_df = loader.load_clubelo_ratings(logger)
        us_df = loader.load_understat_matches(logger)
        if progress:
            progress.advance(task)

        validate_match_source(of_df, "OpenFootball", "home_goals", "away_goals", results, logger)
        if progress:
            progress.advance(task)

        validate_match_source(fd_e0, "Football-Data E0", "fd_home_goals", "fd_away_goals", results, logger)
        if not fd_e0.empty:
            derived_ftr = fd_e0.apply(
                lambda r: "H" if r["fd_home_goals"] > r["fd_away_goals"]
                else ("A" if r["fd_home_goals"] < r["fd_away_goals"] else "D"),
                axis=1,
            )
            ftr_mismatch = int((derived_ftr != fd_e0["fd_result"]).sum())
            _record(
                results, logger,
                "PASS" if ftr_mismatch == 0 else "FAIL",
                "Football-Data E0: FTR consistency",
                f"mismatches={ftr_mismatch}",
            )
            if {"home_shots", "home_sot", "away_shots", "away_sot"}.issubset(fd_e0.columns):
                bad_sot = int(
                    ((fd_e0["home_sot"] > fd_e0["home_shots"]) | (fd_e0["away_sot"] > fd_e0["away_shots"]))
                    .fillna(False).sum()
                )
                _record(
                    results, logger,
                    "PASS" if bad_sot == 0 else "WARN",
                    "Football-Data E0: SOT <= Shots",
                    f"violations={bad_sot}",
                )
        if progress:
            progress.advance(task)

        if fd_e1.empty:
            _record(results, logger, "WARN", "Football-Data E1", "No Championship E1 files loaded")
        else:
            bad_div = int((fd_e1["div"] != "E1").sum()) if "div" in fd_e1.columns else 0
            _record(
                results, logger,
                "PASS" if bad_div == 0 else "FAIL",
                "Football-Data E1: division check",
                f"rows={len(fd_e1)}, non_E1_rows={bad_div}",
            )
        if progress:
            progress.advance(task)

        if not of_df.empty and not fd_e0.empty:
            a = of_df.assign(
                home_team=_map_team(of_df["home_team_raw"]),
                away_team=_map_team(of_df["away_team_raw"]),
            )[["season", "home_team", "away_team", "home_goals", "away_goals"]]
            b = fd_e0.assign(
                home_team=_map_team(fd_e0["home_team_raw"]),
                away_team=_map_team(fd_e0["away_team_raw"]),
            )[["season", "home_team", "away_team", "fd_home_goals", "fd_away_goals"]]
            merged = a.merge(b, on=["season", "home_team", "away_team"], how="inner")
            disagree = int(
                ((merged["home_goals"] != merged["fd_home_goals"])
                 | (merged["away_goals"] != merged["fd_away_goals"])).sum()
            )
            _record(
                results, logger,
                "PASS" if disagree == 0 else "FAIL",
                "Cross-source score agreement (OpenFootball vs Football-Data)",
                f"matched={len(merged)}, score_disagreements={disagree}",
            )
        if progress:
            progress.advance(task)

        if elo_df.empty:
            _record(results, logger, "WARN", "ClubElo", "No ClubElo files present yet (optional)")
        else:
            out_range = int(((elo_df["elo"] < 1000) | (elo_df["elo"] > 2300)).sum())
            _record(
                results, logger,
                "PASS" if out_range == 0 else "WARN",
                "ClubElo: rating range",
                f"rows={len(elo_df)}, clubs={elo_df['club_raw'].nunique()}, out_of_range={out_range}",
            )

        if us_df.empty:
            _record(results, logger, "WARN", "Understat", "No Understat xG files present yet (optional)")
        else:
            bad_xg = int(
                ((us_df["home_xg"] < 0) | (us_df["away_xg"] < 0) | (us_df["home_xg"] > 8) | (us_df["away_xg"] > 8))
                .fillna(False).sum()
            ) if {"home_xg", "away_xg"}.issubset(us_df.columns) else 0
            _record(
                results, logger,
                "PASS" if bad_xg == 0 else "WARN",
                "Understat: xG range",
                f"rows={len(us_df)}, anomalous_xg={bad_xg}",
            )
        if progress:
            progress.advance(task)

    if show_ui:
        with make_progress() as progress:
            task = progress.add_task("[bold green]Running Validation Suite[/bold green]", total=steps_total)
            _run_checks(progress, task)
    else:
        _run_checks()

    counts = {k: sum(1 for r in results if r["status"] == k) for k in ("PASS", "WARN", "FAIL")}
    logger.info("Validation summary | PASS=%d | WARN=%d | FAIL=%d",
                counts["PASS"], counts["WARN"], counts["FAIL"])

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "data_validation_report.md"
    lines = [
        f"# Phase {ACTIVE_PHASE} Data Validation Report",
        "",
        f"- **PASS:** {counts['PASS']}",
        f"- **WARN:** {counts['WARN']}",
        f"- **FAIL:** {counts['FAIL']}",
        "",
        "| Status | Check | Detail |",
        "|---|---|---|",
    ]
    for r in results:
        lines.append(f"| `{r['status']}` | {r['check']} | {r['detail']} |")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Saved validation report -> %s", report_path)

    if show_ui:
        table = make_table(
            f"Validation Results ({time.monotonic() - started:.2f}s) — "
            f"[green]PASS: {counts['PASS']}[/green] | "
            f"[yellow]WARN: {counts['WARN']}[/yellow] | "
            f"[red]FAIL: {counts['FAIL']}[/red]",
            [
                ("Status", "center", "bold"),
                ("Check", "left", "white"),
                ("Detail", "left", "dim"),
            ],
        )
        badge_map = {
            "PASS": "[bold green]✔ PASS[/bold green]",
            "WARN": "[bold yellow]⚠ WARN[/bold yellow]",
            "FAIL": "[bold red]✖ FAIL[/bold red]",
        }
        for r in results:
            table.add_row(badge_map[r["status"]], r["check"], r["detail"])
        console.print()
        console.print(table)
        console.print(f"[dim]Markdown report -> {report_path}[/dim]")
        console.print(f"[dim]Full log        -> {LOGS_DIR / '03_validate_data.log'}[/dim]\n")

    return results


if __name__ == "__main__":
    validate_all(show_ui=True)
