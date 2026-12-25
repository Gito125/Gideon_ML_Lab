# ==============================================================================
# FILE: scripts/data_processing/05_build_match_table.py
# PURPOSE: Merge all 4 cleaned sources into one unified matches_clean.parquet
# ==============================================================================

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import ACTIVE_PHASE, DATA_PROCESSED_DIR, LOGS_DIR
from scripts.utils.logging_setup import get_logger, log_dataframe_summary, log_row_count_diff
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner


def _import_sibling(module_filename: str):
    module_path = Path(__file__).resolve().parent / module_filename
    spec = importlib.util.spec_from_file_location(module_path.stem, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _lookup_prematch_clubelo(
    matches: pd.DataFrame, elo_df: pd.DataFrame, logger
) -> pd.DataFrame:
    """Attach strictly pre-match ClubElo ratings (evaluated at match_date - 1 day)."""
    out = matches.copy()
    if elo_df.empty:
        logger.warning("ClubElo DataFrame is empty — setting home/away_clubelo_pre to NaN.")
        out["home_clubelo_pre"] = np.nan
        out["away_clubelo_pre"] = np.nan
        out["clubelo_diff_pre"] = np.nan
        return out

    elo_by_team = {
        team: grp.sort_values("from_date").reset_index(drop=True)
        for team, grp in elo_df.groupby("team")
    }

    def _get_elo(team: str, match_date: pd.Timestamp) -> float:
        grp = elo_by_team.get(team)
        if grp is None or pd.isna(match_date):
            return np.nan
        pre_date = match_date - pd.Timedelta(days=1)
        hit = grp[(grp["from_date"] <= pre_date) & (grp["to_date"] >= pre_date)]
        if not hit.empty:
            return float(hit.iloc[-1]["elo"])
        prior = grp[grp["from_date"] < match_date]
        if not prior.empty:
            return float(prior.iloc[-1]["elo"])
        return np.nan

    out["home_clubelo_pre"] = [
        _get_elo(team, dt) for team, dt in zip(out["home_team"], out["date"])
    ]
    out["away_clubelo_pre"] = [
        _get_elo(team, dt) for team, dt in zip(out["away_team"], out["date"])
    ]
    out["clubelo_diff_pre"] = out["home_clubelo_pre"] - out["away_clubelo_pre"]

    matched_pct = out[["home_clubelo_pre", "away_clubelo_pre"]].notna().all(axis=1).mean() * 100
    logger.info("Pre-match ClubElo coverage: %.2f%% of matches", matched_pct)
    return out


def build_match_table(logger=None, show_ui: bool = False) -> pd.DataFrame:
    started = time.monotonic()
    logger = logger or (
        get_file_logger("05_build_match_table", "05_build_match_table")
        if show_ui
        else get_logger("05_build_match_table", "05_build_match_table")
    )
    loader = _import_sibling("02_load_data.py")
    cleaner = _import_sibling("04_clean_matches.py")

    if show_ui:
        print_banner(
            f"05_build_match_table — Unified Phase {ACTIVE_PHASE} Match Table Builder",
            ["[cyan]Merging OpenFootball + Football-Data (E0/E1) + ClubElo + Understat[/cyan]"],
            border_style="bright_green",
        )

    merge_summary = []

    def _run(progress=None, task=None):
        # Step 1: Load & clean all sources
        of_clean = cleaner.clean_openfootball(loader.load_openfootball_matches(logger), logger)
        fd_e0_clean = cleaner.clean_football_data_e0(
            loader.load_football_data_matches("E0", logger=logger), logger
        )
        priors_df = cleaner.clean_championship_priors(
            loader.load_football_data_matches("E1", logger=logger), logger
        )
        elo_clean = cleaner.clean_clubelo(loader.load_clubelo_ratings(logger), logger)
        us_clean = cleaner.clean_understat(loader.load_understat_matches(logger), logger)
        if progress:
            progress.advance(task)

        if of_clean.empty and fd_e0_clean.empty:
            raise RuntimeError("Both OpenFootball and Football-Data E0 are empty — run 01_download_data.py first.")

        # Step 2: Initialize canonical backbone (OpenFootball 2010-11+ backfilled by Football-Data E0 for 2006-07..2009-10)
        backbone_cols = [
            "match_id", "season", "matchday", "date",
            "home_team", "away_team",
            "home_goals", "away_goals", "ht_home_goals", "ht_away_goals",
            "result", "target",
        ]
        of_part = of_clean[backbone_cols].copy() if not of_clean.empty else pd.DataFrame(columns=backbone_cols)
        of_seasons = set(of_part["season"].unique())

        backfill_rows = 0
        if not fd_e0_clean.empty:
            missing_fd = fd_e0_clean[~fd_e0_clean["season"].isin(of_seasons)].copy()
            if not missing_fd.empty:
                missing_fd = missing_fd.sort_values(["season", "date", "home_team"], kind="mergesort").reset_index(drop=True)
                missing_fd["matchday"] = missing_fd.groupby("season").cumcount() // 10 + 1
                missing_fd["home_goals"] = missing_fd["fd_home_goals"]
                missing_fd["away_goals"] = missing_fd["fd_away_goals"]
                missing_fd["ht_home_goals"] = missing_fd["fd_ht_home_goals"] if "fd_ht_home_goals" in missing_fd.columns else np.nan
                missing_fd["ht_away_goals"] = missing_fd["fd_ht_away_goals"] if "fd_ht_away_goals" in missing_fd.columns else np.nan
                missing_fd = cleaner.add_target_columns(missing_fd, "home_goals", "away_goals")
                backfill_df = missing_fd[backbone_cols].copy()
                backfill_rows = len(backfill_df)
                df = pd.concat([backfill_df, of_part], ignore_index=True)
                logger.info(
                    "Backfilled %d pre-2010 matches (%s) from Football-Data E0 into backbone",
                    backfill_rows, sorted(missing_fd["season"].unique().tolist()),
                )
            else:
                df = of_part
        else:
            df = of_part

        assert df["match_id"].is_unique, "Backbone match_id is not unique!"
        logger.info("Backbone initialized | total_rows=%d (OpenFootball=%d, FD_backfill=%d)", len(df), len(of_part), backfill_rows)
        of_cov = len(of_part) / len(df) * 100.0
        of_note = "[bold green]✔ OK[/bold green]" if backfill_rows == 0 else "[bold green]✔ 2010+ (+FD 06-10)[/bold green]"
        merge_summary.append(("OpenFootball Backbone", "cyan", f"{len(of_part):,} / {len(df):,}", f"{of_cov:.1f}%", of_note))
        if progress:
            progress.advance(task)

        # Step 3: Merge Football-Data E0 match stats (1-to-1)
        if not fd_e0_clean.empty:
            fd_cols = [
                c for c in (
                    "match_id", "date", "referee",
                    "fd_home_goals", "fd_away_goals",
                    "fd_ht_home_goals", "fd_ht_away_goals",
                    "home_shots", "away_shots", "home_sot", "away_sot",
                    "home_corners", "away_corners", "home_fouls", "away_fouls",
                    "home_yellow", "away_yellow", "home_red", "away_red",
                    "odds_avg_h", "odds_avg_d", "odds_avg_a",
                )
                if c in fd_e0_clean.columns
            ]
            before = len(df)
            df = df.merge(
                fd_e0_clean[fd_cols].rename(columns={"date": "fd_date"}),
                on="match_id",
                how="left",
                validate="one_to_one",
            )
            log_row_count_diff(logger, before, len(df), "merge_football_data_e0")

            matched = int(df["fd_home_goals"].notna().sum())
            pct = matched / len(df) * 100
            both = df["fd_home_goals"].notna() & df["home_goals"].notna()
            disagree = int(
                ((df.loc[both, "home_goals"] != df.loc[both, "fd_home_goals"])
                 | (df.loc[both, "away_goals"] != df.loc[both, "fd_away_goals"])).sum()
            )
            if disagree > 0:
                logger.error("Score disagreements OpenFootball <-> Football-Data: %d", disagree)
            else:
                logger.info("Score agreement OpenFootball <-> Football-Data: 100%% (%d matches)", int(both.sum()))

            df["date"] = df["fd_date"].fillna(df["date"])
            if "fd_ht_home_goals" in df.columns:
                df["ht_home_goals"] = df["ht_home_goals"].fillna(df["fd_ht_home_goals"])
            if "fd_ht_away_goals" in df.columns:
                df["ht_away_goals"] = df["ht_away_goals"].fillna(df["fd_ht_away_goals"])
            drop_fd = [c for c in ("fd_date", "fd_home_goals", "fd_away_goals", "fd_ht_home_goals", "fd_ht_away_goals") if c in df.columns]
            df = df.drop(columns=drop_fd)
            merge_summary.append((
                "Football-Data E0", "blue", f"{matched:,} / {len(df):,}", f"{pct:.1f}%",
                "[bold green]✔ OK[/bold green]" if disagree == 0 and matched == len(df) else "[yellow]⚠ PARTIAL[/yellow]",
            ))
        else:
            logger.warning("Football-Data E0 is empty — match stats & odds will be missing.")
            merge_summary.append(("Football-Data E0", "blue", "0 / 1,900", "0.0%", "[yellow]⚠ EMPTY[/yellow]"))
        if progress:
            progress.advance(task)

        # Step 4: Merge Understat xG stats (1-to-1)
        xg_cols = ["home_xg", "away_xg", "home_npxg", "away_npxg", "home_ppda", "away_ppda", "home_deep", "away_deep"]
        if not us_clean.empty:
            keep_us = ["match_id"] + [c for c in xg_cols if c in us_clean.columns]
            before = len(df)
            df = df.merge(us_clean[keep_us], on="match_id", how="left", validate="one_to_one")
            log_row_count_diff(logger, before, len(df), "merge_understat")
            matched_us = int(df["home_xg"].notna().sum()) if "home_xg" in df.columns else 0
            merge_summary.append(("Understat xG", "yellow", f"{matched_us:,} / {len(df):,}", f"{matched_us / len(df) * 100:.1f}%", "[bold green]✔ OK[/bold green]"))
        else:
            logger.warning("Understat DataFrame is empty — setting xG columns to NaN.")
            for col in xg_cols:
                df[col] = np.nan
            merge_summary.append(("Understat xG", "yellow", f"0 / {len(df):,}", "0.0%", "[dim yellow]↷ OPTIONAL[/dim yellow]"))
        if progress:
            progress.advance(task)

        # Step 5: Attach pre-match ClubElo ratings
        df = _lookup_prematch_clubelo(df, elo_clean, logger)
        matched_elo = int(df[["home_clubelo_pre", "away_clubelo_pre"]].notna().all(axis=1).sum())
        merge_summary.append((
            "ClubElo (pre-match)", "magenta", f"{matched_elo:,} / {len(df):,}", f"{matched_elo / len(df) * 100:.1f}%",
            "[bold green]✔ OK[/bold green]" if matched_elo > 0 else "[dim yellow]↷ OPTIONAL[/dim yellow]",
        ))
        if not priors_df.empty:
            merge_summary.append(("Championship Priors (E1)", "bright_blue", f"{len(priors_df):,} team-seasons", "100.0%", "[bold green]✔ SAVED[/bold green]"))
        if progress:
            progress.advance(task)

        # Step 6: Sort & export
        df = df.sort_values(["date", "season", "home_team"], kind="mergesort").reset_index(drop=True)
        DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        parquet_path = DATA_PROCESSED_DIR / "matches_clean.parquet"
        csv_path = DATA_PROCESSED_DIR / "matches_clean.csv"
        df.to_parquet(parquet_path, index=False)
        df.to_csv(csv_path, index=False)

        logger.info("Saved unified match table -> %s (and %s)", parquet_path, csv_path)
        log_dataframe_summary(logger, df, "matches_clean")
        if progress:
            progress.advance(task)
        return df, parquet_path, csv_path

    if show_ui:
        with make_progress() as progress:
            task = progress.add_task("[bold green]Building Unified Table[/bold green]", total=6)
            df, parquet_path, csv_path = _run(progress, task)
    else:
        df, parquet_path, csv_path = _run()

    if show_ui:
        table = make_table(
            f"Unified Match Table Build Summary ({time.monotonic() - started:.2f}s)",
            [
                ("Source / Join", "left", "bold"),
                ("Matched", "right", "white"),
                ("Coverage", "right", "cyan"),
                ("Status", "center", "bold"),
            ],
        )
        for name, color, matched_str, cov_str, status in merge_summary:
            table.add_row(f"[{color}]{name}[/{color}]", matched_str, cov_str, status)

        console.print()
        console.print(table)
        console.print(
            f"[bold green]✔ Exported:[/bold green] {parquet_path} "
            f"[dim]({len(df):,} rows × {df.shape[1]} cols | {df['date'].min().date()} → {df['date'].max().date()})[/dim]"
        )
        console.print(f"[dim]CSV copy -> {csv_path}[/dim]")
        console.print(f"[dim]Full log -> {LOGS_DIR / '05_build_match_table.log'}[/dim]\n")

    return df


if __name__ == "__main__":
    build_match_table(show_ui=True)
