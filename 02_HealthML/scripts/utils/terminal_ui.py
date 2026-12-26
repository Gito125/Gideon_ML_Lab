# ==============================================================================
# FILE: scripts/utils/terminal_ui.py
# PURPOSE: Shared Rich terminal UI helpers for clean, consistent CLI output
# ==============================================================================

from __future__ import annotations

import logging
from typing import Any, cast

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

from scripts.utils.logging_setup import get_logger

console = Console()


def get_file_logger(name: str, log_filename: str, debug_mode: bool = False) -> logging.Logger:
    """Return a logger that writes full structured logs to logs/<file>.log while Rich drives CLI UI."""
    logger = get_logger(name, log_filename, debug_mode=debug_mode)
    for handler in list(logger.handlers):
        if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
            logger.removeHandler(handler)
    return logger


def print_banner(title: str, lines: list[str], border_style: str = "bright_cyan") -> None:
    """Render a consistent top-of-script Rich banner panel."""
    body = "\n".join([f"[bold white]{title}[/bold white]"] + lines)
    console.print(Panel.fit(body, border_style=border_style))


def make_progress() -> Progress:
    """Return a standardized Rich progress bar with spinner, percent, M/N count, and timer."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description:<36}"),
        BarColumn(bar_width=32),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    )


def make_table(title: str, columns: list[tuple[str, str, str]]) -> Table:
    """Create a styled Rich table from (header, justify, style) tuples."""
    table = Table(
        title=title,
        show_header=True,
        header_style="bold white",
        border_style="bright_black",
    )
    for header, justify, style in columns:
        table.add_column(header, justify=cast(Any, justify), style=style)
    return table
