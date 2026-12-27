# ==============================================================================
# FILE: scripts/feature_engineering/__init__.py
# PURPOSE: Clean Python exports for leak-free item content and user RFM features
# ==============================================================================

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any


def _load_mod(filename: str, mod_name: str) -> Any:
    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_item_mod = _load_mod("01_item_content_features.py", "fe_01_item_content_features")
_user_mod = _load_mod("02_user_behavioral_features.py", "fe_02_user_behavioral_features")

fit_item_content_representations = _item_mod.fit_item_content_representations
compute_item_historical_features = _item_mod.compute_item_historical_features
compute_user_historical_features = _user_mod.compute_user_historical_features

__all__ = [
    "compute_item_historical_features",
    "compute_user_historical_features",
    "fit_item_content_representations",
]
