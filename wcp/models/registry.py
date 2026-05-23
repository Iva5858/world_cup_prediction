"""Auto-discovery model registry.

Scans wcp/models/*.py and registers every concrete subclass of BaseModel
that has a `name` class attribute.  New models appear automatically at
startup — no central list to maintain.

Usage:
    from wcp.models.registry import discover, get_active

    all_cls  = discover()    # {name: ModelClass}
    active   = get_active()  # {name: instance} for names listed in config.yaml
"""

from __future__ import annotations

import importlib
import logging
import pickle
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

_MODELS_DIR = Path(__file__).parent
_SKIP = frozenset({"base", "registry", "training_data", "run", "__init__"})
_PROJECT_ROOT = _MODELS_DIR.parent.parent
_CONFIG_PATH = _PROJECT_ROOT / "config.yaml"


def discover() -> dict[str, type]:
    """Return {model_name: ModelClass} for every auto-discovered model."""
    from wcp.models.base import BaseModel

    found: dict[str, type] = {}
    for path in sorted(_MODELS_DIR.glob("*.py")):
        if path.stem in _SKIP:
            continue
        module_name = f"wcp.models.{path.stem}"
        try:
            mod = importlib.import_module(module_name)
        except Exception as exc:
            log.warning("Could not import %s: %s", module_name, exc)
            continue
        for attr in vars(mod).values():
            if (
                isinstance(attr, type)
                and issubclass(attr, BaseModel)
                and attr is not BaseModel
                and hasattr(attr, "name")
            ):
                found[attr.name] = attr
                log.debug("Discovered model: %s (%s)", attr.name, module_name)

    return found


def get_active() -> dict[str, object]:
    """Return instantiated model objects for each name listed in config.yaml."""
    with open(_CONFIG_PATH) as fh:
        cfg = yaml.safe_load(fh)
    active_names: list[str] = cfg.get("models", {}).get("active_models", [])

    all_models = discover()
    result: dict[str, object] = {}
    for name in active_names:
        if name not in all_models:
            log.warning("Active model '%s' not found in discovered models", name)
            continue
        result[name] = all_models[name]()
    return result


def get_all_trained() -> dict[str, object]:
    """Return all models that have a pickle on disk, keyed by model name."""
    models_dir = _PROJECT_ROOT / "data" / "models"
    result: dict[str, object] = {}
    if not models_dir.exists():
        return result
    for pkl_path in sorted(models_dir.glob("*.pkl")):
        try:
            with open(pkl_path, "rb") as fh:
                result[pkl_path.stem] = pickle.load(fh)
            log.debug("Loaded trained model '%s'", pkl_path.stem)
        except Exception as exc:
            log.warning("Could not load %s: %s", pkl_path, exc)
    return result


def get_tournament_model() -> object | None:
    """Load the trained tournament model from disk.

    The model name comes from config.yaml tournament.active_model.
    Returns None if the pickle does not exist — run wcp.models.run first.
    """
    with open(_CONFIG_PATH) as fh:
        cfg = yaml.safe_load(fh)
    model_name: str = cfg.get("tournament", {}).get("active_model", "poisson_regression")
    pkl_path = _PROJECT_ROOT / "data" / "models" / f"{model_name}.pkl"
    if not pkl_path.exists():
        log.warning(
            "Trained model '%s' not found at %s — run python -m wcp.models.run first",
            model_name, pkl_path,
        )
        return None
    with open(pkl_path, "rb") as fh:
        model = pickle.load(fh)
    log.info("Loaded trained model '%s' from %s", model_name, pkl_path)
    return model
