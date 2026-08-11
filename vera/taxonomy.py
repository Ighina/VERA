"""
Taxonomy discovery and loading.

VERA now ships several taxonomies side by side in ``config/``:

    taxonomy_task_based.yaml   the modular, subtask-anchored taxonomy (PLAN.md)
    taxonomy_paperaudit.yaml   the eight PaperAudit-Bench corruption types
    taxonomy_spot.yaml         the six SPOT error categories
    taxonomy_wild.yaml         placeholder for the induced taxonomy

so a taxonomy has to be *selectable*.  Everything that takes a taxonomy accepts
either a path or a short name (the ``taxonomy_<name>.yaml`` stem), and
:func:`resolve_taxonomy_path` is the single place that turns one into the other.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

from vera.pipeline.extractor import load_taxonomy

logger = logging.getLogger(__name__)

CONFIG_DIR = Path("config")
PREFIX = "taxonomy_"


def list_taxonomies(config_dir: str | Path = CONFIG_DIR) -> Dict[str, Path]:
    """Map short name → path for every non-empty ``taxonomy_*.yaml`` in *config_dir*.

    Empty files are skipped: ``taxonomy_wild.yaml`` is a placeholder for a
    taxonomy that does not exist until ``run.py induce`` has produced one, and
    offering it as a choice would only produce a confusing load error.
    """
    config_dir = Path(config_dir)
    if not config_dir.is_dir():
        return {}
    found: Dict[str, Path] = {}
    for path in sorted(config_dir.glob(f"{PREFIX}*.y*ml")):
        if path.stat().st_size == 0:
            continue
        found[path.stem[len(PREFIX):]] = path
    return found


def resolve_taxonomy_path(spec: str | Path, config_dir: str | Path = CONFIG_DIR) -> Path:
    """Resolve a taxonomy spec — a path or a short name — to a file.

    Raises :class:`FileNotFoundError` naming the available taxonomies, since a
    typo'd short name is the likeliest way to get here.
    """
    path = Path(spec)
    if path.is_file():
        return path

    known = list_taxonomies(config_dir)
    name = str(spec)
    if name in known:
        return known[name]
    # Tolerate "taxonomy_spot" and "taxonomy_spot.yaml" as well as "spot".
    stem = Path(name).stem
    if stem.startswith(PREFIX):
        stem = stem[len(PREFIX):]
    if stem in known:
        return known[stem]

    raise FileNotFoundError(
        f"Taxonomy not found: {spec!r}. Give a path, or one of: "
        f"{', '.join(sorted(known)) or '(none in ' + str(config_dir) + ')'}"
    )


def taxonomy_name(path: str | Path) -> str:
    """Short name of a taxonomy file, used to label outputs."""
    stem = Path(path).stem
    return stem[len(PREFIX):] if stem.startswith(PREFIX) else stem


def load(spec: str | Path, config_dir: str | Path = CONFIG_DIR) -> Tuple[str, List[Dict[str, Any]]]:
    """Resolve *spec* and load it. Returns ``(short name, modules)``."""
    path = resolve_taxonomy_path(spec, config_dir)
    modules = load_taxonomy(path)
    logger.info("Taxonomy '%s': %d modules from %s", taxonomy_name(path), len(modules), path)
    return taxonomy_name(path), modules
