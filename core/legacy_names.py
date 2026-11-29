"""Adopt dataset files written under the app's old AnimaForge name.

The app was renamed AnimaForge -> LoRA Forge, and two per-dataset files carried the
old name: the `.animaforge/` caption-progress folder and `animaforge_characters.json`.
The first time a dataset is touched after the rename, the old file is renamed to
the new name in place, so nothing is copied and nothing is lost.
"""
from pathlib import Path


def adopt(new: Path, old: Path) -> Path:
    """Rename `old` to `new` when only `old` exists; return the path to use.

    When both exist the new one wins and the old one is left alone (never
    clobbered). If the rename fails (file locked, read-only share) the old path
    is returned so the dataset's data is still the data that gets read and written.
    """
    if new.exists() or not old.exists():
        return new
    try:
        old.rename(new)
    except OSError:
        return old
    return new
