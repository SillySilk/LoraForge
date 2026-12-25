"""Where the folder and project pickers open: the last place used, kept between sessions."""
import os
from pathlib import Path

from core.paths import app_root, from_portable, to_portable
from core.settings import AppSettings

DATASET = "last_dataset_folder"
PROJECT = "last_project_folder"


def remember(key: str, folder: str) -> None:
    if folder:
        AppSettings().set(key, to_portable(str(folder)))


def last(key: str) -> str:
    """The last folder used, or the nearest one above it that still exists."""
    saved = from_portable(AppSettings().get(key))
    if not saved:
        return ""
    for folder in (Path(saved), *Path(saved).parents):
        if folder.is_dir():
            return os.path.normpath(folder)
    return ""


def projects_dir(root=None) -> str:
    folder = Path(root or app_root()) / "projects"
    folder.mkdir(parents=True, exist_ok=True)
    return str(folder)


def project_start() -> str:
    return last(PROJECT) or projects_dir()
