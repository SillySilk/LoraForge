"""Load the two bundled faces: Averia Serif Libre for titles, Figtree for the rest.

They ship in ``assets/fonts`` and are registered at startup via ``QFontDatabase``, so
the app looks the same on any machine without a system install.

Call :func:`load_app_fonts` once, after the ``QApplication`` exists but before the
stylesheet is applied. It returns the map of logical role -> QSS family stack.
"""

from __future__ import annotations

import os
import re

from PySide6.QtGui import QFontDatabase

_FONT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "fonts"
)

# "System font" in Setup: every role uses the Windows interface face.
UI_STACK = '"Segoe UI", "Malgun Gothic", "Segoe UI Symbol", sans-serif'

# role -> (files, family name, fallback stack)
# "Segoe UI Symbol" is kept in every stack so Qt's per-glyph fallback can render the
# UI's arrows and check marks; "Malgun Gothic" follows so CJK text (Korean Windows)
# renders cleanly instead of falling into whatever Qt picks last.
_SYM = '"Segoe UI Symbol", "Malgun Gothic"'
_FONTS = {
    "display": (("averia-serif-libre-bold.ttf",), "Averia Serif Libre", f'"Segoe UI", {_SYM}, serif'),
    "body": (("figtree-regular.ttf", "figtree-bold.ttf"), "Figtree", f'"Segoe UI", {_SYM}, sans-serif'),
}

# Populated by load_app_fonts(); role -> a ready-to-use QSS font-family stack.
FAMILIES: dict[str, str] = {}


def load_app_fonts() -> dict[str, str]:
    """Register the bundled fonts and return role -> QSS family stack.

    Idempotent: safe to call more than once (Qt de-dupes by content).
    """
    FAMILIES.clear()
    for role, (filenames, name, fallback) in _FONTS.items():
        for filename in filenames:
            QFontDatabase.addApplicationFont(os.path.join(_FONT_DIR, filename))
        FAMILIES[role] = f'"{name}", {fallback}'
    return FAMILIES


# The role -> stack map currently IN EFFECT after mode resolution. Updated by
# apply_app_font(); empty means "forge" (fall through to FAMILIES).
ACTIVE_FAMILIES: dict[str, str] = {}


def resolve_families(mode: str | None = None, custom_family: str | None = None) -> dict[str, str]:
    """Role -> QSS stack honoring the user's font preference.

    Pass ``mode``/``custom_family`` explicitly (tests), or leave ``None`` to read
    the persisted setting. Unknown modes and custom-without-a-family resolve to
    forge (the bundled faces) so a corrupt setting can never blank the UI.
    """
    if mode is None:
        from core.settings import AppSettings
        s = AppSettings()
        mode = s.get("ui_font_mode")
        custom_family = s.get("ui_font_family")
    if mode == "system":
        return {role: UI_STACK for role in _FONTS}
    if mode == "custom" and (custom_family or "").strip():
        fam = custom_family.strip().replace('"', "")
        stack = f'"{fam}", "Segoe UI Symbol", "Malgun Gothic", sans-serif'
        return {role: stack for role in _FONTS}
    return dict(FAMILIES)


def apply_app_font(app=None) -> dict[str, str]:
    """Re-resolve the font preference and re-apply the app stylesheet, live."""
    from PySide6.QtWidgets import QApplication

    from utils.styles import build_stylesheet

    ACTIVE_FAMILIES.clear()
    ACTIVE_FAMILIES.update(resolve_families())
    target = app or QApplication.instance()
    if target is not None:
        target.setStyleSheet(build_stylesheet(ACTIVE_FAMILIES))
    return ACTIVE_FAMILIES


def family(role: str) -> str:
    """QSS font-family stack for a role ('display'/'body')."""
    stack = ACTIVE_FAMILIES.get(role) or FAMILIES.get(role)
    return stack or "sans-serif"


def primary_family(role: str) -> str:
    """First family name (unquoted) of the active stack — for QFont() consumers."""
    stack = family(role)
    m = re.match(r'\s*"([^"]+)"', stack)
    return m.group(1) if m else stack.split(",")[0].strip()
