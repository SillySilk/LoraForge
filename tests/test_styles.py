import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from PySide6.QtWidgets import (
    QApplication,
    QPushButton,
    QStyle,
    QStyleOptionButton,
)
from utils import styles

_app = QApplication.instance() or QApplication([])


def test_stylesheet_covers_the_named_widgets():
    s = styles.DARK_STYLESHEET
    for sel in ("#btn_start", "#btn_stop", "#image_card", "#label_section", "#af_nav",
                "#af_screen_title"):
        assert sel in s, sel


def test_every_picture_the_stylesheet_names_exists():
    import re
    urls = re.findall(r"url\(([^)]+)\)", styles.DARK_STYLESHEET)
    assert urls and all(Path(u).is_file() for u in urls)
    assert Path(styles.asset_url("anvil.webp")).is_file()


def test_every_icon_used_in_the_ui_exists():
    import re
    root = Path(__file__).resolve().parents[1]
    used = set()
    for f in (root / "ui").glob("*.py"):
        text = f.read_text(encoding="utf-8")
        for call in re.findall(r"\bicon\(([^)]*)\)", text):
            used |= set(re.findall(r'"([a-z-]+)"', call))
    assert used and all(not styles.icon(n).isNull() for n in used)
    assert all((root / "assets" / "icons" / f"{n}.svg").is_file() for n in used)


def test_stylesheet_applies_without_error():
    _app.setStyleSheet(styles.DARK_STYLESHEET)
    assert _app.styleSheet() == styles.DARK_STYLESHEET


def _content_width(object_name: str, w: int, h: int) -> int:
    """Width the style leaves for the button's label, after border + padding.

    Measured through QStyle rather than by counting painted pixels: a pixel
    count depends on which fonts happen to be installed and on whichever
    stylesheet an earlier test left applied, so it flakes. The content rect is
    pure geometry.
    """
    _app.setStyleSheet(styles.build_stylesheet())
    b = QPushButton("X")
    b.setObjectName(object_name)
    b.setFixedSize(w, h)
    b.show()
    opt = QStyleOptionButton()
    opt.initFrom(b)
    opt.rect = b.rect()
    return b.style().subElementRect(QStyle.SE_PushButtonContents, opt, b).width()


@pytest.mark.parametrize(
    "object_name, w, h",
    [
        ("af_collapse_btn", 26, 26),   # sidebar collapse / expand
        ("af_icon_btn", 32, 32),       # batch row: move up, move down, remove
        ("af_icon_btn", 28, 28),       # train recovery dismiss
        ("af_modal_close", 32, 32),    # modal close
    ],
)
def test_square_icon_buttons_leave_room_for_their_glyph(object_name, w, h):
    """A square icon button must not inherit QPushButton's 14px side padding.

    At 26px wide that padding leaves a *negative* content rect, so Qt clips the
    glyph away entirely and the button ships as an empty box — which is exactly
    what happened to the Batch row's up/down/remove buttons, the Train recovery
    dismiss, and the sidebar collapse chevron.
    """
    assert _content_width(object_name, w, h) >= 16
