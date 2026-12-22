"""Pop-ups are as tall as their content when the window has room for it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtWidgets import QApplication, QLabel, QWidget  # noqa: E402

from ui.forge_modal import ForgeModal  # noqa: E402


def _open(content_height: int, window_height: int) -> ForgeModal:
    QApplication.instance() or QApplication([])
    window = QWidget()
    window.resize(1200, window_height)
    modal = ForgeModal(window, title="Tall")
    modal._test_window = window
    block = QLabel("content")
    block.setFixedHeight(content_height)
    modal.body.addWidget(block)
    modal.add_footer_button("Close")
    modal.open()
    return modal


def test_tall_content_is_not_cut_off_when_it_fits():
    assert _open(600, 1000)._card.height() >= 700


def test_card_stays_inside_a_short_window():
    modal = _open(2000, 720)
    assert modal._card.height() <= 720 * 0.9
