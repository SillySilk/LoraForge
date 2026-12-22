"""CollapsibleBox — a titled, click-to-expand section.

Used to sink set-once Train-tab configuration (Anima settings, optimizer, run
options, sample previews) below the primary flow while keeping it one click away.
"""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from utils.styles import icon


class CollapsibleBox(QWidget):
    def __init__(self, title: str, expanded: bool = False, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        self._toggle = QToolButton()
        self._toggle.setText(title)
        self._toggle.setCheckable(True)
        self._toggle.setChecked(expanded)
        self._toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self._toggle.setIcon(icon("chevron" if expanded else "right"))
        self._toggle.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._toggle.setCursor(Qt.PointingHandCursor)
        self._toggle.toggled.connect(self._on_toggled)
        v.addWidget(self._toggle)

        self._content = QFrame()
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(8, 8, 8, 8)
        self._content.setVisible(expanded)
        v.addWidget(self._content)

    def content_layout(self) -> QVBoxLayout:
        """The layout to add this section's widgets to."""
        return self._content_layout

    def set_expanded(self, expanded: bool) -> None:
        self._toggle.setChecked(expanded)

    def _on_toggled(self, checked: bool) -> None:
        self._toggle.setIcon(icon("chevron" if checked else "right"))
        self._content.setVisible(checked)
