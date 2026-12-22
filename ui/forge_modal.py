"""Reusable forge-style modal overlay.

Options and pickers open here (Caption Options, Train Options, presets, the Ready
checklist) instead of in separate OS windows: :class:`ForgeModal` is an overlay
``QWidget`` parented to the main window, a dimmed scrim behind a centred card with a
close button and a short fade-and-rise entrance.

Usage::

    m = ForgeModal(main_window, title="Captioning",
                   subtitle="Pick the passes. The set runs top to bottom.")
    m.body.addWidget(...)            # content
    cancel = m.add_footer_button("Cancel")
    run = m.add_footer_button("Run Captioning", primary=True)
    cancel.clicked.connect(m.close_modal)
    m.open()

The scrim swallows clicks to the app behind it; clicking the scrim (or Esc, or
the close button) closes. Connect :attr:`closed` for teardown.
"""

from __future__ import annotations

from PySide6.QtCore import (
    Qt, Signal, QEvent, QObject, QPoint, QPropertyAnimation, QEasingCurve,
    QParallelAnimationGroup,
)
from PySide6.QtWidgets import (
    QFrame, QGraphicsOpacityEffect, QHBoxLayout, QLabel, QPushButton,
    QScrollArea, QVBoxLayout, QWidget,
)

from utils.styles import icon


class ForgeModal(QWidget):
    closed = Signal()

    def __init__(self, parent: QWidget, title: str, subtitle: str | None = None, max_width: int = 520):
        super().__init__(parent)
        self.setObjectName("af_modal_scrim")
        self.setAttribute(Qt.WA_StyledBackground)
        self._max_width = max_width
        self._anim = None

        # ---- card ----
        self._card = QWidget(self)
        self._card.setObjectName("af_modal_card")
        card_v = QVBoxLayout(self._card)
        card_v.setContentsMargins(0, 0, 0, 0)
        card_v.setSpacing(0)

        # scrolling inner content so tall modals stay within the window
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = self._inner = QWidget()
        inner.setObjectName("af_modal_card")
        iv = QVBoxLayout(inner)
        iv.setContentsMargins(28, 22, 28, 24)
        iv.setSpacing(8)

        lbl_title = QLabel(title)
        lbl_title.setObjectName("af_modal_title")
        iv.addWidget(lbl_title)
        if subtitle:
            lbl_sub = QLabel(subtitle)
            lbl_sub.setObjectName("af_marker")
            lbl_sub.setWordWrap(True)
            lbl_sub.setContentsMargins(0, 2, 0, 10)
            iv.addWidget(lbl_sub)
        else:
            iv.addSpacing(8)

        # caller-populated content
        self.body = QVBoxLayout()
        self.body.setSpacing(12)
        iv.addLayout(self.body)

        iv.addStretch()

        # footer (right-aligned action buttons)
        self._footer = QHBoxLayout()
        self._footer.setSpacing(12)
        self._footer.addStretch()
        iv.addSpacing(12)
        iv.addLayout(self._footer)

        scroll.setWidget(inner)
        card_v.addWidget(scroll)

        # floating close button
        self._close_btn = QPushButton(self._card)
        self._close_btn.setObjectName("af_modal_close")
        self._close_btn.setIcon(icon("close"))
        self._close_btn.setToolTip("Close")
        self._close_btn.setFixedSize(32, 32)
        self._close_btn.setCursor(Qt.PointingHandCursor)
        self._close_btn.clicked.connect(self.close_modal)

        # opacity effect used for the fade portion of af-rise
        self._fx = QGraphicsOpacityEffect(self._card)
        self._card.setGraphicsEffect(self._fx)

        if parent is not None:
            parent.installEventFilter(self)

    # ------------------------------------------------------------------
    def add_footer_button(self, text: str, primary: bool = False,
                          danger: bool = False) -> QPushButton:
        btn = QPushButton(text)
        if primary:
            btn.setObjectName("btn_start")
        elif danger:
            btn.setObjectName("btn_danger")
        else:
            btn.setObjectName("af_btn_ghost")
        btn.setMinimumHeight(40)
        btn.setCursor(Qt.PointingHandCursor)
        self._footer.addWidget(btn)
        return btn

    def open(self):
        """Show the modal centred over the parent with the af-rise entrance."""
        self._reposition()
        self.show()
        self.raise_()
        self._animate_in()
        self.setFocus()

    def close_modal(self):
        self.hide()
        self.closed.emit()
        self.deleteLater()

    # ------------------------------------------------------------------
    def _reposition(self):
        parent = self.parentWidget()
        if parent is None:
            return
        self.setGeometry(parent.rect())
        pw, ph = parent.width(), parent.height()
        w = min(self._max_width, max(320, pw - 64))
        self._card.setFixedWidth(w)
        # Ask the content, not the card: a scroll area reports a small fixed size
        # whatever is inside it, which cut tall pop-ups off with room to spare.
        layout = self._inner.layout()
        layout.activate()
        needed = (layout.heightForWidth(w) if layout.hasHeightForWidth()
                  else layout.sizeHint().height())
        h = min(needed, int(ph * 0.9))
        self._card.resize(w, h)
        x = (pw - w) // 2
        y = (ph - h) // 2
        self._card.move(x, max(24, y))
        self._card_home = self._card.pos()
        self._close_btn.move(w - 32 - 12, 12)
        self._close_btn.raise_()

    def _animate_in(self):
        home = self._card_home
        start = QPoint(home.x(), home.y() + 16)
        move = QPropertyAnimation(self._card, b"pos", self)
        move.setDuration(360)
        move.setStartValue(start)
        move.setEndValue(home)
        move.setEasingCurve(QEasingCurve.OutCubic)
        fade = QPropertyAnimation(self._fx, b"opacity", self)
        fade.setDuration(220)
        fade.setStartValue(0.0)
        fade.setEndValue(1.0)
        fade.setEasingCurve(QEasingCurve.OutCubic)
        group = QParallelAnimationGroup(self)
        group.addAnimation(move)
        group.addAnimation(fade)
        group.start(QPropertyAnimation.DeleteWhenStopped)
        self._anim = group

    # ---- input: scrim click / Esc close, keep parent-sized ----
    def mousePressEvent(self, event):
        # clicks that reach the scrim (not the card) dismiss the modal
        self.close_modal()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.close_modal()
        else:
            super().keyPressEvent(event)

    def eventFilter(self, obj: QObject, event: QEvent):
        if obj is self.parentWidget() and event.type() == QEvent.Resize:
            if self.isVisible():
                self._reposition()
        return False
