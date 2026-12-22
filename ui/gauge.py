"""The four live training readouts on the Train screen: Epoch, Loss, Speed, ETA.

Each :class:`Gauge` shows its label, the current value in large figures and a thin
bar for how far along it is. :class:`DialRow` lays the four out in a row.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import QPainter, QColor, QFont
from PySide6.QtWidgets import QWidget, QHBoxLayout, QFrame

from utils.fonts import primary_family
from utils.styles import BUTTON, CREAM, QUIET, TEAL


class Gauge(QWidget):
    def __init__(self, label: str, parent=None):
        super().__init__(parent)
        self._label = label
        self._value_text = "—"
        self._frac = 0.0
        self._note = ""
        self.setMinimumSize(96, 74)

    def set(self, value_text: str, fraction: float, note: str = "") -> None:
        """Update the readout: value text, 0..1 bar fill and a small note after the label."""
        self._value_text = value_text
        self._frac = max(0.0, min(1.0, float(fraction)))
        self._note = note
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        font = QFont(primary_family("body"))
        font.setPixelSize(14)
        p.setFont(font)
        p.setPen(QColor(QUIET))
        text = f"{self._label}, {self._note}" if self._note else self._label
        p.drawText(QRectF(0, 0, w, 20), Qt.AlignLeft | Qt.AlignVCenter, text)
        font.setBold(True)
        font.setPixelSize(22)
        while font.pixelSize() > 14:
            p.setFont(font)
            if p.fontMetrics().horizontalAdvance(self._value_text) <= w:
                break
            font.setPixelSize(font.pixelSize() - 1)
        p.setFont(font)
        p.setPen(QColor(CREAM))
        p.drawText(QRectF(0, 22, w, 32), Qt.AlignLeft | Qt.AlignVCenter, self._value_text)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(BUTTON))
        p.drawRoundedRect(QRectF(0, h - 8, w, 6), 3, 3)
        if self._frac > 0:
            p.setBrush(QColor(TEAL))
            p.drawRoundedRect(QRectF(0, h - 8, max(6.0, w * self._frac), 6), 3, 3)
        p.end()


class DialRow(QFrame):
    """Row of the four training dials. Update via the typed setters below."""

    _LOSS_FACE = 0.25

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("af_card")
        self._last_loss = None
        row = QHBoxLayout(self)
        row.setContentsMargins(16, 12, 16, 12)
        row.setSpacing(24)
        self.epoch = Gauge("Epoch")
        self.loss = Gauge("Loss")
        self.speed = Gauge("Speed")
        self.eta = Gauge("ETA")
        for g in (self.epoch, self.loss, self.speed, self.eta):
            row.addWidget(g, 1)

    def set_epoch(self, current: int, total: int):
        frac = (current / total) if total else 0.0
        self.epoch.set(f"{current} / {total}" if total else f"{current}", frac)

    def set_loss(self, loss: float):
        # Informational only — no green/amber/red 'danger' zones. For a flow-matching model
        # like Anima the absolute loss is a weak, noisy overfitting signal; the user judges by
        # the sample previews and stops by eye. We show the value + a simple trend arrow.
        frac = min(1.0, loss / self._LOSS_FACE)
        trend = ""
        if self._last_loss is not None:
            if loss < self._last_loss - 1e-4:
                trend = "falling"
            elif loss > self._last_loss + 1e-4:
                trend = "rising"
            else:
                trend = "flat"
        self._last_loss = loss
        self.loss.set(f"{loss:.3f}", frac, note=trend)

    def set_speed(self, it_s: float, ceiling: float = 4.0):
        # Fast GPUs (RTX 5090) exceed a fixed 4 it/s and would fill the bar for the
        # whole run — let the session's observed peak stretch the scale instead.
        self._speed_peak = max(getattr(self, "_speed_peak", 0.0), it_s)
        self.speed.set(f"{it_s:.2f} it/s", min(1.0, it_s / max(ceiling, self._speed_peak)))

    def set_eta(self, eta_seconds: int, elapsed_seconds: int = 0):
        from core.train_metrics import format_eta
        total = eta_seconds + elapsed_seconds
        frac = (elapsed_seconds / total) if total else 0.0
        self.eta.set(format_eta(eta_seconds), frac)
