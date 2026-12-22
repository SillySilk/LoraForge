"""The painted band across the top of every screen."""
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtWidgets import QWidget

# The strip of assets/anvil.webp to show: crystal tip to anvil, full width.
_SCENE = QRect(0, 36, 1536, 420)


class Painting(QWidget):
    """The scene stands whole at the right; its own left edge of open sky is stretched
    across the rest, so a title can sit there at any window width."""

    def __init__(self, picture: QPixmap, parent=None):
        super().__init__(parent)
        self._scene = picture.copy(_SCENE)
        self._scaled = self._sky = QPixmap()

    def paintEvent(self, _event):
        ratio = self.devicePixelRatioF()
        height = round(self.height() * ratio)
        if self._scaled.height() != height:
            self._scaled = self._scene.scaledToHeight(height, Qt.SmoothTransformation)
            # Squeezed to a few pixels and back: the sky's colours without its paper
            # grain, which would stretch into stripes.
            self._sky = self._scene.copy(0, 0, 40, self._scene.height()).scaled(
                1, 8, Qt.IgnoreAspectRatio, Qt.SmoothTransformation).scaled(
                1, height, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        scene_width = round(self._scaled.width() / ratio)
        left = self.width() - scene_width
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        if left > 0:
            painter.drawPixmap(QRect(0, 0, left, self.height()), self._sky)
        painter.drawPixmap(QRect(left, 0, scene_width, self.height()), self._scaled)
