"""A read-only log pane that shows every line exactly as written.

QTextEdit.append() renders a line that looks like HTML, and log lines carry file names and
text from dataset folders, which may come from anywhere: markup there could make the app
load a file or a network path.
"""
from PySide6.QtWidgets import QPlainTextEdit


class PlainLog(QPlainTextEdit):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setObjectName("log_output")

    def append(self, line: str):
        self.appendPlainText(line)
