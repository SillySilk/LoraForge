"""A thick, shared run-progress widget used on both Home and the Train tab.

Replaces the thin QProgressBar that lived only on the Train tab. It shows a phase
label (Detecting / Captioning / Training / Done / Error), a step / total count and
a bar. The same instance type is reused in both places so
the two surfaces always look and behave identically.
"""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QVBoxLayout, QWidget


class RunProgress(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)

        top = QHBoxLayout()
        self._phase = QLabel("Idle")
        self._phase.setObjectName("step_title")
        top.addWidget(self._phase)
        top.addStretch()
        self._counter = QLabel("")
        self._counter.setObjectName("step_status")
        top.addWidget(self._counter)
        v.addLayout(top)

        self._bar = QProgressBar()
        self._bar.setMinimum(0)
        self._bar.setMaximum(100)
        self._bar.setValue(0)
        self._bar.setTextVisible(False)
        self._bar.setFixedHeight(10)
        v.addWidget(self._bar)
        self._mark("")

    # ---- styling helper ----
    def _mark(self, state: str):
        """state "error" turns the label and bar rose; "" is the normal look."""
        self._bar.setProperty("state", state)
        self._phase.setObjectName("label_bad" if state == "error" else "step_title")
        for widget in (self._bar, self._phase):
            widget.style().unpolish(widget)
            widget.style().polish(widget)

    # ---- public API ----
    def set_phase(self, label: str):
        self._phase.setText(label or "")
        self._mark("")

    def set_progress(self, step: int, total: int):
        """Determinate progress. total <= 0 falls back to a waiting state."""
        total = int(total or 0)
        step = max(0, int(step or 0))
        if total <= 0:
            self._bar.setMaximum(100)
            self._bar.setValue(0)
            self._counter.setText("")
            return
        self._bar.setMaximum(total)
        self._bar.setValue(min(step, total))
        self._counter.setText(f"{min(step, total)} / {total}")

    def set_indeterminate(self, label: str = ""):
        """Busy mode for phases with no known step total (detect / caption warmup)."""
        if label:
            self.set_phase(label)
        self._bar.setMaximum(0)  # Qt renders a busy/marquee bar
        self._counter.setText("")

    def set_done(self, label: str = "Done"):
        self.set_phase(label)
        self._bar.setMaximum(100)
        self._bar.setValue(100)

    def set_error(self, label: str = "Error"):
        self._phase.setText(label)
        self._bar.setMaximum(100)
        self._mark("error")

    def reset(self):
        self._phase.setText("Idle")
        self._counter.setText("")
        self._bar.setMaximum(100)
        self._bar.setValue(0)
        self._mark("")

    def apply(self, payload: dict):
        """Drive the widget from a serializable payload, so one signal can mirror this
        progress onto multiple RunProgress instances (Train + Home)."""
        kind = (payload or {}).get("kind")
        if kind == "phase":
            self.set_phase(payload.get("label", ""))
        elif kind == "progress":
            self.set_progress(payload.get("step", 0), payload.get("total", 0))
        elif kind == "indeterminate":
            self.set_indeterminate(payload.get("label", ""))
        elif kind == "done":
            self.set_done(payload.get("label", "Done"))
        elif kind == "error":
            self.set_error(payload.get("label", "Stopped"))
        elif kind == "reset":
            self.reset()
