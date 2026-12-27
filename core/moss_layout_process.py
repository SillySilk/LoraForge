"""Run scripts/moss_layout_run.py for one image, and decide which models may.

Mirrors core.joycaption.JoyCaptionProcess. JoyCaption can't place boxes, so it is
refused before anything loads; models the box test (2026-12-13 spike) found
unusable join it in LAYOUT_REFUSED_MODELS.
"""
import json
import re
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal

from core.moss_cast import NO_BOXES, STOP, WHO_IS_WHO
from utils.proc import apply_no_window

JOYCAPTION_ID = "fancyfeast/llama-joycaption-beta-one-hf-llava"
LAYOUT_REFUSED_MODELS = {JOYCAPTION_ID}
_REFUSALS = {
    JOYCAPTION_ID: "JoyCaption can't place boxes. Pick a Qwen 3.5 describe model in "
                   "Setup for MOSS Layout.",
}
_WARNING = "Make sure this describe model is a Qwen-style vision model that can place boxes."


def layout_model_problem(model_id: str) -> str:
    mid = (model_id or "").strip()
    if mid in LAYOUT_REFUSED_MODELS:
        return _REFUSALS.get(mid, f"{mid} failed the box test and can't make MOSS layouts. "
                                  f"Pick another describe model in Setup.")
    return ""


def layout_model_warning(model_id: str) -> str:
    """A warning for a model the app can't vouch for (a custom ID or a local GGUF)."""
    from core.describe_models import entry_for_repo
    mid = (model_id or "").strip()
    if mid in LAYOUT_REFUSED_MODELS or (entry_for_repo(mid) and mid.startswith("Qwen/")):
        return ""
    return _WARNING


def build_set_args(script: str, jobs_file: str, model_id: str = "", cache_dir: str = "",
                   gguf_model: str = "", gguf_mmproj: str = "", llama_server: str = "") -> list:
    """Arguments for scripts/moss_layout_set_run.py (a whole photo set)."""
    args = [script, jobs_file]
    for flag, value in (("model_id", model_id), ("cache_dir", cache_dir),
                        ("gguf_model", gguf_model), ("gguf_mmproj", gguf_mmproj),
                        ("llama_server", llama_server)):
        if value.strip():
            args.append(f"--{flag}={value.strip()}")
    return args


def build_layout_args(script: str, image: str, out: str, model_id: str = "",
                      cache_dir: str = "", omit=(), gguf_model: str = "",
                      gguf_mmproj: str = "", llama_server: str = "",
                      think_find: bool = False, recheck: str = "",
                      canvas: str = "auto") -> list:
    args = [script, image, "--out", out]
    if model_id.strip():
        args.append(f"--model_id={model_id.strip()}")
    if cache_dir.strip():
        args.append(f"--cache_dir={cache_dir.strip()}")
    if omit:
        from core.moss_layout import OMIT_KEYS
        args.append("--omit=" + ",".join(sorted(k for k in omit if k in OMIT_KEYS)))
    if think_find:
        args.append("--think_find")
    if recheck:
        args.append(f"--recheck={recheck}")
    if canvas and canvas != "auto":
        args.append(f"--canvas={canvas}")
    if gguf_model.strip() or llama_server.strip():
        args += [f"--gguf_model={gguf_model.strip()}",
                 f"--gguf_mmproj={gguf_mmproj.strip()}",
                 f"--llama_server={llama_server.strip()}"]
    return args


class MossLayoutProcess(QObject):
    log_line = Signal(str)
    finished = Signal(bool)  # True = layout written
    pick_needed = Signal(str)  # the run waits at Who's who; the found characters' file

    def __init__(self, parent=None):
        super().__init__(parent)
        self._process = None
        self._partial = ""     # output after the last line break, kept for the next read

    def start(self, sdscripts_path: str, image: str, out: str, model_id: str = "",
              cache_dir: str = "", omit=(), think_find: bool = False, recheck: str = "",
              canvas: str = "auto"):
        """`recheck` is a layout file whose text is checked again, instead of a new layout."""
        if self.is_running():
            return
        from core.env import subprocess_python
        from core.joycaption import resolve_run_inputs
        python = subprocess_python(sdscripts_path)
        script = str(Path(__file__).resolve().parents[1] / "scripts" / "moss_layout_run.py")
        extra = resolve_run_inputs("", model_id)
        args = build_layout_args(script, image, out, model_id, cache_dir, omit,
                                 extra["gguf_model"], extra["gguf_mmproj"],
                                 extra["llama_server"], think_find, recheck, canvas)
        self._launch(python, args)

    def _launch(self, python: str, args: list):
        self._partial = ""
        self._process = QProcess(self)
        apply_no_window(self._process)
        self._process.setProcessChannelMode(QProcess.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUTF8", "1")
        env.insert("PYTHONWARNINGS", "ignore::UserWarning")
        self._process.setProcessEnvironment(env)
        self._process.readyReadStandardOutput.connect(self._on_read)
        self._process.finished.connect(self._on_finished)
        self._process.start(python, args)
        self.log_line.emit(f"[Layout] {python} {' '.join(args)}")

    def stop(self):
        if self.is_running():
            self._process.terminate()
            if not self._process.waitForFinished(5000):
                self._process.kill()

    def is_running(self) -> bool:
        return self._process is not None and self._process.state() != QProcess.NotRunning

    def _on_read(self):
        if not self._process:
            return
        text = self._partial + bytes(self._process.readAllStandardOutput()).decode(
            "utf-8", errors="replace")
        lines = re.split(r"\r\n|\r|\n", text)     # progress bars redraw with a lone \r
        self._partial = lines.pop()
        for line in lines:
            self._on_line(line)

    def _on_line(self, line: str):
        if line.startswith(WHO_IS_WHO):
            self.pick_needed.emit(line[len(WHO_IS_WHO):].strip())
        elif line.strip():
            self.log_line.emit(line)

    def answer(self, picks):
        """Let a run waiting at Who's who go on with `picks` ({n: pick}), or stop it (None)."""
        if not self.is_running():
            return
        line = STOP if picks is None else json.dumps({str(n): p for n, p in picks.items()},
                                                     ensure_ascii=False)
        self._process.write((line + "\n").encode("utf-8"))

    def _on_finished(self, exit_code: int, _status):
        if self._partial.strip():
            self.log_line.emit(self._partial)
        self._partial = ""
        ok = exit_code == 0
        self.log_line.emit("[Layout] Finished." if ok else f"[Layout] Failed (exit code {exit_code}).")
        self.finished.emit(ok)


class MossLayoutSetProcess(MossLayoutProcess):
    """Box captions for a whole photo set, unattended: scripts/moss_layout_set_run.py."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.unboxable = []     # pictures this run looked at twice and could not box

    def _on_line(self, line: str):
        if line.startswith(NO_BOXES):
            self.unboxable.append(line[len(NO_BOXES):].strip())
        else:
            super()._on_line(line)

    def start_set(self, sdscripts_path: str, jobs: list, model_id: str = "",
                  cache_dir: str = ""):
        if self.is_running():
            return
        self.unboxable = []
        self._start_file(sdscripts_path, "moss_layout_set_run.py", jobs, model_id, cache_dir)

    def _start_file(self, sdscripts_path: str, script: str, jobs, model_id: str, cache_dir: str):
        import os
        import tempfile
        from core.env import subprocess_python
        from core.joycaption import resolve_run_inputs
        fd, self._jobs_file = tempfile.mkstemp(prefix="af_boxes_", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(jobs, f, ensure_ascii=False)
        script = str(Path(__file__).resolve().parents[1] / "scripts" / script)
        extra = resolve_run_inputs("", model_id)
        self._launch(subprocess_python(sdscripts_path), build_set_args(
            script, self._jobs_file, model_id, cache_dir, extra["gguf_model"],
            extra["gguf_mmproj"], extra["llama_server"]))

    def _on_finished(self, exit_code: int, status):
        Path(self._jobs_file).unlink(missing_ok=True)
        super()._on_finished(exit_code, status)


class MossNamesProcess(MossLayoutSetProcess):
    """Pictures looked at again for who is who: scripts/moss_names_run.py."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.found = {}        # {picture: {box index: name}} for each one looked at

    def start_names(self, sdscripts_path: str, jobs: list, model_id: str = "",
                    cache_dir: str = ""):
        import os
        import tempfile
        if self.is_running():
            return
        fd, self._out = tempfile.mkstemp(prefix="af_names_", suffix=".json")
        os.close(fd)
        self.found = {}
        self._start_file(sdscripts_path, "moss_names_run.py", {"jobs": jobs, "out": self._out},
                         model_id, cache_dir)

    def _on_finished(self, exit_code: int, status):
        text = Path(self._out).read_text(encoding="utf-8")
        Path(self._out).unlink()
        if text:
            self.found = {d["image"]: {i: name for name, i in d["found"].items()}
                          for d in json.loads(text)}
        super()._on_finished(exit_code, status)
