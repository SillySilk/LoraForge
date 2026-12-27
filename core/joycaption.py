import sys
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal

from utils.proc import apply_no_window


def build_args(script: str, image_folder: str, ext: str = ".nl", overwrite: bool = False,
               prompt: str = "", model_id: str = "", cache_dir: str = "",
               name: str = "", subject: str = "", gguf_model: str = "",
               gguf_mmproj: str = "", llama_server: str = "",
               use_boxes: bool = False, redo_file: str = "", only_redo: bool = False) -> list:
    args = [script, image_folder, f"--ext={ext}"]
    if overwrite:
        args.append("--overwrite")
    if prompt.strip():
        args.append(f"--prompt={prompt.strip()}")
    if model_id.strip():
        args.append(f"--model_id={model_id.strip()}")
    # Empty means auto — the flag is omitted entirely so Hugging Face falls back
    # to HF_HUB_CACHE / HF_HOME / ~/.cache/huggingface/hub and finds a model the
    # user already has (including one reached through a directory junction).
    if cache_dir.strip():
        args.append(f"--cache_dir={cache_dir.strip()}")
    # The trigger word the prose calls the subject by when no character is assigned.
    if name.strip():
        args.append(f"--name={name.strip()}")
    # The LoRA's subject type: decides whether a name may name a person.
    if subject.strip():
        args.append(f"--subject={subject.strip().lower()}")
    # Tell the model who is where, from the set's box layouts (core/named_captions.py).
    if use_boxes:
        args.append("--use_boxes")
    if redo_file:
        args.append(f"--redo_file={redo_file}")
    if only_redo:
        args.append("--only_redo")
    # A local GGUF runs through llama.cpp instead of transformers. The flags go even
    # when a file is unset, so the script names the gap instead of handing the
    # "gguf:local" placeholder to Hugging Face as if it were a repo.
    if gguf_model.strip() or llama_server.strip():
        args += [f"--gguf_model={gguf_model.strip()}",
                 f"--gguf_mmproj={gguf_mmproj.strip()}",
                 f"--llama_server={llama_server.strip()}"]
    return args


def resolve_run_inputs(prompt: str, model_id: str, settings=None) -> dict:
    """What a describe run needs beyond the caller's own arguments: the instruction
    for the chosen style (when the caller gave none) and, for the local-GGUF choice,
    its two files and the llama.cpp server. Settings own both choices."""
    from core import describe_models as dm
    from core.settings import AppSettings
    s = settings or AppSettings()
    out = {"prompt": prompt.strip() or dm.describe_instruction(s.get("describe_style")),
           "gguf_model": "", "gguf_mmproj": "", "llama_server": ""}
    if model_id.strip() == dm.GGUF_REPO_ID:
        out.update(gguf_model=s.get("describe_gguf_model"),
                   gguf_mmproj=s.get("describe_gguf_mmproj"),
                   llama_server=str(dm.llama_server_path()))
    return out


class JoyCaptionProcess(QObject):
    """QProcess wrapper that runs scripts/joycaption_run.py in the sd-scripts venv.

    Mirrors core.tagger.TaggerProcess so the Dataset tab can drive both the same way.
    """

    log_line = Signal(str)
    finished = Signal(bool)  # True = success

    def __init__(self, parent=None):
        super().__init__(parent)
        self._process = None

    def start(
        self,
        sdscripts_path: str,
        image_folder: str,
        ext: str = ".nl",
        overwrite: bool = False,
        prompt: str = "",
        model_id: str = "",
        cache_dir: str = "",
        name: str = "",
        subject: str = "",
        use_boxes: bool = False,
        redo_file: str = "",
        only_redo: bool = False,
    ):
        if self._process is not None and self._process.state() != QProcess.NotRunning:
            return

        # JoyCaption needs torch/transformers — present in the unified .venv.
        from core.env import subprocess_python
        python = subprocess_python(sdscripts_path)

        script = str(Path(__file__).resolve().parents[1] / "scripts" / "joycaption_run.py")

        extra = resolve_run_inputs(prompt, model_id)
        args = build_args(script, image_folder, ext, overwrite, extra["prompt"], model_id,
                          cache_dir, name, subject, extra["gguf_model"], extra["gguf_mmproj"],
                          extra["llama_server"], use_boxes, redo_file, only_redo)

        self._process = QProcess(self)
        apply_no_window(self._process)  # no console window pop-up on Windows
        self._process.setProcessChannelMode(QProcess.MergedChannels)

        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUTF8", "1")
        env.insert("PYTHONWARNINGS", "ignore::UserWarning")
        self._process.setProcessEnvironment(env)

        self._process.readyReadStandardOutput.connect(self._on_read)
        self._process.finished.connect(self._on_finished)

        self._process.start(python, args)
        self.log_line.emit(f"[Describe] {python} {' '.join(args)}")

    def stop(self):
        if self._process and self._process.state() != QProcess.NotRunning:
            self._process.terminate()
            if not self._process.waitForFinished(5000):
                self._process.kill()

    def is_running(self) -> bool:
        return self._process is not None and self._process.state() != QProcess.NotRunning

    def _on_read(self):
        if not self._process:
            return
        data = self._process.readAllStandardOutput()
        text = bytes(data).decode("utf-8", errors="replace")
        for line in text.splitlines():
            if line.strip():
                self.log_line.emit(line)

    def _on_finished(self, exit_code: int, _status):
        success = exit_code == 0
        msg = "completed successfully" if success else f"failed (exit code {exit_code})"
        self.log_line.emit(f"[Describe] Captioning {msg}.")
        self.finished.emit(success)
