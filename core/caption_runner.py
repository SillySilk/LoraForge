"""The tag -> describe -> combine caption chain, without a GUI.

Lifted out of ui.dataset_tab so BatchRunner and DatasetTab drive the same code.
It is a QObject, not a QWidget: it needs a Qt event loop (QProcess) but no display,
so `main.py --run-batch` can run it under a bare QCoreApplication.

`plan_stages` is pure and carries the policy decision; the runner just executes.
"""
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from core import af_log, caption_manifest, caption_policy as cp, named_captions, recycle, whos_who
from core.caption_progress import parse_progress
from core.dataset_manager import combine_all
from core.gpu_check import free_vram_mb
from core.joycaption import JoyCaptionProcess
from core.moss_layout_process import MossLayoutSetProcess, layout_model_problem
from core.settings import AppSettings
from core.tagger import TaggerProcess


# Pictures that can't be boxed go to the Recycle Bin, unless they are more than this
# share of the set: then the model or the names are likelier at fault than the pictures.
MAX_BINNED_SHARE = 0.25

VALID_STAGES = ("tag", "describe", "combine", "layout")


def _default_chain():
    return ["tag", "describe", "combine"]


_STYLE_CHAINS = {
    "prose": ["describe", "combine"],
    "tags": ["tag", "combine"],
    "prose+tags": ["tag", "describe", "combine"],
}
_STYLE_SOURCES = {"prose": ("nl",), "tags": ("tags",), "prose+tags": ("nl", "tags")}


def vram_warning():
    """The pre-describe memory warning line, or None. Never raises: an unreadable
    probe is no reason to block or crash a caption run. Uses the describe threshold,
    not training's: a 4-bit describe model needs about 6 GB."""
    threshold = AppSettings().get("min_free_vram_describe_mb")
    if not threshold:
        return None
    try:
        free = free_vram_mb()
    except Exception:
        return None
    if free is None or free >= threshold:
        return None
    return (f"[Caption] only {free} MB VRAM free — the describe model may run out of "
            f"memory. Close other GPU apps if it fails.")


def chain_for_style(style: str) -> list:
    """The caption stages a caption style runs (core.models.CAPTION_STYLES)."""
    if style not in _STYLE_CHAINS:
        raise ValueError(f"unknown caption style {style!r}; expected one of {tuple(_STYLE_CHAINS)}")
    return list(_STYLE_CHAINS[style])


def sources_for_style(style: str) -> tuple:
    """Which sidecars Combine reads for a caption style."""
    if style not in _STYLE_SOURCES:
        raise ValueError(f"unknown caption style {style!r}; expected one of {tuple(_STYLE_SOURCES)}")
    return _STYLE_SOURCES[style]


@dataclass
class CaptionJob:
    dataset_folder: str
    sdscripts_path: str
    trigger: str = ""
    prefix: str = ""
    order: str = "nl_first"
    chain: list = field(default_factory=_default_chain)
    policy: str = cp.OVERWRITE
    characters_file: str = ""
    tagger_model_id: str = ""
    tagger_threshold: float = 0.35
    tagger_use_onnx: bool = True
    # Describe model. Empty describe_model_id lets the run script use its own
    # default; empty describe_cache_dir means auto (Hugging Face decides where
    # to look), which is what makes an already-downloaded model get found.
    describe_model_id: str = ""
    describe_cache_dir: str = ""
    caption_rules: list = field(default_factory=list)
    # core.models.CAPTION_STYLES; decides which sidecars Combine reads. The chain is
    # set separately (chain_for_style builds the matching one for unattended runs).
    caption_style: str = "prose+tags"
    # The LoRA's subject (character / concept / style). The describe prompt names a
    # person only for a character; a concept's name goes on the item and a style's on
    # nothing (characters.describe_prompt_for_image), so neither is learned as a person.
    subject_type: str = "character"
    # Just these pictures, described again whatever they have (the picture window's Rerun
    # names). None = the whole set, by `policy`.
    only: list = None
    keep_typed: bool = False    # with `only`: leave captions edited by hand as they are

    def combine_prefix(self) -> str:
        """What `combine_all(prefix=...)` receives. The trigger is NOT a separate
        parameter of combine_all — it rides at the head of the prefix. Mirrors
        ui/dataset_tab.py::_rebuild_txt_from_sidecars."""
        return ", ".join(b for b in [self.trigger.strip(), self.prefix.strip()] if b)


def plan_stages(job: CaptionJob, state) -> list:
    """[(stage, images)] in chain order. Stages with no images are dropped, so a
    fully-captioned folder under KEEP plans nothing at all."""
    for stage in job.chain:
        if stage not in VALID_STAGES:
            raise ValueError(
                f"unknown caption stage {stage!r} in job.chain — must be one of "
                f"{VALID_STAGES}")
    if job.only is not None:
        boxes = [j["image"] for j in whos_who.layout_jobs(job.dataset_folder, only=job.only)]
        words = [i for i in job.only
                 if not (job.keep_typed and named_captions.edited_by_hand(i))]
        return ([("layout", boxes)] if boxes and "layout" in job.chain else []) + [
            (s, list(words)) for s in ("describe", "combine") if s in job.chain and words]
    if "layout" in job.chain:
        # Boxes come first: the descriptions are told who they found where. They keep their
        # own record of what is done, so a set whose captions are finished can still have
        # pictures waiting for boxes.
        chain = [s for s in job.chain if s != "layout"]
        rest = plan_stages(replace(job, chain=chain), state)
        if job.policy == cp.KEEP:
            rest = _with_outdated(rest, chain, named_captions.outdated(
                job.dataset_folder, job.subject_type))
        waiting = whos_who.layout_jobs(job.dataset_folder, redo=job.policy == cp.OVERWRITE)
        return ([("layout", [j["image"] for j in waiting])] if waiting else []) + rest
    images = cp.images_for(state, job.policy)
    if not images:
        return []
    if job.policy == cp.FILL:
        # Only the sidecars each image lacks; Combine rebuilds every .txt.
        from core.dataset_manager import NL_EXT, TAGS_EXT
        need = {"tag": TAGS_EXT, "describe": NL_EXT}
        out = []
        for stage in job.chain:
            todo = list(images) if stage not in need else [
                i for i in images if not _has_sidecar(i, need[stage])]
            if todo:
                out.append((stage, todo))
        return out
    return [(stage, list(images)) for stage in job.chain]


def _with_outdated(stages: list, chain: list, outdated: list) -> list:
    """The planned stages, with the pictures whose people were (re)named since added to
    the ones that write their descriptions. Their tags don't depend on names."""
    if not outdated or "describe" not in chain:
        return stages
    plan = dict(stages)
    for stage in ("describe", "combine"):
        if stage in chain:
            have = plan.get(stage, [])
            plan[stage] = have + [i for i in outdated if i not in have]
    return [(s, plan[s]) for s in chain if plan.get(s)]


def _has_sidecar(image: str, ext: str) -> bool:
    try:
        return bool(Path(image).with_suffix(ext).read_text(encoding="utf-8").strip())
    except OSError:
        return False


class CaptionRunner(QObject):
    log_line = Signal(str)
    tick = Signal(str, int, int, str)   # phase, done, total, filename
    stage_started = Signal(str)         # a stage is launching (model loads come before any tick)
    stage_done = Signal(str)
    pictures_removed = Signal(list)     # paths sent to the Recycle Bin, before finished
    finished = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._job = None
        self._stages = []
        self._running = False
        self._only_file = None
        self._tagger = TaggerProcess(self)
        self._joy = JoyCaptionProcess(self)
        self._boxes = MossLayoutSetProcess(self)
        for proc in (self._tagger, self._joy, self._boxes):
            proc.log_line.connect(self._on_log)
        self._tagger.finished.connect(lambda ok: self._step_done("tag", ok))
        self._joy.finished.connect(lambda ok: self._step_done("describe", ok))
        self._boxes.finished.connect(lambda ok: self._step_done("layout", ok))

    def is_running(self) -> bool:
        return self._running

    def start(self, job: CaptionJob) -> bool:
        if self._running or not job.sdscripts_path or not job.dataset_folder:
            return False
        state = cp.scan(job.dataset_folder)
        self._stages = plan_stages(job, state)
        self._job = job
        if not self._stages:
            self.log_line.emit("[Caption] every image already captioned — nothing to do.")
            self.finished.emit(True)
            return True
        if job.only is None:
            caption_manifest.record_settings(
                job.dataset_folder, job.trigger, job.prefix, job.order, job.chain,
                caption_style=job.caption_style)
        if any(stage in ("describe", "layout") for stage, _ in self._stages):
            self._warn_if_vram_low()
        self._running = True
        self._next()
        return True

    def _warn_if_vram_low(self):
        """Best-effort pre-describe VRAM probe (see vram_warning). Never blocks."""
        line = vram_warning()
        if line:
            self.log_line.emit(line)

    def stop(self):
        """Abort the chain. Emits finished(False) exactly once, whether or not a
        subprocess is currently alive. Tearing state down BEFORE terminating the
        processes matters: QProcess.finished fires synchronously inside
        waitForFinished(), re-entering _step_done, which must find _running False
        and no-op rather than emit a second finished()."""
        if not self._running:
            return
        self._running = False
        self._stages = []
        for proc in (self._tagger, self._joy, self._boxes):
            if proc.is_running():
                proc.stop()
        self._cleanup_only_file()
        self.finished.emit(False)

    # ------------------------------------------------------------------

    def _write_only_file(self, images) -> str:
        fd, path = tempfile.mkstemp(prefix="af_only_", suffix=".txt", text=True)
        with open(fd, "w", encoding="utf-8") as f:
            f.write("\n".join(images))
        self._only_file = path
        return path

    def _cleanup_only_file(self):
        """Remove the temp --only file, if any. Safe to call more than once."""
        if self._only_file:
            Path(self._only_file).unlink(missing_ok=True)
            self._only_file = None

    def _on_log(self, line: str):
        af_log.append(line)
        self.log_line.emit(line)
        t = parse_progress(line)
        if t is not None:
            self.tick.emit(t.phase, t.done, t.total, t.filename)

    def _next(self):
        if not self._running:
            return
        if not self._stages:
            self._running = False
            self.finished.emit(True)
            return
        stage, images = self._stages[0]
        job = self._job
        self.stage_started.emit(stage)
        if stage == "tag":
            self._tagger.start(
                sdscripts_path=job.sdscripts_path, image_folder=job.dataset_folder,
                model_id=job.tagger_model_id, threshold=job.tagger_threshold,
                use_onnx=job.tagger_use_onnx,
                only_file=self._write_only_file(images))
        elif stage == "describe":
            named = {}
            if "layout" in job.chain:
                named["use_boxes"] = True
                redo = [i for i in named_captions.outdated(job.dataset_folder, job.subject_type)
                        if i in images]
                if job.only is not None:
                    named.update(redo_file=self._write_only_file(images), only_redo=True)
                elif redo:
                    named["redo_file"] = self._write_only_file(redo)
            self._joy.start(sdscripts_path=job.sdscripts_path,
                            image_folder=job.dataset_folder,
                            overwrite=(job.policy == cp.OVERWRITE),
                            model_id=job.describe_model_id,
                            cache_dir=job.describe_cache_dir,
                            name=job.trigger, subject=job.subject_type, **named)
        elif stage == "combine":
            written, errors = combine_all(
                job.dataset_folder, prefix=job.combine_prefix(), order=job.order,
                only=images, rules=job.caption_rules,
                sources=sources_for_style(job.caption_style))
            self.log_line.emit(f"[Combine] {written} caption file(s) built, {errors} error(s).")
            self._step_done("combine", errors == 0)
        elif stage == "layout":
            problem = layout_model_problem(job.describe_model_id)
            if problem:
                self._on_log(f"[Boxes] {problem}")
                self._step_done("layout", False)
                return
            todo = set(images)
            jobs = [j for j in whos_who.layout_jobs(job.dataset_folder, redo=True)
                    if j["image"] in todo]
            self._boxes.start_set(job.sdscripts_path, jobs, job.describe_model_id,
                                  job.describe_cache_dir)

    def _settle_boxes(self) -> bool:
        """After the box step: send the pictures that can't be boxed to the Recycle Bin.
        Judged against the whole set, never against this run's share of it: a retry of
        one stuck picture would otherwise always read as a total failure. False only when
        most of the set has no boxes."""
        folder = self._job.dataset_folder
        if self._job.only is not None:       # pictures asked for by name: never binned
            waiting = {j["image"] for j in whos_who.layout_jobs(folder, only=self._job.only)}
            for i in sorted(waiting):
                self._on_log(f"[Boxes] no new boxes for {Path(i).name}, so its description "
                             f"stays as it was.")
            left = ((s, [i for i in images if i not in waiting]) for s, images in self._stages)
            self._stages = [(s, images) for s, images in left if images]
            return len(waiting) < len(self._job.only)
        total = len(whos_who.pictures(folder))
        jobs = whos_who.layout_jobs(folder)
        waiting = {j["image"] for j in jobs}
        if len(waiting) * 2 > total:
            self._on_log(f"[Boxes] {len(waiting)} of {total} pictures have no boxes. "
                         f"Nothing was removed.")
            return False
        # A picture where everyone named has a face really shows them: the model failed, not
        # the picture. Only one that may be wrongly named is ever removed.
        # Nor is one whose people were boxed but not told apart: Who's who asks about those.
        shown = {j["image"] for j in jobs if j["people"] and all(p["face"] for p in j["people"])}
        asked = {j["image"] for j in jobs
                 if whos_who.who_found(folder, whos_who.picture_id(j["image"]))}
        shown |= asked
        stuck = [p for p in self._boxes.unboxable if p in waiting]
        good = [p for p in stuck if p in shown]
        stuck = [p for p in stuck if p not in shown]
        if good:
            self._on_log(f"[Boxes] no boxes yet for {', '.join(Path(p).name for p in good)}. "
                         f"Kept, and tried again on the next run.")
        if len(stuck) > total * MAX_BINNED_SHARE:
            self._on_log(f"[Boxes] {len(stuck)} of {total} pictures couldn't be boxed. That "
                         f"is too many to remove; they train on their normal captions.")
            return True
        removed = []
        for picture in stuck:
            name = Path(picture).name
            try:
                recycle.recycle_picture(picture)
            except OSError as e:
                self._on_log(f"[Boxes] couldn't remove {name} ({e}); it trains on its "
                             f"normal caption.")
                continue
            removed.append(picture)
            self._on_log(f"[Boxes] {name} couldn't be boxed after three tries, so it went to "
                         f"the Recycle Bin. Check that everyone in its file name is really "
                         f"in it before putting it back.")
        if removed:
            left = ((s, [i for i in images if i not in removed]) for s, images in self._stages)
            self._stages = [(s, images) for s, images in left if images]
            self.pictures_removed.emit(removed)
        return True

    def _report_names(self):
        wrong = named_captions.to_check(self._job.dataset_folder)
        if wrong:
            self._on_log(f"[Caption] {len(wrong)} description(s) need a look, their names may "
                         f"be wrong: " + "; ".join(f"{n} ({why})" for n, why in wrong))

    def _step_done(self, stage: str, ok: bool):
        if not self._running or not self._stages or self._stages[0][0] != stage:
            return
        _stage, images = self._stages.pop(0)
        self._cleanup_only_file()
        if stage == "layout" and ok:
            ok = self._settle_boxes()
            images = [i for i in images if Path(i).is_file()]
            if ok and self._job.policy == cp.KEEP and self._job.only is None:
                # People boxed just now may be missing from a description made earlier.
                chain = [s for s in self._job.chain if s != "layout"]
                self._stages = _with_outdated(self._stages, chain, named_captions.outdated(
                    self._job.dataset_folder, self._job.subject_type))
        if not ok:
            self._running = False
            self.log_line.emit(f"[Caption] {stage} failed — stopping. Completed steps are kept.")
            self.finished.emit(False)
            return
        caption_manifest.mark_stage(self._job.dataset_folder, stage, images)
        if stage == "describe" and "layout" in self._job.chain:
            self._report_names()
        self.stage_done.emit(stage)
        self._next()
