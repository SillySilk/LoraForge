"""Central app configuration over QSettings.

One typed home for every configurable value (paths, connections, app defaults, and the
Anima-honored advanced training knobs), replacing scattered ad-hoc QSettings calls and the
hardcoded Forge-Neo path. `build_extra_training_args()` / `prepare_sample_args()` turn the
advanced settings into the dict that `config_generator.generate_configs(extra_args=...)` merges.
"""
from pathlib import Path

from PySide6.QtCore import QSettings

from core.caption_policy import ASK

SETTINGS_ORG = "LoRA Forge"
SETTINGS_APP = "LoRA Forge"

# Older stores, newest first, each migrated once into the current store:
# AnimaForge (the app's name until the LoRA Forge rename) and PonyExpress/LoRATrainer
# (the project's first working name).
ANIMAFORGE_ORG = ANIMAFORGE_APP = "AnimaForge"
LEGACY_ORG = "PonyExpress"
LEGACY_APP = "LoRATrainer"
_MIGRATED_KEY = "_migrated_from_pony"
_MIGRATED_ANIMAFORGE_KEY = "_migrated_from_animaforge"
_MARKERS = {_MIGRATED_KEY, _MIGRATED_ANIMAFORGE_KEY}   # bookkeeping, not user data


def _migrate_between(old: QSettings, new: QSettings, marker: str = _MIGRATED_KEY) -> None:
    """Pure: copy keys from an older store into the new one, once, losslessly.

    No-op if `marker` is already set or if the new store already has data (never overwrites).
    """
    if new.value(marker, False, type=bool):
        return
    own = [k for k in new.allKeys() if k not in _MARKERS]
    if old.allKeys() and not own:
        for k in old.allKeys():
            new.setValue(k, old.value(k))
    new.setValue(marker, True)
    new.sync()


def _migrate_chain(sources, new: QSettings) -> None:
    """Pure: try each (store, marker) in order; the first one holding data fills `new`."""
    for old, marker in sources:
        _migrate_between(old, new, marker)


def migrate_legacy_settings() -> None:
    """One-time migration of the AnimaForge (or older PonyExpress) store into LoRA Forge."""
    _migrate_chain(
        [(QSettings(ANIMAFORGE_ORG, ANIMAFORGE_APP), _MIGRATED_ANIMAFORGE_KEY),
         (QSettings(LEGACY_ORG, LEGACY_APP), _MIGRATED_KEY)],
        QSettings(SETTINGS_ORG, SETTINGS_APP))

# Preview sampling is hardwired, not configurable. The compare grid is a fixed
# three-wide row per epoch (ui.train_tab.PREVIEW_COLS), and the earliest-best
# workflow needs a preview EVERY epoch. Exposing these as settings let a stray
# value (2) persist into every saved set and re-infect the store on load.
SAMPLE_EVERY_N_EPOCHS = 1
SAMPLE_COUNT = 3

DEFAULTS = {
    # Paths
    "model_scan_dir": "",
    "sdscripts_path": "",
    "dit_path": "",
    "qwen3_path": "",
    "vae_path": "",
    "output_dir": "",
    # Where the dataset and project pickers open next (core/recent_folders.py).
    "last_dataset_folder": "",
    "last_project_folder": "",
    "onetrainer_root": "",
    # Ask OneTrainer for profiler traces (OT_DEBUG_PROFILES) on Krea 2 runs; the
    # session moves them into the run folder afterwards.
    "debug_profiles": False,
    # Set once Krea Forge's settings and past runs were imported (core/kreaforge_import.py).
    "kreaforge_imported": False,
    # Model preset id (core/models.py) the app opens on: the last one chosen.
    "model": "anima",
    # Connections
    "forge_api_url": "http://127.0.0.1:7860",
    "forge_lora_dir": "",
    # MOSS box captions: on/off, and a folder holding InsightFace's buffalo_l files when
    # they aren't beside the MOSS models (core/face_match.py).
    "box_captions": False,
    "face_pack_dir": "",
    # On by default for every model: the finished LoRA is copied into forge_lora_dir.
    "forge_auto_deliver": True,
    # ComfyUI has no test-render API we can target (workflows vary), but a plain
    # copy into its LoRA folder covers the ComfyUI crowd (user feedback).
    "comfyui_lora_dir": "",
    # Custom training presets (JSON array — see core/train_presets.py)
    "train_presets_json": "",
    # Caption find/replace rules (JSON array of {"find","replace"} — see core/caption_rules.py).
    # Applied to the caption BODY only (nl/tags), never the trigger/prefix/lead, when a .txt
    # is built — never to the .tags/.nl sidecars on disk.
    "caption_rules_json": "[]",
    # App defaults (Train tab initializes from these)
    "default_optimizer": "prodigy",
    "default_network_dim": 16,
    "default_network_alpha": 8,
    "default_target_steps": 500,
    # Steps for each per-character LoRA (Home "Style + Characters", core/character_runs.py).
    "character_lora_steps": 500,
    # Power-user escape hatch: when True the auto step suggestion ignores the soft cap
    # (SOFT_CAP_STEPS) so large datasets can train longer. The floor still applies.
    "default_uncap_steps": False,
    "default_caption_order": "nl_first",
    # What captioning does when the dataset folder already holds .txt captions.
    # "ask" (default) prompts; "overwrite" clobbers; "keep" treats a captioned
    # image as done and skips it entirely. Batch resolves "ask" up front, once,
    # for the whole queue; headless has no GUI and degrades "ask" to "keep".
    "caption_existing_policy": ASK,
    # Describe (natural-language caption) model. index -1 == custom repo ID.
    # describe_cache_dir "" means auto: let Hugging Face use HF_HUB_CACHE /
    # HF_HOME / ~/.cache/huggingface/hub, so an already-downloaded model (or a
    # junction to one) is found instead of re-downloaded.
    "describe_model_index": 0,
    "describe_model_custom_id": "",
    "describe_cache_dir": "",
    # The local-GGUF describe choice (llama.cpp): the model file and its vision
    # (mmproj) file. Both are required; there is no download for this choice.
    "describe_gguf_model": "",
    "describe_gguf_mmproj": "",
    # Which describe instruction to send (core.describe_models.DESCRIBE_STYLES).
    "describe_style": "moss",
    "default_train_text_encoder": False,
    # Advanced training (Anima-honored only)
    "weighting_scheme": "sigmoid",
    "logit_mean": 0.0,
    "logit_std": 1.0,
    "caption_dropout_rate": 0.0,
    "flip_aug": False,
    "network_dropout": 0.0,
    # Resumability: write a training state every N steps (0 = epoch boundaries only)
    # so a mid-epoch Stop can resume losing at most this many steps.
    "save_every_n_steps": 250,
    # Pre-launch guard: warn if free VRAM is below this many MB before training (0 disables).
    "min_free_vram_mb": 12000,
    # Pictures added to a trained set (Past runs → Add character / element) are shown
    # this many times as often as the set's original pictures (core/added_sets.py).
    "added_set_emphasis": 3.0,
    # Describe (JoyCaption etc.) runs 4-bit and needs ~6 GB, far less than training;
    # warn below this before a describe pass. 0 disables.
    "min_free_vram_describe_mb": 7000,
    # Windows only: force USE_LIBUV=0 for training even when the user's own
    # environment already sets one (Setup → Training Environment). Off by default —
    # training_env_overrides() normally leaves an explicit USE_LIBUV alone so a
    # libuv-enabled build can opt in.
    "force_use_libuv_off": False,
    # Sample images during training (on by default so progress previews "just happen").
    # Every epoch by default: the workflow is watching per-epoch previews and stopping
    # at the earliest-best — a sparse default hid progress for whole runs (user feedback).
    "sample_enable": True,
    "sample_prompts": "",
    "sample_sampler": "euler_a",
    "sample_at_first": True,
    # Quality/safety scaffolding prepended to every preview prompt (after the trigger/anchor)
    # so progress images don't render in Anima's plain "unrefined base" style. Editable in
    # Setup; clear it to preview raw LoRA output. Lowercase, score_* keeps its underscore.
    "sample_quality_prefix": "masterpiece, best quality, score_7, safe",
    # UI font preference (decorative roles only — functional text always stays
    # on the system UI stack). mode: "forge" (bundled faces) | "system" | "custom".
    "ui_font_mode": "forge",
    "ui_font_family": "",   # family name; used only when mode == "custom"
    # Startup update check: compare the local commit against GitHub main and offer to
    # update when behind. skipped_update_commit silences the popup for one main SHA.
    "startup_update_check": True,
    "skipped_update_commit": "",
}

# Note: fp8_scaled is intentionally absent — anima_train_network.py hard-disables it
# ("Anima DiT does not support fp8_scaled"), so exposing it would be a dead control.


# Keys held in memory for the session only — never written to the backing store, so
# they start fresh each app launch instead of carrying last session's value over. The
# sample-prompts box is auto-filled from the dataset, so persisting it just left stale text.
# Turning previews off is a one-run choice: remembered, it silently cost later runs theirs.
EPHEMERAL_KEYS = {"sample_prompts", "sample_enable"}


# Anima preview seeds: prompt i renders with seed SAMPLE_SEED_BASE + i.
SAMPLE_SEED_BASE = 1000


class AppSettings:
    def __init__(self, settings: QSettings = None):
        self._s = settings or QSettings(SETTINGS_ORG, SETTINGS_APP)
        # Session-only store for EPHEMERAL_KEYS; shared across tabs because they share
        # this AppSettings instance, but gone on restart since it never hits disk.
        self._ephemeral = {}

    def get(self, key: str):
        default = DEFAULTS[key]
        if key in EPHEMERAL_KEYS:
            val = self._ephemeral.get(key, default)
        else:
            val = self._s.value(key, default)
        if isinstance(default, bool):
            if isinstance(val, str):
                return val.strip().lower() in ("true", "1", "yes")
            return bool(val)
        if isinstance(default, int):
            try:
                return int(val)
            except (TypeError, ValueError):
                return default
        if isinstance(default, float):
            try:
                return float(val)
            except (TypeError, ValueError):
                return default
        return str(val) if val is not None else default

    def set(self, key: str, value) -> None:
        if key in EPHEMERAL_KEYS:
            self._ephemeral[key] = value
            return
        self._s.setValue(key, value)
        self._s.sync()

    def first_run_scan_default(self) -> str:
        """Prefill for the model scan folder: saved value, else a generic auto-guess."""
        saved = self.get("model_scan_dir")
        if saved:
            return saved
        from core.model_locations import guess_model_scan_dir
        return guess_model_scan_dir()

    def build_extra_training_args(self) -> dict:
        """Advanced training-block args, omitting defaults/disabled (no dead keys)."""
        e = {}
        if self.get("weighting_scheme") != "sigmoid":
            e["weighting_scheme"] = self.get("weighting_scheme")
        if self.get("logit_mean") != 0.0:
            e["logit_mean"] = self.get("logit_mean")
        if self.get("logit_std") != 1.0:
            e["logit_std"] = self.get("logit_std")
        if self.get("caption_dropout_rate") > 0:
            e["caption_dropout_rate"] = self.get("caption_dropout_rate")
        if self.get("flip_aug"):
            e["flip_aug"] = True
        if self.get("network_dropout") > 0:
            e["network_dropout"] = self.get("network_dropout")
        return e

    def prepare_sample_args(self, output_dir: str, lora_name: str, trigger_word: str = "",
                            style_anchor: str = "", prompts=None, force: bool = False,
                            sample_flags: str = "",
                            sample_every_n_epochs: int = SAMPLE_EVERY_N_EPOCHS) -> dict:
        """If sample images are enabled, write the prompts file and return sample-* training args.

        Activation words (the trigger and the style anchor, if any) are prepended to every prompt
        so previews actually exercise the trained concept/style — each only added if not already
        present as a comma-separated token. `prompts` (a list) overrides the settings box —
        batch runs pass their own snapshot so the queue never depends on live UI state.
        `sample_flags` (the model recipe's preview flags, "" for Anima) go before the seed.
        `sample_every_n_epochs` is the model recipe's preview cadence.
        """
        if not self.get("sample_enable") and not force:
            return {}
        activations = [a.strip() for a in (trigger_word, style_anchor) if a and a.strip()]
        quality = [q.strip() for q in self.get("sample_quality_prefix").split(",") if q.strip()]
        if prompts is None:
            prompts = [p.strip() for p in self.get("sample_prompts").splitlines() if p.strip()]
        else:
            prompts = [" ".join(p.split()) for p in prompts if p and p.strip()]
        if not prompts:
            # Enabled but no prompts authored yet: fall back to a minimal preview so
            # progress images still render (activation words alone exercise likeness/style).
            prompts = [", ".join(activations)] if activations else ["portrait, high quality"]
        lines = []
        for p in prompts:
            existing = {t.strip().lower() for t in p.split(",") if t.strip()}
            # Canonical Anima order: quality/safety scaffolding first, then the learned
            # activations (trigger + @style anchor), then the prompt body. Skip duplicates.
            prefix = []
            for tok in quality + activations:
                if tok.lower() not in existing:
                    prefix.append(tok)
                    existing.add(tok.lower())
            if prefix:
                p = ", ".join(prefix + [p])
            # A fixed seed per prompt: previews from one epoch to the next, and from
            # two runs being compared, differ only by what the LoRA learned.
            flags = f" {sample_flags.strip()}" if sample_flags and sample_flags.strip() else ""
            if " --d " not in f" {p.lower()} ":
                p = f"{p}{flags} --d {SAMPLE_SEED_BASE + len(lines)}"
            elif flags:
                p = f"{p}{flags}"
            lines.append(p)
        cfg_dir = Path(output_dir) / "configs"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        f = cfg_dir / f"{lora_name}_sample.txt"
        f.write_text("\n".join(lines) + "\n", encoding="utf-8")
        args = {
            "sample_prompts": str(f.as_posix()),
            "sample_every_n_epochs": sample_every_n_epochs,
            "sample_sampler": self.get("sample_sampler"),
        }
        if self.get("sample_at_first"):
            args["sample_at_first"] = True
        return args
