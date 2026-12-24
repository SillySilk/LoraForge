"""Model presets: which base model a LoRA is for, and how that model is trained.

Each preset names the engine that trains it and the caption style it starts with.
Adding a model later means adding an entry here plus one proven real run — no new
code paths.
"""
from dataclasses import dataclass

KOHYA = "kohya"            # bundled sd-scripts (core/trainer.py)
ONETRAINER = "onetrainer"  # external OneTrainer install (core/engines/onetrainer)

CAPTION_STYLES = ("prose", "tags", "prose+tags")


@dataclass(frozen=True)
class StepProfile:
    """How a model's auto step target is derived (see core/step_calculator.py)."""
    batch_size: int
    exposures: dict        # {"character": int, "concept": int, "style": int}
    floor_steps: dict      # same keys
    soft_cap_steps: int
    # 0 = steps grow 1:1 with image count. Otherwise `exposures` hold exactly at this
    # many images, and steps grow by the square root of image count either side of it:
    # a character's face is in every picture, so extra pictures add variety, not a
    # proportional amount of new material to learn.
    anchor_images: int = 0


ANIMA_STEPS = StepProfile(4, {"character": 56, "concept": 34, "style": 26},
                          {"character": 800, "concept": 800, "style": 800}, 3000)
# MOSS people: 2,000 steps for 40 images = 50 exposures/image (2026-12-24), the middle of
# the 1,500-3,000 that published MOSS likeness recipes use. The earlier 800 left faces
# weak. Concept/style are unchanged. Steps grow by the square root of image count from
# that anchor (60 images -> ~2,450, not 3,000).
MOSS_STEPS = StepProfile(1, {"character": 50, "concept": 12, "style": 6},
                         {"character": 600, "concept": 400, "style": 300}, 2500,
                         anchor_images=40)


@dataclass(frozen=True)
class ModelPreset:
    id: str
    name: str
    engine: str
    caption_style: str
    # What a fresh run's "target steps" starts at. 0 = Auto (engine-computed).
    default_target_steps: int
    steps: "StepProfile | None" = None   # None = the engine computes steps (OneTrainer)
    min_vram_gb: int = 0
    forge_test: bool = True              # can the Forge test-render client use this model
    auto_character_steps: bool = False   # sizes each character LoRA's steps from its image count
    auto_memory: bool = False            # picks its own memory settings from the GPU (no Low-VRAM mode)


MODELS = {
    m.id: m for m in (
        ModelPreset("anima", "Anima", KOHYA, "prose+tags", 500, steps=ANIMA_STEPS),
        ModelPreset("krea2", "Krea 2", ONETRAINER, "prose+tags", 0),
        ModelPreset("moss", "MOSS-Image", KOHYA, "prose+tags", 2000,
                    steps=MOSS_STEPS, min_vram_gb=12, forge_test=False, auto_character_steps=True,
                    auto_memory=True),
    )
}

DEFAULT_MODEL = "anima"


def get(model_id: str) -> ModelPreset:
    try:
        return MODELS[model_id]
    except KeyError:
        raise KeyError(f"Unknown model preset: {model_id!r}") from None
