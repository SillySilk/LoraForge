"""The caption files a MOSS run trains on when box captions are on (no Qt).

Each picture gets a `.moss` file with two captions: its layout as the JSON MOSS reads,
and its ordinary caption. The trainer picks one at random each time it sees the picture,
so the LoRA answers to both kinds of prompt. The ordinary `.txt` is never touched.

The boxes are written for the exact picture the trainer makes: scaled and centre-cropped
to its size bucket, as sd-scripts' BucketManager.select_bucket and
trim_and_resize_if_required do (checked against them in tests/test_moss_captions.py).
"""
import json
import math
from pathlib import Path

from core import whos_who

EXT = ".moss"
SEPARATOR = "---===---"
_MIN_PX = 16


class BoxCaptionError(Exception):
    """This run can't use box captions; the message says why."""


def bucket_for(w: int, h: int, resolution: int, step: int = 64):
    """(bucket size, scaled size) for a picture, with bucket_no_upscale on."""
    area, ratio = resolution * resolution, w / h
    down = lambda x: int(x + 0.5) - int(x + 0.5) % step
    scaled = (w, h)
    if w * h > area:
        rw = math.sqrt(area * ratio)
        rh = area / rw
        by_w = down(rw)
        by_h = down(rh)
        ratio_w = by_w / down(by_w / ratio)
        ratio_h = down(by_h * ratio) / by_h
        if abs(ratio_w - ratio) < abs(ratio_h - ratio):
            scaled = (by_w, int(by_w / ratio + 0.5))
        else:
            scaled = (int(by_h * ratio + 0.5), by_h)
    return (scaled[0] - scaled[0] % step, scaled[1] - scaled[1] % step), scaled


def compile_layout(draft: dict, size, resolution: int) -> str:
    """The draft as MOSS's one-line JSON, its boxes measured from the centre of the
    picture the trainer will see. Raises BoxCaptionError if no box is left in view."""
    (bw, bh), (sw, sh) = bucket_for(size[0], size[1], resolution)
    fx, fy = sw / draft["width"], sh / draft["height"]
    left, top = (sw - bw) // 2, (sh - bh) // 2
    items = []
    for item in draft["items"]:
        x1, y1, x2, y2 = item["bbox"]
        x1, x2 = (min(max(x * fx - left, 0), bw) for x in (x1, x2))
        y1, y2 = (min(max(y * fy - top, 0), bh) for y in (y1, y2))
        if x2 - x1 < _MIN_PX or y2 - y1 < _MIN_PX:
            continue
        lo = lambda v, mid: math.floor(round(v, 9)) - mid
        hi = lambda v, mid: math.ceil(round(v, 9)) - mid
        box = [lo(y1, bh // 2), lo(x1, bw // 2), hi(y2, bh // 2), hi(x2, bw // 2)]
        items.append({k: box if k == "bbox" else v for k, v in item.items()})
    if not items:
        raise BoxCaptionError("no box is left after the trainer's crop")
    return json.dumps({"summary": draft["summary"], "items": items,
                       "bbox_coord_space": "abs_centralized", "bbox_format": "yxyx"},
                      ensure_ascii=False, separators=(",", ":"))


def _plain_caption(image: Path) -> str:
    """The ordinary caption as the trainer reads it without box captions: line one."""
    try:
        lines = image.with_suffix(".txt").read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""
    return lines[0].strip() if lines else ""


def dataset_settings() -> dict:
    """The dataset settings that make the trainer read the `.moss` files."""
    return {"caption_extension": EXT, "enable_multiline_caption": True,
            "multiline_caption_separator": SEPARATOR}


def _dataset_config(config_path: str):
    import toml
    path = toml.load(config_path).get("dataset_arguments", {}).get("dataset_config")
    return toml.load(path) if path else {}


def write_for_run(config_path: str) -> str:
    """Write the `.moss` files a generated config asks for, just before it trains.
    Returns a line for the log, "" when the run doesn't use box captions."""
    cfg = _dataset_config(config_path)
    general = cfg.get("general", {})
    if general.get("caption_extension") != EXT:
        return ""
    if not general.get("enable_bucket") or not general.get("bucket_no_upscale"):
        raise BoxCaptionError("Box captions need aspect-ratio bucketing, which is off for "
                              "this run (a picture may have a side under 64 px).")
    boxed = total = 0
    for ds in cfg.get("datasets", []):
        for sub in ds.get("subsets", []):
            for scope in (general, ds, sub):
                for key in ("flip_aug", "random_crop"):
                    if scope.get(key):
                        raise BoxCaptionError(f"Box captions can't be used with {key}: it "
                                              f"moves things away from their boxes.")
            for name in whos_who.pictures(sub["image_dir"]):
                total += 1
                boxed += _write_one(Path(name), sub["image_dir"], int(ds["resolution"]))
    if not boxed:
        raise BoxCaptionError("Box captions are on, but none have been made for this set. "
                              "Run captioning first, or switch them off in Who's who.")
    return (f"Box captions: {boxed} of {total} pictures train on both their boxes and their "
            f"normal caption" + (f"; {total - boxed} on the normal caption only."
                                 if boxed < total else "."))


def parts_for(image: Path, folder: str, resolution: int) -> tuple:
    """(box caption, ordinary caption) exactly as a run trains on them; "" for a missing one."""
    from PIL import Image
    plain, boxes = _plain_caption(image), ""
    saved = whos_who.read_layout(folder, whos_who.picture_id(str(image)))
    if saved:
        with Image.open(image) as im:
            size = im.size
        try:
            boxes = compile_layout(saved["draft"], size, resolution)
        except BoxCaptionError:
            boxes = ""
    return boxes, plain


def _write_one(image: Path, folder: str, resolution: int) -> int:
    boxes, plain = parts_for(image, folder, resolution)
    parts = [p for p in (boxes, plain) if p]
    if not parts:
        raise BoxCaptionError(f"{image.name} has no caption. Run captioning first.")
    image.with_suffix(EXT).write_text(f"\n{SEPARATOR}\n".join(parts) + "\n", encoding="utf-8")
    return 1 if boxes else 0
