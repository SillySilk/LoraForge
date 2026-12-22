import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.describe_models import (
    CUSTOM_INDEX, DESCRIBE_MODELS, entry_for_repo, has_model_snapshot,
    resolve_cache_dir, resolve_model_id,
)

JOY = "fancyfeast/llama-joycaption-beta-one-hf-llava"


def _rev_dir(root: Path, repo_id: str) -> Path:
    return root / f"models--{repo_id.replace('/', '--')}" / "snapshots" / "abc123"


def _make_snapshot(root: Path, repo_id: str) -> Path:
    """A complete Hugging Face hub snapshot: config plus real weights."""
    d = _rev_dir(root, repo_id)
    d.mkdir(parents=True)
    (d / "config.json").write_text("{}", encoding="utf-8")
    (d / "model-00001-of-00002.safetensors").write_bytes(b"\x00" * 64)
    return d


def test_default_model_is_first_entry():
    assert DESCRIBE_MODELS[0][1] == JOY


def test_resolve_model_id_maps_index():
    assert resolve_model_id(0, "") == DESCRIBE_MODELS[0][1]


def test_resolve_model_id_uses_custom_at_custom_index():
    assert resolve_model_id(CUSTOM_INDEX, "some/repo") == "some/repo"


def test_resolve_model_id_falls_back_when_custom_is_invalid():
    assert resolve_model_id(CUSTOM_INDEX, "no-slash") == DESCRIBE_MODELS[0][1]
    assert resolve_model_id(CUSTOM_INDEX, "  ") == DESCRIBE_MODELS[0][1]
    assert resolve_model_id(CUSTOM_INDEX, "has space/repo") == DESCRIBE_MODELS[0][1]


def test_resolve_model_id_falls_back_on_out_of_range_index():
    assert resolve_model_id(99, "") == DESCRIBE_MODELS[0][1]


def test_legacy_has_snapshot_true_when_repo_present(tmp_path):
    _make_snapshot(tmp_path, JOY)
    assert has_model_snapshot(tmp_path, JOY) is True


def test_legacy_has_snapshot_false_for_a_different_repo(tmp_path):
    _make_snapshot(tmp_path, "someone/other-model")
    assert has_model_snapshot(tmp_path, JOY) is False


def test_has_model_snapshot_false_when_snapshot_dir_is_empty(tmp_path):
    (tmp_path / f"models--{JOY.replace('/', '--')}" / "snapshots" / "abc").mkdir(parents=True)
    assert has_model_snapshot(tmp_path, JOY) is False


def test_has_model_snapshot_false_when_dir_missing(tmp_path):
    assert has_model_snapshot(tmp_path / "nope", JOY) is False


def test_has_model_snapshot_false_for_an_aborted_download(tmp_path):
    """The real failure mode observed on disk: refs/main points at a valid
    revision whose snapshot holds only a stray 195-byte processor_config.json.
    Reporting that as downloaded sends the run straight into a load failure."""
    d = _rev_dir(tmp_path, JOY)
    d.mkdir(parents=True)
    (d / "processor_config.json").write_text('{"x": 1}', encoding="utf-8")
    assert has_model_snapshot(tmp_path, JOY) is False


def test_has_model_snapshot_false_when_weights_are_zero_bytes(tmp_path):
    d = _rev_dir(tmp_path, JOY)
    d.mkdir(parents=True)
    (d / "config.json").write_text("{}", encoding="utf-8")
    (d / "model.safetensors").write_bytes(b"")
    assert has_model_snapshot(tmp_path, JOY) is False


def test_has_model_snapshot_false_with_weights_but_no_config(tmp_path):
    d = _rev_dir(tmp_path, JOY)
    d.mkdir(parents=True)
    (d / "model.safetensors").write_bytes(b"\x00" * 64)
    assert has_model_snapshot(tmp_path, JOY) is False


def test_has_model_snapshot_accepts_pytorch_bin_weights(tmp_path):
    d = _rev_dir(tmp_path, JOY)
    d.mkdir(parents=True)
    (d / "config.json").write_text("{}", encoding="utf-8")
    (d / "pytorch_model.bin").write_bytes(b"\x00" * 64)
    assert has_model_snapshot(tmp_path, JOY) is True


def test_resolve_cache_dir_ignores_an_aborted_legacy_download(tmp_path):
    """An incomplete legacy folder must fall through to the HF default rather
    than pinning the run to a directory that cannot load."""
    d = _rev_dir(tmp_path, JOY)
    d.mkdir(parents=True)
    (d / "processor_config.json").write_text('{"x": 1}', encoding="utf-8")
    assert resolve_cache_dir("", tmp_path, JOY) is None


def test_resolve_cache_dir_prefers_explicit(tmp_path):
    _make_snapshot(tmp_path, JOY)
    assert resolve_cache_dir("D:/models", tmp_path, JOY) == "D:/models"


def test_resolve_cache_dir_reuses_legacy_when_model_present(tmp_path):
    _make_snapshot(tmp_path, JOY)
    assert resolve_cache_dir("", tmp_path, JOY) == str(tmp_path)


def test_resolve_cache_dir_returns_none_when_legacy_empty(tmp_path):
    assert resolve_cache_dir("", tmp_path, JOY) is None


def test_resolve_cache_dir_returns_none_when_legacy_holds_other_model(tmp_path):
    _make_snapshot(tmp_path, "someone/other-model")
    assert resolve_cache_dir("", tmp_path, JOY) is None


def test_entry_for_repo_finds_curated_and_misses_custom():
    assert entry_for_repo(JOY)[1] == JOY
    assert entry_for_repo("nobody/unknown") is None


def test_every_style_asks_for_the_caption_only():
    from core.describe_models import DESCRIBE_STYLES, FORMAT_RULE, describe_instruction
    for key, _label, prompt in DESCRIBE_STYLES:
        assert describe_instruction(key) == f"{prompt} {FORMAT_RULE}"


def test_unknown_style_falls_back_to_the_default():
    from core.describe_models import DEFAULT_STYLE, describe_instruction
    assert describe_instruction("nope") == describe_instruction(DEFAULT_STYLE)


def test_gguf_problem_names_each_gap(tmp_path):
    from core.describe_models import gguf_problem
    model = tmp_path / "m.gguf"
    vision = tmp_path / "mmproj-m.gguf"
    assert "model file is not set" in gguf_problem("", "")
    assert "missing" in gguf_problem(str(model), str(vision))
    model.write_bytes(b"x")
    assert "vision (mmproj) file is missing" in gguf_problem(str(model), str(vision))
    vision.write_bytes(b"x")
    assert gguf_problem(str(model), str(vision)) == ""
    other = tmp_path / "v.bin"
    other.write_bytes(b"x")
    assert "not a .gguf" in gguf_problem(str(model), str(other))


def test_find_mmproj_finds_the_vision_file_beside_the_model(tmp_path):
    from core.describe_models import find_mmproj
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    assert find_mmproj(str(model)) == ""
    (tmp_path / "mmproj-m-BF16.gguf").write_bytes(b"x")
    assert find_mmproj(str(model)) == str(tmp_path / "mmproj-m-BF16.gguf")


def test_gguf_entry_is_a_curated_choice():
    from core.describe_models import GGUF_REPO_ID
    assert entry_for_repo(GGUF_REPO_ID) is not None


def test_moss_is_the_default_style_and_listed_first():
    from core.describe_models import DEFAULT_STYLE, DESCRIBE_STYLES
    from core.settings import DEFAULTS
    assert DEFAULT_STYLE == "moss" == DESCRIBE_STYLES[0][0] == DEFAULTS["describe_style"]


def test_moss_style_asks_for_quoted_described_text():
    from core.describe_models import describe_instruction
    moss = describe_instruction("moss")
    assert "double quotation marks" in moss and "typeface" in moss and "outline" in moss


def test_instructions_carry_no_double_quotes():
    """They travel as a command-line argument."""
    from core.describe_models import DESCRIBE_STYLES, describe_instruction
    for key, _label, _p in DESCRIBE_STYLES:
        assert '"' not in describe_instruction(key)


def test_word_table_models_keep_it_in_normal_memory(tmp_path):
    # Qwen 4 35B is 24 GB, but about 11 GB of that is a lookup table the card never needs.
    # Sent to the card with the rest, the model doesn't fit in 16 GB.
    from core.describe_models import gguf_server_command
    model = tmp_path / "Qwen4.gguf"
    model.write_bytes(b"GGUF" + b"\0" * 5000 + b"per_layer_token_embd.weight" + b"\0" * 100)
    cmd = gguf_server_command("srv.exe", str(model), "vision.gguf", 8123)
    assert cmd[cmd.index("--override-tensor") + 1] == "per_layer_token_embd=CPU"
    assert cmd[cmd.index("--load-mode") + 1] == "mmap"
    assert cmd[cmd.index("--lazy-mode") + 1] == "on"
    assert cmd[cmd.index("-ngl") + 1] == "99"      # everything else stays on the card


def test_other_models_start_as_before(tmp_path):
    from core.describe_models import gguf_server_command
    model = tmp_path / "Plain.gguf"
    model.write_bytes(b"GGUF" + b"\0" * 5000 + b"token_embd.weight")
    assert gguf_server_command("srv.exe", str(model), "vision.gguf", 8123) == [
        "srv.exe", "-m", str(model), "--mmproj", "vision.gguf", "-ngl", "99", "-c", "8192",
        "-np", "1", "--host", "127.0.0.1", "--port", "8123", "--no-webui"]
