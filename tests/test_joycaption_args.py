from core import joycaption


def test_name_flag_is_passed_when_set():
    args = joycaption.build_args("run.py", "C:/ds", name="mrx")
    assert "--name=mrx" in args


def test_no_name_flag_when_blank():
    assert not any(a.startswith("--name") for a in joycaption.build_args("run.py", "C:/ds", name="  "))


def test_existing_flags_unchanged():
    args = joycaption.build_args("run.py", "C:/ds", overwrite=True, model_id="m/x", cache_dir="D:/c")
    assert args[:3] == ["run.py", "C:/ds", "--ext=.nl"]
    assert "--overwrite" in args and "--model_id=m/x" in args and "--cache_dir=D:/c" in args


def test_subject_flag_is_passed_when_set():
    assert "--subject=concept" in joycaption.build_args("run.py", "C:/ds", subject="Concept")


def test_gguf_flags_only_when_a_gguf_model_is_given():
    assert not any(a.startswith("--gguf") for a in joycaption.build_args("run.py", "C:/ds"))
    args = joycaption.build_args("run.py", "C:/ds", gguf_model="m.gguf", gguf_mmproj="v.gguf",
                                 llama_server="srv.exe")
    assert "--gguf_model=m.gguf" in args and "--gguf_mmproj=v.gguf" in args
    assert "--llama_server=srv.exe" in args


class _FakeSettings(dict):
    def get(self, key, default=None):
        return dict.get(self, key, default)


def test_run_inputs_use_the_saved_style_and_gguf_files():
    from core import describe_models as dm
    s = _FakeSettings(describe_style="moss", describe_gguf_model="m.gguf",
                      describe_gguf_mmproj="v.gguf")
    out = joycaption.resolve_run_inputs("", dm.GGUF_REPO_ID, s)
    assert out["prompt"] == dm.describe_instruction("moss")
    assert out["gguf_model"] == "m.gguf" and out["gguf_mmproj"] == "v.gguf"
    assert out["llama_server"].endswith("llama-server.exe")


def test_run_inputs_keep_a_caller_prompt_and_skip_gguf_for_hf_models():
    s = _FakeSettings(describe_style="moss", describe_gguf_model="m.gguf")
    out = joycaption.resolve_run_inputs("Say hi.", "org/model", s)
    assert out["prompt"] == "Say hi." and out["gguf_model"] == ""


def test_gguf_choice_with_unset_files_still_routes_to_llama_cpp():
    from core import describe_models as dm
    s = _FakeSettings(describe_gguf_model="", describe_gguf_mmproj="")
    extra = joycaption.resolve_run_inputs("", dm.GGUF_REPO_ID, s)
    args = joycaption.build_args("run.py", "C:/ds", model_id=dm.GGUF_REPO_ID, **{
        k: extra[k] for k in ("gguf_model", "gguf_mmproj", "llama_server")})
    assert any(a.startswith("--llama_server=") for a in args)
