"""The run script's Who's who pause (scripts/moss_layout_run.py)."""
import importlib.util
import io
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "moss_layout_run.py"


def _run_module():
    spec = importlib.util.spec_from_file_location("_moss_layout_run", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_closed_input_stops_the_run(tmp_path, monkeypatch):
    m = _run_module()
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    with pytest.raises(m._Stopped):
        m._who_is_who(str(tmp_path / "o.json"))([{"n": 1, "name": "Woman1", "bbox": None}])


def test_blank_answer_means_nobody_picked(tmp_path, monkeypatch):
    m = _run_module()
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n"))
    assert m._who_is_who(str(tmp_path / "o.json"))([{"n": 1, "name": "W", "bbox": None}]) == {}
