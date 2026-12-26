"""Who's who: naming a set's people by face and file name (no face files needed)."""
import json

import numpy as np
import pytest
from PIL import Image

from core import whos_who as ww
from core.face_match import Face, align_matrix, find_pack, suppress

_RNG = np.random.default_rng(7)
_BASE = {n: v / np.linalg.norm(v) for n, v in
         ((n, _RNG.normal(size=512)) for n in ("Jack", "Janet", "Furley", "Extra", "Other"))}


def _sig(who, spread=1.0):
    """A face signature about as alike to that person's others as real photos are (~0.5)."""
    noise = _RNG.normal(size=512)
    v = _BASE[who] + spread * noise / np.linalg.norm(noise)
    return (v / np.linalg.norm(v)).astype("float32")


def _pic(*faces, file=None, others=0):
    entry = ww.picture_entry((640, 480), [Face([100 * i, 10, 100 * i + 50, 70], 0.9, _sig(w))
                                          for i, w in enumerate(faces)])
    entry["file"] = None if file is None else {"people": list(file), "others": others}
    return entry


def _data(people, **pictures):
    return {"version": 1, "people": [{"name": n, "description": ""} for n in people],
            "pictures": pictures}


def _solos():
    return {f"{n}{i}": _pic(n, file=[n]) for n in ("Jack", "Janet", "Furley") for i in range(5)}


def _names(answers):
    return [a.name for a in answers]


def test_named_photos_teach_the_rest():
    d = _data(["Jack", "Janet"], a=_pic("Jack"), b=_pic("Jack"), c=_pic("Janet"), d=_pic("Janet"),
              e=_pic("Janet", "Jack"), f=_pic("Extra", "Jack"))
    for pid, n in (("a", "Jack"), ("b", "Jack"), ("c", "Janet"), ("d", "Janet")):
        d["pictures"][pid]["faces"][0]["name"] = n
    got = ww.resolve(d)
    assert _names(got["e"]) == ["Janet", "Jack"]
    assert _names(got["f"]) == ["", "Jack"] and got["f"][0].how == ww.STRANGE


def test_nobody_named_means_everyone_is_asked_about():
    got = ww.resolve(_data([], a=_pic("Jack", "Janet")))
    assert [a.how for a in got["a"]] == [ww.UNSURE, ww.UNSURE]


def test_file_names_alone_name_a_group_shot():
    d = _data(["Jack", "Janet", "Furley"], **_solos(), g=_pic("Furley", "Jack", file=["Jack", "Furley"]))
    assert _names(ww.resolve(d)["g"]) == ["Furley", "Jack"]
    assert ww.summary(d)["unsure"] == 0


def test_a_strong_face_counts_even_when_the_file_name_leaves_them_out():
    d = _data(["Jack", "Janet", "Furley"], **_solos(), g=_pic("Jack", "Furley", file=["Jack"]))
    assert _names(ww.resolve(d)["g"]) == ["Jack", "Furley"]


def test_a_wrong_solo_file_does_not_teach_the_wrong_face():
    d = _data(["Jack", "Janet", "Furley"], **_solos(), bad=_pic("Extra", file=["Jack"]))
    assert ww.resolve(d)["bad"][0].how == ww.UNSURE


def test_the_users_word_beats_the_likeness():
    d = _data(["Jack", "Janet", "Furley"], **_solos())
    d["pictures"]["Jack0"]["faces"][0]["name"] = ww.NOBODY
    a = ww.resolve(d)["Jack0"][0]
    assert (a.name, a.how) == ("", ww.YOU)


def test_one_person_is_named_once_per_picture():
    d = _data(["Jack", "Janet", "Furley"], **_solos(), twins=_pic("Jack", "Jack"))
    assert sorted(_names(ww.resolve(d)["twins"])) == ["", "Jack"]


def test_a_listed_person_without_a_face_is_still_there():
    d = _data(["Jack", "Janet", "Furley"], **_solos(), back=_pic("Jack", file=["Jack", "Janet"]))
    people = ww.people_in(d, "back", ww.resolve(d))
    assert [(p["name"], p["face"] is None) for p in people] == [("Jack", False), ("Janet", True)]


def test_rename_and_remove_carry_through():
    d = _data(["Jack", "Janet", "Furley"], **_solos())
    ww.rename_person(d, "Jack", "jck_man")
    assert _names(ww.resolve(d)["Jack0"]) == ["jck_man"]
    ww.remove_person(d, "jck_man")
    assert "jck_man" not in ww.person_names(d) and _names(ww.resolve(d)["Jack0"]) == [""]


# ---- boxes -------------------------------------------------------------------

def _found(*boxes):
    return [{"n": n, "name": f"Man{n}", "bbox": b} for n, b in enumerate(boxes, 1)]


def _person(name, face):
    return {"name": name, "description": "", "face": face}


def test_overlapping_boxes_go_to_the_face_that_owns_them():
    found = _found([0, 0, 600, 960], [400, 0, 1000, 960])
    picks, missing = ww.place_people(
        found, [_person("Janet", [330, 50, 370, 90]), _person("Jack", [130, 50, 170, 90])],
        (640, 480), (1280, 960))
    assert {n: p["name"] for n, p in picks.items()} == {1: "Jack", 2: "Janet"} and not missing


def test_a_turned_head_gets_the_one_box_with_no_face():
    found = _found([0, 0, 200, 480], [200, 0, 400, 480], [400, 0, 640, 480])
    men = [[280, 50, 320, 90], [500, 50, 540, 90]]
    picks, missing = ww.place_people(found, [_person("Krissy", None)], (640, 480), (640, 480),
                                     men, others=1)
    assert picks[1]["name"] == "Krissy" and not missing
    _p, missing = ww.place_people(found, [_person("Krissy", None)], (640, 480), (640, 480),
                                  men[:1], others=2)
    assert missing == ["Krissy"]        # two boxes could be Krissy: never guessed


def test_someone_not_in_any_box_is_reported():
    _p, missing = ww.place_people(_found([0, 0, 100, 100]), [_person("Jack", [300, 50, 340, 90])],
                                  (640, 480), (640, 480))
    assert missing == ["Jack"]


def test_someone_named_from_behind_goes_to_the_box_they_were_found_in():
    found = _found([0, 0, 200, 480], [210, 0, 400, 480], [410, 0, 640, 480])
    janet = {**_person("Janet", None), "spot": [400, 0, 640, 480]}
    picks, missing = ww.place_people(found, [_person("Jack", [80, 50, 120, 90]), janet],
                                     (640, 480), (640, 480))
    assert {n: p["name"] for n, p in picks.items()} == {1: "Jack", 3: "Janet"} and not missing


def test_boxes_that_miss_or_merge_people_are_doubted():
    doubts = lambda found, people, strangers=(), others=0: ww.box_doubts(
        found, ww.place(found, people, (640, 480), (640, 480), strangers, others),
        (640, 480), others)
    jack, janet = _person("Jack", [80, 50, 120, 90]), _person("Janet", [400, 50, 440, 90])
    apart = _found([0, 0, 200, 480], [300, 0, 600, 480])
    assert doubts(apart, [jack, janet]) == []
    assert "no box of their own" in doubts(apart[:1], [jack], [[400, 50, 440, 90]])[0]
    merged = _found([0, 0, 220, 480], [50, 0, 640, 480])
    assert "takes in most of another" in doubts(merged, [jack, janet])[0]
    assert "only 1 of at least 2" in doubts(apart[:1], [jack], others=1)[0]


def test_a_face_the_file_name_leaves_out_is_asked_about():
    d = _data(["Jack", "Janet"], a=_pic("Jack", file=["Jack"]), b=_pic("Janet", file=["Janet"]),
              two=_pic("Jack", "Extra", file=["Jack"]),
              said=_pic("Jack", "Extra", file=["Jack"], others=1))
    got = ww.resolve(d)
    assert [a.how for a in got["two"]] == [ww.MATCHED, ww.UNSURE]
    assert got["said"][1].how == ww.STRANGE


# ---- on disk -----------------------------------------------------------------

class _Finder:
    def faces(self, image):
        return [Face([10, 10, 60, 70], 0.9, _sig("Jack"))]


class _NoFaces:
    def faces(self, image):
        return []


def _set(tmp_path, *names):
    for i, n in enumerate(names):
        Image.new("RGB", (640, 480), (i * 20, 5, 9)).save(tmp_path / n)
    return str(tmp_path)


def test_scan_jobs_and_resume(tmp_path):
    folder = _set(tmp_path, "Jack_001_Character.png", "Jack-Unknown Men_001_Character.png")
    data = ww.scan(folder, _Finder())
    assert ww.person_names(data) == ["Jack"]          # an "unknown" is never a person
    jobs = ww.layout_jobs(folder)
    assert len(jobs) == 2
    out = ww.layout_path(folder, ww.picture_id(jobs[0]["image"]))
    out.parent.mkdir(parents=True)
    out.write_text(json.dumps({"people": jobs[0]["mark"], "draft": {"items": []}, "who": []}))
    assert len(ww.layout_jobs(folder)) == 1 and len(ww.layout_jobs(folder, redo=True)) == 2
    ww.rename_person(data, "Jack", "jck")             # a new name makes the box captions stale
    ww.save(folder, data)
    assert len(ww.layout_jobs(folder)) == 2


def test_renaming_a_picture_keeps_its_faces(tmp_path):
    folder = _set(tmp_path, "Jack_001_Character.png")
    before = ww.picture_id(tmp_path / "Jack_001_Character.png")
    (tmp_path / "Jack_001_Character.png").rename(tmp_path / "x.png")
    assert ww.picture_id(tmp_path / "x.png") == before


def test_problem_says_what_to_do(tmp_path):
    folder = _set(tmp_path, "a.png")
    assert "nobody is named" in ww.problem(folder)
    assert ww.problem(folder, "style") == ""
    ww.scan(folder, _Finder())
    Image.new("RGB", (640, 480), "red").save(tmp_path / "b.png")
    assert "1 picture(s) are new" in ww.problem(folder)


def test_face_maths():
    square = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                       [41.5493, 92.3655], [70.7299, 92.2041]])
    m = align_matrix(square * 3 + 40)
    back = (square * 3 + 40) @ m[:, :2].T + m[:, 2]
    assert np.allclose(back, square, atol=1e-3)
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], float)
    assert suppress(boxes, np.array([.6, .9, .7])) == [1, 2]


def test_the_face_files_are_found_beside_the_models(tmp_path):
    pack = tmp_path / "models" / "insightface" / "models" / "buffalo_l"
    pack.mkdir(parents=True)
    vae = tmp_path / "models" / "VAE" / "v.safetensors"
    assert find_pack("", [str(vae)]) == ""
    for n in ("det_10g.onnx", "w600k_r50.onnx"):
        (pack / n).write_bytes(b"x")
    assert find_pack("", ["", str(vae)]) == str(pack)
