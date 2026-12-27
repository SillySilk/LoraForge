"""Shared pytest setup.

Tear down every widget a finished test module left behind. Test functions build
top-level widgets (whole MainWindows, tabs, dialogs) and drop them, but Qt keeps them
alive from the C++ side, so they pile up across the suite. Any test that sets an
application-wide stylesheet (utils.fonts.apply_app_font, via the font tests and the
Setup tab's font mode) re-polishes EVERY live widget in that pile, and doing so
intermittently died with a Windows access violation. Krea Forge diagnosed this
(~1 run in 8) and fixed it in its own runner; this brings the same teardown to pytest.
"""
import tempfile

import pytest


def pytest_configure(config):
    """Point every QSettings the suite makes at a throwaway INI folder. QSettings(org,
    app) on Windows is the registry, so tests that loaded an image from tmp_path wrote
    over the maintainer's real remembered folders (the Caption tab's Browse then opened
    a deleted pytest folder). Runs before any test module imports the app.
    QSettings(org, app) ignores setDefaultFormat and always uses the registry, so the
    class itself is swapped for one that sends that form to INI files."""
    import PySide6.QtCore as qc
    real = qc.QSettings
    if getattr(real, "_lf_test_isolated", False):
        return
    real.setPath(real.IniFormat, real.UserScope, tempfile.mkdtemp(prefix="lf_test_settings_"))

    class IsolatedSettings(real):
        _lf_test_isolated = True

        def __init__(self, *args, **kwargs):
            if args and all(isinstance(a, str) for a in args[:2]) and len(args) <= 2:
                args = (real.IniFormat, real.UserScope) + tuple(args)
            elif not args and not kwargs:
                args = (real.IniFormat, real.UserScope, "LoRA Forge tests")
            super().__init__(*args, **kwargs)

    qc.QSettings = IsolatedSettings


def _destroy_leaked_widgets():
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return
    for w in QApplication.topLevelWidgets():
        w.close()
        w.deleteLater()
    # deleteLater only queues the destruction; drain it here, not later inside
    # another test's widget walk.
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    QCoreApplication.processEvents()


@pytest.fixture(autouse=True, scope="module")
def _destroy_widgets_after_each_module():
    yield
    _destroy_leaked_widgets()


@pytest.fixture(autouse=True)
def _no_blocking_message_boxes(monkeypatch):
    """A QMessageBox built by hand and exec()'d blocks forever under the offscreen
    platform, since nobody can click it. Whether one appears can hang on the
    machine's own saved settings (the "Name your characters?" prompt fires while
    prompt_name_characters is unset), so a suite that passed one day hung the next.
    Every such box now returns at once with nothing clicked; a test that wants a
    specific answer patches exec itself."""
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "exec", lambda self, *a, **k: 0)


@pytest.fixture(autouse=True)
def _keep_out_of_the_real_sets(monkeypatch, tmp_path):
    """A finished run deletes its set's caption backups: never the maintainer's own."""
    from core import sets
    monkeypatch.setattr(sets, "_project_root", lambda: tmp_path / "lf_project")


@pytest.fixture(autouse=True)
def _keep_out_of_the_real_logs(request, monkeypatch, tmp_path_factory):
    """The app keeps only the last two training runs' logs, and tests that start a
    trainer count as runs: one pass of the suite rotated the maintainer's real
    training.log away and filled caption.log with made-up lines."""
    if request.module.__name__.endswith("test_af_log"):
        return   # tests the real paths, and writes only to its own tmp_path
    from core import af_log
    folder = tmp_path_factory.getbasetemp() / "lf_logs"
    monkeypatch.setattr(af_log, "log_path", lambda: folder / "caption.log")
    monkeypatch.setattr(af_log, "train_log_path", lambda: folder / "training.log")
