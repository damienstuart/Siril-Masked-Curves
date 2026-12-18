"""Pytest fixtures for the Masked Curves tests."""

from __future__ import annotations

import types

import numpy as np
import pytest

from support import SMALL_SCENE, FakeSiril, WindowDriver, mc, scene, siril_layout


@pytest.fixture(scope="session")
def qapp():
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


class MessageLog(list):
    """
    Message boxes shown, as (kind, text). Questions are answered with
    ``answer``: Discard unless a test sets another button.
    """

    def __init__(self):
        super().__init__()
        from PyQt6.QtWidgets import QMessageBox

        self.answer = QMessageBox.StandardButton.Discard


@pytest.fixture
def messages(monkeypatch) -> MessageLog:
    """Message boxes the window shows, recorded instead of displayed."""
    from PyQt6.QtWidgets import QMessageBox

    shown = MessageLog()

    def recorder(kind):
        def show(parent, title, text, *args, **kwargs):
            shown.append((kind, text))
            return shown.answer

        return show

    monkeypatch.setattr(
        mc,
        "QMessageBox",
        types.SimpleNamespace(
            information=recorder("information"),
            warning=recorder("warning"),
            critical=recorder("critical"),
            question=recorder("question"),
            StandardButton=QMessageBox.StandardButton,
        ),
    )
    return shown


@pytest.fixture(autouse=True)
def settings_folder(tmp_path):
    """
    Keep saved settings in a folder of the test's own, so tests start from
    the defaults and never touch the user's settings.
    """
    from PyQt6.QtCore import QSettings

    folder = tmp_path / "settings"
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(folder))
    return folder


@pytest.fixture
def open_window(qapp, messages):
    """
    Factory that opens a shown MaskedCurvesWindow and waits for its first
    preview. ``image`` is a top-down H×W×C image in the data type to test
    (float32 by default, a synthetic scene of ``scene_size``). Every window
    still open at the end of the test is closed.
    """
    opened: list[WindowDriver] = []

    def open_(
        scene_size: tuple[int, int] = SMALL_SCENE,
        image: np.ndarray | None = None,
        files: dict | None = None,
    ) -> WindowDriver:
        if image is None:
            image = scene(*scene_size)
        siril = FakeSiril(siril_layout(image), files)
        window = mc.MaskedCurvesWindow(siril)
        window.resize(1400, 950)
        window.show()
        window.activateWindow()
        driver = WindowDriver(qapp, window, siril, image)
        driver.messages = messages
        opened.append(driver)
        # The first preview can finish before the driver starts recording
        # previews, so wait for the window to show it.
        assert driver.wait_until(
            lambda: window._processed_image is not None
            and not driver.viewer.source_image.isNull()
        ), "first preview never arrived"
        return driver

    yield open_
    for driver in opened:
        if driver.window.isVisible():
            driver.window.close()
        driver.window.deleteLater()
    qapp.processEvents()


@pytest.fixture
def driver(request, open_window):
    """
    An open window with its first preview rendered. Parametrize indirectly
    with a (rows, columns) scene size; the default is SMALL_SCENE.
    """
    return open_window(getattr(request, "param", SMALL_SCENE))
