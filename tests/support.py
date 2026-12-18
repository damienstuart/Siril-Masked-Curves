"""
Shared test support.

Loads Masked_Curves.py outside Siril with a stub ``sirilpy`` module (the real
one exists only inside Siril), and provides synthetic images, a fake Siril
connection, and a driver that operates the window with simulated mouse and
keyboard input.
"""

from __future__ import annotations

import contextlib
import functools
import importlib.util
import os
import sys
import time
import types
from pathlib import Path

import numpy as np

# Render offscreen so the tests run without a display. Set before Qt loads.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "Masked_Curves.py"


def load_script() -> types.ModuleType:
    """Import the script with a stub sirilpy that installs nothing."""
    stub = types.ModuleType("sirilpy")
    stub.ensure_installed = lambda *args, **kwargs: None
    stub.SirilInterface = object
    sys.modules["sirilpy"] = stub
    spec = importlib.util.spec_from_file_location("masked_curves", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


mc = load_script()

from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PyQt6.QtGui import QKeyEvent  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402


# Full-resolution scene sizes (rows, columns). The default 1600 px preview
# shows the small scene at full size and the large one at half size, so tests
# run on both cover the preview-to-full-resolution mapping.
SMALL_SCENE = (360, 540)
LARGE_SCENE = (2000, 3200)

# Regions of every scene, as fractions of (rows, columns): a red nebula, a
# blue reflection nebula and a bright galaxy core.
RED_CENTER = (0.35, 0.3)
BLUE_CENTER = (0.65, 0.75)
CORE_CENTER = (0.3, 0.75)


@functools.lru_cache(maxsize=None)
def _scene(height: int, width: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    image = np.full((height, width, 3), 0.1, dtype=np.float32)
    image += rng.normal(0.0, 0.01, image.shape).astype(np.float32)

    def blob(center, size):
        return np.exp(
            -(((yy - center[0] * height) / (size * height)) ** 2)
            - ((xx - center[1] * width) / (size * width)) ** 2
        )[..., None]

    image += 0.45 * blob(RED_CENTER, 0.15) * np.array([1.0, 0.2, 0.25], np.float32)
    image += 0.35 * blob(BLUE_CENTER, 0.12) * np.array([0.25, 0.45, 1.0], np.float32)
    image += 0.85 * blob(CORE_CENTER, 0.04) * np.array([1.0, 0.95, 0.85], np.float32)
    for _ in range(max(20, height * width // 4000)):
        cy, cx = rng.uniform(0, height), rng.uniform(0, width)
        sigma = float(rng.uniform(0.7, 2.5))
        radius = int(sigma * 5) + 2
        y0, y1 = max(int(cy) - radius, 0), min(int(cy) + radius + 1, height)
        x0, x1 = max(int(cx) - radius, 0), min(int(cx) + radius + 1, width)
        sy, sx = np.mgrid[y0:y1, x0:x1]
        profile = rng.uniform(0.3, 0.9) * np.exp(
            -((sy - cy) ** 2 + (sx - cx) ** 2) / (2 * sigma * sigma)
        )
        image[y0:y1, x0:x1] += profile[..., None]
    image = np.clip(image, 0.0, 1.0).astype(np.float32)
    image.setflags(write=False)
    return image


def scene(height: int, width: int, seed: int = 7) -> np.ndarray:
    """
    A stretched-looking RGB image, top-down rows, 0..1: a noisy background,
    a red and a blue nebula, a bright galaxy core and stars.
    """
    return _scene(height, width, seed).copy()


def to_uint16(image: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(image, 0.0, 1.0) * 65535.0).astype(np.uint16)


def siril_layout(image_hwc: np.ndarray) -> np.ndarray:
    """A top-down H×W×C image as sirilpy hands it over: bottom-up, C×H×W or H×W."""
    flipped = np.flipud(image_hwc)
    if flipped.shape[2] == 1:
        return np.ascontiguousarray(flipped[..., 0])
    return np.ascontiguousarray(np.moveaxis(flipped, -1, 0))


def from_siril_layout(data: np.ndarray) -> np.ndarray:
    """Undo siril_layout: top-down H×W×C."""
    hwc = data[..., None] if data.ndim == 2 else np.moveaxis(data, 0, -1)
    return np.flipud(hwc)


class FakeSiril:
    """
    The parts of sirilpy.SirilInterface the window uses. ``data`` is in
    sirilpy's layout. ``files`` maps paths to image data that
    load_image_from_file returns, also in sirilpy's layout.
    """

    def __init__(self, data: np.ndarray, files: dict | None = None):
        self.data = data
        self.files = dict(files or {})
        self.pushed: np.ndarray | None = None
        self.undo_labels: list[str] = []
        self.logs: list[str] = []

    def image_lock(self):
        return contextlib.nullcontext()

    def get_image(self):
        return types.SimpleNamespace(data=self.data)

    def get_image_shape(self):
        if self.data.ndim == 2:
            return (1,) + self.data.shape
        return self.data.shape

    def get_siril_wd(self) -> str:
        return ""

    def log(self, message: str, color=None) -> None:
        self.logs.append(message)

    def undo_save_state(self, label: str) -> None:
        self.undo_labels.append(label)

    def set_image_pixeldata(self, data: np.ndarray) -> None:
        self.pushed = np.array(data, copy=True)
        self.data = self.pushed

    def load_image_from_file(self, path: str):
        if path not in self.files:
            raise FileNotFoundError(path)
        return types.SimpleNamespace(data=self.files[path])


def line(start, end, steps: int = 25) -> list[tuple[float, float]]:
    return [
        (start[0] + (end[0] - start[0]) * t, start[1] + (end[1] - start[1]) * t)
        for t in np.linspace(0.0, 1.0, steps)
    ]


class WindowDriver:
    """Operates a MaskedCurvesWindow the way a user would."""

    def __init__(self, app: QApplication, window, siril: FakeSiril, image: np.ndarray):
        self.app = app
        self.window = window
        self.siril = siril
        self.image = image  # top-down H×W×C in the image's own data type
        self.previews: dict[int, np.ndarray] = {}
        window.worker.preview_done.connect(self._record_preview)

    def _record_preview(self, job_id: int, result, *_rest) -> None:
        self.previews[job_id] = result

    @property
    def viewer(self):
        return self.window.viewer

    @property
    def editor(self):
        return self.window.curve_editor

    @property
    def scale(self) -> float:
        """Preview pixels per full-resolution pixel."""
        return self.window.preview_scale

    # ----- waiting ---------------------------------------------------------------

    def process_events(self) -> None:
        self.app.processEvents()

    def wait_until(self, condition, timeout: float = 60.0) -> bool:
        end = time.time() + timeout
        while time.time() < end:
            self.app.processEvents()
            if condition():
                return True
            QTest.qWait(10)
        return False

    def activate(self) -> None:
        """Make the window active, which window shortcuts need."""
        self.window.activateWindow()
        assert self.wait_until(self.window.isActiveWindow, 5.0), "window never became active"

    def refresh_preview(self) -> np.ndarray:
        """Render the preview for the current settings and return it."""
        self.window.timer.stop()
        self.window.request_preview()
        job_id = self.window._preview_job_id
        assert self.wait_until(lambda: job_id in self.previews), "preview never arrived"
        self.process_events()
        return self.previews[job_id]

    def send(self) -> np.ndarray:
        """Press Send to Siril, wait for the result, and return it top-down."""
        self.siril.pushed = None
        self.window.push_button.click()
        assert self.wait_until(
            lambda: self.siril.pushed is not None and not self.window._busy
        ), "result never sent"
        return from_siril_layout(self.siril.pushed)

    def save_mask(self, path, single_channel: bool = False) -> None:
        """Save the mask to ``path`` as Save mask does, and wait for the file."""
        self.window.save_mask(str(path), single_channel)
        assert self.wait_until(lambda: not self.window._busy), "mask never saved"

    # ----- controls ----------------------------------------------------------------

    def select_combo_data(self, combo, data) -> None:
        combo.setCurrentIndex(combo.findData(data))
        self.process_events()

    def set_curve(self, key: str, points) -> None:
        """Choose a channel and give it a curve, as editing it would."""
        self.select_combo_data(self.window.channel_combo, key)
        self.editor.set_points(points, self.window.channel_color(key))
        self.editor.pointsChanged.emit()
        self.process_events()

    def editor_pos(self, x: float, y: float) -> QPoint:
        return self.editor.to_view(x, y).toPoint()

    def click_editor(self, x: float, y: float, button=Qt.MouseButton.LeftButton) -> None:
        QTest.mouseClick(
            self.editor, button, Qt.KeyboardModifier.NoModifier, self.editor_pos(x, y)
        )
        self.process_events()

    def drag_editor(self, start, end) -> None:
        left, none = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
        QTest.mousePress(self.editor, left, none, self.editor_pos(*start))
        for x, y in line(start, end, 8)[1:]:
            QTest.mouseMove(self.editor, self.editor_pos(x, y))
            self.process_events()
        QTest.mouseRelease(self.editor, left, none, self.editor_pos(*end))
        self.process_events()

    # ----- viewer ------------------------------------------------------------------

    def viewport_pos(self, px: float, py: float) -> QPoint:
        """Viewport position of a preview-pixel coordinate, in whole pixels."""
        position = self.viewer.view_point(QPointF(px, py))
        return QPoint(int(round(position.x())), int(round(position.y())))

    def full_to_preview(self, row: float, column: float) -> tuple[float, float]:
        """Preview-pixel (x, y) of a full-resolution (row, column)."""
        return column * self.scale, row * self.scale

    def drag(self, points, modifier=Qt.KeyboardModifier.NoModifier) -> None:
        """Left-drag through ``points`` given in preview pixels."""
        viewport = self.viewer.viewport()
        left = Qt.MouseButton.LeftButton
        QTest.mousePress(viewport, left, modifier, self.viewport_pos(*points[0]))
        for point in points[1:]:
            QTest.mouseMove(viewport, self.viewport_pos(*point))
            self.app.processEvents()
        QTest.mouseRelease(viewport, left, modifier, self.viewport_pos(*points[-1]))
        self.app.processEvents()

    def click(self, px: float, py: float, modifier=Qt.KeyboardModifier.NoModifier) -> None:
        QTest.mouseClick(
            self.viewer.viewport(),
            Qt.MouseButton.LeftButton,
            modifier,
            self.viewport_pos(px, py),
        )
        self.app.processEvents()

    def hover(self, px: float, py: float) -> None:
        """
        Move the pointer to preview pixel (px, py). It first steps one pixel
        aside: Qt sends no move event when the pointer is already there,
        which happens when an earlier test's window, at the same place on
        screen, left the pointer at the same spot.
        """
        viewport = self.viewer.viewport()
        target = self.viewport_pos(px, py)
        QTest.mouseMove(viewport, target + QPoint(1, 1))
        QTest.mouseMove(viewport, target)
        self.app.processEvents()

    def space(self, event_type: QEvent.Type) -> None:
        event = QKeyEvent(event_type, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(self.window, event)
        self.app.processEvents()
