"""Tests that operate the Masked Curves window as a user would."""

from __future__ import annotations

import types

import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtTest import QTest

from support import (
    LARGE_SCENE,
    RED_CENTER,
    SMALL_SCENE,
    line,
    mc,
    scene,
    siril_layout,
    to_uint16,
)

LIFT = ((0.0, 0.0), (0.4, 0.6), (1.0, 1.0))


def rectangle(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    """A closed rectangular lasso path in preview pixels."""
    return (
        line((x0, y0), (x1, y0), 10)
        + line((x1, y0), (x1, y1), 10)[1:]
        + line((x1, y1), (x0, y1), 10)[1:]
        + line((x0, y1), (x0, y0), 10)[1:]
    )


def changed_pixels(result: np.ndarray, original: np.ndarray) -> np.ndarray:
    return np.any(result != original, axis=2)


# ----- opening and previews ------------------------------------------------------------


def test_opens_showing_the_image_with_nothing_to_send(driver):
    window = driver.window
    assert not window.push_button.isEnabled()
    assert driver.viewer.source_image.width() == SMALL_SCENE[1]
    assert window.channel_combo.count() == len(mc.CHANNELS)
    assert not window.input_note.isVisibleTo(window)
    assert window.curve_editor._histogram is not None


def test_linear_images_get_a_note(open_window):
    driver = open_window(image=scene(*SMALL_SCENE) ** 6)
    assert driver.window.input_note.isVisibleTo(driver.window)


def test_editing_the_curve_brightens_the_preview_and_enables_send(driver):
    driver.click_editor(0.4, 0.6)
    window = driver.window
    assert len(window.curves["k"]) == 3
    assert window.push_button.isEnabled()
    assert window.channel_combo.itemText(0).endswith("•")
    preview = driver.refresh_preview()
    assert preview.mean() > window.preview_base.mean() + 0.02


def test_curve_editor_points_can_be_moved_and_removed(driver):
    editor = driver.editor
    driver.click_editor(0.5, 0.5)
    assert len(editor.points()) == 3
    driver.drag_editor((0.5, 0.5), (0.3, 0.7))
    x, y = editor.points()[1]
    assert x == pytest.approx(0.3, abs=0.01) and y == pytest.approx(0.7, abs=0.01)
    # A point can't pass its neighbors.
    driver.drag_editor((0.3, 0.7), (-0.2, 0.7))
    assert editor.points()[1][0] == pytest.approx(mc.MIN_POINT_GAP)
    # Arrow keys nudge the selected point.
    before = editor.points()[1]
    QTest.keyClick(editor, Qt.Key.Key_Up, Qt.KeyboardModifier.ShiftModifier)
    assert editor.points()[1][1] == pytest.approx(before[1] + editor.NUDGE_LARGE)
    # End points stay; the others can be removed.
    driver.click_editor(0.0, 0.0, Qt.MouseButton.RightButton)
    assert len(editor.points()) == 3
    QTest.keyClick(editor, Qt.Key.Key_Delete)
    assert editor.points() == mc.IDENTITY_POINTS
    assert driver.window.curves["k"] == mc.IDENTITY_POINTS
    assert not driver.window.push_button.isEnabled()


def test_dragging_an_end_point_clips_the_shadows(driver):
    driver.drag_editor((0.0, 0.0), (0.2, 0.0))
    assert driver.editor.points()[0] == pytest.approx((0.2, 0.0), abs=0.01)
    preview = driver.refresh_preview()
    dark = driver.window.preview_base < 0.19
    assert np.all(preview[dark] == 0.0)


def test_each_channel_keeps_its_own_curve(driver):
    window = driver.window
    driver.set_curve("r", LIFT)
    driver.select_combo_data(window.channel_combo, "k")
    assert driver.editor.points() == mc.IDENTITY_POINTS
    driver.select_combo_data(window.channel_combo, "r")
    assert driver.editor.points() == LIFT
    preview = driver.refresh_preview()
    assert np.array_equal(preview[..., 1], window.preview_base[..., 1])
    assert preview[..., 0].mean() > window.preview_base[..., 0].mean()
    window.reset_curves_button.click()
    assert all(points == mc.IDENTITY_POINTS for points in window.curves.values())


# ----- sending ---------------------------------------------------------------------------


def test_send_applies_through_the_luminance_range_and_starts_another_pass(open_window):
    image = to_uint16(scene(*SMALL_SCENE))
    driver = open_window(image=image)
    window = driver.window
    window.luminance_checkbox.setChecked(True)
    window.luminance_low_control.setValue(0.3)
    window.luminance_high_control.setValue(1.0)
    window.luminance_transition_control.setValue(0.0)
    driver.set_curve("k", LIFT)

    result = driver.send()
    assert result.dtype == np.uint16
    selected = mc.luminance(image.astype(np.float32) / 65535.0) >= 0.3
    assert np.array_equal(result[~selected], image[~selected])
    assert changed_pixels(result, image)[selected].mean() > 0.9
    assert driver.siril.undo_labels == [mc.UNDO_LABEL]
    assert any("curves RGB/K; mask luminance range" in log for log in driver.siril.logs)

    # The result is the new original and the curves start over.
    assert np.array_equal(window.raw_hwc, result)
    assert all(points == mc.IDENTITY_POINTS for points in window.curves.values())
    assert not window.push_button.isEnabled()
    assert window.luminance_checkbox.isChecked()
    preview = driver.refresh_preview()
    np.testing.assert_allclose(preview, result.astype(np.float32) / 65535.0, atol=1e-6)


def test_strength_blends_with_the_original(driver):
    driver.window.strength_control.setValue(50)
    driver.set_curve("k", LIFT)
    result = driver.send()
    image = driver.image
    full = mc.apply_curves(image, {"k": LIFT})
    np.testing.assert_allclose(result, image + 0.5 * (full - image), atol=1e-6)


def test_a_changed_image_in_siril_is_not_overwritten(driver):
    driver.set_curve("k", LIFT)
    driver.siril.data = np.zeros((3, 10, 10), np.float32)
    driver.window.push_button.click()
    assert driver.wait_until(lambda: not driver.window._busy and driver.messages)
    assert driver.messages[-1][0] == "critical"
    assert driver.siril.pushed is None
    assert driver.window.push_button.isEnabled()


def test_mono_16_bit_images(open_window):
    image = to_uint16(scene(*SMALL_SCENE)[..., :1])
    driver = open_window(image=image)
    window = driver.window
    assert window.channel_combo.count() == 1
    assert not window.color_checkbox.isEnabled()
    driver.set_curve("k", LIFT)
    result = driver.send()
    assert driver.siril.pushed.shape == SMALL_SCENE
    expected = np.rint(
        mc.apply_curves(image.astype(np.float32) / 65535.0, {"k": LIFT}) * 65535.0
    )
    assert np.abs(result.astype(np.float64) - expected).max() <= 1.0


# ----- painted mask --------------------------------------------------------------------


@pytest.mark.parametrize("driver", [SMALL_SCENE, LARGE_SCENE], indirect=True)
def test_lasso_limits_the_curves_to_the_outlined_area(driver):
    window = driver.window
    window.painted_checkbox.setChecked(True)
    window.lasso_button.click()
    rows, columns = driver.image.shape[:2]
    top, bottom = int(0.2 * rows), int(0.6 * rows)
    left, right = int(0.3 * columns), int(0.7 * columns)
    x0, y0 = driver.full_to_preview(top, left)
    x1, y1 = driver.full_to_preview(bottom, right)
    driver.drag(rectangle(x0, y0, x1, y1))
    assert len(window.mask_strokes) == 1
    assert driver.wait_until(lambda: not driver.viewer._pending_strokes)

    driver.set_curve("k", LIFT)
    result = driver.send()
    changed = changed_pixels(result, driver.image)
    margin = int(np.ceil(2.0 / driver.scale))
    outside = np.ones_like(changed)
    outside[top - margin : bottom + margin, left - margin : right + margin] = False
    assert not changed[outside].any()
    inside = changed[top + margin : bottom - margin, left + margin : right - margin]
    assert inside.mean() > 0.99


def test_brush_strokes_undo_and_invert(driver):
    window = driver.window
    window.painted_checkbox.setChecked(True)
    window.brush_button.click()
    window.brush_size_control.setValue(40)
    driver.drag(line((100, 100), (300, 120), 12))
    assert len(window.mask_strokes) == 1
    driver.refresh_preview()
    assert window.preview_mask[110, 200] == 1.0
    assert window.preview_mask[300, 50] == 0.0

    window.painted_invert_checkbox.setChecked(True)
    driver.refresh_preview()
    assert window.preview_mask[110, 200] == 0.0

    QTest.keyClick(window, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    driver.process_events()
    assert window.mask_strokes == ()
    driver.refresh_preview()
    assert window.preview_mask[110, 200] == 1.0


def test_turning_painted_off_returns_to_the_pan_tool(driver):
    window = driver.window
    window.painted_checkbox.setChecked(True)
    window.brush_button.click()
    assert driver.viewer.tool == "brush"
    window.painted_checkbox.setChecked(False)
    assert driver.viewer.tool == "pan"
    assert not window.painted_section.content.isEnabled()


# ----- mask file ---------------------------------------------------------------------


def test_a_mask_file_limits_the_curves(open_window):
    rows, columns = SMALL_SCENE
    mask = np.zeros((rows, columns, 1), np.float32)
    mask[:, : columns // 2] = 1.0
    files = {
        "/masks/left.fit": siril_layout(mask),
        "/masks/wrong.fit": np.zeros((50, 50), np.float32),
    }
    driver = open_window(files=files)
    window = driver.window
    assert window.load_mask_file("/masks/left.fit")
    assert window.file_checkbox.isChecked()
    assert window.file_name_label.text() == "left.fit"
    driver.set_curve("k", LIFT)
    result = driver.send()
    changed = changed_pixels(result, driver.image)
    assert not changed[:, columns // 2 :].any()
    assert changed[:, : columns // 2].mean() > 0.95

    assert not window.load_mask_file("/masks/wrong.fit")
    assert driver.messages[-1][0] == "warning"
    assert window.file_mask.name == "left.fit"


def test_sources_combine_by_intersection_or_union(open_window):
    rows, columns = SMALL_SCENE
    mask = np.zeros((rows, columns, 1), np.float32)
    mask[:, : columns // 2] = 1.0
    driver = open_window(files={"/left.fit": siril_layout(mask)})
    window = driver.window
    window.load_mask_file("/left.fit")
    window.luminance_checkbox.setChecked(True)
    window.luminance_low_control.setValue(0.3)
    window.luminance_transition_control.setValue(0.0)
    driver.refresh_preview()
    lum = mc.luminance(window.preview_base) >= 0.3
    assert np.array_equal(window.preview_mask > 0.5, lum & (mask[..., 0] > 0.5))
    driver.select_combo_data(window.combine_combo, "union")
    driver.refresh_preview()
    assert np.array_equal(window.preview_mask > 0.5, lum | (mask[..., 0] > 0.5))


# ----- viewer interaction ------------------------------------------------------------


def test_shift_click_adds_a_curve_point_at_the_pixels_value(driver):
    window = driver.window
    # Click the pixel's center: its corner can round onto a neighbor.
    x, y = 200.0, 150.0
    driver.click(x + 0.5, y + 0.5, Qt.KeyboardModifier.ShiftModifier)
    points = driver.editor.points()
    assert len(points) == 3
    expected = float(mc.luminance(window.preview_base[int(y) : int(y) + 1, int(x) : int(x) + 1])[0, 0])
    assert points[1][0] == pytest.approx(expected, abs=0.002)
    assert points[1][1] == pytest.approx(points[1][0], abs=0.002)
    # A plain click with the Pan tool adds nothing.
    driver.click(300.0, 100.0)
    assert len(driver.editor.points()) == 3


def test_pick_sets_the_hue_from_the_image(driver):
    window = driver.window
    window.color_checkbox.setChecked(True)
    window.hue_control.setValue(200)
    window.pick_hue_button.click()
    x, y = driver.full_to_preview(RED_CENTER[0] * SMALL_SCENE[0], RED_CENTER[1] * SMALL_SCENE[1])
    driver.click(x, y)
    hue = window.hue_control.value()
    assert min(hue, 360.0 - hue) < 15.0
    assert not window.pick_hue_button.isChecked()
    driver.refresh_preview()
    assert window.preview_mask[int(y), int(x)] > 0.9


def test_pointer_readout_and_curve_markers(driver):
    window = driver.window
    driver.hover(120.0, 90.0)
    text = window.pixel_readout.text()
    assert "Luminance" in text and "Mask 1.00" in text
    assert len(driver.editor._markers) == 3
    driver.select_combo_data(window.channel_combo, "s")
    driver.hover(121.0, 90.0)
    assert len(driver.editor._markers) == 1


def test_show_mask_turns_the_mask_display_on_and_off(driver):
    window = driver.window
    window.luminance_checkbox.setChecked(True)
    driver.refresh_preview()
    assert not window.show_mask_checkbox.isChecked()
    assert driver.viewer._overlay is None

    window.show_mask_checkbox.click()
    assert window.show_mask_checkbox.isChecked()
    assert driver.viewer.source_image == window._processed_image
    assert driver.viewer._overlay is not None
    # The overlay follows the mask as it changes.
    overlay = driver.viewer._overlay
    window.luminance_low_control.setValue(0.8)
    driver.refresh_preview()
    assert driver.viewer._overlay is not overlay and driver.viewer._overlay is not None

    driver.select_combo_data(window.mask_style_combo, "mask")
    assert driver.viewer.source_image == window._mask_image
    assert driver.viewer._overlay is None

    window.show_mask_checkbox.click()
    assert not window.show_mask_checkbox.isChecked()
    assert driver.viewer.source_image == window._processed_image
    assert driver.viewer._overlay is None


def test_m_toggles_the_mask_and_choosing_a_style_shows_it(driver):
    window = driver.window
    driver.activate()
    QTest.keyClick(window, Qt.Key.Key_M)
    driver.process_events()
    assert window.show_mask_checkbox.isChecked()
    QTest.keyClick(window, Qt.Key.Key_M)
    driver.process_events()
    assert not window.show_mask_checkbox.isChecked()

    index = window.mask_style_combo.findData("mask")
    window.mask_style_combo.setCurrentIndex(index)
    window.mask_style_combo.activated.emit(index)
    driver.process_events()
    assert window.show_mask_checkbox.isChecked()
    assert driver.viewer.source_image == window._mask_image


def test_space_shows_the_original_while_held(driver):
    window = driver.window
    driver.set_curve("k", LIFT)
    driver.refresh_preview()
    assert driver.viewer.source_image == window._processed_image
    driver.space(QEvent.Type.KeyPress)
    assert driver.viewer.source_image == window._original_image
    driver.space(QEvent.Type.KeyRelease)
    assert driver.viewer.source_image == window._processed_image


@pytest.mark.parametrize("driver", [LARGE_SCENE], indirect=True)
def test_preview_resolution_changes_keep_the_mask_aligned(driver):
    window = driver.window
    window.painted_checkbox.setChecked(True)
    window.lasso_button.click()
    driver.drag(rectangle(200, 200, 600, 500))
    driver.select_combo_data(window.preview_resolution_combo, 0)
    preview = driver.refresh_preview()
    assert preview.shape[:2] == LARGE_SCENE
    stroke = window.mask_strokes[0]
    xs = [x for x, _y in stroke.points]
    assert min(xs) == pytest.approx(400, abs=3) and max(xs) == pytest.approx(1200, abs=3)
    assert window.preview_mask[700, 800] == 1.0 and window.preview_mask[100, 100] == 0.0


# ----- settings ----------------------------------------------------------------------


def test_settings_are_saved_and_restored(open_window):
    driver = open_window()
    window = driver.window
    window.strength_control.setValue(70)
    window.hue_control.setValue(120)
    window.luminance_checkbox.setChecked(True)
    driver.select_combo_data(window.combine_combo, "union")
    driver.select_combo_data(window.mask_style_combo, "mask")
    window.show_mask_checkbox.click()
    window.blur_control.setValue(250)
    driver.select_combo_data(window.gradient_shape_combo, "linear")
    window.gradient_inner_control.setValue(30)
    window.save_settings_button.click()
    window.close()

    reopened = open_window().window
    assert reopened.strength_control.value() == 70
    assert reopened.hue_control.value() == 120
    assert reopened.combine_combo.currentData() == "union"
    assert reopened.show_mask_checkbox.isChecked()
    assert reopened.mask_view() == "mask"
    assert reopened.blur_control.value() == 250
    assert reopened.gradient_shape_combo.currentData() == "linear"
    assert reopened.gradient_inner_control.value() == 30
    assert not reopened.luminance_checkbox.isChecked()

    reopened.strength_control.setValue(20)
    reopened.reset_saved_button.click()
    assert reopened.strength_control.value() == 70
    reopened.reset_button.click()
    assert reopened.strength_control.value() == mc.DEFAULT_SETTINGS["strength"]


def test_reset_to_defaults_keeps_curves_and_painted_areas(driver):
    window = driver.window
    driver.set_curve("k", LIFT)
    window.painted_checkbox.setChecked(True)
    window.lasso_button.click()
    driver.drag(rectangle(50, 50, 200, 200))
    window.reset_button.click()
    assert window.curves["k"] == LIFT
    assert len(window.mask_strokes) == 1
    assert not window.painted_checkbox.isChecked()
    assert driver.viewer.tool == "pan"


# ----- applied steps -----------------------------------------------------------------


def curve_points(points) -> list[tuple[float, float]]:
    return [tuple(map(float, point)) for point in points]


def test_apply_keeps_steps_with_their_own_masks_and_send_applies_them_all(driver):
    window = driver.window
    assert not window.apply_button.isEnabled()
    assert not window.undo_apply_button.isEnabled()
    window.luminance_checkbox.setChecked(True)
    window.luminance_low_control.setValue(0.25)
    driver.set_curve("k", LIFT)
    assert window.apply_button.isEnabled()
    with_curves = driver.refresh_preview()

    window.apply_button.click()
    assert len(window.stages) == 1
    assert not window.has_active_curves() and not window.apply_button.isEnabled()
    assert window.steps_label.text() == "1 step applied, not yet sent to Siril"
    assert window.push_button.isEnabled() and window.undo_apply_button.isEnabled()
    # The working image is the preview with the step, and the next curves
    # start from it.
    np.testing.assert_array_equal(driver.refresh_preview(), with_curves)
    np.testing.assert_array_equal(window.preview_working, with_curves)

    # A second step through a different mask.
    window.luminance_checkbox.setChecked(False)
    window.painted_checkbox.setChecked(True)
    window.lasso_button.click()
    driver.drag(rectangle(60, 60, 260, 220))
    driver.set_curve("s", LIFT)
    window.apply_button.click()
    assert window.steps_label.text() == "2 steps applied, not yet sent to Siril"
    stages = tuple(window.stages)
    assert stages[0].mask != stages[1].mask
    assert driver.siril.pushed is None

    base, scale = mc.normalize_image(driver.image)
    identity = {key: mc.IDENTITY_POINTS for key, _label in mc.CHANNELS}
    expected = mc.process_full(driver.image, base, scale, identity, mc.MaskSettings(), stages)
    result = driver.send()
    np.testing.assert_array_equal(result, expected)
    assert driver.siril.undo_labels == [mc.UNDO_LABEL]
    assert "2 steps" in driver.siril.logs[-1]
    assert window.stages == [] and window.steps_label.text() == ""
    assert not window.push_button.isEnabled()


def test_undo_apply_restores_the_steps_curves_and_mask(driver):
    window = driver.window
    window.luminance_checkbox.setChecked(True)
    window.luminance_low_control.setValue(0.3)
    window.luminance_invert_checkbox.setChecked(True)
    window.painted_checkbox.setChecked(True)
    window.lasso_button.click()
    driver.drag(rectangle(60, 60, 260, 220))
    strokes = window.mask_strokes
    driver.set_curve("k", LIFT)
    before_apply = driver.refresh_preview()
    window.apply_button.click()

    # Change the mask and start other curves, then step back.
    window.luminance_checkbox.setChecked(False)
    window.clear_mask_button.click()
    window.painted_checkbox.setChecked(False)
    window.blur_control.setValue(40)
    driver.set_curve("k", ((0.0, 0.1), (1.0, 0.9)))
    window.undo_apply_button.click()

    assert window.stages == [] and not window.undo_apply_button.isEnabled()
    assert curve_points(window.curves["k"]) == curve_points(LIFT)
    assert window.luminance_checkbox.isChecked()
    assert window.luminance_low_control.value() == 0.3
    assert window.luminance_invert_checkbox.isChecked()
    assert window.painted_checkbox.isChecked() and window.mask_strokes == strokes
    assert window.blur_control.value() == 0
    np.testing.assert_array_equal(driver.refresh_preview(), before_apply)


def test_closing_with_applied_steps_asks_first(driver):
    window = driver.window
    driver.set_curve("k", LIFT)
    window.apply_button.click()
    driver.messages.answer = mc.QMessageBox.StandardButton.Cancel
    window.close()
    assert window.isVisible()
    assert driver.messages[-1][0] == "question"
    assert "1 applied step has not been sent" in driver.messages[-1][1]
    driver.messages.answer = mc.QMessageBox.StandardButton.Discard
    window.close()
    assert not window.isVisible()


# ----- saving the mask ---------------------------------------------------------------


@pytest.mark.parametrize("driver", [LARGE_SCENE], indirect=True)
def test_save_mask_writes_the_full_resolution_mask(driver, tmp_path):
    from astropy.io import fits

    window = driver.window
    driver.set_curve("k", LIFT)
    window.apply_button.click()
    window.luminance_checkbox.setChecked(True)
    window.luminance_low_control.setValue(0.3)
    window.gradient_checkbox.setChecked(True)
    window.blur_control.setValue(12)
    path = tmp_path / "mask.fit"
    driver.save_mask(path)

    data = fits.getdata(path)
    # One plane per color channel, so PixelMath accepts it next to the image.
    assert data.shape == (3, *LARGE_SCENE)
    # The mask of the working image, with the applied step, at full resolution.
    working = mc.replay_stages(window.base_full, tuple(window.stages))
    expected = mc.full_mask(working, window.mask_settings())
    for plane in data:
        np.testing.assert_array_equal(np.flipud(plane), expected)
    assert 0.0 < expected.mean() < 1.0
    assert "saved the mask" in driver.siril.logs[-1]

    # Loading it as a mask file gives the same mask.
    driver.siril.files[str(path)] = data
    assert window.load_mask_file(str(path))
    np.testing.assert_array_equal(window.file_mask.data, expected)


def test_save_mask_without_sources_writes_a_full_mask(driver, tmp_path):
    from astropy.io import fits

    path = tmp_path / "everything.fit"
    driver.save_mask(path)
    data = fits.getdata(path)
    assert data.shape == (3, *SMALL_SCENE) and data.min() == 1.0


def test_save_mask_of_a_mono_image_has_one_channel(open_window, tmp_path):
    from astropy.io import fits

    driver = open_window(image=to_uint16(scene(*SMALL_SCENE)[..., :1]))
    driver.window.luminance_checkbox.setChecked(True)
    path = tmp_path / "mono.fit"
    driver.save_mask(path)
    data = fits.getdata(path)
    assert data.shape == SMALL_SCENE
    working = driver.window.base_full
    expected = mc.full_mask(working, driver.window.mask_settings())
    np.testing.assert_array_equal(np.flipud(data), expected)


class FakeSaveDialog:
    """
    Stands in for QFileDialog.getSaveFileName: records each call's file
    types, initial file type and options, and answers with ``answers`` in
    turn, then as if canceled.
    """

    def __init__(self, monkeypatch, answers):
        from PyQt6.QtWidgets import QFileDialog

        self.answers = list(answers)
        self.calls = []
        monkeypatch.setattr(
            mc,
            "QFileDialog",
            types.SimpleNamespace(getSaveFileName=self.ask, Option=QFileDialog.Option),
        )

    def ask(self, parent, caption, directory, filters, initial, options):
        self.calls.append(
            dict(directory=directory, filters=filters.split(";;"), initial=initial, options=options)
        )
        return self.answers.pop(0) if self.answers else ("", "")


def click_save_mask(driver) -> None:
    driver.window.save_mask_button.click()
    assert driver.wait_until(lambda: not driver.window._busy), "mask never saved"


def test_save_mask_offers_one_channel_for_a_color_image(driver, monkeypatch, tmp_path):
    from astropy.io import fits

    single, image = mc.MASK_SAVE_FILTERS["single"], mc.MASK_SAVE_FILTERS["image"]
    path = tmp_path / "single.fit"
    dialog = FakeSaveDialog(monkeypatch, [(str(path), single), (str(tmp_path / "rgb.fit"), image)])
    driver.window.luminance_checkbox.setChecked(True)
    click_save_mask(driver)
    first = dialog.calls[0]
    assert first["filters"] == [image, single] and first["initial"] == image
    data = fits.getdata(path)
    assert data.shape == SMALL_SCENE
    expected = mc.full_mask(driver.window.base_full, driver.window.mask_settings())
    np.testing.assert_array_equal(np.flipud(data), expected)

    # The next save starts from the file type last chosen, and saves the one picked.
    click_save_mask(driver)
    assert dialog.calls[1]["initial"] == single
    assert fits.getdata(tmp_path / "rgb.fit").shape == (3, *SMALL_SCENE)
    assert driver.window.settings_store.value(mc.MASK_FORMAT_SETTING) == "image"


def test_save_mask_of_a_mono_image_offers_only_one_channel(open_window, monkeypatch, tmp_path):
    single = mc.MASK_SAVE_FILTERS["single"]
    driver = open_window(image=to_uint16(scene(*SMALL_SCENE)[..., :1]))
    dialog = FakeSaveDialog(monkeypatch, [(str(tmp_path / "mono.fit"), single)])
    click_save_mask(driver)
    assert dialog.calls[0]["filters"] == [single] and dialog.calls[0]["initial"] == single
    assert (tmp_path / "mono.fit").exists()


def test_save_mask_asks_before_replacing_a_file(driver, monkeypatch, messages, tmp_path):
    from astropy.io import fits
    from PyQt6.QtWidgets import QFileDialog, QMessageBox

    existing = tmp_path / "mask.fit"
    existing.write_bytes(b"old")
    image = mc.MASK_SAVE_FILTERS["image"]
    # A name typed without the extension still names the existing file.
    dialog = FakeSaveDialog(monkeypatch, [(str(tmp_path / "mask"), image)])
    messages.answer = QMessageBox.StandardButton.No
    click_save_mask(driver)
    assert messages[-1][0] == "question" and "mask.fit" in messages[-1][1]
    # The window does its own check, so the dialog's is turned off.
    assert dialog.calls[0]["options"] == QFileDialog.Option.DontConfirmOverwrite
    # Declining reopens the dialog on the same file; canceling it saves nothing.
    assert len(dialog.calls) == 2 and dialog.calls[1]["directory"] == str(existing)
    assert existing.read_bytes() == b"old"

    dialog.answers = [(str(existing), image)]
    messages.answer = QMessageBox.StandardButton.Yes
    click_save_mask(driver)
    assert fits.getdata(existing).shape == (3, *SMALL_SCENE)


def test_save_mask_to_a_new_file_asks_nothing(driver, monkeypatch, messages, tmp_path):
    FakeSaveDialog(monkeypatch, [(str(tmp_path / "new.fits"), mc.MASK_SAVE_FILTERS["image"])])
    click_save_mask(driver)
    assert (tmp_path / "new.fits").exists()
    assert not [kind for kind, _text in messages if kind == "question"]


# ----- gradient ----------------------------------------------------------------------


def gradient_preview_points(driver) -> tuple:
    """The gradient's start and end points in preview pixels."""
    return tuple(
        (x * driver.scale, y * driver.scale) for x, y in driver.window.gradient_points
    )


def cursor_at(driver, px: float, py: float):
    driver.hover(px, py)
    return driver.viewer.viewport().cursor().shape()


def test_using_the_gradient_places_one_in_the_middle(driver):
    window = driver.window
    assert window.gradient_points is None and not window.clear_gradient_button.isEnabled()
    window.gradient_checkbox.setChecked(True)
    rows, columns = SMALL_SCENE
    radius = min(rows, columns) / 3.0
    assert window.gradient_points == (
        (columns / 2.0, rows / 2.0),
        (columns / 2.0, rows / 2.0 + radius),
    )
    assert window.clear_gradient_button.isEnabled()

    # A radial gradient keeps the curves in full within its solid center and
    # leaves everything beyond its edge alone.
    window.gradient_inner_control.setValue(50)
    driver.set_curve("k", LIFT)
    changed = changed_pixels(driver.send(), driver.image)
    center_row, center_column = int(rows / 2), int(columns / 2)
    assert changed[center_row, center_column]
    assert changed[center_row, center_column + int(radius * 0.4)]
    assert not changed[center_row, center_column + int(radius * 1.1)]
    assert not changed[:, : int(columns / 2 - radius * 1.05)].any()


def test_drawing_a_gradient_places_it_on_the_image(driver):
    window = driver.window
    window.gradient_checkbox.setChecked(True)
    driver.select_combo_data(window.gradient_shape_combo, "linear")
    assert not window.gradient_inner_control.isEnabled()
    window.gradient_edit_button.click()
    assert driver.viewer.tool == "gradient"

    driver.drag(line((100.0, 150.0), (300.0, 150.0), 12))
    (x0, y0), (x1, y1) = window.gradient_points
    assert (x0, y0) == pytest.approx((100.0 / driver.scale, 150.0 / driver.scale), abs=1.0)
    assert (x1, y1) == pytest.approx((300.0 / driver.scale, 150.0 / driver.scale), abs=1.0)
    driver.refresh_preview()
    mask = window.preview_mask
    assert mask[:, 90].min() == 1.0 and mask[:, 310].max() == 0.0
    assert mask[40, 200] == pytest.approx(0.5, abs=0.05)

    # A click without a drag leaves the gradient where it is.
    driver.click(400.0, 300.0)
    driver.process_events()
    assert window.gradient_points == ((x0, y0), (x1, y1))

    # Choosing a painting tool stops editing; so does turning Gradient off.
    window.painted_checkbox.setChecked(True)
    window.lasso_button.click()
    assert not window.gradient_edit_button.isChecked() and driver.viewer.tool == "lasso"
    window.gradient_edit_button.click()
    assert driver.viewer.tool == "gradient"
    window.gradient_checkbox.setChecked(False)
    assert not window.gradient_edit_button.isChecked() and driver.viewer.tool == "lasso"


def key(driver, key, event_type) -> None:
    """
    Press or release a modifier ``key`` in the window. QTest's key events
    leave Qt's application-wide modifier state as it was; a key event sent
    directly would leave the key recorded as held for later tests, whose
    simulated mouse moves would then carry it.
    """
    if event_type == QEvent.Type.KeyPress:
        QTest.keyPress(driver.window, key)
    else:
        QTest.keyRelease(driver.window, key)
    driver.app.processEvents()


def hover_holding(driver, px: float, py: float, modifiers):
    """Move the pointer to (px, py) with ``modifiers`` held, and return the cursor."""
    from PyQt6.QtGui import QMouseEvent
    from PyQt6.QtWidgets import QApplication

    viewport = driver.viewer.viewport()
    position = QPointF(driver.viewport_pos(px, py))
    event = QMouseEvent(
        QEvent.Type.MouseMove,
        position,
        QPointF(viewport.mapToGlobal(position.toPoint())),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.NoButton,
        modifiers,
    )
    QApplication.sendEvent(viewport, event)
    driver.app.processEvents()
    return viewport.cursor().shape()


def viewer_cursor(driver):
    return driver.viewer.viewport().cursor().shape()


def test_holding_shift_shows_a_crosshair_for_picking_a_pixel(driver):
    cross, hand = Qt.CursorShape.CrossCursor, Qt.CursorShape.OpenHandCursor
    assert driver.viewer.tool == "pan"
    assert cursor_at(driver, 100, 80) == hand
    key(driver, Qt.Key.Key_Shift, QEvent.Type.KeyPress)
    assert viewer_cursor(driver) == cross
    # The pan key wins: Shift with it pans rather than picks.
    key(driver, Qt.Key.Key_Control, QEvent.Type.KeyPress)
    assert viewer_cursor(driver) == hand
    key(driver, Qt.Key.Key_Control, QEvent.Type.KeyRelease)
    assert viewer_cursor(driver) == cross
    key(driver, Qt.Key.Key_Shift, QEvent.Type.KeyRelease)
    assert viewer_cursor(driver) == hand
    # Shift held while the pointer moves, pressed over another window.
    assert hover_holding(driver, 110, 90, Qt.KeyboardModifier.ShiftModifier) == cross
    assert hover_holding(driver, 120, 90, Qt.KeyboardModifier.NoModifier) == hand


def test_holding_shift_hides_the_brush_outline(driver):
    window = driver.window
    window.painted_checkbox.setChecked(True)
    window.brush_button.click()
    driver.hover(100, 80)
    assert driver.viewer._hover is not None
    key(driver, Qt.Key.Key_Shift, QEvent.Type.KeyPress)
    assert driver.viewer._hover is None
    assert viewer_cursor(driver) == Qt.CursorShape.CrossCursor
    key(driver, Qt.Key.Key_Shift, QEvent.Type.KeyRelease)
    assert driver.viewer._hover is not None


def test_holding_shift_over_a_gradient_handle_shows_a_crosshair(driver):
    window = driver.window
    window.gradient_checkbox.setChecked(True)
    window.gradient_edit_button.click()
    (cx, cy), _end = gradient_preview_points(driver)
    assert cursor_at(driver, cx, cy) == Qt.CursorShape.OpenHandCursor
    assert driver.viewer._gradient_hover == "move"
    key(driver, Qt.Key.Key_Shift, QEvent.Type.KeyPress)
    assert viewer_cursor(driver) == Qt.CursorShape.CrossCursor
    assert driver.viewer._gradient_hover is None
    key(driver, Qt.Key.Key_Shift, QEvent.Type.KeyRelease)
    assert viewer_cursor(driver) == Qt.CursorShape.OpenHandCursor
    assert driver.viewer._gradient_hover == "move"


def test_pick_from_image_shows_a_crosshair_until_the_pick(driver):
    window = driver.window
    window.color_checkbox.setChecked(True)
    assert cursor_at(driver, 100, 80) == Qt.CursorShape.OpenHandCursor
    window.pick_hue_button.click()
    assert viewer_cursor(driver) == Qt.CursorShape.CrossCursor
    driver.click(100, 80)
    assert not window.pick_hue_button.isChecked()
    assert viewer_cursor(driver) == Qt.CursorShape.OpenHandCursor


def test_dragging_the_handles_moves_and_resizes_a_radial_gradient(driver):
    window = driver.window
    window.gradient_checkbox.setChecked(True)
    window.gradient_edit_button.click()
    (cx, cy), (ex, ey) = gradient_preview_points(driver)
    radius = ey - cy
    move, resize = Qt.CursorShape.OpenHandCursor, Qt.CursorShape.PointingHandCursor
    assert cursor_at(driver, cx, cy) == move
    assert cursor_at(driver, ex, ey) == resize
    assert cursor_at(driver, cx - radius, cy) == resize  # the edge circle
    assert cursor_at(driver, cx - radius / 2, cy) == Qt.CursorShape.CrossCursor
    # Holding a handle shows a closed hand.
    viewport = driver.viewer.viewport()
    left, none = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    QTest.mousePress(viewport, left, none, driver.viewport_pos(ex, ey))
    assert viewport.cursor().shape() == Qt.CursorShape.ClosedHandCursor
    QTest.mouseRelease(viewport, left, none, driver.viewport_pos(ex, ey))
    assert viewport.cursor().shape() == resize

    # The filled dot moves the whole gradient.
    driver.drag(line((cx, cy), (cx - 70.0, cy - 30.0), 10))
    (mx, my), (mex, mey) = gradient_preview_points(driver)
    assert (mx, my) == pytest.approx((cx - 70.0, cy - 30.0), abs=1.0)
    assert (mex, mey) == pytest.approx((ex - 70.0, ey - 30.0), abs=1.0)
    driver.refresh_preview()
    mask = window.preview_mask
    # With no solid center the fade starts at the center itself.
    assert mask[int(my), int(mx)] == pytest.approx(1.0, abs=1e-3)
    assert mask[int(my), int(mx + radius + 5)] == 0.0

    # The hollow dot resizes it around the same center.
    driver.drag(line((mex, mey), (mex, mey + 40.0), 10))
    (sx, sy), (rx, ry) = gradient_preview_points(driver)
    assert (sx, sy) == (mx, my)
    assert ry - sy == pytest.approx(radius + 40.0, abs=1.0)

    # So does the edge circle, grabbed anywhere.
    driver.drag(line((sx - (radius + 40.0), sy), (sx - 60.0, sy), 10))
    (sx2, sy2), (rx2, ry2) = gradient_preview_points(driver)
    assert (sx2, sy2) == (sx, sy)
    assert np.hypot(rx2 - sx2, ry2 - sy2) == pytest.approx(60.0, abs=1.0)

    # Dragging the edge onto the center would leave no gradient, so it is
    # undone.
    before = window.gradient_points
    driver.drag(line((rx2, ry2), (sx2, sy2), 10))
    assert window.gradient_points == before


def test_dragging_the_dashed_circle_sets_the_solid_center(driver):
    window = driver.window
    window.gradient_checkbox.setChecked(True)
    window.gradient_inner_control.setValue(30)
    window.gradient_edit_button.click()
    points = window.gradient_points
    (cx, cy), (ex, ey) = gradient_preview_points(driver)
    radius = ey - cy
    assert cursor_at(driver, cx - radius * 0.3, cy) == Qt.CursorShape.PointingHandCursor
    assert driver.viewer._gradient_hover == "inner"

    driver.drag(line((cx - radius * 0.3, cy), (cx - radius * 0.6, cy), 10))
    assert window.gradient_inner_control.value() == 60
    assert window.gradient_points == points
    driver.refresh_preview()
    mask = window.preview_mask
    assert mask[int(cy), int(cx - radius * 0.55)] == 1.0
    assert mask[int(cy), int(cx - radius * 0.8)] < 1.0

    # Dragged past the edge, it stops at the most Solid center allows.
    driver.drag(line((cx - radius * 0.6, cy), (cx - radius * 1.3, cy), 10))
    assert window.gradient_inner_control.value() == 95
    assert window.gradient_points == points


def test_option_dragging_the_center_starts_a_solid_center(driver):
    window = driver.window
    window.gradient_checkbox.setChecked(True)
    window.gradient_edit_button.click()
    assert window.gradient_inner_control.value() == 0
    points = window.gradient_points
    (cx, cy), (ex, ey) = gradient_preview_points(driver)
    radius = ey - cy
    driver.drag(
        line((cx, cy), (cx + radius * 0.5, cy), 10), Qt.KeyboardModifier.AltModifier
    )
    assert window.gradient_inner_control.value() == 50
    assert window.gradient_points == points
    # Without Option/Alt, the center moves the gradient.
    driver.drag(line((cx, cy), (cx + 20.0, cy), 10))
    assert window.gradient_points != points
    assert window.gradient_inner_control.value() == 50


def test_dragging_a_linear_gradients_start_moves_it(driver):
    window = driver.window
    window.gradient_checkbox.setChecked(True)
    driver.select_combo_data(window.gradient_shape_combo, "linear")
    window.gradient_edit_button.click()
    driver.drag(line((100.0, 100.0), (250.0, 100.0), 10))
    driver.drag(line((100.0, 100.0), (150.0, 200.0), 10))
    (x0, y0), (x1, y1) = gradient_preview_points(driver)
    assert (x0, y0) == pytest.approx((150.0, 200.0), abs=1.0)
    assert (x1, y1) == pytest.approx((300.0, 200.0), abs=1.0)


def test_clear_removes_the_gradient(driver):
    window = driver.window
    window.gradient_checkbox.setChecked(True)
    driver.refresh_preview()
    assert window.preview_mask is not None

    window.clear_gradient_button.click()
    assert window.gradient_points is None
    assert not window.clear_gradient_button.isEnabled()
    driver.refresh_preview()
    # With no other source, nothing limits the curves.
    assert window.preview_mask is None
    assert window.mask_settings().gradient is None

    # With Edit on, a click draws nothing; a drag draws a new gradient.
    window.gradient_edit_button.click()
    driver.click(200.0, 200.0)
    assert window.gradient_points is None and driver.viewer._gradient_points is None
    driver.drag(line((200.0, 200.0), (260.0, 200.0), 10))
    assert window.gradient_points is not None and window.clear_gradient_button.isEnabled()

    # Using the gradient again after clearing it places one in the middle.
    window.clear_gradient_button.click()
    window.gradient_checkbox.setChecked(False)
    window.gradient_checkbox.setChecked(True)
    assert window.gradient_points == window.default_gradient_points()


def test_blur_slider_favors_small_values(driver):
    control = driver.window.blur_control
    assert control.spin.maximum() == mc.BLUR_MAX == 1000
    control.slider.setValue(100)
    assert control.value() == 1.0
    control.slider.setValue(500)
    assert control.value() == 125.0
    control.slider.setValue(1000)
    assert control.value() == 1000.0
    control.setValue(8)
    assert control.slider.value() == 200


def test_only_cursors_macos_provides_are_used():
    """
    Qt draws other cursor shapes from images on macOS, and converting those
    images can crash the script's process there. Offscreen tests never
    create native cursors, so check the script's source instead.
    """
    import re

    from support import SCRIPT_PATH

    source = SCRIPT_PATH.read_text()
    used = set(re.findall(r"CursorShape\.(\w+)", source))
    native = {shape.name for shape in mc.ZoomPreview.MAC_NATIVE_CURSORS}
    assert used and used <= native, sorted(used - native)
    assert "QCursor(" not in source
