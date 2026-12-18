"""Tests of the curve, mask and processing functions, without the window."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage as ndi

from support import mc, scene, to_uint16

LIFT = ((0.0, 0.0), (0.4, 0.55), (1.0, 1.0))


def reference_lab(rgb: np.ndarray) -> np.ndarray:
    """CIE L*a*b* of sRGB values (D65), computed in float64 from the standard formulas."""
    rgb = np.asarray(rgb, dtype=np.float64)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    matrix = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ]
    )
    xyz = linear @ matrix.T / matrix.sum(axis=1)
    delta = 6.0 / 29.0
    f = np.where(xyz > delta**3, np.cbrt(xyz), xyz / (3 * delta**2) + 4.0 / 29.0)
    return np.stack(
        [
            116.0 * f[..., 1] - 16.0,
            500.0 * (f[..., 0] - f[..., 1]),
            200.0 * (f[..., 1] - f[..., 2]),
        ],
        axis=-1,
    )


def reference_hue(rgb: np.ndarray) -> np.ndarray:
    import colorsys

    flat = rgb.reshape(-1, 3)
    return np.array([colorsys.rgb_to_hsv(*map(float, p))[0] * 360.0 for p in flat]).reshape(
        rgb.shape[:-1]
    )


def random_colors(n: int, seed: int = 3, low: float = 0.05, high: float = 0.95) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(low, high, (1, n, 3)).astype(np.float32)


# ----- curves ------------------------------------------------------------------------


def test_identity_curves_return_the_image_itself():
    image = scene(40, 60)
    curves = {key: mc.IDENTITY_POINTS for key, _label in mc.CHANNELS}
    assert mc.apply_curves(image, curves) is image
    assert mc.is_identity_curve(((0.0, 0.0), (0.5, 0.5), (1.0, 1.0)))
    assert not mc.is_identity_curve(LIFT)
    assert not mc.is_identity_curve(((0.1, 0.0), (1.0, 1.0)))


def test_curve_passes_through_its_points_without_overshoot():
    points = ((0.0, 0.0), (0.2, 0.6), (0.25, 0.62), (0.7, 0.65), (1.0, 1.0))
    xs = np.array([p[0] for p in points])
    np.testing.assert_allclose(mc.evaluate_curve(points, xs), [p[1] for p in points], atol=1e-12)
    dense = mc.evaluate_curve(points, np.linspace(0.0, 1.0, 5001))
    # Monotone points give a monotone curve that stays within the points' range.
    assert np.all(np.diff(dense) >= -1e-12)
    assert dense.min() >= 0.0 and dense.max() <= 1.0


def test_curve_is_flat_beyond_moved_end_points():
    points = ((0.1, 0.0), (0.5, 0.6), (0.9, 1.0))
    values = mc.evaluate_curve(points, np.array([0.0, 0.05, 0.1, 0.9, 0.95, 1.0]))
    np.testing.assert_allclose(values, [0.0, 0.0, 0.0, 1.0, 1.0, 1.0], atol=1e-12)


def test_lookup_table_matches_the_curve():
    lut = mc.curve_lut(LIFT)
    levels = np.arange(0, 65536, 97, dtype=np.float32) / 65535.0
    expected = mc.evaluate_curve(LIFT, levels.astype(np.float64))
    np.testing.assert_allclose(mc.apply_lut(levels, lut), expected, atol=2e-6)
    between = np.random.default_rng(1).uniform(0, 1, 2000).astype(np.float32)
    np.testing.assert_allclose(
        mc.apply_lut(between, lut), mc.evaluate_curve(LIFT, between.astype(np.float64)), atol=2e-6
    )
    assert mc.apply_lut(between, lut).dtype == np.float32


def test_k_curve_applies_to_every_channel_and_keeps_float32():
    image = scene(30, 40)
    out = mc.apply_curves(image, {"k": LIFT})
    assert out.dtype == np.float32
    for channel in range(3):
        np.testing.assert_allclose(
            out[..., channel],
            mc.evaluate_curve(LIFT, image[..., channel].astype(np.float64)),
            atol=2e-6,
        )


def test_single_color_curve_changes_only_its_channel():
    image = scene(30, 40)
    out = mc.apply_curves(image, {"g": LIFT})
    assert np.array_equal(out[..., 0], image[..., 0])
    assert np.array_equal(out[..., 2], image[..., 2])
    assert not np.array_equal(out[..., 1], image[..., 1])


def test_lightness_curve_keeps_hue_and_chroma():
    colors = random_colors(400, low=0.15, high=0.75)
    out = mc.apply_curves(colors, {"l": LIFT})
    before, after = reference_lab(colors), reference_lab(out)
    np.testing.assert_allclose(after[..., 1:], before[..., 1:], atol=0.3)
    expected_l = 100.0 * mc.evaluate_curve(LIFT, before[..., 0].ravel() / 100.0).reshape(
        before.shape[:-1]
    )
    np.testing.assert_allclose(after[..., 0], expected_l, atol=0.3)


def test_saturation_curve_keeps_hue_and_value_and_leaves_gray_alone():
    colors = random_colors(400)
    colors[0, :20] = colors[0, :20, :1]  # gray pixels
    boost = ((0.0, 0.0), (0.3, 0.5), (1.0, 1.0))
    out = mc.apply_curves(colors, {"s": boost})
    np.testing.assert_allclose(out.max(axis=2), colors.max(axis=2), atol=1e-6)
    assert np.array_equal(out[0, :20], colors[0, :20])
    _v, saturation = mc.value_saturation(colors)
    _v, new_saturation = mc.value_saturation(out)
    np.testing.assert_allclose(
        new_saturation, mc.evaluate_curve(boost, saturation.astype(np.float64)), atol=1e-5
    )
    colored = saturation[0] > 0.05
    hue_shift = np.abs(
        np.mod(reference_hue(out)[0] - reference_hue(colors)[0] + 180.0, 360.0) - 180.0
    )
    assert hue_shift[colored].max() < 0.1


def test_mono_images_use_the_k_curve_only():
    image = scene(30, 40)[..., :1].copy()
    out = mc.apply_curves(image, {"l": LIFT, "s": LIFT, "r": LIFT})
    assert out is image
    out = mc.apply_curves(image, {"k": LIFT})
    assert out.shape == image.shape and not np.array_equal(out, image)


def test_hue_matches_hsv():
    colors = random_colors(300)
    np.testing.assert_allclose(mc.hue_degrees(colors), reference_hue(colors), atol=1e-3)


# ----- masks -------------------------------------------------------------------------


def test_soft_range_is_one_inside_and_fades_over_the_transition():
    values = np.array([0.1, 0.25, 0.3, 0.5, 0.7, 0.75, 0.9], dtype=np.float32)
    weights = mc.soft_range(values, 0.3, 0.7, 0.1)
    np.testing.assert_allclose(weights, [0.0, 0.5, 1.0, 1.0, 1.0, 0.5, 0.0], atol=1e-6)
    hard = mc.soft_range(values, 0.3, 0.7, 0.0)
    np.testing.assert_array_equal(hard, [0, 0, 1, 1, 1, 0, 0])


def test_color_range_selects_by_hue_and_saturation():
    pixels = np.array(
        [
            [
                [0.8, 0.1, 0.1],
                [0.1, 0.8, 0.1],
                [0.5, 0.5, 0.5],
                [0.8, 0.75, 0.75],
                [0.8, 0.1, 0.5],
                [0.6, 0.1, 0.8],
            ]
        ],
        dtype=np.float32,
    )
    source = mc.ColorRange(hue=0.0, width=40.0, transition=20.0, min_saturation=0.2)
    weights = mc.color_range_mask(pixels, source)[0]
    assert weights[0] == pytest.approx(1.0)  # red
    assert weights[1] == 0.0  # green
    assert weights[2] == 0.0  # gray
    assert 0.0 < weights[3] < 0.5  # barely saturated red
    # Pink, hue 326°: 34° from red, within the 20° half-width plus 20° transition.
    assert 0.0 < weights[4] < 0.5
    assert weights[5] == 0.0  # violet, hue 283°


def test_color_range_wraps_around_red():
    hues = np.array([350.0, 10.0, 30.0], dtype=np.float32)
    rgb = np.stack(
        [mc.QColor.fromHsvF(h / 360.0, 1.0, 1.0).getRgbF()[:3] for h in hues]
    ).astype(np.float32)[None]
    source = mc.ColorRange(hue=0.0, width=40.0, transition=0.0, min_saturation=0.0)
    np.testing.assert_array_equal(mc.color_range_mask(rgb, source)[0], [1.0, 1.0, 0.0])


def test_luminance_range_uses_rec709_luminance():
    pixels = np.array([[[0.0, 0.7, 0.0], [0.7, 0.0, 0.0]]], dtype=np.float32)
    source = mc.LuminanceRange(0.4, 1.0, 0.0)
    np.testing.assert_array_equal(mc.luminance_range_mask(pixels, source), [[1.0, 0.0]])


@pytest.mark.parametrize("radius", [3.0, 12.0, 40.0])
def test_grow_is_round_and_about_the_requested_size(radius):
    size = 241
    mask = np.zeros((size, size), dtype=np.float32)
    mask[size // 2, size // 2] = 1.0
    grown = mc.grow_shrink(mask, radius) > 0.5
    rows, columns = np.nonzero(grown)
    distance = np.hypot(rows - size // 2, columns - size // 2)
    # The farthest selected pixel is about the radius away in every direction.
    axis_extent = np.abs(columns[rows == size // 2] - size // 2).max()
    diagonal = distance[np.abs(rows - size // 2) == np.abs(columns - size // 2)].max()
    assert axis_extent == pytest.approx(radius, abs=max(1.0, 0.2 * radius))
    assert diagonal == pytest.approx(radius, abs=max(1.5, 0.2 * radius))
    assert grown.sum() == pytest.approx(np.pi * radius**2, rel=0.35)


def test_shrink_removes_small_features_and_narrows_large_ones():
    yy, xx = np.mgrid[0:200, 0:200]
    disk = (np.hypot(yy - 100, xx - 100) <= 50).astype(np.float32)
    dot = np.zeros_like(disk)
    dot[20, 20] = 1.0
    shrunk = mc.grow_shrink(np.maximum(disk, dot), -10.0)
    assert shrunk[20, 20] == 0.0
    remaining = np.hypot(*np.nonzero(shrunk > 0.5) - np.array([[100], [100]])).max()
    assert remaining == pytest.approx(40.0, abs=4.0)


@pytest.mark.parametrize("sigma", [2.0, 20.0])
def test_blur_matches_a_gaussian_blur(sigma):
    yy, xx = np.mgrid[0:300, 0:300]
    mask = (np.hypot(yy - 150, xx - 150) <= 60).astype(np.float32)
    expected = ndi.gaussian_filter(mask, sigma, mode="nearest")
    assert np.abs(mc.gaussian_blur(mask, sigma) - expected).max() < 0.02


def test_build_mask_without_sources():
    image = scene(30, 40)
    assert mc.build_mask(image, mc.MaskSettings(), 1.0) is None
    np.testing.assert_array_equal(
        mc.build_mask(image, mc.MaskSettings(invert=True), 1.0), np.zeros((30, 40))
    )
    np.testing.assert_allclose(
        mc.build_mask(image, mc.MaskSettings(strength=0.4), 1.0), np.full((30, 40), 0.4)
    )


def test_build_mask_combines_and_inverts_sources():
    image = scene(60, 80)
    luminance = mc.LuminanceRange(0.2, 0.6, 0.05)
    color = mc.ColorRange(0.0, 60.0, 30.0, 0.1)
    lum_mask = mc.luminance_range_mask(image, luminance)
    color_mask = mc.color_range_mask(image, color)
    both = mc.build_mask(image, mc.MaskSettings(luminance=luminance, color=color), 1.0)
    np.testing.assert_allclose(both, lum_mask * color_mask, atol=1e-6)
    either = mc.build_mask(
        image, mc.MaskSettings(luminance=luminance, color=color, combine="union"), 1.0
    )
    np.testing.assert_allclose(either, np.maximum(lum_mask, color_mask), atol=1e-6)
    inverted_source = mc.build_mask(
        image, mc.MaskSettings(luminance=mc.LuminanceRange(0.2, 0.6, 0.05, invert=True)), 1.0
    )
    np.testing.assert_allclose(inverted_source, 1.0 - lum_mask, atol=1e-6)
    inverted = mc.build_mask(
        image, mc.MaskSettings(luminance=luminance, invert=True, strength=0.5), 1.0
    )
    np.testing.assert_allclose(inverted, 0.5 * (1.0 - lum_mask), atol=1e-6)


def test_painted_mask_with_nothing_painted_selects_nothing():
    image = scene(30, 40)
    mask = mc.build_mask(image, mc.MaskSettings(painted=mc.PaintedMask(())), 1.0)
    np.testing.assert_array_equal(mask, np.zeros((30, 40)))
    inverted = mc.build_mask(image, mc.MaskSettings(painted=mc.PaintedMask((), True)), 1.0)
    np.testing.assert_array_equal(inverted, np.ones((30, 40)))


def test_painted_strokes_scale_with_the_resolution():
    stroke = mc.MaskStroke("lasso", ((100.0, 100.0), (300.0, 100.0), (300.0, 200.0), (100.0, 200.0)))
    full = mc.rasterize_mask((stroke,), (400, 600), 1.0)
    half = mc.rasterize_mask((stroke,), (200, 300), 0.5)
    assert full.sum() == pytest.approx(200 * 100, rel=0.03)
    assert half.sum() == pytest.approx(100 * 50, rel=0.05)
    assert full[150, 200] == 1.0 and full[50, 50] == 0.0


def test_mask_file_data_is_flipped_and_resized():
    shape = (120, 180)
    target = np.zeros(shape, dtype=np.float32)
    target[:30] = 1.0  # top rows, as displayed
    # sirilpy hands over rows bottom-up; a color mask uses its luminance.
    siril_data = np.repeat(np.flipud(target)[None], 3, axis=0)
    np.testing.assert_allclose(mc.mask_from_image_data(siril_data, shape), target, atol=1e-6)
    doubled = np.repeat(np.repeat(np.flipud(target), 2, axis=0), 2, axis=1)
    resized = mc.mask_from_image_data(to_uint16(doubled), shape)
    assert resized.shape == shape
    assert resized[:28].min() > 0.99 and resized[32:].max() < 0.01
    with pytest.raises(ValueError, match="same frame"):
        mc.mask_from_image_data(np.zeros((100, 100), np.float32), shape)


# ----- processing --------------------------------------------------------------------


def test_render_leaves_unmasked_pixels_exactly_unchanged():
    image = scene(80, 120)
    mask = np.zeros((80, 120), dtype=np.float32)
    mask[:, 60:] = np.linspace(0.1, 1.0, 60, dtype=np.float32)
    out = mc.render(image, {"k": LIFT, "s": LIFT}, mask)
    assert np.array_equal(out[:, :60], image[:, :60])
    assert not np.array_equal(out[:, 60:], image[:, 60:])
    full = mc.apply_curves(image, {"k": LIFT, "s": LIFT})
    np.testing.assert_allclose(out[:, -1], full[:, -1], atol=1e-6)


def test_full_resolution_16_bit_result_is_bit_identical_outside_the_mask():
    raw = to_uint16(scene(600, 400))
    base, scale = mc.normalize_image(raw)
    settings = mc.MaskSettings(luminance=mc.LuminanceRange(0.4, 1.0, 0.0))
    out = mc.process_full(raw, base, scale, {"k": LIFT}, settings)
    assert out.dtype == np.uint16
    selected = mc.luminance(base) >= 0.4
    assert selected.any() and (~selected).any()
    assert np.array_equal(out[~selected], raw[~selected])
    changed = np.any(out != raw, axis=2)
    assert changed[selected].mean() > 0.9
    expected = np.rint(mc.apply_curves(base, {"k": LIFT}) * 65535.0)
    assert np.abs(out[selected].astype(np.float64) - expected[selected]).max() <= 1.0


def test_float_values_outside_the_range_survive_where_unmasked():
    raw = scene(300, 300)
    raw[:20, :20] = 1.5
    raw[20:40, :20] = -0.2
    base, scale = mc.normalize_image(raw)
    assert scale.input_clipped
    stroke = mc.MaskStroke("lasso", ((150.0, 150.0), (300.0, 150.0), (300.0, 300.0), (150.0, 300.0)))
    settings = mc.MaskSettings(painted=mc.PaintedMask((stroke,)))
    out = mc.process_full(raw, base, scale, {"k": LIFT}, settings)
    assert np.array_equal(out[:150], raw[:150])
    assert np.array_equal(out[:, :150], raw[:, :150])
    assert out.min() >= -0.2 and out[160:, 160:].max() <= 1.0


def test_full_resolution_matches_the_preview_computation():
    raw = scene(700, 500)
    base, scale = mc.normalize_image(raw)
    stroke = mc.MaskStroke("brush", ((100.0, 100.0), (400.0, 500.0)), diameter=80.0)
    settings = mc.MaskSettings(
        luminance=mc.LuminanceRange(0.15, 0.8, 0.1),
        painted=mc.PaintedMask((stroke,)),
        combine="union",
        grow=6.0,
        blur=4.0,
        strength=0.9,
    )
    curves = {"r": LIFT, "k": ((0.0, 0.05), (1.0, 0.95)), "l": LIFT, "s": LIFT}
    out = mc.process_full(raw, base, scale, curves, settings)
    expected = mc.render(base, curves, mc.build_mask(base, settings, 1.0))
    assert np.array_equal(out, expected)


def test_histogram_counts_every_pixel_and_weights_by_the_mask():
    image = scene(50, 60)
    mask = np.zeros((50, 60), dtype=np.float32)
    mask[:, :30] = 0.5
    counts, masked = mc.channel_histogram(image, "k", mask)
    assert counts.sum() == 50 * 60 * 3
    assert masked.sum() == pytest.approx(0.5 * 50 * 30 * 3)
    counts, masked = mc.channel_histogram(image, "s", None)
    assert counts.sum() == 50 * 60 and masked is None


def test_layout_round_trip():
    chw = np.arange(2 * 3 * 4 * 3, dtype=np.float32).reshape(3, 4, 6)[:, :4, :5].copy()
    hwc, layout = mc.canonical_hwc(chw)
    assert layout == "CHW" and hwc.shape == (4, 5, 3)
    assert np.array_equal(mc.restore_layout(hwc, layout), chw)
    mono = np.zeros((4, 5), np.uint16)
    hwc, layout = mc.canonical_hwc(mono)
    assert hwc.shape == (4, 5, 1) and mc.restore_layout(hwc, layout).shape == (4, 5)


def test_linear_images_are_recognized():
    assert not mc.looks_linear(scene(60, 80))
    assert mc.looks_linear(scene(60, 80) ** 6)


def test_saved_settings_fall_back_to_defaults(settings_folder):
    store = mc.settings_store()
    store.setValue("strength", "not a number")
    store.setValue("grow", "12")
    store.setValue("combine_mode", "xor")
    store.setValue("mask_style", "mask")
    store.setValue("show_mask", "true")
    store.sync()
    settings = mc.load_settings(mc.settings_store())
    assert settings["strength"] == mc.DEFAULT_SETTINGS["strength"]
    assert settings["grow"] == 12.0
    assert settings["combine_mode"] == "intersect"
    assert settings["mask_style"] == "mask"
    assert settings["show_mask"] is True


# ----- gradients ---------------------------------------------------------------------


def test_linear_gradient_fades_from_start_to_end():
    gradient = mc.GradientMask("linear", start=(20.0, 50.0), end=(80.0, 50.0))
    mask = mc.gradient_mask(gradient, (100, 100), 1.0)
    # Full before the start line, nothing past the end line, the same down
    # each column, and fading steadily in between.
    assert mask[:, :20].min() == 1.0 and mask[:, 80:].max() == 0.0
    assert np.array_equal(mask[0], mask[99])
    assert np.all(np.diff(mask[0]) <= 0.0)
    assert mask[0, 50] == pytest.approx(0.5, abs=0.03)


def test_radial_gradient_keeps_a_solid_center_and_scales_with_the_preview():
    gradient = mc.GradientMask("radial", start=(100.0, 100.0), end=(180.0, 100.0), inner=0.5)
    mask = mc.gradient_mask(gradient, (200, 200), 1.0)
    distance = np.hypot(*np.mgrid[0:200, 0:200] + 0.5 - 100.0)
    assert mask[distance <= 39.0].min() == 1.0
    assert mask[distance >= 80.0].max() == 0.0
    assert 0.0 < mask[100, 160] < 1.0
    # Positions are in full-resolution pixels; at half size the gradient
    # covers the same part of the image.
    half = mc.gradient_mask(gradient, (100, 100), 0.5)
    np.testing.assert_allclose(half, mc.block_reduce(mask, 2, np.mean), atol=0.03)


def test_coincident_gradient_points_select_everything():
    gradient = mc.GradientMask("radial", start=(10.0, 10.0), end=(10.0, 10.0))
    assert mc.gradient_mask(gradient, (20, 30), 1.0).min() == 1.0


def test_the_gradient_fades_the_combined_mask():
    image = scene(120, 160)
    gradient = mc.GradientMask("linear", start=(0.0, 0.0), end=(160.0, 0.0))
    ramp = mc.gradient_mask(gradient, (120, 160), 1.0)
    # Alone, the gradient is the mask, and it has its own invert.
    np.testing.assert_allclose(
        mc.build_mask(image, mc.MaskSettings(gradient=gradient), 1.0), ramp, atol=1e-6
    )
    reversed_gradient = mc.GradientMask("linear", (0.0, 0.0), (160.0, 0.0), invert=True)
    np.testing.assert_allclose(
        mc.build_mask(image, mc.MaskSettings(gradient=reversed_gradient), 1.0),
        1.0 - ramp,
        atol=1e-6,
    )
    # With sources, it multiplies their mask after the blur and before the
    # strength, whichever way the sources combine.
    luminance_range = mc.LuminanceRange(0.15, 1.0, 0.05)
    for combine in ("intersect", "union"):
        sources = mc.MaskSettings(luminance=luminance_range, combine=combine, blur=3.0)
        faded = mc.MaskSettings(
            luminance=luminance_range, combine=combine, blur=3.0, gradient=gradient, strength=0.5
        )
        np.testing.assert_allclose(
            mc.build_mask(image, faded, 1.0),
            mc.build_mask(image, sources, 1.0) * ramp * 0.5,
            atol=1e-6,
        )


# ----- applied steps -----------------------------------------------------------------


def two_steps() -> tuple:
    """A brightening step through a luminance range, then a darkening step whose
    luminance range selects pixels only the first step made bright enough."""
    brighten = mc.Stage.create(
        {"k": ((0.0, 0.0), (0.3, 0.5), (1.0, 1.0))},
        mc.MaskSettings(luminance=mc.LuminanceRange(0.25, 1.0, 0.05)),
    )
    darken = mc.Stage.create(
        {"k": ((0.0, 0.0), (0.6, 0.45), (1.0, 1.0))},
        mc.MaskSettings(luminance=mc.LuminanceRange(0.45, 1.0, 0.0)),
    )
    return brighten, darken


def test_steps_apply_in_order_each_with_a_mask_of_the_image_before_it():
    base = scene(200, 300)
    brighten, darken = two_steps()
    after_first = mc.render(
        base, brighten.curve_dict(), mc.build_mask(base, brighten.mask, 1.0)
    )
    expected = mc.render(
        after_first, darken.curve_dict(), mc.build_mask(after_first, darken.mask, 1.0)
    )
    working = mc.replay_stages(base, (brighten, darken))
    np.testing.assert_array_equal(working, expected)
    np.testing.assert_array_equal(mc.apply_stage(after_first, darken, 1.0), expected)
    # The second step's mask depends on the first step's result.
    assert not np.array_equal(
        mc.build_mask(base, darken.mask, 1.0), mc.build_mask(after_first, darken.mask, 1.0)
    )
    assert mc.replay_stages(base, ()) is base


def test_sending_steps_returns_untouched_pixels_bit_identical():
    raw = to_uint16(scene(300, 400))
    base, scale = mc.normalize_image(raw)
    stages = two_steps()
    identity = {"k": mc.IDENTITY_POINTS}
    out = mc.process_full(raw, base, scale, identity, mc.MaskSettings(), stages)
    working = mc.replay_stages(base, stages)
    untouched = np.all(working == base, axis=2)
    assert untouched.any() and (~untouched).any()
    assert np.array_equal(out[untouched], raw[untouched])
    np.testing.assert_allclose(
        out[~untouched] / 65535.0, working[~untouched], atol=1.0 / 65535.0
    )
    # Curves still being edited apply after the steps.
    lifted = mc.process_full(raw, base, scale, {"k": LIFT}, mc.MaskSettings(), stages)
    expected = np.rint(mc.apply_curves(working, {"k": LIFT}) * 65535.0)
    assert np.abs(lifted.astype(np.float64) - expected).max() <= 1.0


def test_preview_step_cache_gives_the_same_images_when_trimmed(qapp, monkeypatch):
    base = scene(120, 180)
    stages = two_steps() + (
        mc.Stage.create({"s": LIFT}, mc.MaskSettings(strength=0.5)),
    )
    worker = mc.CurvesWorker()
    full = worker._preview_working(base, 1.0, stages)
    np.testing.assert_array_equal(full, mc.replay_stages(base, stages))
    # Undoing reuses the cached image after the earlier steps.
    cached = worker._step_images[1][1]
    assert worker._preview_working(base, 1.0, stages[:2]) is cached
    # With room for one image only, earlier ones are dropped and recomputed.
    monkeypatch.setattr(mc, "STEP_CACHE_BYTES", base.nbytes)
    worker = mc.CurvesWorker()
    np.testing.assert_array_equal(worker._preview_working(base, 1.0, stages), full)
    assert [image is None for _stage, image in worker._step_images] == [True, True, False]
    np.testing.assert_array_equal(
        worker._preview_working(base, 1.0, stages[:2]), mc.replay_stages(base, stages[:2])
    )


# ----- saving the mask ---------------------------------------------------------------


@pytest.mark.parametrize("channels", [1, 3])
def test_saved_mask_is_a_valid_fits_file_in_siril_row_order(tmp_path, channels):
    from astropy.io import fits

    rng = np.random.default_rng(5)
    mask = rng.random((7, 11), dtype=np.float32)
    mask[0, :] = 1.0  # the top row as displayed
    mask[3, 4] = 0.0
    path = tmp_path / "mask.fit"
    mc.save_mask_file(str(path), mask, channels)
    assert path.stat().st_size % 2880 == 0
    with fits.open(path) as hdus:
        hdus.verify("exception")
        header, data = hdus[0].header, hdus[0].data
        assert header["BITPIX"] == -32 and header["ROWORDER"] == "BOTTOM-UP"
        # One plane per channel, C×H×W as Siril reads it; 2-D for one channel.
        assert data.shape == ((7, 11) if channels == 1 else (channels, 7, 11))
        planes = data.reshape(channels, 7, 11)
        for plane in planes:
            # FITS rows run bottom-up, as Siril stores them.
            np.testing.assert_array_equal(plane, np.flipud(mask))
        # Loading it back as a mask file gives the same mask exactly.
        np.testing.assert_array_equal(mc.mask_from_image_data(data, (7, 11)), mask)


def test_a_color_mask_file_uses_luminance_unless_it_is_gray():
    rng = np.random.default_rng(8)
    color = rng.random((3, 6, 9), dtype=np.float32)
    np.testing.assert_allclose(
        mc.mask_from_image_data(color, (6, 9)),
        np.flipud(mc.luminance(np.moveaxis(color, 0, -1))),
        atol=1e-6,
    )
    gray = np.repeat(color[:1], 3, axis=0)
    np.testing.assert_array_equal(mc.mask_from_image_data(gray, (6, 9)), np.flipud(gray[0]))
