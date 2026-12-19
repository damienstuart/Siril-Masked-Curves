#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Damien Stuart
# Project and support: https://github.com/damienstuart/Siril-Masked-Curves
"""
Masked Curves for Siril 1.4.x
=============================

Applies tone curves to the image loaded in Siril through a mask, with a live
preview. Steps can be applied and undone in the window, and Send to Siril sends
them all as a single undoable step.

Features:
  * Curves for RGB/K, red, green, blue, lightness (CIE L*, which changes
    brightness without shifting color) and saturation. Curves pass smoothly
    through their points without overshooting them. Moving an end point
    inward clips the shadows or highlights.
  * The mask is built from any combination of five sources:
      - Luminance range: pixels within a brightness range, with a soft
        transition.
      - Color range: pixels near a hue and above a minimum saturation.
      - Mask file: any image Siril can open, such as a star mask.
      - Painted: areas drawn with a lasso or a resizable brush.
      - Gradient: a linear or radial gradient dragged on the preview.
    Each source can be inverted. Sources combine by intersection or union,
    and the combined mask can be inverted, grown or shrunk, blurred and
    scaled by a strength. Save mask writes the mask to a FITS file with the
    image's number of channels, as PixelMath needs, or with one channel.
  * The curve editor shows the current channel's histogram, with the pixels
    under the mask highlighted. Hovering over the preview marks the pixel's
    value on the curve and reads out its color and mask values;
    Shift-click adds a curve point at that value.
  * Preview with wheel zoom, panning and double-click to fit, and Space to
    compare with the original. Show mask (M) displays the mask as an overlay
    or on its own.
  * Apply bakes the curves, through the current mask, into the window's
    working image and resets the curves for the next step, which can use a
    different mask. Undo apply steps back. Send to Siril applies every step,
    and any curves still being edited, at full resolution as one undo step
    in Siril.
  * Pixels the curves leave unchanged, including every pixel outside the
    mask, are returned to Siril bit-identical.
  * Save settings stores the mask and preview settings, and the window opens
    with them next time.

Install: put this file in a folder listed under Preferences -> Scripts in Siril,
refresh the scripts list, then run it from the Scripts menu.

Version:  1.1.2
Author:   Damien Stuart
License:  GPL-3.0-or-later
Requires: Siril >= 1.4.0 with sirilpy (scipy and PyQt6 are installed on first run).

Copyright (C) 2026 Damien Stuart

This program is free software: you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version. It is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See the GNU General Public License (LICENSE) for details.
"""

from __future__ import annotations

import contextlib
import os
import sys
import textwrap
import threading
import traceback
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import sirilpy as s

s.ensure_installed("scipy", "PyQt6")

from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator
from PyQt6.QtCore import (
    QEvent,
    QPointF,
    QRect,
    QRectF,
    QSettings,
    Qt,
    QThread,
    QTimer,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QColor,
    QImage,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPalette,
    QPen,
    QPolygonF,
    QShortcut,
    QTransform,
)
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)


APP_TITLE = "Masked Curves"
APP_VERSION = "1.1.2"
APP_AUTHOR = "Damien Stuart"
# Name of each pass in Siril's undo history.
UNDO_LABEL = "Masked curves"

# Preview resolutions offered, as (label, longest side in pixels); 0 means
# full resolution.
PREVIEW_RESOLUTIONS = (
    ("Preview: 1200 px", 1200),
    ("Preview: 1600 px", 1600),
    ("Preview: 2400 px", 2400),
    ("Preview: 3200 px", 3200),
    ("Preview: Full resolution", 0),
)

# Curve channels offered, as (key, label). Mono images offer K only.
CHANNELS = (
    ("k", "RGB/K"),
    ("r", "Red"),
    ("g", "Green"),
    ("b", "Blue"),
    ("l", "Lightness (L*)"),
    ("s", "Saturation"),
)
CHANNEL_LABELS = dict(CHANNELS)
MONO_CHANNEL_LABEL = "K"
# Order the curves are applied in: the single-color channels first, then
# RGB/K, lightness and saturation.
CURVE_ORDER = ("r", "g", "b", "k", "l", "s")
CHANNEL_COLORS = {
    "k": (225, 225, 225),
    "r": (235, 85, 85),
    "g": (95, 205, 95),
    "b": (95, 145, 255),
    "l": (240, 235, 190),
    "s": (235, 175, 60),
}
IDENTITY_POINTS = ((0.0, 0.0), (1.0, 1.0))
# Curves are evaluated through a lookup table with one entry per 16-bit level.
CURVE_LUT_SIZE = 65536
# Neighboring curve points stay at least this far apart in input.
MIN_POINT_GAP = 0.01
MAX_CURVE_POINTS = 20

# How the mask sources combine, as (key, label).
COMBINE_MODES = (
    ("intersect", "Intersect: all sources"),
    ("union", "Union: any source"),
)
# How Show mask displays the mask, as (key, label).
MASK_STYLES = (
    ("overlay", "As overlay"),
    ("mask", "Mask only"),
)
BRUSH_SIZE_STEP = 1.25  # factor applied by the [ and ] shortcuts
HISTOGRAM_BINS = 256
# Rows per block when applying the curves at full resolution, which bounds
# the memory used for temporary values.
PROCESS_BLOCK_ROWS = 256
# Grow/shrink and blurring of large radii run on a reduced copy of the
# mask, so their cost doesn't grow with the radius. Above these radii, in
# pixels, the mask is reduced.
MORPH_MAX_RADIUS = 3.0
BLUR_MAX_SIGMA = 8.0
# An image whose median luminance is below this level is taken to be linear.
LINEAR_MEDIAN_LEVEL = 0.03
# Picking a hue averages the color over a square this many pixels from the
# clicked pixel in each direction.
HUE_PICK_RADIUS = 2
# Gradient shapes offered, as (key, label).
GRADIENT_SHAPES = (
    ("radial", "Radial"),
    ("linear", "Linear"),
)
# Largest mask blur (Gaussian standard deviation), in full-resolution pixels.
BLUR_MAX = 1000.0
# Preview images after each applied step are kept up to this many bytes in
# total, so stepping back is instant; the latest is always kept.
STEP_CACHE_BYTES = 512 * 1024 * 1024
# File types Save mask offers for a color image. Three identical channels
# match the image, which PixelMath requires of every image it loads; one
# channel suits other uses. A mono image's mask always has one channel.
MASK_SAVE_FILTERS = {
    "image": "FITS, 3 channels like the image, for PixelMath (*.fit *.fits *.fts)",
    "single": "FITS, 1 channel (*.fit *.fits *.fts)",
}
FITS_EXTENSIONS = (".fit", ".fits", ".fts")
# Settings key remembering the file type last chosen in Save mask.
MASK_FORMAT_SETTING = "save_mask_format"
FITS_BLOCK = 2880  # FITS files are written in blocks of this many bytes
MASK_FILE_FILTER = (
    "Images (*.fit *.fits *.fts *.fit.fz *.fits.fz *.fts.fz *.tif *.tiff "
    "*.png *.jpg *.jpeg *.xisf *.pnm *.pgm *.ppm *.bmp);;All files (*)"
)

# Control values on first run and for Reset to defaults. The keys are also
# the names the settings are saved under. Luminance values are in Siril's
# 0..1 range, hues and hue widths in degrees, grow and blur in
# full-resolution pixels, and strength and the gradient's solid center in
# percent.
DEFAULT_SETTINGS = {
    "preview_resolution": 1600,
    "show_mask": False,
    "mask_style": "overlay",
    "luminance_low": 0.5,
    "luminance_high": 1.0,
    "luminance_transition": 0.1,
    "hue": 0.0,
    "hue_width": 60.0,
    "hue_transition": 30.0,
    "min_saturation": 0.1,
    "brush_size": 120.0,
    "gradient_shape": "radial",
    "gradient_inner": 0.0,
    "combine_mode": "intersect",
    "grow": 0.0,
    "blur": 0.0,
    "strength": 100.0,
}
# The saved settings are kept in an INI file in the user's configuration
# folder: ~/.config/MaskedCurves/settings.ini on macOS and Linux,
# %APPDATA%\MaskedCurves\settings.ini on Windows.
SETTINGS_ORGANIZATION = "MaskedCurves"
SETTINGS_APPLICATION = "settings"


# ----- image data ------------------------------------------------------------------


@dataclass
class ImageScale:
    """How the image's own pixel values map to the 0..1 working range."""

    white: float
    original_dtype: np.dtype
    input_clipped: bool = False


def canonical_hwc(data: np.ndarray) -> tuple[np.ndarray, str]:
    """Return the image in rows × columns × channels form and its original layout."""
    arr = np.asarray(data)
    if arr.ndim == 2:
        return arr[..., None], "HW"
    if arr.ndim != 3:
        raise ValueError(f"Unsupported image shape: {arr.shape}")
    # sirilpy hands over color images as channels × rows × columns.
    if arr.shape[0] in (1, 3):
        return np.moveaxis(arr, 0, -1), "CHW"
    if arr.shape[-1] in (1, 3):
        return arr, "HWC"
    raise ValueError(f"Cannot determine the channel axis of image shape {arr.shape}")


def restore_layout(data_hwc: np.ndarray, layout: str) -> np.ndarray:
    if layout == "HW":
        return data_hwc[..., 0]
    if layout == "CHW":
        return np.moveaxis(data_hwc, -1, 0)
    return data_hwc


def normalize_image(data_hwc: np.ndarray) -> tuple[np.ndarray, ImageScale]:
    """
    Convert linearly to float32 in Siril's 0..1 working range: 16-bit images
    are divided by 65535 and float images are used as they are. Float values
    outside 0..1 are clipped for processing only; compose_output returns
    pixels the curves don't change exactly as they were.
    """
    arr = data_hwc.astype(np.float32, copy=False)
    dtype = data_hwc.dtype
    finite = np.isfinite(arr)
    if not finite.any():
        raise ValueError("The loaded image contains no finite pixels.")
    input_clipped = False
    if np.issubdtype(dtype, np.integer):
        white = float(np.iinfo(dtype).max)
    else:
        white = 1.0
        finite_values = arr[finite]
        input_clipped = bool(
            float(finite_values.min()) < 0.0 or float(finite_values.max()) > 1.0
        )
    norm = np.nan_to_num(arr / white, nan=0.0, posinf=1.0, neginf=0.0)
    norm = np.clip(norm, 0.0, 1.0)
    return norm.astype(np.float32), ImageScale(white, dtype, input_clipped)


def compose_output(
    raw: np.ndarray, base: np.ndarray, result: np.ndarray, scale: ImageScale
) -> np.ndarray:
    """
    The result in the image's own data type. Pixel values the curves did not
    change (``result == base``) are taken from ``raw`` bit-identical,
    including float values outside 0..1.
    """
    changed = result != base
    if np.issubdtype(scale.original_dtype, np.integer):
        info = np.iinfo(scale.original_dtype)
        converted = np.clip(np.rint(result * scale.white), info.min, info.max)
    else:
        converted = result * scale.white
    return np.where(changed, converted.astype(scale.original_dtype), raw)


def block_reduce(arr: np.ndarray, factor: int, reducer) -> np.ndarray:
    """
    Reduce ``arr`` by ``factor`` in rows and columns, combining each
    factor × factor block with ``reducer`` (np.mean, np.max, ...). Edge rows
    and columns are repeated to fill the last blocks.
    """
    height, width = arr.shape[:2]
    pad_rows, pad_columns = -height % factor, -width % factor
    if pad_rows or pad_columns:
        padding = [(0, pad_rows), (0, pad_columns)] + [(0, 0)] * (arr.ndim - 2)
        arr = np.pad(arr, padding, mode="edge")
    height, width = arr.shape[:2]
    blocks = arr.reshape(
        height // factor, factor, width // factor, factor, *arr.shape[2:]
    )
    return reducer(blocks, axis=(1, 3)).astype(np.float32)


def fit_shape(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Crop ``arr`` to ``shape`` rows × columns, repeating edges if it is short."""
    arr = arr[: shape[0], : shape[1]]
    pad_rows, pad_columns = shape[0] - arr.shape[0], shape[1] - arr.shape[1]
    if pad_rows or pad_columns:
        padding = [(0, pad_rows), (0, pad_columns)] + [(0, 0)] * (arr.ndim - 2)
        arr = np.pad(arr, padding, mode="edge")
    return arr


def resample(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """
    ``arr`` (rows × columns, optionally × channels) resized to ``shape``
    rows × columns. Reductions by two or more are area-averaged by the whole
    factor first, so small stars keep their brightness, then resized
    bilinearly to the exact size.
    """
    height, width = arr.shape[:2]
    if (height, width) == tuple(shape):
        return arr
    factor = min(height // shape[0], width // shape[1])
    if factor >= 2:
        arr = block_reduce(arr, factor, np.mean)
        height, width = arr.shape[:2]
    zoom = (shape[0] / height, shape[1] / width) + (1.0,) * (arr.ndim - 2)
    out = ndi.zoom(arr, zoom, order=1, grid_mode=True, mode="nearest")
    return np.ascontiguousarray(fit_shape(out, shape), dtype=np.float32)


def preview_shape(shape: tuple[int, int], max_side: int) -> tuple[int, int]:
    """Rows and columns of a preview whose longest side is at most ``max_side``."""
    height, width = shape
    scale = min(1.0, max_side / max(height, width))
    return max(1, int(round(height * scale))), max(1, int(round(width * scale)))


# ----- color ---------------------------------------------------------------------

# Rec. 709 weights, applied to the pixel values as they are.
LUMA_WEIGHTS = (0.2126, 0.7152, 0.0722)
# sRGB primaries with the D65 white point.
RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float32,
)
XYZ_TO_RGB = np.linalg.inv(RGB_TO_XYZ.astype(np.float64)).astype(np.float32)
D65_WHITE = RGB_TO_XYZ.sum(axis=1)
LAB_DELTA = 6.0 / 29.0


def luminance(rgb: np.ndarray) -> np.ndarray:
    """Rec. 709 luminance of the pixel values; a mono image's own values."""
    if rgb.shape[2] == 1:
        return rgb[..., 0]
    red, green, blue = LUMA_WEIGHTS
    return (red * rgb[..., 0] + green * rgb[..., 1] + blue * rgb[..., 2]).astype(
        np.float32
    )


def srgb_to_linear(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return np.where(
        values <= 0.04045,
        values / 12.92,
        np.power((np.maximum(values, 0.04045) + 0.055) / 1.055, 2.4),
    ).astype(np.float32)


def linear_to_srgb(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return np.where(
        values <= 0.0031308,
        values * 12.92,
        1.055 * np.power(np.maximum(values, 0.0031308), 1.0 / 2.4) - 0.055,
    ).astype(np.float32)


def lab_f(t: np.ndarray) -> np.ndarray:
    """The CIE L*a*b* companding function."""
    return np.where(
        t > LAB_DELTA**3,
        np.cbrt(np.maximum(t, LAB_DELTA**3)),
        t / (3.0 * LAB_DELTA**2) + 4.0 / 29.0,
    ).astype(np.float32)


def lab_f_inverse(u: np.ndarray) -> np.ndarray:
    return np.where(
        u > LAB_DELTA, u * u * u, 3.0 * LAB_DELTA**2 * (u - 4.0 / 29.0)
    ).astype(np.float32)


def lightness(rgb: np.ndarray) -> np.ndarray:
    """
    CIE L* scaled to 0..1, taking the pixel values as sRGB-encoded display
    values. A mono image's L* is that of the gray with its value.
    """
    if rgb.shape[2] == 1:
        y = srgb_to_linear(rgb[..., 0])
    else:
        y = srgb_to_linear(rgb) @ RGB_TO_XYZ[1]
    return ((116.0 * lab_f(y) - 16.0) / 100.0).astype(np.float32)


def value_saturation(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """HSV value (the largest channel) and saturation of each pixel."""
    value = rgb.max(axis=2)
    spread = value - rgb.min(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        saturation = np.where(value > 0.0, spread / value, 0.0)
    return value, saturation.astype(np.float32)


def hue_degrees(rgb: np.ndarray) -> np.ndarray:
    """HSV hue of each pixel in degrees, 0..360 (red 0, green 120, blue 240)."""
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    high = rgb.max(axis=2)
    spread = high - rgb.min(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        safe = np.where(spread > 0.0, spread, 1.0)
        hue = np.where(
            high == red,
            np.mod((green - blue) / safe, 6.0),
            np.where(high == green, (blue - red) / safe + 2.0, (red - green) / safe + 4.0),
        )
    return np.where(spread > 0.0, hue * 60.0, 0.0).astype(np.float32)


# ----- curves --------------------------------------------------------------------


def is_identity_curve(points) -> bool:
    """Whether the curve leaves every value unchanged."""
    return (
        tuple(points[0]) == (0.0, 0.0)
        and tuple(points[-1]) == (1.0, 1.0)
        and all(x == y for x, y in points)
    )


def evaluate_curve(points, x: np.ndarray) -> np.ndarray:
    """
    The curve through ``points`` at the inputs ``x`` (an array), within 0..1.

    Between the end points the curve is a monotone cubic (PCHIP) spline: it
    passes smoothly through every point and never overshoots between them.
    Beyond the end points it is flat, so moving an end point inward clips
    the shadows or highlights.
    """
    xs = np.array([point[0] for point in points], dtype=np.float64)
    ys = np.array([point[1] for point in points], dtype=np.float64)
    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    y = np.interp(x, xs, ys)
    if len(points) > 2:
        inside = (x >= xs[0]) & (x <= xs[-1])
        y[inside] = PchipInterpolator(xs, ys)(x[inside])
    return np.clip(y, 0.0, 1.0)


@lru_cache(maxsize=64)
def curve_lut(points: tuple) -> np.ndarray:
    """The curve sampled at CURVE_LUT_SIZE evenly spaced inputs, as float32."""
    lut = evaluate_curve(points, np.linspace(0.0, 1.0, CURVE_LUT_SIZE)).astype(
        np.float32
    )
    lut.setflags(write=False)
    return lut


def apply_lut(values: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Look up 0..1 values in ``lut``, interpolating linearly between entries."""
    last = lut.size - 1
    position = np.clip(values, 0.0, 1.0).astype(np.float32) * np.float32(last)
    index = np.minimum(position.astype(np.int32), last - 1)
    fraction = position - index.astype(np.float32)
    low = lut[index]
    return low + (lut[index + 1] - low) * fraction


def apply_lightness_curve(rgb: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """
    Apply a curve to each pixel's CIE L*, keeping its a* and b* (hue and
    chroma). Colors pushed outside the RGB range are clipped.
    """
    xyz = srgb_to_linear(rgb) @ RGB_TO_XYZ.T
    f = lab_f(xyz / D65_WHITE)
    current = (116.0 * f[..., 1] - 16.0) / 100.0
    target_f_y = (apply_lut(current, lut) * 100.0 + 16.0) / 116.0
    # With a* and b* fixed, f(X) and f(Z) move by the same amount as f(Y).
    f += (target_f_y - f[..., 1])[..., None]
    linear = (lab_f_inverse(f) * D65_WHITE) @ XYZ_TO_RGB.T
    return np.clip(linear_to_srgb(linear), 0.0, 1.0)


def apply_saturation_curve(rgb: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """
    Apply a curve to each pixel's HSV saturation, keeping its hue and value
    (largest channel). Gray pixels have no hue and are left unchanged.
    """
    value, saturation = value_saturation(rgb)
    target = apply_lut(saturation, lut)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(saturation > 0.0, target / saturation, 1.0).astype(np.float32)
    value = value[..., None]
    return np.clip(value - (value - rgb) * ratio[..., None], 0.0, 1.0)


def apply_curves(rgb: np.ndarray, curves: dict) -> np.ndarray:
    """
    Apply every curve that changes something, in CURVE_ORDER. Returns
    ``rgb`` itself when no curve changes anything. Mono images use the K
    curve only.
    """
    color = rgb.shape[2] == 3
    out = rgb
    for key in CURVE_ORDER:
        points = curves.get(key)
        if points is None or is_identity_curve(points):
            continue
        if key != "k" and not color:
            continue
        lut = curve_lut(tuple(tuple(point) for point in points))
        if key in ("r", "g", "b"):
            if out is rgb:
                out = rgb.copy()
            channel = "rgb".index(key)
            out[..., channel] = apply_lut(out[..., channel], lut)
        elif key == "k":
            out = apply_lut(out, lut)
        elif key == "l":
            out = apply_lightness_curve(out, lut)
        else:
            out = apply_saturation_curve(out, lut)
    return out


def active_channels(curves: dict, color: bool) -> list[str]:
    """Keys of the curves that change something, in CURVE_ORDER."""
    offered = CURVE_ORDER if color else ("k",)
    return [
        key
        for key in offered
        if key in curves and not is_identity_curve(curves[key])
    ]


# ----- masks ---------------------------------------------------------------------


@dataclass(frozen=True)
class MaskStroke:
    """One painted-mask edit, stored in full-resolution pixel coordinates."""

    kind: str  # "lasso" (filled polygon) or "brush" (round-capped polyline)
    points: tuple[tuple[float, float], ...]
    erase: bool = False
    diameter: float = 0.0  # brush diameter in full-resolution pixels


@dataclass(frozen=True)
class LuminanceRange:
    low: float
    high: float
    transition: float
    invert: bool = False


@dataclass(frozen=True)
class ColorRange:
    hue: float  # degrees
    width: float  # degrees, the full width of the selected hues
    transition: float  # degrees
    min_saturation: float
    invert: bool = False


@dataclass(frozen=True)
class PaintedMask:
    strokes: tuple[MaskStroke, ...]
    invert: bool = False


@dataclass(frozen=True)
class GradientMask:
    """
    A gradient between two points in full-resolution pixel coordinates.

    Linear: fully selected at ``start``, fading to nothing at ``end``, in
    bands perpendicular to the line between them. Radial: centered on
    ``start`` with its edge at ``end``; fully selected within ``inner`` (a
    fraction of the radius), fading to nothing at the edge.
    """

    shape: str  # "linear" or "radial"
    start: tuple[float, float]
    end: tuple[float, float]
    inner: float = 0.0
    invert: bool = False


@dataclass(frozen=True, eq=False)
class FileMask:
    """A mask loaded from a file: full resolution, top-down rows, 0..1."""

    data: np.ndarray
    name: str


@dataclass(frozen=True)
class MaskSettings:
    """
    Everything the mask is built from. A source that is None is not used.
    Sizes are in full-resolution pixels; ``strength`` is 0..1.
    """

    luminance: LuminanceRange | None = None
    color: ColorRange | None = None
    painted: PaintedMask | None = None
    gradient: GradientMask | None = None
    # The loaded mask and whether it is inverted.
    file: tuple[FileMask, bool] | None = None
    combine: str = "intersect"
    invert: bool = False
    grow: float = 0.0
    blur: float = 0.0
    strength: float = 1.0

    def sources(self) -> list[str]:
        """Names of the sources in use, for messages."""
        names = []
        if self.luminance is not None:
            names.append("luminance range")
        if self.color is not None:
            names.append("color range")
        if self.file is not None:
            names.append(f"file {self.file[0].name}")
        if self.painted is not None:
            names.append("painted")
        if self.gradient is not None:
            names.append(f"{self.gradient.shape} gradient")
        return names


def smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def soft_range(values: np.ndarray, low: float, high: float, transition: float) -> np.ndarray:
    """
    Weight 1 for values within [low, high], falling smoothly to 0 at
    ``transition`` beyond either end. Transition 0 gives a hard-edged range.
    """
    if transition <= 0.0:
        return ((values >= low) & (values <= high)).astype(np.float32)
    below = smoothstep((values - (low - transition)) / transition)
    above = smoothstep(((high + transition) - values) / transition)
    return np.minimum(below, above)


def luminance_range_mask(rgb: np.ndarray, source: LuminanceRange) -> np.ndarray:
    low, high = sorted((source.low, source.high))
    return soft_range(luminance(rgb), low, high, source.transition)


def color_range_mask(rgb: np.ndarray, source: ColorRange) -> np.ndarray:
    """
    Pixels whose hue is within half the width of the chosen hue, falling
    smoothly to 0 over the transition. Pixels less saturated than the
    minimum saturation are selected partially, gray pixels not at all.
    """
    distance = np.abs(np.mod(hue_degrees(rgb) - source.hue + 180.0, 360.0) - 180.0)
    weight = soft_range(distance, -1.0, source.width / 2.0, source.transition)
    if source.min_saturation > 0.0:
        _value, saturation = value_saturation(rgb)
        weight = weight * smoothstep(saturation / source.min_saturation)
    return weight


def rasterize_mask(
    strokes: tuple[MaskStroke, ...],
    shape: tuple[int, int],
    scale: float,
) -> np.ndarray:
    """
    Replay mask strokes in order at the requested resolution and return the
    painted area (1.0 = painted).

    Strokes are stored in full-resolution coordinates and re-rendered on
    demand, which avoids the drift of resampling a bitmap mask and gives an
    exact mask at full resolution.
    """
    height, width = shape
    if not strokes:
        return np.zeros(shape, dtype=np.float32)
    image = QImage(width, height, QImage.Format.Format_Grayscale8)
    image.fill(0)
    painter = QPainter(image)
    for stroke in strokes:
        value = QColor(0, 0, 0) if stroke.erase else QColor(255, 255, 255)
        points = [QPointF(x * scale, y * scale) for x, y in stroke.points]
        if not points:
            continue
        if stroke.kind == "lasso":
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(value)
            painter.drawPolygon(QPolygonF(points))
            continue
        brush_width = max(stroke.diameter * scale, 1.0)
        if len(points) == 1:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(value)
            painter.drawEllipse(points[0], brush_width / 2.0, brush_width / 2.0)
        else:
            painter.setPen(
                QPen(
                    value,
                    brush_width,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
            )
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolyline(QPolygonF(points))
    painter.end()

    ptr = image.bits()
    ptr.setsize(image.sizeInBytes())
    raster = np.frombuffer(ptr, dtype=np.uint8).reshape(
        height, image.bytesPerLine()
    )[:, :width]
    return (raster > 127).astype(np.float32)


def gradient_mask(
    source: GradientMask, shape: tuple[int, int], scale: float
) -> np.ndarray:
    """
    The gradient at the requested resolution, sampled at pixel centers.
    Transitions follow a smoothstep, so the gradient has no visible edge
    where it starts or ends. A gradient whose points coincide selects
    everything.
    """
    height, width = shape
    x0, y0 = source.start[0] * scale, source.start[1] * scale
    x1, y1 = source.end[0] * scale, source.end[1] * scale
    ys = (np.arange(height, dtype=np.float32) + 0.5)[:, None]
    xs = (np.arange(width, dtype=np.float32) + 0.5)[None, :]
    dx, dy = x1 - x0, y1 - y0
    length = float(np.hypot(dx, dy))
    if length < 1e-6:
        return np.ones(shape, dtype=np.float32)
    if source.shape == "linear":
        # 0 at the start point, 1 at the end point, along the line between them.
        position = ((xs - x0) * dx + (ys - y0) * dy) / (length * length)
        return (1.0 - smoothstep(position)).astype(np.float32)
    inner = float(np.clip(source.inner, 0.0, 0.99))
    distance = np.hypot(xs - x0, ys - y0) / length
    return (1.0 - smoothstep((distance - inner) / (1.0 - inner))).astype(np.float32)


def disk_footprint(radius: float) -> np.ndarray:
    extent = int(np.floor(radius))
    yy, xx = np.mgrid[-extent : extent + 1, -extent : extent + 1]
    return (xx * xx + yy * yy) <= radius * radius


def dilate_mask(mask: np.ndarray, radius: float) -> np.ndarray:
    """
    Grey dilation with a disk of ``radius`` pixels. Radii above
    MORPH_MAX_RADIUS are dilated on a copy reduced by block maximum, so the
    cost doesn't grow with the radius; the full-resolution detail is kept by
    taking the maximum with the original.
    """
    if radius < 1.0:
        return mask
    factor = max(1, int(np.ceil(radius / MORPH_MAX_RADIUS)))
    if factor == 1:
        return ndi.maximum_filter(mask, footprint=disk_footprint(radius), mode="nearest")
    small = block_reduce(mask, factor, np.max)
    grown = ndi.maximum_filter(
        small, footprint=disk_footprint(radius / factor), mode="nearest"
    )
    grown = ndi.zoom(grown, factor, order=1, grid_mode=True, mode="nearest")
    return np.maximum(fit_shape(grown, mask.shape), mask)


def grow_shrink(mask: np.ndarray, amount: float) -> np.ndarray:
    """Grow the mask by ``amount`` pixels, or shrink it when negative."""
    if amount > 0.0:
        return dilate_mask(mask, amount)
    if amount < 0.0:
        return 1.0 - dilate_mask(1.0 - mask, -amount)
    return mask


def gaussian_blur(mask: np.ndarray, sigma: float) -> np.ndarray:
    """
    Gaussian blur with standard deviation ``sigma`` pixels. Large sigmas are
    blurred on a copy reduced by block mean and enlarged again, which is
    indistinguishable at those sizes and much faster.
    """
    if sigma < 0.3:
        return mask
    factor = max(1, int(np.ceil(sigma / BLUR_MAX_SIGMA)))
    if factor == 1:
        return ndi.gaussian_filter(mask, sigma, mode="nearest")
    small = ndi.gaussian_filter(
        block_reduce(mask, factor, np.mean), sigma / factor, mode="nearest"
    )
    blurred = ndi.zoom(small, factor, order=1, grid_mode=True, mode="nearest")
    return fit_shape(blurred, mask.shape)


def invert_if(mask: np.ndarray, invert: bool) -> np.ndarray:
    return 1.0 - mask if invert else mask


def build_mask(rgb: np.ndarray, settings: MaskSettings, scale: float) -> np.ndarray | None:
    """
    The mask for ``rgb`` (0 = curves have no effect, 1 = full effect), or
    None when the curves apply everywhere at full strength.

    The sources are computed from ``rgb``, each inverted if asked, and
    combined: intersection multiplies them, union takes their maximum.
    With no source the whole image is selected. The combined mask is then
    inverted, grown or shrunk, blurred, multiplied by the gradient and
    scaled by the strength, in that order. The gradient fades the mask; with
    no source it is the mask. ``scale`` converts full-resolution pixel sizes and positions to
    ``rgb``'s resolution.
    """
    shape = rgb.shape[:2]
    sources: list[np.ndarray] = []
    if settings.luminance is not None:
        sources.append(
            invert_if(luminance_range_mask(rgb, settings.luminance), settings.luminance.invert)
        )
    if settings.color is not None and rgb.shape[2] == 3:
        sources.append(invert_if(color_range_mask(rgb, settings.color), settings.color.invert))
    if settings.painted is not None:
        painted = rasterize_mask(settings.painted.strokes, shape, scale)
        sources.append(invert_if(painted, settings.painted.invert))
    if settings.file is not None:
        file_mask, invert = settings.file
        sources.append(invert_if(resample(file_mask.data, shape), invert))

    mask = None
    for source in sources:
        if mask is None:
            mask = source
        elif settings.combine == "union":
            mask = np.maximum(mask, source)
        else:
            mask = mask * source
    if settings.invert:
        mask = np.zeros(shape, dtype=np.float32) if mask is None else 1.0 - mask
    if mask is not None:
        mask = grow_shrink(mask, settings.grow * scale)
        mask = gaussian_blur(mask, settings.blur * scale)
    if settings.gradient is not None:
        gradient = invert_if(
            gradient_mask(settings.gradient, shape, scale), settings.gradient.invert
        )
        mask = gradient if mask is None else mask * gradient
    if settings.strength < 1.0:
        strength = max(0.0, float(settings.strength))
        mask = (
            np.full(shape, strength, dtype=np.float32) if mask is None else mask * strength
        )
    if mask is None:
        return None
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def is_gray(rgb: np.ndarray) -> bool:
    """True for a color image whose three planes are identical."""
    return (
        rgb.shape[2] == 3
        and np.array_equal(rgb[..., 0], rgb[..., 1])
        and np.array_equal(rgb[..., 0], rgb[..., 2])
    )


def mask_from_image_data(data: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """
    A mask from image data as sirilpy hands it over (bottom-up rows): top-down,
    0..1, luminance for color images, at ``shape`` rows × columns. An image
    of another size is resized when its aspect ratio matches, as for a
    binned or drizzled copy of the same frame.
    """
    hwc, _layout = canonical_hwc(np.asarray(data))
    norm, _scale = normalize_image(np.flipud(hwc))
    if is_gray(norm):
        # A gray image, such as a color mask written by Save mask, is its own
        # luminance; taking one plane keeps its values exact.
        mask = norm[..., 0]
    else:
        mask = luminance(norm)
    if mask.shape != tuple(shape):
        image_ratio = shape[1] / shape[0]
        mask_ratio = mask.shape[1] / mask.shape[0]
        if abs(mask_ratio / image_ratio - 1.0) > 0.01:
            raise ValueError(
                f"The mask image is {mask.shape[1]}×{mask.shape[0]} pixels and the "
                f"image is {shape[1]}×{shape[0]}. Use a mask of the same frame "
                "and crop."
            )
        mask = resample(mask, shape)
    return np.ascontiguousarray(mask, dtype=np.float32)


# ----- processing ------------------------------------------------------------------


def render(base: np.ndarray, curves: dict, mask: np.ndarray | None) -> np.ndarray:
    """
    The curves applied to ``base`` through ``mask``:
    ``base + mask * (curved - base)``. Where the mask is 0 or the curves
    change nothing, the result equals ``base`` exactly.
    """
    curved = apply_curves(base, curves)
    if curved is base or mask is None:
        return curved
    return base + mask[..., None] * (curved - base)


@dataclass(frozen=True)
class Stage:
    """An applied step: curves, as (channel, points) pairs, and the mask they apply through."""

    curves: tuple
    mask: MaskSettings

    @classmethod
    def create(cls, curves: dict, mask: MaskSettings) -> Stage:
        return cls(tuple((key, tuple(points)) for key, points in curves.items()), mask)

    def curve_dict(self) -> dict:
        return dict(self.curves)


def apply_stage(image: np.ndarray, stage: Stage, scale: float) -> np.ndarray:
    """
    One applied step on ``image``, whose resolution is ``scale`` times full
    resolution. The step's mask is built from ``image`` itself, the image as
    the earlier steps left it.
    """
    return render(image, stage.curve_dict(), build_mask(image, stage.mask, scale))


def replay_stages(base: np.ndarray, stages, progress=None) -> np.ndarray:
    """
    The full-resolution working image: ``base`` with every step applied in
    order, in float32. Returns ``base`` itself when there are no steps.
    ``progress`` is called with the fraction done.
    """
    if not stages:
        return base
    working = base.copy()
    rows = working.shape[0]
    for index, stage in enumerate(stages):
        mask = build_mask(working, stage.mask, 1.0)
        curves = stage.curve_dict()
        # Each block depends only on its own pixels and the mask built
        # beforehand, so the blocks can be updated in place.
        for start in range(0, rows, PROCESS_BLOCK_ROWS):
            block = slice(start, start + PROCESS_BLOCK_ROWS)
            working[block] = render(
                working[block], curves, None if mask is None else mask[block]
            )
        if progress is not None:
            progress((index + 1) / len(stages))
    return working


def finish_full(
    raw: np.ndarray,
    base: np.ndarray,
    working: np.ndarray,
    scale: ImageScale,
    curves: dict,
    settings: MaskSettings,
) -> np.ndarray:
    """
    The result to send to Siril: ``curves`` applied through the mask to the
    working image, converted to the image's own data type, top-down rows.
    Pixels equal to ``base``, the original, are returned from ``raw``
    bit-identical.
    """
    mask = (
        build_mask(working, settings, 1.0)
        if active_channels(curves, working.shape[2] == 3)
        else None
    )
    out = np.empty(raw.shape, dtype=scale.original_dtype)
    for start in range(0, working.shape[0], PROCESS_BLOCK_ROWS):
        block = slice(start, start + PROCESS_BLOCK_ROWS)
        result = render(working[block], curves, None if mask is None else mask[block])
        out[block] = compose_output(raw[block], base[block], result, scale)
    return out


def process_full(
    raw: np.ndarray,
    base: np.ndarray,
    scale: ImageScale,
    curves: dict,
    settings: MaskSettings,
    stages=(),
) -> np.ndarray:
    """
    The full-resolution result in the image's own data type, top-down rows:
    the applied ``stages`` in order, then ``curves`` through ``settings``.
    """
    working = replay_stages(base, stages)
    return finish_full(raw, base, working, scale, curves, settings)


def full_mask(working: np.ndarray, settings: MaskSettings) -> np.ndarray:
    """The full-resolution mask of ``settings`` on the working image, always an array."""
    mask = build_mask(working, settings, 1.0)
    if mask is None:
        return np.ones(working.shape[:2], dtype=np.float32)
    return mask


def fits_card(keyword: str, value, comment: str = "") -> str:
    """One 80-character FITS header card in the fixed format."""
    if isinstance(value, bool):
        text = f"{'T' if value else 'F':>20}"
    elif isinstance(value, (int, float)):
        text = f"{value:>20}"
    else:
        text = f"'{value:<8}'".ljust(20)
    card = f"{keyword:<8}= {text}"
    if comment:
        card += f" / {comment}"
    return card[:80].ljust(80)


def save_mask_file(path: str, mask: np.ndarray, channels: int = 1) -> None:
    """
    Write a top-down mask to a 32-bit float FITS file with ``channels``
    identical planes. Giving it the image's channel count lets PixelMath load
    it next to the image, since PixelMath accepts only images that match in
    width, height and number of channels. Rows are stored bottom-up, the FITS
    convention Siril uses, so the mask lines up with the image in Siril.
    """
    height, width = mask.shape
    plane = np.ascontiguousarray(np.flipud(mask), dtype=">f4").tobytes()
    axis_cards = [
        fits_card("NAXIS", 2 if channels == 1 else 3),
        fits_card("NAXIS1", width),
        fits_card("NAXIS2", height),
    ]
    if channels > 1:
        axis_cards.append(fits_card("NAXIS3", channels))
    cards = [
        fits_card("SIMPLE", True, "conforms to FITS standard"),
        fits_card("BITPIX", -32, "32-bit floating point"),
        *axis_cards,
        fits_card("ROWORDER", "BOTTOM-UP", "order of the rows"),
        fits_card("CREATOR", f"{APP_TITLE} {APP_VERSION}"),
        "END".ljust(80),
    ]
    header = "".join(cards).encode("ascii")
    with open(path, "wb") as handle:
        handle.write(header + b" " * (-len(header) % FITS_BLOCK))
        # Writing the one plane once per channel avoids building a copy of
        # the whole multi-channel image in memory.
        for _channel in range(channels):
            handle.write(plane)
        handle.write(b"\0" * (-(len(plane) * channels) % FITS_BLOCK))


def channel_values(rgb: np.ndarray, key: str) -> np.ndarray:
    """The values a channel's curve works on; RGB/K pools all three colors."""
    if rgb.shape[2] == 1:
        return rgb[..., 0]
    if key == "k":
        return rgb
    if key in ("r", "g", "b"):
        return rgb[..., "rgb".index(key)]
    if key == "l":
        return lightness(rgb)
    return value_saturation(rgb)[1]


def channel_histogram(
    rgb: np.ndarray, key: str, mask: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Histogram of a channel's values over HISTOGRAM_BINS bins, and the same
    histogram with each pixel weighted by the mask (None without a mask).
    """
    values = channel_values(rgb, key)
    bins = np.minimum(
        (np.clip(values, 0.0, 1.0) * HISTOGRAM_BINS).astype(np.int32), HISTOGRAM_BINS - 1
    )
    counts = np.bincount(bins.ravel(), minlength=HISTOGRAM_BINS).astype(np.float64)
    if mask is None:
        return counts, None
    weights = mask if values.ndim == 2 else np.broadcast_to(mask[..., None], values.shape)
    masked = np.bincount(bins.ravel(), weights=weights.ravel(), minlength=HISTOGRAM_BINS)
    return counts, masked


def looks_linear(rgb: np.ndarray) -> bool:
    """Whether the image's median luminance is low enough to be linear data."""
    return float(np.median(luminance(rgb))) < LINEAR_MEDIAN_LEVEL


# ----- settings --------------------------------------------------------------------


def settings_store() -> QSettings:
    """The INI file holding the saved settings."""
    return QSettings(
        QSettings.Format.IniFormat,
        QSettings.Scope.UserScope,
        SETTINGS_ORGANIZATION,
        SETTINGS_APPLICATION,
    )


def load_settings(store: QSettings) -> dict:
    """
    Saved settings merged over DEFAULT_SETTINGS. A missing or unreadable
    value, or a choice that is not offered, uses its default. Numeric values
    are kept as saved; the controls clamp them to their ranges.
    """
    settings = dict(DEFAULT_SETTINGS)
    for key, default in DEFAULT_SETTINGS.items():
        if not store.contains(key):
            continue
        raw = store.value(key)
        try:
            if isinstance(default, bool):
                value = str(raw).strip().lower() in ("true", "1", "yes")
            elif isinstance(default, int):
                value = int(raw)
            elif isinstance(default, float):
                value = float(raw)
                if not np.isfinite(value):
                    continue
            else:
                value = str(raw)
        except (TypeError, ValueError):
            continue
        settings[key] = value
    choices = {
        "preview_resolution": tuple(side for _label, side in PREVIEW_RESOLUTIONS),
        "mask_style": tuple(key for key, _label in MASK_STYLES),
        "combine_mode": tuple(key for key, _label in COMBINE_MODES),
        "gradient_shape": tuple(key for key, _label in GRADIENT_SHAPES),
    }
    for key, allowed in choices.items():
        if settings[key] not in allowed:
            settings[key] = DEFAULT_SETTINGS[key]
    return settings


def save_settings(store: QSettings, settings: dict) -> bool:
    """Write ``settings`` to the INI file; returns whether the write succeeded."""
    for key in DEFAULT_SETTINGS:
        store.setValue(key, settings[key])
    store.sync()
    return store.status() == QSettings.Status.NoError


# ----- display images --------------------------------------------------------------

# Green tint marking where the curves apply, stronger where the mask is.
# Green stands out on astronomical images, which are rarely green.
MASK_OVERLAY_RGB = (40, 230, 110)
MASK_OVERLAY_ALPHA = 130


def to_qimage(rgb: np.ndarray) -> QImage:
    """
    Convert a 0..1 float image to a 32-bit RGB QImage, the format Qt draws
    fastest with scaling transforms.
    """
    rgb8 = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if rgb8.shape[2] == 1:
        red = green = blue = rgb8[..., 0].astype(np.uint32)
    else:
        red, green, blue = (rgb8[..., c].astype(np.uint32) for c in range(3))
    packed = np.ascontiguousarray(
        np.uint32(0xFF000000) | (red << 16) | (green << 8) | blue
    )
    height, width = packed.shape
    return QImage(
        packed.data, width, height, 4 * width, QImage.Format.Format_RGB32
    ).copy()


def mask_overlay_image(mask: np.ndarray) -> QImage:
    """Premultiplied ARGB overlay tinting the mask red in proportion to its value."""
    alpha = np.rint(np.clip(mask, 0.0, 1.0) * MASK_OVERLAY_ALPHA).astype(np.uint8)
    levels = np.arange(256, dtype=np.uint32)
    red, green, blue = (np.uint32(c) for c in MASK_OVERLAY_RGB)
    # Premultiplied format: color channels are scaled by alpha.
    lookup = (
        (levels << 24)
        | (((red * levels + 127) // 255) << 16)
        | (((green * levels + 127) // 255) << 8)
        | ((blue * levels + 127) // 255)
    )
    packed = np.ascontiguousarray(lookup[alpha])
    height, width = packed.shape
    return QImage(
        packed.data,
        width,
        height,
        4 * width,
        QImage.Format.Format_ARGB32_Premultiplied,
    ).copy()


# ----- widgets ---------------------------------------------------------------------

# Tooltip text wraps at this many characters per line.
TOOLTIP_WRAP_CHARACTERS = 60


def wrap_tooltip(text: str, width: int = TOOLTIP_WRAP_CHARACTERS) -> str:
    """
    ``text`` with each line wrapped at ``width`` characters. Line breaks in
    the text are kept, so lists and separate paragraphs stay as written.
    """
    return "\n".join(
        textwrap.fill(line, width, break_long_words=False, break_on_hyphens=False)
        if line.strip()
        else line
        for line in text.split("\n")
    )


class NumericControl(QWidget):
    """
    Slider plus an editable value box with native up/down step buttons.
    Double-clicking the slider sets the reset value: the initial value until
    setResetValue changes it. ``reset_name`` names the reset value in the
    slider's tooltip.

    With ``slider_power`` above 1 the slider's scale is curved: the value
    grows with the slider position raised to that power, so small values
    get most of the slider's travel while large ones stay reachable.
    """

    valueChanged = pyqtSignal(float)
    # Slider positions of a curved scale.
    CURVED_STEPS = 1000

    def __init__(
        self,
        minimum: float,
        maximum: float,
        step: float,
        value: float,
        decimals: int = 2,
        suffix: str = "",
        reset_name: str = "saved value",
        slider_power: float = 1.0,
    ):
        super().__init__()
        self.decimals = int(decimals)
        self.scale = 10 ** self.decimals
        self.slider_power = float(slider_power)
        self.reset_value = float(value)
        self.reset_name = reset_name
        self._description = ""
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.installEventFilter(self)
        self.spin = QDoubleSpinBox()
        self.spin.setDecimals(decimals)
        self.spin.setKeyboardTracking(False)
        self.spin.setMinimumWidth(94)
        self.setRange(minimum, maximum)
        self.setSingleStep(step)
        self.setSuffix(suffix)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.spin)

        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)
        self.setValue(value)
        self._update_tooltips()

    def setRange(self, minimum: float, maximum: float) -> None:
        self.spin.setRange(minimum, maximum)
        if self.slider_power == 1.0:
            self.slider.setRange(
                int(round(minimum * self.scale)),
                int(round(maximum * self.scale)),
            )
        else:
            self.slider.setRange(0, self.CURVED_STEPS)

    def setSingleStep(self, step: float) -> None:
        self.spin.setSingleStep(step)
        if self.slider_power == 1.0:
            self.slider.setSingleStep(max(1, int(round(step * self.scale))))
            self.slider.setPageStep(max(1, int(round(step * self.scale * 5))))
        else:
            self.slider.setSingleStep(1)
            self.slider.setPageStep(self.CURVED_STEPS // 20)

    def slider_position(self, value: float) -> int:
        """The slider position showing ``value``."""
        if self.slider_power == 1.0:
            return int(round(value * self.scale))
        low, high = self.spin.minimum(), self.spin.maximum()
        fraction = (value - low) / (high - low) if high > low else 0.0
        fraction = min(max(fraction, 0.0), 1.0)
        return int(round(fraction ** (1.0 / self.slider_power) * self.CURVED_STEPS))

    def slider_value(self, position: int) -> float:
        """The value at a slider position, rounded to the shown decimals."""
        if self.slider_power == 1.0:
            return position / self.scale
        low, high = self.spin.minimum(), self.spin.maximum()
        fraction = position / self.CURVED_STEPS
        return round(low + (high - low) * fraction**self.slider_power, self.decimals)

    def setSuffix(self, suffix: str) -> None:
        self.spin.setSuffix(suffix)

    def setToolTip(self, text: str) -> None:
        """
        Show ``text`` on the slider and the value box. The slider's tooltip
        also explains how to reset it.
        """
        self._description = text
        self._update_tooltips()

    def setResetValue(self, value: float) -> None:
        """Set the value a double-click on the slider restores, within range."""
        self.reset_value = min(max(float(value), self.spin.minimum()), self.spin.maximum())
        self._update_tooltips()

    def _update_tooltips(self) -> None:
        # A non-breaking space keeps the value and its unit on one line.
        reset_text = (
            self.spin.textFromValue(self.reset_value) + self.spin.suffix()
        ).replace(" ", "\u00a0")
        reset_hint = (
            f"Double-click the slider to reset it to the {self.reset_name}, {reset_text}."
        )
        super().setToolTip(self._description)
        self.spin.setToolTip(self._description)
        self.slider.setToolTip(
            f"{self._description}\n\n{reset_hint}" if self._description else reset_hint
        )

    def setValue(self, value: float) -> None:
        self.spin.setValue(value)
        self.slider.setValue(self.slider_position(self.spin.value()))

    def value(self) -> float:
        return float(self.spin.value())

    def eventFilter(self, watched, event) -> bool:
        if (
            watched is self.slider
            and event.type() == QEvent.Type.MouseButtonDblClick
        ):
            self.setValue(self.reset_value)
            return True
        return super().eventFilter(watched, event)

    def _from_slider(self, position: int) -> None:
        numeric = self.slider_value(position)
        if numeric == self.spin.value():
            return
        self.spin.blockSignals(True)
        self.spin.setValue(numeric)
        self.spin.blockSignals(False)
        self.valueChanged.emit(float(self.spin.value()))

    def _from_spin(self, value: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(self.slider_position(value))
        self.slider.blockSignals(False)
        self.valueChanged.emit(float(value))


def secondary_text_color(palette: QPalette) -> QColor:
    """
    Dimmed color for secondary text: the theme's window text, as drawn on the
    window background, moved 35% of the way toward that background. It
    stays readable in light and dark themes.
    """
    window = palette.color(QPalette.ColorRole.Window)
    text = palette.color(QPalette.ColorRole.WindowText)
    opacity = text.alphaF()

    def channel(text_value: int, window_value: int) -> int:
        drawn = opacity * text_value + (1.0 - opacity) * window_value
        return int(round(0.65 * drawn + 0.35 * window_value))

    return QColor(
        channel(text.red(), window.red()),
        channel(text.green(), window.green()),
        channel(text.blue(), window.blue()),
    )


class SecondaryLabel(QLabel):
    """Label in the secondary text color, updated when the theme changes."""

    def __init__(self, text: str = ""):
        super().__init__(text)
        self._apply_color()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() in (
            QEvent.Type.PaletteChange,
            QEvent.Type.ApplicationPaletteChange,
            QEvent.Type.StyleChange,
        ):
            self._apply_color()

    def _apply_color(self) -> None:
        # Derived from the application palette, not this label's own, so
        # setting the color does not feed back into the next update.
        color = secondary_text_color(QApplication.palette(self))
        palette = self.palette()
        if palette.color(QPalette.ColorRole.WindowText) != color:
            palette.setColor(QPalette.ColorRole.WindowText, color)
            self.setPalette(palette)


class CollapsibleSection(QWidget):
    """
    Titled control group whose contents can be hidden by clicking its title.
    The header can also hold extra widgets, such as an enable checkbox, that
    stay visible while the section is collapsed.
    """

    def __init__(self, title: str, tooltip: str, expanded: bool = True):
        super().__init__()
        self.toggle_button = QToolButton()
        self.toggle_button.setText(title)
        self.toggle_button.setToolTip(tooltip)
        self.toggle_button.setCheckable(True)
        self.toggle_button.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self.toggle_button.setStyleSheet(
            "QToolButton { border: none; font-weight: bold; padding: 2px; }"
        )

        self.header_layout = QHBoxLayout()
        self.header_layout.setContentsMargins(0, 0, 0, 0)
        self.header_layout.addWidget(self.toggle_button)
        self.header_layout.addStretch(1)

        self.content = QFrame()
        self.content.setObjectName("sectionContent")
        self.content.setStyleSheet(
            "QFrame#sectionContent { border: 1px solid palette(mid); "
            "border-radius: 6px; }"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addLayout(self.header_layout)
        layout.addWidget(self.content)

        self.toggle_button.toggled.connect(self._show_expanded)
        self.toggle_button.setChecked(expanded)
        self._show_expanded(expanded)

    def set_content_layout(self, layout) -> None:
        self.content.setLayout(layout)

    def add_header_widget(self, widget: QWidget) -> None:
        self.header_layout.addWidget(widget)

    def set_expanded(self, expanded: bool) -> None:
        self.toggle_button.setChecked(expanded)

    def is_expanded(self) -> bool:
        return self.toggle_button.isChecked()

    def _show_expanded(self, expanded: bool) -> None:
        self.toggle_button.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )
        self.content.setVisible(expanded)
        # Layouts cache each widget's size; refresh them so the new size
        # takes effect even before the window is first shown.
        self.content.updateGeometry()
        self.updateGeometry()


class CurveEditor(QWidget):
    """
    Editor for one tone curve: the curve over the channel's histogram, with
    draggable control points.

    Left-click an empty spot to add a point there, and drag to move it; drag
    an existing point to move it. Right-click or double-click a point to
    remove it. The end points can't be removed; dragging them inward clips
    the shadows or highlights. The selected point can be nudged with the
    arrow keys (Shift for larger steps) and removed with Delete.

    ``pointsChanged`` is emitted for every change; ``hovered`` reports the
    (input, output) pair under the pointer, or None.
    """

    pointsChanged = pyqtSignal()
    hovered = pyqtSignal(object)

    BACKGROUND = QColor(22, 22, 22)
    GRID = QColor(58, 58, 58)
    DIAGONAL = QColor(80, 80, 80)
    HISTOGRAM = QColor(70, 70, 70)
    MASKED_HISTOGRAM = QColor(135, 135, 135)
    MARGIN = 6.0
    POINT_RADIUS = 4.5
    HIT_RADIUS = 9.0
    NUDGE = 0.001
    NUDGE_LARGE = 0.01

    def __init__(self):
        super().__init__()
        policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.setMinimumSize(240, 240)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setMouseTracking(True)
        self._points: list[tuple[float, float]] = list(IDENTITY_POINTS)
        self._color = QColor(*CHANNEL_COLORS["k"])
        self._selected: int | None = None
        self._dragging = False
        # (counts of all pixels, counts weighted by the mask or None).
        self._histogram: tuple[np.ndarray, np.ndarray | None] | None = None
        # Pixel values marked on the curve: (input, color).
        self._markers: list[tuple[float, QColor]] = []

    # ----- size ------------------------------------------------------------------

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return width

    # ----- state -----------------------------------------------------------------

    def points(self) -> tuple[tuple[float, float], ...]:
        return tuple(self._points)

    def selected_point(self) -> tuple[float, float] | None:
        return None if self._selected is None else self._points[self._selected]

    def set_points(self, points, color: QColor) -> None:
        """Show another curve, without emitting pointsChanged."""
        self._points = [tuple(map(float, point)) for point in points]
        self._color = QColor(color)
        self._selected = None
        self._dragging = False
        self.update()

    def set_histogram(self, histogram) -> None:
        self._histogram = histogram
        self.update()

    def set_markers(self, markers: list[tuple[float, QColor]]) -> None:
        self._markers = list(markers)
        self.update()

    def add_point_at(self, x: float) -> bool:
        """
        Add a point at input ``x`` on the current curve, so the curve keeps
        its shape until the point is moved, and select it. A point already
        within MIN_POINT_GAP is selected instead.
        """
        y = float(evaluate_curve(self._points, [x])[0])
        index = self._insert(x, y)
        if index is None:
            return False
        self._selected = index
        self.update()
        self.pointsChanged.emit()
        return True

    # ----- geometry --------------------------------------------------------------

    def plot_rect(self) -> QRectF:
        side = max(min(self.width(), self.height()) - 2.0 * self.MARGIN, 1.0)
        return QRectF(
            (self.width() - side) / 2.0, (self.height() - side) / 2.0, side, side
        )

    def to_view(self, x: float, y: float) -> QPointF:
        rect = self.plot_rect()
        return QPointF(rect.left() + x * rect.width(), rect.bottom() - y * rect.height())

    def to_curve(self, position: QPointF) -> tuple[float, float]:
        rect = self.plot_rect()
        x = (position.x() - rect.left()) / rect.width()
        y = (rect.bottom() - position.y()) / rect.height()
        return float(np.clip(x, 0.0, 1.0)), float(np.clip(y, 0.0, 1.0))

    def _hit(self, position: QPointF) -> int | None:
        best, best_distance = None, self.HIT_RADIUS
        for index, (x, y) in enumerate(self._points):
            point = self.to_view(x, y)
            distance = float(np.hypot(point.x() - position.x(), point.y() - position.y()))
            if distance <= best_distance:
                best, best_distance = index, distance
        return best

    # ----- editing ---------------------------------------------------------------

    def _insert(self, x: float, y: float) -> int | None:
        """
        Insert a point at (x, y) between the end points. Returns its index,
        the index of an existing point within MIN_POINT_GAP, or None when the
        input is beyond the end points or the curve has MAX_CURVE_POINTS.
        """
        xs = [point[0] for point in self._points]
        for index, existing in enumerate(xs):
            if abs(existing - x) < MIN_POINT_GAP:
                return index
        if not xs[0] < x < xs[-1] or len(xs) >= MAX_CURVE_POINTS:
            return None
        index = int(np.searchsorted(xs, x))
        self._points.insert(index, (float(x), float(np.clip(y, 0.0, 1.0))))
        return index

    def _move(self, index: int, x: float, y: float) -> None:
        last = len(self._points) - 1
        low = 0.0 if index == 0 else self._points[index - 1][0] + MIN_POINT_GAP
        high = 1.0 if index == last else self._points[index + 1][0] - MIN_POINT_GAP
        self._points[index] = (
            float(np.clip(x, low, max(low, high))),
            float(np.clip(y, 0.0, 1.0)),
        )

    def _remove(self, index: int) -> None:
        if index in (0, len(self._points) - 1):
            return
        del self._points[index]
        self._selected = None
        self.update()
        self.pointsChanged.emit()

    # ----- events ----------------------------------------------------------------

    def mousePressEvent(self, event) -> None:
        position = event.position()
        index = self._hit(position)
        if event.button() == Qt.MouseButton.RightButton:
            if index is not None:
                self._remove(index)
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if index is None:
            count = len(self._points)
            index = self._insert(*self.to_curve(position))
            if index is None:
                return
            if len(self._points) != count:
                self.pointsChanged.emit()
        self._selected = index
        self._dragging = True
        self._report(self._points[index][0])
        self.update()

    def mouseMoveEvent(self, event) -> None:
        x, y = self.to_curve(event.position())
        if self._dragging and self._selected is not None:
            self._move(self._selected, x, y)
            self._report(self._points[self._selected][0])
            self.update()
            self.pointsChanged.emit()
            return
        self._report(x)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            index = self._hit(event.position())
            if index is not None:
                self._remove(index)

    def leaveEvent(self, event) -> None:
        if not self._dragging:
            self.hovered.emit(None)
        super().leaveEvent(event)

    def keyPressEvent(self, event) -> None:
        if self._selected is None:
            super().keyPressEvent(event)
            return
        key = event.key()
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self._remove(self._selected)
            return
        step = (
            self.NUDGE_LARGE
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier
            else self.NUDGE
        )
        moves = {
            Qt.Key.Key_Left: (-step, 0.0),
            Qt.Key.Key_Right: (step, 0.0),
            Qt.Key.Key_Up: (0.0, step),
            Qt.Key.Key_Down: (0.0, -step),
        }
        if key not in moves:
            super().keyPressEvent(event)
            return
        dx, dy = moves[key]
        x, y = self._points[self._selected]
        self._move(self._selected, x + dx, y + dy)
        self._report(self._points[self._selected][0])
        self.update()
        self.pointsChanged.emit()

    def _report(self, x: float) -> None:
        self.hovered.emit((x, float(evaluate_curve(self._points, [x])[0])))

    # ----- painting --------------------------------------------------------------

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            rect = self.plot_rect()
            painter.fillRect(rect, self.BACKGROUND)
            self._paint_histogram(painter, rect)

            painter.setPen(QPen(self.GRID, 1))
            for step in range(1, 4):
                fraction = step / 4.0
                x = rect.left() + fraction * rect.width()
                y = rect.top() + fraction * rect.height()
                painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
                painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            painter.setPen(QPen(self.DIAGONAL, 1, Qt.PenStyle.DashLine))
            painter.drawLine(rect.bottomLeft(), rect.topRight())

            for value, color in self._markers:
                x = rect.left() + float(np.clip(value, 0.0, 1.0)) * rect.width()
                painter.setPen(QPen(color, 1))
                painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))

            samples = max(int(rect.width()), 2)
            xs = np.linspace(0.0, 1.0, samples)
            ys = evaluate_curve(self._points, xs)
            painter.setPen(QPen(self._color, 2))
            painter.drawPolyline(
                QPolygonF([self.to_view(float(x), float(y)) for x, y in zip(xs, ys)])
            )

            for index, (x, y) in enumerate(self._points):
                center = self.to_view(x, y)
                selected = index == self._selected
                painter.setPen(QPen(self._color, 1.5))
                painter.setBrush(self._color if selected else self.BACKGROUND)
                painter.drawEllipse(center, self.POINT_RADIUS, self.POINT_RADIUS)

            painter.setPen(QPen(self.GRID, 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(rect)
        finally:
            painter.end()

    def _paint_histogram(self, painter: QPainter, rect: QRectF) -> None:
        """Histogram bars on a log scale: all pixels dim, masked pixels brighter."""
        if self._histogram is None:
            return
        counts, masked = self._histogram
        peak = float(np.log1p(counts.max())) if counts.size else 0.0
        if peak <= 0.0:
            return
        bin_width = rect.width() / counts.size
        layers = [(counts, self.HISTOGRAM)]
        if masked is not None:
            layers.append((masked, self.MASKED_HISTOGRAM))
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        for layer, color in layers:
            heights = np.log1p(np.maximum(layer, 0.0)) / peak * rect.height()
            painter.setBrush(color)
            for index, height in enumerate(heights):
                if height <= 0.0:
                    continue
                painter.drawRect(
                    QRectF(
                        rect.left() + index * bin_width,
                        rect.bottom() - height,
                        bin_width + 0.5,
                        height,
                    )
                )
        painter.restore()


class PreviewCanvas(QWidget):
    """
    The viewer's drawing surface. It fills the viewer, paints only the
    exposed area, and leaves all mouse input to the viewer's event filter.
    """

    def __init__(self, viewer: ZoomPreview):
        super().__init__(viewer)
        self._viewer = viewer
        # Every exposed pixel is painted, so Qt can skip erasing first.
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setMouseTracking(True)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        try:
            self._viewer.paint_view(painter, event.rect())
        finally:
            painter.end()


def brush_outline(points: list[QPointF], width: float) -> QPainterPath:
    """The area a round brush of ``width`` covers along ``points``."""
    if len(points) == 1:
        outline = QPainterPath()
        outline.addEllipse(points[0], width / 2.0, width / 2.0)
    else:
        path = QPainterPath(points[0])
        for point in points[1:]:
            path.lineTo(point)
        stroker = QPainterPathStroker()
        stroker.setWidth(width)
        stroker.setCapStyle(Qt.PenCapStyle.RoundCap)
        stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        outline = stroker.createStroke(path)
    outline.setFillRule(Qt.FillRule.WindingFill)
    return outline


class ZoomPreview(QWidget):
    """
    Image viewer with wheel zoom, panning and mask painting tools.

    The view is a zoom factor and an offset, the position of the image's
    top-left corner in the view, both kept in floating point. There are no
    scroll bars. Wheel zoom keeps the image point under the pointer fixed,
    and panning can move the image until its edge reaches the middle of the
    view.

    Tools: "pan" (left-drag pans), "lasso" (drag a closed region), "brush"
    (paint with a round brush) and "gradient" (edit the gradient set with
    set_gradient: drag its start point to move it, its end point, or a
    radial gradient's edge circle, to resize it, a radial gradient's solid
    center circle (or Option/Alt-drag its center) to set the solid center,
    or anywhere else to draw a new one). Gradient changes are reported as
    they happen through ``gradient_changed_callback(points)``:
    ((x0, y0), (x1, y1)) in the pixels of the image shown, or None for no
    gradient. Solid center changes go to ``gradient_inner_callback(fraction)``. The gradient is drawn as a guide while the gradient tool is
    chosen. Middle-drag, or left-drag with the
    pan key held (Command on macOS, Ctrl elsewhere), pans with any tool, and
    a left double-click fits the image to the viewer with any tool; a dot the
    brush painted on the double-click's first click is withdrawn through
    ``stroke_withdrawn_callback()``. Finished strokes are reported in
    preview-pixel coordinates through
    ``stroke_committed_callback(kind, points, erase)`` and stay drawn until
    clear_pending_strokes is called, so they show until the preview that
    includes them arrives.

    ``click_callback(point, modifiers)`` is offered every left click first;
    returning True consumes it. ``pointer_callback(point)`` reports the
    preview pixel under the pointer, or None when the pointer leaves.

    Rendering never builds an enlarged copy of the image. At zoom >= 1 the
    visible area is drawn straight from the preview image. Below zoom 1 the
    image is area-averaged down to the zoomed size and cached until the zoom
    changes. The overlay is a separate layer.
    """

    BACKGROUND = QColor(17, 17, 17)
    ADD_COLOR = QColor(70, 170, 255)
    ERASE_COLOR = QColor(255, 150, 60)
    STROKE_ALPHA = 110
    # Zoom limits, in screen pixels per preview pixel.
    MIN_ZOOM = 0.1
    MAX_ZOOM = 12.0
    # Held, left-drag pans with any tool. Qt reports the Command key on macOS
    # as the Control modifier, so this is Command on macOS and Ctrl elsewhere.
    PAN_MODIFIER = Qt.KeyboardModifier.ControlModifier
    # Held while clicking, it picks the pixel under the pointer (a curve
    # point at its value) instead of using the tool.
    PICK_MODIFIER = Qt.KeyboardModifier.ShiftModifier

    def __init__(self):
        super().__init__()
        self._view = PreviewCanvas(self)
        self._view.installEventFilter(self)
        self.setMinimumSize(600, 500)
        self.source_image = QImage()
        # Area-averaged source at the current zoom, for zoom < 1, keyed by
        # its size.
        self._zoomed_out: tuple[tuple[int, int], QImage] | None = None
        self._overlay: QImage | None = None
        self.zoom = 1.0
        # View position of the image's top-left corner.
        self.offset = QPointF(0.0, 0.0)
        self.fit_mode = True
        self.dragging = False
        self._drag_start = QPointF()
        self._offset_start = QPointF()
        self.tool = "pan"
        self.erase_mode = False
        self.brush_diameter = 20.0  # preview pixels
        self.stroke_committed_callback = None
        self.stroke_withdrawn_callback = None
        self.click_callback = None
        self.pointer_callback = None
        self.gradient_changed_callback = None
        self.gradient_inner_callback = None
        # The gradient: its shape, a radial gradient's solid center as a
        # fraction of the radius, and its start and end points in the pixels
        # of the image shown, or None when there is no gradient.
        self._gradient_shape = "radial"
        self._gradient_inner = 0.0
        self._gradient_points: tuple[QPointF, QPointF] | None = None
        # The gradient drag in progress: "draw", "move", "resize" or "inner"
        # (the solid center), or None.
        self._gradient_drag: str | None = None
        # The part of the gradient under the pointer: "move", "resize",
        # "inner" or None.
        self._gradient_hover: str | None = None
        # The points before the drag, the pointer position where it started,
        # and whether the drag has been reported yet.
        self._gradient_before_drag: tuple[QPointF, QPointF] | None = None
        self._gradient_drag_origin = QPointF()
        self._gradient_reported = False
        self._click_dot_committed = False
        self._stroke_active = False
        self._stroke_erase = False
        self._stroke_points: list[QPointF] = []  # preview pixel coordinates
        # Zoomed image coordinates: preview pixels times the zoom, drawn with
        # the painter moved to the offset.
        self._stroke_outline: QPainterPath | None = None
        # Committed strokes still drawn: (area in preview pixels, erase).
        self._pending_strokes: list[tuple[QPainterPath, bool]] = []
        self._hover: QPointF | None = None  # brush cursor, view coordinates
        self._hover_erase = False
        # Last mouse position over the view, or None while the mouse is
        # elsewhere.
        self._pointer: QPointF | None = None
        self._pan_key_held = False
        self._pick_key_held = False
        self._pick_armed = False
        self._update_pointer_feedback()

    def viewport(self) -> QWidget:
        """The widget that shows the image and receives mouse input."""
        return self._view

    # ----- state setters -------------------------------------------------

    def set_source_image(self, image: QImage) -> None:
        """
        Show ``image``. An image of a different size is the same picture at
        another preview resolution: when zoomed in or out, the view keeps
        its magnification and the point at its center, within the zoom
        limits. When fitted, the new image is fitted. The brush size and any
        stroke in progress or pending are rescaled to the new image's pixels.
        """
        previous = self.source_image
        resized = (
            not previous.isNull()
            and not image.isNull()
            and previous.size() != image.size()
        )
        keep_view = resized and not self.fit_mode
        if keep_view:
            center = self._view_center()
            image_center = self.image_point(center)
            fraction = (
                image_center.x() / previous.width(),
                image_center.y() / previous.height(),
            )
        if resized:
            ratio = image.width() / previous.width()
            self._stroke_points = [
                QPointF(point.x() * ratio, point.y() * ratio)
                for point in self._stroke_points
            ]
            transform = QTransform.fromScale(ratio, ratio)
            self._pending_strokes = [
                (transform.map(path), erase) for path, erase in self._pending_strokes
            ]
            self.brush_diameter = max(self.brush_diameter * ratio, 0.5)
            if self._gradient_points is not None:
                start, end = self._gradient_points
                self._gradient_points = (start * ratio, end * ratio)
        self.source_image = image
        self._zoomed_out = None
        if keep_view:
            zoom = float(
                np.clip(
                    self.zoom * previous.width() / image.width(),
                    self.MIN_ZOOM,
                    self.MAX_ZOOM,
                )
            )
            self._place(
                zoom,
                QPointF(fraction[0] * image.width(), fraction[1] * image.height()),
                center,
            )
        elif self.fit_mode:
            self._apply_fit()
        self._view_changed()

    def set_overlay(self, overlay: QImage | None) -> None:
        """Draw ``overlay`` over the whole image, or no overlay."""
        self._overlay = overlay
        self._view.update()

    def set_gradient(
        self,
        shape: str,
        inner: float,
        points: tuple[QPointF, QPointF] | None,
    ) -> None:
        """
        Set the gradient, with its points in the pixels of the image shown,
        or None for no gradient. During a drag only the shape and solid
        center change.
        """
        self._gradient_shape = shape
        self._gradient_inner = float(inner)
        if self._gradient_drag is None:
            self._gradient_points = (
                None if points is None else (QPointF(points[0]), QPointF(points[1]))
            )
            self._gradient_hover = None
        self._update_pointer_feedback()
        self._view.update()

    def set_tool(self, tool: str) -> None:
        self._cancel_stroke()
        self._gradient_drag = None
        self._gradient_hover = None
        self._click_dot_committed = False
        self.tool = tool
        self._update_pointer_feedback()

    def set_pan_key_held(self, held: bool) -> None:
        """
        Track the pan key. While it is held, a left-drag pans with any tool
        and the cursor shows the pan hand instead of the lasso or brush.
        """
        held = bool(held)
        if held != self._pan_key_held:
            self._pan_key_held = held
            self._update_pointer_feedback()

    def set_pick_key_held(self, held: bool) -> None:
        """Track the pick key. While it is held, a click picks a pixel."""
        held = bool(held)
        if held != self._pick_key_held:
            self._pick_key_held = held
            self._refresh_pick_feedback()

    def set_pick_armed(self, armed: bool) -> None:
        """While armed, as for picking a hue, the next click picks a pixel."""
        armed = bool(armed)
        if armed != self._pick_armed:
            self._pick_armed = armed
            self._refresh_pick_feedback()

    def picking(self) -> bool:
        """
        True when a left-click would pick the pixel under the pointer rather
        than use the tool: the pick key is held or a pick is armed, the pan
        key is not held, and no pan, stroke or gradient drag is in progress.
        """
        return (
            (self._pick_key_held or self._pick_armed)
            and self.click_callback is not None
            and not self._pan_key_held
            and not self.dragging
            and not self._stroke_active
            and self._gradient_drag is None
        )

    def _refresh_pick_feedback(self) -> None:
        """Hide or restore the gradient handle highlight, then the cursor and brush outline."""
        if self.tool == "gradient" and self._gradient_drag is None:
            self._gradient_hover = (
                None
                if self.picking() or self._pointer is None
                else self._gradient_hit(self._pointer)
            )
            self._view.update()
        self._update_pointer_feedback()

    def set_erase_mode(self, erase: bool) -> None:
        self.erase_mode = bool(erase)
        self._hover_erase = self.erase_mode
        self._set_hover(self._hover)

    def set_brush_diameter(self, diameter: float) -> None:
        """Brush diameter in preview pixels."""
        hover = self._hover
        self._set_hover(None)
        self.brush_diameter = max(float(diameter), 0.5)
        self._set_hover(hover)

    def clear_pending_strokes(self) -> None:
        if self._pending_strokes:
            self._pending_strokes = []
            self._view.update()

    def fit_to_viewer(self) -> None:
        self.fit_mode = True
        self._apply_fit()
        self._view_changed()

    def set_zoom(self, zoom: float, anchor: QPointF | None = None) -> None:
        """
        Zoom to ``zoom``, within the zoom limits, keeping the image point at
        view position ``anchor`` (the view center by default) where it is.
        Over the background the nearest image point is kept instead, so the
        image never zooms away out of view.
        """
        if self.source_image.isNull():
            return
        anchor = self._view_center() if anchor is None else QPointF(anchor)
        image_anchor = self.source_point(anchor)
        view_anchor = self.view_point(image_anchor)
        self.fit_mode = False
        self._place(
            float(np.clip(zoom, self.MIN_ZOOM, self.MAX_ZOOM)),
            image_anchor,
            view_anchor,
        )
        self._view_changed()

    # ----- view geometry ---------------------------------------------------

    def _view_center(self) -> QPointF:
        return QPointF(self._view.width() / 2.0, self._view.height() / 2.0)

    def _place(self, zoom: float, image_point: QPointF, view_point: QPointF) -> None:
        """Set the zoom and put ``image_point`` at view position ``view_point``."""
        self.zoom = zoom
        self.offset = QPointF(
            view_point.x() - image_point.x() * zoom,
            view_point.y() - image_point.y() * zoom,
        )

    def _apply_fit(self) -> None:
        """Zoom to show the whole image, centered."""
        if self.source_image.isNull():
            return
        width, height = self._view.width(), self._view.height()
        image_width, image_height = self.source_image.width(), self.source_image.height()
        self.zoom = max(min(width / image_width, height / image_height), 1e-6)
        self.offset = QPointF(
            (width - image_width * self.zoom) / 2.0,
            (height - image_height * self.zoom) / 2.0,
        )

    def _clamped_offset(self, offset: QPointF) -> QPointF:
        """
        Limit panning so the image still covers the middle of the view. An
        offset outside that range, which zooming near the edge of the view
        can leave, stays allowed for the drag that starts from it.
        """
        limited = []
        for value, start, view_extent, image_extent in (
            (
                offset.x(),
                self._offset_start.x(),
                self._view.width(),
                self.source_image.width() * self.zoom,
            ),
            (
                offset.y(),
                self._offset_start.y(),
                self._view.height(),
                self.source_image.height() * self.zoom,
            ),
        ):
            middle = view_extent / 2.0
            low = min(middle - image_extent, start)
            high = max(middle, start)
            limited.append(float(np.clip(value, low, high)))
        return QPointF(*limited)

    def _view_changed(self) -> None:
        """Rebuild zoom-dependent drawing state and repaint the view."""
        if self._stroke_active and self.tool == "brush":
            self._rebuild_stroke_outline()
        self._view.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        old_center = self._view_center()
        self._view.setGeometry(self.rect())
        if self.fit_mode:
            self._apply_fit()
        else:
            # Keep the image point at the middle of the view in the middle.
            self.offset = self.offset + (self._view_center() - old_center)
        self._view_changed()

    # ----- coordinates ---------------------------------------------------

    def image_point(self, view_point: QPointF) -> QPointF:
        """Preview-pixel coordinates of a view position."""
        zoom = max(self.zoom, 1e-9)
        return QPointF(
            (view_point.x() - self.offset.x()) / zoom,
            (view_point.y() - self.offset.y()) / zoom,
        )

    def view_point(self, image_point: QPointF) -> QPointF:
        """View position of preview-pixel coordinates."""
        return QPointF(
            self.offset.x() + image_point.x() * self.zoom,
            self.offset.y() + image_point.y() * self.zoom,
        )

    def source_point(self, view_point: QPointF) -> QPointF:
        """Preview-pixel coordinates of a view position, limited to the image."""
        point = self.image_point(QPointF(view_point))
        return QPointF(
            float(np.clip(point.x(), 0.0, self.source_image.width())),
            float(np.clip(point.y(), 0.0, self.source_image.height())),
        )

    def _inside_image(self, point: QPointF) -> bool:
        return (
            0.0 <= point.x() < self.source_image.width()
            and 0.0 <= point.y() < self.source_image.height()
        )

    def _to_canvas(self, point: QPointF) -> QPointF:
        """Zoomed image coordinates, used while the painter is at the offset."""
        return QPointF(point.x() * self.zoom, point.y() * self.zoom)

    # ----- mouse handling ------------------------------------------------

    def eventFilter(self, watched, event) -> bool:
        if watched is not self._view:
            return super().eventFilter(watched, event)
        etype = event.type()
        if etype == QEvent.Type.Wheel and not self.source_image.isNull():
            steps = event.angleDelta().y() / 120.0
            if steps:
                self.set_zoom(self.zoom * (1.2 ** steps), event.position())
                return True
        elif etype == QEvent.Type.MouseButtonPress:
            button = event.button()
            self.set_pan_key_held(self._pan_key_in(event))
            if (
                button == Qt.MouseButton.LeftButton
                and not self._pan_key_held
                and self.click_callback is not None
                and not self.source_image.isNull()
            ):
                point = self.image_point(event.position())
                if self._inside_image(point) and self.click_callback(
                    point, event.modifiers()
                ):
                    return True
            if button == Qt.MouseButton.MiddleButton or (
                button == Qt.MouseButton.LeftButton
                and (self.tool == "pan" or self._pan_key_held)
            ):
                self._begin_pan(event)
                return True
            if button == Qt.MouseButton.LeftButton and self.tool in (
                "lasso",
                "brush",
            ):
                self._begin_stroke(event)
                return True
            if button == Qt.MouseButton.LeftButton and self.tool == "gradient":
                self._begin_gradient_drag(event.position(), self._alt_held(event))
                return True
        elif etype == QEvent.Type.MouseMove:
            self._pointer = event.position()
            self._report_pointer(event.position())
            if self.dragging:
                self.offset = self._clamped_offset(
                    self._offset_start + (event.position() - self._drag_start)
                )
                self._view.update()
                return True
            if self._stroke_active:
                self._extend_stroke(event)
                return True
            if self._gradient_drag is not None:
                self._extend_gradient_drag(event.position())
                return True
            # Key presses go to the window with focus, so a pan or pick key
            # pressed or released over another window is only seen here.
            self.set_pan_key_held(self._pan_key_in(event))
            self.set_pick_key_held(self._pick_key_in(event))
            if self.tool == "gradient":
                self._set_gradient_hover(
                    None
                    if self._pan_key_held or self.picking()
                    else self._gradient_hit(event.position(), self._alt_held(event))
                )
            if self.tool == "brush" and not self._pan_key_held and not self.picking():
                self._hover_erase = self.erase_mode != self._alt_held(event)
                self._set_hover(event.position())
                return True
        elif etype == QEvent.Type.MouseButtonRelease:
            if self.dragging and event.button() in (
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.MiddleButton,
            ):
                self.dragging = False
                self._pan_key_held = self._pan_key_in(event)
                self._update_pointer_feedback()
                return True
            if self._stroke_active and event.button() == Qt.MouseButton.LeftButton:
                self._finish_stroke()
                self._pan_key_held = self._pan_key_in(event)
                self._update_pointer_feedback()
                return True
            if self._gradient_drag is not None and event.button() == Qt.MouseButton.LeftButton:
                self._finish_gradient()
                self._set_gradient_hover(
                    self._gradient_hit(event.position(), self._alt_held(event))
                )
                return True
        elif (
            etype == QEvent.Type.MouseButtonDblClick
            and event.button() == Qt.MouseButton.LeftButton
            and not self.source_image.isNull()
        ):
            self._fit_on_double_click()
            return True
        elif etype == QEvent.Type.Leave:
            self._pointer = None
            self._set_hover(None)
            if self._gradient_drag is None:
                self._set_gradient_hover(None)
            if self.pointer_callback is not None:
                self.pointer_callback(None)
        return super().eventFilter(watched, event)

    def _report_pointer(self, view_position: QPointF) -> None:
        if self.pointer_callback is None or self.source_image.isNull():
            return
        point = self.image_point(view_position)
        self.pointer_callback(point if self._inside_image(point) else None)

    @staticmethod
    def _alt_held(event) -> bool:
        return bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)

    @classmethod
    def _pan_key_in(cls, event) -> bool:
        return bool(event.modifiers() & cls.PAN_MODIFIER)

    @classmethod
    def _pick_key_in(cls, event) -> bool:
        return bool(event.modifiers() & cls.PICK_MODIFIER)

    def _update_pointer_feedback(self) -> None:
        """
        Set the cursor and the brush outline for the current tool and state:
        a closed hand while panning or dragging part of the gradient; a
        crosshair, without the brush outline, while a click would pick a
        pixel; an open hand over the gradient's start point and when a
        left-drag would pan; a pointing hand over the gradient's end point
        and circles; and otherwise a crosshair, with the brush outline at the
        pointer for the brush. A stroke in progress keeps its crosshair and
        outline even if the pan key is pressed.

        Only cursors in MAC_NATIVE_CURSORS are used. Qt draws the other
        shapes from images on macOS, and converting those images can crash
        the script's process there (a trap in CoreGraphics' CGImageCreate).
        """
        picking = self.picking()
        gradient_part = self._gradient_hover if self.tool == "gradient" else None
        if self.dragging or self._gradient_drag is not None:
            shape = Qt.CursorShape.ClosedHandCursor
        elif picking:
            shape = Qt.CursorShape.CrossCursor
        elif gradient_part == "move":
            shape = Qt.CursorShape.OpenHandCursor
        elif gradient_part in ("resize", "inner"):
            shape = Qt.CursorShape.PointingHandCursor
        elif not self._stroke_active and (self.tool == "pan" or self._pan_key_held):
            shape = Qt.CursorShape.OpenHandCursor
        else:
            shape = Qt.CursorShape.CrossCursor
        self._view.setCursor(shape)

        show_brush = (
            self.tool == "brush"
            and not self.dragging
            and not picking
            and (self._stroke_active or not self._pan_key_held)
            and self._pointer is not None
        )
        if not show_brush:
            self._set_hover(None)
        elif self._hover is None:
            self._set_hover(QPointF(self._pointer))

    def _begin_pan(self, event) -> None:
        self.dragging = True
        self._drag_start = event.position()
        self._offset_start = QPointF(self.offset)
        self._update_pointer_feedback()

    # ----- strokes -------------------------------------------------------

    def _begin_stroke(self, event) -> None:
        if self.source_image.isNull():
            return
        # Holding Option/Alt flips between adding and erasing for this stroke.
        self._stroke_erase = self.erase_mode != self._alt_held(event)
        point = self.source_point(event.position())
        self._stroke_points = [point]
        self._stroke_active = True
        if self.tool == "brush":
            self._hover_erase = self._stroke_erase
            self._rebuild_stroke_outline()
            self._set_hover(self.view_point(point))
        self._update_segment(point, point)

    def _extend_stroke(self, event) -> None:
        point = self.source_point(event.position())
        last = self._stroke_points[-1]
        # Skip tiny moves to keep stroke paths compact: one screen pixel for
        # the lasso, a tenth of the brush width for the brush.
        min_step = 1.0
        if self.tool == "brush":
            min_step = max(1.0, 0.1 * self.brush_diameter * self.zoom)
            self._set_hover(self.view_point(point))
        moved = max(abs(point.x() - last.x()), abs(point.y() - last.y()))
        if moved * self.zoom < min_step:
            return
        self._stroke_points.append(point)
        if self.tool == "brush":
            self._rebuild_stroke_outline()
        self._update_segment(last, point)

    def _finish_stroke(self) -> None:
        kind = self.tool
        points = [(point.x(), point.y()) for point in self._stroke_points]
        erase = self._stroke_erase
        committed = (kind == "brush" or len(points) >= 3) and (
            self.stroke_committed_callback is not None
        )
        if committed:
            if kind == "brush":
                area = brush_outline(list(self._stroke_points), self.brush_diameter)
            else:
                area = QPainterPath()
                area.addPolygon(QPolygonF(self._stroke_points))
                area.closeSubpath()
            self._pending_strokes.append((area, erase))
            self.stroke_committed_callback(kind, points, erase)
        # A brush click without movement leaves a single dot; remember it in
        # case this click turns out to be the first half of a double-click.
        # Every committed stroke overwrites this, so it always describes the
        # most recent one.
        self._click_dot_committed = committed and kind == "brush" and len(points) == 1
        self._cancel_stroke()

    # Cursor shapes macOS provides itself (Qt maps them to NSCursor's
    # built-in cursors); see _update_pointer_feedback.
    MAC_NATIVE_CURSORS = frozenset(
        {
            Qt.CursorShape.ArrowCursor,
            Qt.CursorShape.CrossCursor,
            Qt.CursorShape.OpenHandCursor,
            Qt.CursorShape.ClosedHandCursor,
            Qt.CursorShape.PointingHandCursor,
        }
    )

    # Screen distance, in pixels, within which a gradient handle or a radial
    # gradient's circles can be grabbed.
    GRADIENT_GRAB_DISTANCE = 8.0
    # Largest solid center, as a fraction of the radius; the Solid center
    # control's maximum.
    MAX_SOLID_CENTER = 0.95

    def _gradient_hit(self, view_position: QPointF, alt: bool = False) -> str | None:
        """
        The part of the gradient at a view position: "resize" for the end
        point or a radial gradient's edge circle, "move" for the start point
        ("inner" with Option/Alt, on a radial gradient), "inner" for the
        solid center circle, None elsewhere. The end point wins where it
        overlaps the start, so a tiny gradient can always be enlarged; where
        the two circles are both in reach, the nearer one wins.
        """
        if self._gradient_points is None or self.source_image.isNull():
            return None
        start, end = (self.view_point(point) for point in self._gradient_points)

        def distance(a: QPointF, b: QPointF) -> float:
            return float(np.hypot(a.x() - b.x(), a.y() - b.y()))

        reach = self.GRADIENT_GRAB_DISTANCE
        radial = self._gradient_shape == "radial"
        if distance(view_position, end) <= reach:
            return "resize"
        if distance(view_position, start) <= reach:
            return "inner" if alt and radial else "move"
        if not radial:
            return None
        from_center = distance(view_position, start)
        radius = distance(start, end)
        to_edge = abs(from_center - radius)
        to_inner = (
            abs(from_center - radius * self._gradient_inner)
            if self._gradient_inner > 0.0
            else float("inf")
        )
        if min(to_edge, to_inner) > reach:
            return None
        return "inner" if to_inner < to_edge else "resize"

    def _set_gradient_hover(self, part: str | None) -> None:
        if part != self._gradient_hover:
            self._gradient_hover = part
            self._update_pointer_feedback()
            self._view.update()

    def _begin_gradient_drag(self, view_position: QPointF, alt: bool = False) -> None:
        """
        Start moving, resizing or drawing the gradient, or setting its solid
        center, by what is under the pointer.
        """
        point = self.image_point(view_position)
        part = self._gradient_hit(view_position, alt)
        self._gradient_before_drag = self._gradient_points
        self._gradient_drag_origin = point
        self._gradient_reported = False
        if part is None:
            self._gradient_drag = "draw"
            self._gradient_points = (point, QPointF(point))
        else:
            self._gradient_drag = part
            self._gradient_hover = part
        self._update_pointer_feedback()
        self._view.update()

    def _extend_gradient_drag(self, view_position: QPointF) -> None:
        point = self.image_point(view_position)
        before = self._gradient_before_drag
        if self._gradient_drag == "inner":
            start, end = self._gradient_points
            radius = float(np.hypot(end.x() - start.x(), end.y() - start.y()))
            reach = float(np.hypot(point.x() - start.x(), point.y() - start.y()))
            self._gradient_inner = float(
                np.clip(reach / radius if radius > 0.0 else 0.0, 0.0, self.MAX_SOLID_CENTER)
            )
            if self.gradient_inner_callback is not None:
                self.gradient_inner_callback(self._gradient_inner)
            self._view.update()
            return
        if self._gradient_drag == "move":
            delta = point - self._gradient_drag_origin
            self._gradient_points = (before[0] + delta, before[1] + delta)
        else:
            # Drawing or resizing: the end point follows the pointer.
            self._gradient_points = (self._gradient_points[0], point)
        if self._gradient_long_enough():
            self._report_gradient(self._gradient_points)
        self._view.update()

    def _gradient_long_enough(self) -> bool:
        """Whether the gradient spans at least three screen pixels."""
        start, end = self._gradient_points
        return float(np.hypot(end.x() - start.x(), end.y() - start.y())) * self.zoom >= 3.0

    def _report_gradient(self, points: tuple[QPointF, QPointF] | None) -> None:
        self._gradient_reported = True
        if self.gradient_changed_callback is not None:
            self.gradient_changed_callback(
                None
                if points is None
                else tuple((point.x(), point.y()) for point in points)
            )

    def _finish_gradient(self) -> None:
        """
        End a gradient drag. A gradient that ends shorter than three screen
        pixels, such as from a click, is undone: the gradient stays as it was
        before the drag.
        """
        self._gradient_drag = None
        if not self._gradient_long_enough():
            self._gradient_points = self._gradient_before_drag
            if self._gradient_reported:
                self._report_gradient(self._gradient_points)
        self._update_pointer_feedback()
        self._view.update()

    def _fit_on_double_click(self) -> None:
        """
        Fit the image to the viewer. A double-click arrives after the press
        and release of its first click, and on some platforms after a second
        press too, so discard whatever those clicks painted.
        """
        self._cancel_stroke()
        if self._click_dot_committed and self.stroke_withdrawn_callback is not None:
            if self._pending_strokes:
                self._pending_strokes.pop()
            self.stroke_withdrawn_callback()
        self._click_dot_committed = False
        self.fit_to_viewer()

    def _cancel_stroke(self) -> None:
        was_active = self._stroke_active
        self._stroke_active = False
        self._stroke_points = []
        self._stroke_outline = None
        if was_active:
            self._view.update()

    def _rebuild_stroke_outline(self) -> None:
        width = max(self.brush_diameter * self.zoom, 1.0)
        points = [self._to_canvas(point) for point in self._stroke_points]
        self._stroke_outline = brush_outline(points, width)

    def _stroke_color(self, erase: bool) -> QColor:
        color = QColor(self.ERASE_COLOR if erase else self.ADD_COLOR)
        color.setAlpha(self.STROKE_ALPHA)
        return color

    # ----- repainting ----------------------------------------------------

    def _update_segment(self, start: QPointF, end: QPointF) -> None:
        pad = 4.0
        if self.tool == "brush":
            pad += self.brush_diameter * self.zoom / 2.0
        a = self.view_point(start)
        b = self.view_point(end)
        self._view.update(
            QRectF(
                min(a.x(), b.x()) - pad,
                min(a.y(), b.y()) - pad,
                abs(a.x() - b.x()) + 2.0 * pad,
                abs(a.y() - b.y()) + 2.0 * pad,
            ).toAlignedRect()
        )

    def _hover_rect(self, center: QPointF) -> QRect:
        radius = self.brush_diameter * self.zoom / 2.0 + 4.0
        return QRectF(
            center.x() - radius, center.y() - radius, 2.0 * radius, 2.0 * radius
        ).toAlignedRect()

    def _set_hover(self, point: QPointF | None) -> None:
        if self._hover is not None:
            self._view.update(self._hover_rect(self._hover))
        self._hover = None if point is None else QPointF(point)
        if point is not None:
            self._view.update(self._hover_rect(self._hover))

    def _zoomed_out_size(self) -> tuple[int, int]:
        return (
            max(1, int(round(self.source_image.width() * self.zoom))),
            max(1, int(round(self.source_image.height() * self.zoom))),
        )

    def _layer_scale(self) -> tuple[float, float]:
        """
        Scale from preview pixels to zoomed image coordinates. Below zoom 1
        it matches the whole-pixel size of the area-averaged image.
        """
        if self.zoom >= 1.0:
            return self.zoom, self.zoom
        width, height = self._zoomed_out_size()
        return (
            width / self.source_image.width(),
            height / self.source_image.height(),
        )

    def _draw_source(self, painter: QPainter) -> None:
        """Draw the source image, clipped to the paint area."""
        if self.zoom >= 1.0:
            self._draw_layer(painter, self.source_image)
            return
        size = self._zoomed_out_size()
        if self._zoomed_out is None or self._zoomed_out[0] != size:
            self._zoomed_out = (
                size,
                self.source_image.scaled(
                    size[0],
                    size[1],
                    Qt.AspectRatioMode.IgnoreAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                ),
            )
        painter.drawImage(0, 0, self._zoomed_out[1])

    def _draw_layer(self, painter: QPainter, image: QImage) -> None:
        """
        Draw a layer over the whole image, scaled from its own size. The
        painter's clip limits the work to the area being repainted.
        """
        scale_x, scale_y = self._layer_scale()
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.scale(
            scale_x * self.source_image.width() / max(image.width(), 1),
            scale_y * self.source_image.height() / max(image.height(), 1),
        )
        painter.drawImage(0, 0, image)
        painter.restore()

    def _paint_gradient(self, painter: QPainter) -> None:
        """
        Draw the gradient guide. Linear: the line from start to end, with the
        start and end bands drawn across the image. Radial: the edge circle,
        the solid center circle (dashed) and the radius. The start point is
        a filled dot and the end point a hollow one; the part under the
        pointer or being dragged is drawn larger.
        """
        start, end = self._gradient_points
        a, b = self._to_canvas(start), self._to_canvas(end)
        dx, dy = b.x() - a.x(), b.y() - a.y()
        length = float(np.hypot(dx, dy))
        active = self._gradient_drag or self._gradient_hover
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        lines: list[tuple[QPointF, QPointF]] = [(a, b)]
        # Radius, whether dashed, and whether highlighted.
        circles: list[tuple[float, bool, bool]] = []
        if self._gradient_shape == "linear" and length > 0.0:
            # Bands perpendicular to the line, long enough to cross the view.
            reach = 4.0 * max(self._view.width(), self._view.height())
            nx, ny = -dy / length * reach, dx / length * reach
            for point in (a, b):
                lines.append(
                    (QPointF(point.x() - nx, point.y() - ny), QPointF(point.x() + nx, point.y() + ny))
                )
        elif self._gradient_shape == "radial":
            circles.append((length, False, active == "resize"))
            if self._gradient_inner > 0.0:
                circles.append((length * self._gradient_inner, True, active == "inner"))
        for color, width in ((QColor(0, 0, 0, 170), 3.0), (self.ADD_COLOR, 1.0)):
            painter.setPen(QPen(color, width))
            for start_point, end_point in lines:
                painter.drawLine(start_point, end_point)
            for radius, dashed, highlighted in circles:
                pen = QPen(color, width + (1.5 if highlighted else 0.0))
                if dashed:
                    pen.setStyle(Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.drawEllipse(a, radius, radius)
        start_size = 6.5 if active in ("move", "inner") else 4.5
        end_size = 6.5 if active == "resize" else 4.5
        painter.setPen(QPen(QColor(0, 0, 0, 200), 1))
        painter.setBrush(self.ADD_COLOR)
        painter.drawEllipse(a, start_size, start_size)
        painter.setBrush(self.BACKGROUND)
        painter.setPen(QPen(self.ADD_COLOR, 2.0))
        painter.drawEllipse(b, end_size, end_size)
        painter.restore()

    def paint_view(self, painter: QPainter, rect: QRect) -> None:
        """
        Paint the exposed area: background, image, overlay, pending strokes,
        any stroke in progress, then the brush cursor.
        """
        painter.fillRect(rect, self.BACKGROUND)
        if self.source_image.isNull():
            return
        painter.save()
        painter.translate(self.offset)
        self._draw_source(painter)
        if self._overlay is not None:
            self._draw_layer(painter, self._overlay)
        if self._pending_strokes:
            painter.save()
            painter.scale(self.zoom, self.zoom)
            for area, erase in self._pending_strokes:
                painter.fillPath(area, self._stroke_color(erase))
            painter.restore()
        if (
            self._stroke_active
            and self.tool == "brush"
            and self._stroke_outline is not None
        ):
            painter.fillPath(self._stroke_outline, self._stroke_color(self._stroke_erase))
        if (
            self._stroke_active
            and self.tool == "lasso"
            and len(self._stroke_points) > 1
        ):
            color = self.ERASE_COLOR if self._stroke_erase else self.ADD_COLOR
            painter.setPen(QPen(color, 2))
            painter.drawPolyline(
                QPolygonF([self._to_canvas(point) for point in self._stroke_points])
            )
        if self._gradient_points is not None and self.tool == "gradient":
            self._paint_gradient(painter)
        painter.restore()
        if self.tool == "brush" and self._hover is not None:
            radius = self.brush_diameter * self.zoom / 2.0
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(0, 0, 0, 170), 3))
            painter.drawEllipse(self._hover, radius, radius)
            painter.setPen(
                QPen(
                    self.ERASE_COLOR if self._hover_erase else self.ADD_COLOR,
                    1,
                )
            )
            painter.drawEllipse(self._hover, radius, radius)


# ----- worker ----------------------------------------------------------------------


class CurvesWorker(QThread):
    """
    Computes previews and full-resolution results off the GUI thread.

    Preview requests coalesce: only the most recently submitted preview is
    computed, so dragging a curve point never queues up a backlog. A pending
    full-resolution job (sending to Siril or saving the mask) always takes
    priority over a pending preview.

    Previews start from the preview image with the applied steps replayed;
    the image after each step is kept (see STEP_CACHE_BYTES), so applying or
    undoing a step recomputes at most one. The latest preview mask and
    histogram are kept and reused while only the curves change, and the
    full-resolution working image is kept while the applied steps stay the
    same.
    """

    # Job id, result, mask (or None), histogram of the requested channel,
    # and the working image the curves were applied to.
    preview_done = pyqtSignal(int, object, object, object, object)
    preview_failed = pyqtSignal(int, str)
    push_done = pyqtSignal(object)
    push_failed = pyqtSignal(str)
    # Path of the mask file written.
    mask_done = pyqtSignal(str)
    mask_failed = pyqtSignal(str)
    status_changed = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._condition = threading.Condition()
        self._preview_job: tuple[int, dict] | None = None
        self._full_job: dict | None = None
        self._stopping = False
        # (base image, scale, mask settings) and the mask built from them.
        self._mask_inputs: tuple | None = None
        self._mask: np.ndarray | None = None
        # (base image, mask, channel) and their histogram.
        self._histogram_inputs: tuple | None = None
        self._histogram = None
        # (original image, steps) and the full-resolution working image.
        self._working_inputs: tuple | None = None
        self._working: np.ndarray | None = None
        # The preview image the applied steps start from, and per step the
        # step and the preview image after it (None once dropped from the cache).
        self._steps_base: np.ndarray | None = None
        self._step_images: list[tuple[Stage, np.ndarray | None]] = []

    def _preview_working(self, base: np.ndarray, scale: float, stages: tuple) -> np.ndarray:
        """The preview image with ``stages`` applied, reusing cached steps."""
        if self._steps_base is not base:
            self._steps_base, self._step_images = base, []
        kept = 0
        while (
            kept < min(len(self._step_images), len(stages))
            and self._step_images[kept][0] == stages[kept]
        ):
            kept += 1
        del self._step_images[kept:]
        # Resume from the latest image still cached.
        start, image = 0, base
        for index in range(kept - 1, -1, -1):
            if self._step_images[index][1] is not None:
                start, image = index + 1, self._step_images[index][1]
                break
        for index in range(start, len(stages)):
            image = apply_stage(image, stages[index], scale)
            if index < len(self._step_images):
                self._step_images[index] = (stages[index], image)
            else:
                self._step_images.append((stages[index], image))
        # Drop the oldest images beyond the cache size, keeping the latest.
        total = sum(cached.nbytes for _stage, cached in self._step_images if cached is not None)
        for index in range(len(self._step_images) - 1):
            if total <= STEP_CACHE_BYTES:
                break
            stage, cached = self._step_images[index]
            if cached is not None:
                total -= cached.nbytes
                self._step_images[index] = (stage, None)
        return image

    def _preview_mask(self, base: np.ndarray, scale: float, settings: MaskSettings):
        inputs = self._mask_inputs
        if inputs is None or inputs[0] is not base or inputs[1:] != (scale, settings):
            self._mask = build_mask(base, settings, scale)
            self._mask_inputs = (base, scale, settings)
        return self._mask

    def _preview_histogram(self, base: np.ndarray, mask, channel: str):
        inputs = self._histogram_inputs
        if (
            inputs is None
            or inputs[0] is not base
            or inputs[1] is not mask
            or inputs[2] != channel
        ):
            self._histogram = channel_histogram(base, channel, mask)
            self._histogram_inputs = (base, mask, channel)
        return self._histogram

    def _preview(self, job: dict):
        working = self._preview_working(job["base"], job["scale"], job["stages"])
        mask = self._preview_mask(working, job["scale"], job["mask"])
        histogram = self._preview_histogram(working, mask, job["channel"])
        result = render(working, job["curves"], mask)
        return result, mask, histogram, working

    def _working_image(self, base: np.ndarray, stages: tuple) -> np.ndarray:
        inputs = self._working_inputs
        if inputs is None or inputs[0] is not base or inputs[1] != stages:
            self._working = None
            if stages:
                self.status_changed.emit(
                    f"Applying {len(stages)} step{'' if len(stages) == 1 else 's'} "
                    "at full resolution…"
                )
            self._working = replay_stages(base, stages)
            self._working_inputs = (base, stages)
        return self._working

    def _full(self, job: dict) -> None:
        try:
            working = self._working_image(job["base"], job["stages"])
            if job["kind"] == "mask":
                self.status_changed.emit("Saving the mask at full resolution…")
                channels = 1 if job["single_channel"] else working.shape[2]
                save_mask_file(job["path"], full_mask(working, job["mask"]), channels)
                self.mask_done.emit(job["path"])
                return
            self.status_changed.emit("Applying the curves at full resolution…")
            output = finish_full(
                job["raw"], job["base"], working, job["scale"], job["curves"], job["mask"]
            )
            # The original changes once the result is sent; free the memory.
            self._working_inputs = self._working = None
            self.push_done.emit(output)
        finally:
            self.status_changed.emit("")

    def submit_preview(self, job_id: int, job: dict) -> None:
        with self._condition:
            self._preview_job = (job_id, job)
            self._condition.notify_all()

    def submit_full(self, job: dict) -> None:
        """
        Submit a full-resolution job: ``kind`` "send" (push_done with the
        output) or "mask" (writes the mask file, then mask_done).
        """
        with self._condition:
            self._full_job = job
            self._condition.notify_all()

    def stop(self) -> None:
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
        self.wait()

    def run(self) -> None:
        while True:
            with self._condition:
                while not (self._preview_job or self._full_job or self._stopping):
                    self._condition.wait()
                if self._stopping:
                    return
                full_job = self._full_job
                self._full_job = None
                preview_job = None
                if full_job is None:
                    preview_job = self._preview_job
                    self._preview_job = None

            if full_job is not None:
                try:
                    self._full(full_job)
                except Exception as exc:
                    message = str(exc) or type(exc).__name__
                    if full_job["kind"] == "mask":
                        self.mask_failed.emit(message)
                    else:
                        self.push_failed.emit(message)
            else:
                job_id, job = preview_job
                try:
                    result, mask, histogram, working = self._preview(job)
                except Exception as exc:
                    self.preview_failed.emit(job_id, str(exc) or type(exc).__name__)
                else:
                    self.preview_done.emit(job_id, result, mask, histogram, working)


# ----- window ----------------------------------------------------------------------


class MaskedCurvesWindow(QMainWindow):
    """Main window: controls on the left, preview on the right."""

    SEND_LABEL = "Send to Siril"
    # Preview requests wait this long for further changes, in milliseconds.
    PREVIEW_DELAY = 40

    def __init__(self, siril: s.SirilInterface):
        super().__init__()
        self.siril = siril
        self.setWindowTitle(APP_TITLE)
        self.resize(1280, 880)

        with self.siril.image_lock():
            image = self.siril.get_image()
            if image is None or image.data is None:
                raise RuntimeError("No image is currently loaded in Siril.")
            raw = np.array(image.data, copy=True)

        raw_hwc, self.layout = canonical_hwc(raw)
        if raw_hwc.shape[2] not in (1, 3):
            raise RuntimeError("Only mono and RGB images are supported.")
        self.color = raw_hwc.shape[2] == 3
        # Siril stores rows bottom-up (FITS convention). All processing runs in
        # top-down display order so the preview and the painted mask match
        # what Siril shows; on_push_done flips the result back.
        self.set_original(np.flipud(raw_hwc))
        if self.scale.input_clipped:
            self.siril.log(
                f"{APP_TITLE}: the float image contains values outside 0..1. "
                "They are clipped where the curves change pixels; other pixels "
                "are returned unchanged."
            )

        # One curve per channel; the identity curve changes nothing.
        self.curves: dict[str, tuple] = {key: IDENTITY_POINTS for key, _label in CHANNELS}
        # Painted mask strokes in full-resolution coordinates. Each edit
        # pushes the previous stroke tuple onto the undo history.
        self.mask_strokes: tuple[MaskStroke, ...] = ()
        self._mask_history: list[tuple[MaskStroke, ...]] = []
        self.file_mask: FileMask | None = None
        # Gradient start and end points in full-resolution pixels, or None
        # when there is no gradient.
        self.gradient_points: tuple | None = None
        # Steps applied in the window and not yet sent to Siril, in order.
        self.stages: list[Stage] = []
        # Mask of the latest preview at the preview resolution, or None when
        # the curves apply everywhere at full strength.
        self.preview_mask: np.ndarray | None = None
        self._processed_image: QImage | None = None
        self._mask_image: QImage | None = None
        self._overlay_image: QImage | None = None
        # Painted strokes stay drawn until the preview with this job id or a
        # later one arrives.
        self._clear_strokes_at_job: int | None = None
        self._busy = False

        self.settings_store = settings_store()
        self.saved_settings = load_settings(self.settings_store)
        self.set_preview_base(self.saved_settings["preview_resolution"])
        self.opened_linear = looks_linear(self.preview_base)
        # View state to restore when Space is released; None while Space is
        # not held.
        self._space_restore_view: bool | None = None

        self.viewer = ZoomPreview()
        self._create_controls()
        self._create_layout()

        self.worker = CurvesWorker(self)
        self.worker.status_changed.connect(self.on_worker_status)
        self.worker.preview_done.connect(self.on_preview_done)
        self.worker.preview_failed.connect(self.on_preview_failed)
        self.worker.push_done.connect(self.on_push_done)
        self.worker.push_failed.connect(self.on_push_failed)
        self.worker.mask_done.connect(self.on_mask_saved)
        self.worker.mask_failed.connect(self.on_mask_save_failed)
        self.worker.start()
        self._preview_job_id = 0
        # Space shows the original while held, wherever keyboard focus is.
        QApplication.instance().installEventFilter(self)

        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(self.PREVIEW_DELAY)
        self.timer.timeout.connect(self.request_preview)

        self._connect_signals()
        self.apply_settings(self.saved_settings)
        self.set_reset_values(self.saved_settings)
        self.show_channel()
        self.update_source_controls()
        self.update_mask_buttons()
        self.update_brush_size()
        self.update_hue_swatch()
        self.update_gradient_controls()
        self.clear_gradient_button.setEnabled(False)
        self.update_action_buttons()
        # The updates above schedule a preview; start it right away instead.
        self.timer.stop()
        self.request_preview()

    # ----- construction ------------------------------------------------------

    def _create_controls(self) -> None:
        defaults = DEFAULT_SETTINGS

        # Viewer toolbar.
        self.fit_button = QPushButton("Fit to viewer")
        self.fit_button.setToolTip(
            "Fit the whole image in the viewer. Double-clicking the image does "
            "the same."
        )
        self.preview_resolution_combo = QComboBox()
        for label, max_side in PREVIEW_RESOLUTIONS:
            self.preview_resolution_combo.addItem(label, max_side)
        self.preview_resolution_combo.setCurrentIndex(
            self.preview_resolution_combo.findData(defaults["preview_resolution"])
        )
        self.preview_resolution_combo.setToolTip(
            "Size of the preview image. Lower resolutions update faster. Send "
            "to Siril always applies the curves and mask at full resolution."
        )
        self.show_original_button = QPushButton("Show original")
        self.show_original_button.setCheckable(True)
        self.show_original_button.setToolTip(
            "Show the original image, without the applied steps and the "
            "curves. Hold Space to show it only while the key is down."
        )
        self.show_mask_checkbox = QCheckBox("Show mask")
        self.show_mask_checkbox.setToolTip(
            "Show the mask on the preview, in the style chosen next to this "
            "checkbox. M turns it on and off."
        )
        self.mask_style_combo = QComboBox()
        for key, label in MASK_STYLES:
            self.mask_style_combo.addItem(label, key)
        self.mask_style_combo.setToolTip(
            "How Show mask displays the mask. Choosing a style shows the mask.\n"
            "As overlay: tint the preview green where the curves apply, "
            "stronger where the mask is stronger.\n"
            "Mask only: show the mask itself, white where the curves apply "
            "fully and black where they have no effect."
        )
        self.save_mask_button = QPushButton("Save mask…")
        self.save_mask_button.setToolTip(
            "Save the current mask at full resolution to a 32-bit FITS file, "
            "as Mask only shows it: 1 where the curves apply fully, 0 where "
            "they have no effect. For a color image, choose the file type in "
            "the save dialog: 3 channels like the image, which PixelMath "
            "needs, or 1 channel. Load it again as a Mask file to reuse it."
        )

        # Curves.
        self.channel_combo = QComboBox()
        for key, label in CHANNELS:
            if self.color or key == "k":
                self.channel_combo.addItem(label if self.color else MONO_CHANNEL_LABEL, key)
        self.reset_channel_button = QPushButton("Reset")
        self.reset_channel_button.setToolTip("Reset the curve of the channel shown.")
        self.reset_curves_button = QPushButton("Reset all")
        self.reset_curves_button.setToolTip("Reset the curves of every channel.")
        self.curve_editor = CurveEditor()
        self.curve_editor.setToolTip(
            "Click to add a point and drag to move it. Right-click or "
            "double-click a point to remove it. Arrow keys nudge the selected "
            "point (Shift for larger steps); Delete removes it. Shift-click "
            "the preview to add a point at that pixel's value."
        )
        self.curve_readout = SecondaryLabel()
        self.curve_readout.setMinimumWidth(10)

        # Luminance range.
        self.luminance_checkbox = QCheckBox("Use")
        self.luminance_low_control = NumericControl(
            0.0, 1.0, 0.01, defaults["luminance_low"], 3
        )
        self.luminance_high_control = NumericControl(
            0.0, 1.0, 0.01, defaults["luminance_high"], 3
        )
        self.luminance_transition_control = NumericControl(
            0.0, 0.5, 0.01, defaults["luminance_transition"], 3
        )
        self.luminance_invert_checkbox = QCheckBox("Invert")

        # Color range.
        self.color_checkbox = QCheckBox("Use")
        self.hue_control = NumericControl(0.0, 360.0, 1.0, defaults["hue"], 0, "°")
        self.hue_swatch = QLabel()
        self.hue_swatch.setFixedSize(22, 22)
        self.pick_hue_button = QPushButton("Pick from image")
        self.pick_hue_button.setCheckable(True)
        self.pick_hue_button.setToolTip(
            "Click the preview to set the hue from the color there."
        )
        self.hue_width_control = NumericControl(
            0.0, 360.0, 1.0, defaults["hue_width"], 0, "°"
        )
        self.hue_transition_control = NumericControl(
            0.0, 180.0, 1.0, defaults["hue_transition"], 0, "°"
        )
        self.min_saturation_control = NumericControl(
            0.0, 1.0, 0.01, defaults["min_saturation"], 2
        )
        self.color_invert_checkbox = QCheckBox("Invert")
        self.color_note = SecondaryLabel("Color range needs an RGB image.")
        self.color_note.setWordWrap(True)

        # Mask file.
        self.file_checkbox = QCheckBox("Use")
        self.load_file_button = QPushButton("Load…")
        self.load_file_button.setToolTip(
            "Load an image to use as the mask, such as a star mask. Any format "
            "Siril opens works; color images use their luminance. The image "
            "must show the same frame and crop. A binned or drizzled copy is "
            "resized to fit."
        )
        self.file_name_label = SecondaryLabel("No file loaded")
        self.file_name_label.setWordWrap(True)
        self.file_invert_checkbox = QCheckBox("Invert")

        # Painted.
        self.painted_checkbox = QCheckBox("Use")
        self.pan_button = QPushButton("Pan")
        self.lasso_button = QPushButton("Lasso")
        self.brush_button = QPushButton("Brush")
        self.mask_tool_group = QButtonGroup(self)
        for tool_name, button in (
            ("pan", self.pan_button),
            ("lasso", self.lasso_button),
            ("brush", self.brush_button),
        ):
            button.setCheckable(True)
            button.setProperty("tool_name", tool_name)
            self.mask_tool_group.addButton(button)
        self.pan_button.setChecked(True)
        self.pan_button.setToolTip(
            "Drag the image to move around. With any tool, middle-drag or "
            "Cmd/Ctrl-drag also pans."
        )
        self.lasso_button.setToolTip(
            "Drag on the image to outline an area. Releasing closes the outline."
        )
        self.brush_button.setToolTip(
            "Paint on the image with a round brush. [ and ] change the brush size."
        )
        self.add_button = QPushButton("Add")
        self.erase_button = QPushButton("Erase")
        self.mask_paint_group = QButtonGroup(self)
        for button in (self.add_button, self.erase_button):
            button.setCheckable(True)
            self.mask_paint_group.addButton(button)
        self.add_button.setChecked(True)
        self.add_button.setToolTip(
            "Lasso and brush strokes add to the painted area. Hold Option/Alt "
            "while starting a stroke to erase instead."
        )
        self.erase_button.setToolTip(
            "Lasso and brush strokes remove from the painted area. Hold "
            "Option/Alt while starting a stroke to add instead."
        )
        self.brush_size_control = NumericControl(
            2, 1000, 1, defaults["brush_size"], 0, " px"
        )
        self.undo_mask_button = QPushButton("Undo")
        self.undo_mask_button.setToolTip("Undo the last painted edit (Cmd/Ctrl+Z).")
        self.clear_mask_button = QPushButton("Clear")
        self.clear_mask_button.setToolTip(
            "Remove all painted areas. Undo brings them back."
        )
        self.painted_invert_checkbox = QCheckBox("Invert")

        # Gradient.
        self.gradient_checkbox = QCheckBox("Use")
        self.gradient_shape_combo = QComboBox()
        for key, label in GRADIENT_SHAPES:
            self.gradient_shape_combo.addItem(label, key)
        self.gradient_edit_button = QPushButton("Edit")
        self.gradient_edit_button.setCheckable(True)
        self.gradient_edit_button.setToolTip(
            "Edit the gradient on the image. Drag the filled dot (the center, "
            "or a linear gradient's start) to move it. Drag the hollow dot, or "
            "a radial gradient's edge circle, to resize it. Drag the dashed "
            "circle to set the solid center; Option/Alt-drag the center to "
            "start one. Drag anywhere else to draw a new gradient: radial from "
            "its center to its edge, linear from where the mask is kept in "
            "full to where it has faded out. Click Edit again to stop editing."
        )
        self.clear_gradient_button = QPushButton("Clear")
        self.clear_gradient_button.setToolTip(
            "Remove the gradient, so it no longer fades the mask. With Edit "
            "on, drag on the image to draw a new one."
        )
        self.gradient_inner_control = NumericControl(
            0, ZoomPreview.MAX_SOLID_CENTER * 100, 1, defaults["gradient_inner"], 0, "%"
        )
        self.gradient_invert_checkbox = QCheckBox("Invert")

        # Mask options.
        self.combine_combo = QComboBox()
        for key, label in COMBINE_MODES:
            self.combine_combo.addItem(label, key)
        self.mask_invert_checkbox = QCheckBox("Invert mask")
        self.mask_invert_checkbox.setToolTip(
            "Apply the curves where the combined mask is off instead of where "
            "it is on. With no source in use, nothing is selected."
        )
        self.grow_control = NumericControl(-200, 200, 1, defaults["grow"], 0, " px")
        self.blur_control = NumericControl(
            0, BLUR_MAX, 1, defaults["blur"], 0, " px", slider_power=3.0
        )
        self.strength_control = NumericControl(0, 100, 1, defaults["strength"], 0, "%")

        # Actions.
        self.reset_button = QPushButton("Reset to defaults")
        self.reset_button.setToolTip(
            "Restore every setting to its default and stop using the mask "
            "sources. The curves, the painted areas and the loaded mask file "
            "are kept."
        )
        self.reset_saved_button = QPushButton("Reset to saved")
        self.reset_saved_button.setToolTip(
            "Restore the settings last saved with Save settings and stop using "
            "the mask sources. The curves, the painted areas and the loaded "
            "mask file are kept."
        )
        self.save_settings_button = QPushButton("Save settings")
        self.save_settings_button.setToolTip(
            f"Save the mask and preview settings. {APP_TITLE} opens with them "
            "next time. The curves, which sources are in use, Invert, the "
            "painted areas and the mask file are not saved."
        )
        self.push_button = QPushButton(self.SEND_LABEL)
        self.push_button.setMinimumHeight(42)
        self.push_button.setStyleSheet(
            "QPushButton { background-color: #238636; color: white; "
            "font-weight: bold; padding: 8px 16px; border-radius: 4px; }"
            "QPushButton:disabled { background-color: #5c6f61; }"
        )
        self.close_button = QPushButton("Close")
        self.close_button.setMinimumHeight(42)
        self.apply_button = QPushButton("Apply")
        self.apply_button.setMinimumHeight(42)
        self.undo_apply_button = QPushButton("Undo apply")
        self.undo_apply_button.setMinimumHeight(42)
        self.undo_apply_button.setToolTip(
            "Remove the last applied step and put its curves and mask back "
            "for editing. Curves being edited are replaced."
        )
        self.steps_label = SecondaryLabel()
        self.pixel_readout = SecondaryLabel()
        self.pixel_readout.setMinimumWidth(10)

    def add_form_row(
        self, form: QFormLayout, label_text: str, field, tooltip: str
    ) -> QLabel:
        """Add a labeled row, showing ``tooltip`` on the label and the field."""
        label = QLabel(label_text)
        label.setToolTip(tooltip)
        if isinstance(field, QWidget):
            field.setToolTip(tooltip)
        form.addRow(label, field)
        self._form_labels.append(label)
        return label

    @staticmethod
    def button_row(*widgets: QWidget) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(4)
        for widget in widgets:
            row.addWidget(widget)
        return row

    def _source_section(
        self, title: str, tooltip: str, checkbox: QCheckBox, form: QFormLayout
    ) -> CollapsibleSection:
        checkbox.setToolTip(f"Use the {title.lower()} in the mask.")
        section = CollapsibleSection(title, tooltip, expanded=False)
        section.add_header_widget(checkbox)
        section.set_content_layout(form)
        return section

    def _create_layout(self) -> None:
        # Row labels of every section, sized alike so the controls line up.
        self._form_labels: list[QLabel] = []
        identity = QLabel(
            f"<div style='font-size: 22px; font-weight: bold;'>{APP_TITLE}</div>"
            f"<div>Version {APP_VERSION} · {APP_AUTHOR}</div>"
        )
        identity.setTextFormat(Qt.TextFormat.RichText)
        identity.setWordWrap(True)
        identity.setStyleSheet("QLabel { padding: 6px 4px 4px 4px; }")
        self.input_note = QLabel(
            "This image looks linear (unstretched). Curves are meant for "
            "stretched images: stretch it in Siril first."
        )
        self.input_note.setWordWrap(True)
        self.input_note.setStyleSheet(
            "QLabel { color: #d29922; font-weight: bold; padding: 0 4px 6px 4px; }"
        )
        self.input_note.setVisible(self.opened_linear)

        # Curves.
        curves_layout = QVBoxLayout()
        channel_row = QHBoxLayout()
        channel_row.setSpacing(4)
        channel_row.addWidget(self.channel_combo, 1)
        channel_row.addWidget(self.reset_channel_button)
        channel_row.addWidget(self.reset_curves_button)
        self.channel_combo.setToolTip(
            "The channel whose curve is shown. A dot marks channels with a "
            "curve. Curves apply in this order: Red, Green and Blue, then "
            "RGB/K (each color channel), Lightness and Saturation."
            if self.color
            else "The image's single channel."
        )
        curves_layout.addLayout(channel_row)
        curves_layout.addWidget(self.curve_editor)
        curves_layout.addWidget(self.curve_readout)
        self.curves_section = CollapsibleSection(
            "Curves", "Show or hide the curve editor."
        )
        self.curves_section.set_content_layout(curves_layout)

        # Luminance range.
        luminance_form = QFormLayout()
        self.add_form_row(
            luminance_form,
            "Low",
            self.luminance_low_control,
            "Darkest luminance fully selected. Luminance is the Rec. 709 "
            "weighted sum of the pixel's red, green and blue values, as in "
            "the readout under the preview.",
        )
        self.add_form_row(
            luminance_form,
            "High",
            self.luminance_high_control,
            "Brightest luminance fully selected.",
        )
        self.add_form_row(
            luminance_form,
            "Transition",
            self.luminance_transition_control,
            "Width of the soft edge beyond Low and High, over which the "
            "selection fades to nothing. 0 gives a hard edge.",
        )
        luminance_form.addRow(self.luminance_invert_checkbox)
        self.luminance_invert_checkbox.setToolTip(
            "Select the pixels outside the range instead."
        )
        self.luminance_section = self._source_section(
            "Luminance range",
            "Select pixels by brightness.",
            self.luminance_checkbox,
            luminance_form,
        )

        # Color range.
        color_form = QFormLayout()
        hue_row = QHBoxLayout()
        hue_row.setSpacing(6)
        hue_row.addWidget(self.hue_control, 1)
        hue_row.addWidget(self.hue_swatch)
        hue_widget = QWidget()
        hue_widget.setLayout(hue_row)
        hue_row.setContentsMargins(0, 0, 0, 0)
        self.add_form_row(
            color_form,
            "Hue",
            hue_widget,
            "Center of the selected hues: red 0°, yellow 60°, green 120°, cyan "
            "180°, blue 240°, magenta 300°. Pick from image sets it from the "
            "preview.",
        )
        self.add_form_row(
            color_form,
            "Width",
            self.hue_width_control,
            "Range of hues fully selected, centered on Hue.",
        )
        self.add_form_row(
            color_form,
            "Transition",
            self.hue_transition_control,
            "Hues beyond the width fade out over this many degrees.",
        )
        self.add_form_row(
            color_form,
            "Min. saturation",
            self.min_saturation_control,
            "Pixels less saturated than this are selected partially and gray "
            "pixels not at all, since nearly gray pixels have no reliable hue. "
            "Saturation is as in the readout under the preview.",
        )
        color_form.addRow(self.button_row(self.pick_hue_button, self.color_invert_checkbox))
        self.color_invert_checkbox.setToolTip("Select the other hues instead.")
        color_form.addRow(self.color_note)
        self.color_note.setVisible(not self.color)
        self.color_section = self._source_section(
            "Color range",
            "Select pixels by hue and saturation.",
            self.color_checkbox,
            color_form,
        )

        # Mask file.
        file_form = QFormLayout()
        file_form.addRow(self.button_row(self.load_file_button, self.file_invert_checkbox))
        file_form.addRow(self.file_name_label)
        self.file_invert_checkbox.setToolTip(
            "Select where the mask image is dark instead."
        )
        self.file_section = self._source_section(
            "Mask file",
            "Select pixels by the brightness of another image, such as a star mask.",
            self.file_checkbox,
            file_form,
        )

        # Painted.
        painted_form = QFormLayout()
        self.add_form_row(
            painted_form,
            "Tool",
            self.button_row(self.pan_button, self.lasso_button, self.brush_button),
            "Choose how dragging on the image works: pan, outline an area, or "
            "paint with a brush.",
        )
        self.add_form_row(
            painted_form,
            "Paint",
            self.button_row(self.add_button, self.erase_button),
            "Whether lasso and brush strokes add to or erase from the painted "
            "area. Hold Option/Alt while starting a stroke to use the other.",
        )
        self.add_form_row(
            painted_form,
            "Brush size",
            self.brush_size_control,
            "Brush diameter in full-resolution pixels. [ and ] change it.",
        )
        painted_form.addRow(
            self.button_row(
                self.undo_mask_button, self.clear_mask_button, self.painted_invert_checkbox
            )
        )
        self.painted_invert_checkbox.setToolTip(
            "Select everything except the painted areas."
        )
        painted_help = SecondaryLabel(
            "Painted areas are selected. With nothing painted, nothing is."
        )
        painted_help.setWordWrap(True)
        painted_form.addRow(painted_help)
        self.painted_section = self._source_section(
            "Painted",
            "Select areas drawn with a lasso or a brush.",
            self.painted_checkbox,
            painted_form,
        )

        # Gradient.
        gradient_form = QFormLayout()
        self.add_form_row(
            gradient_form,
            "Shape",
            self.button_row(self.gradient_shape_combo, self.gradient_edit_button),
            "Radial: full at the center, fading out toward the edge circle. "
            "Linear: full at the start line, fading out toward the end line. "
            "Edit moves, resizes or redraws the gradient on the image.",
        )
        self.add_form_row(
            gradient_form,
            "Solid center",
            self.gradient_inner_control,
            "Part of the radius, from the center, where a radial gradient "
            "keeps the mask in full before it starts to fade. With Edit on, "
            "drag the dashed circle on the image, or Option/Alt-drag the "
            "center, to set it.",
        )
        gradient_form.addRow(
            self.button_row(self.clear_gradient_button, self.gradient_invert_checkbox)
        )
        self.gradient_invert_checkbox.setToolTip(
            "Reverse the gradient: fade in toward the edge or end line instead."
        )
        gradient_help = SecondaryLabel(
            "The gradient fades the mask built from the sources above. Used "
            "alone, it is the mask."
        )
        gradient_help.setWordWrap(True)
        gradient_form.addRow(gradient_help)
        self.gradient_section = self._source_section(
            "Gradient",
            "Fade the mask with a linear or radial gradient.",
            self.gradient_checkbox,
            gradient_form,
        )
        self.gradient_checkbox.setToolTip("Fade the mask with the gradient.")

        # Mask options.
        options_form = QFormLayout()
        self.add_form_row(
            options_form,
            "Combine",
            self.combine_combo,
            "How the sources in use combine.\n"
            "Intersect: a pixel is selected as much as the least selecting "
            "source selects it (the sources are multiplied).\n"
            "Union: a pixel is selected as much as the most selecting source "
            "selects it.\n"
            "With no source in use, the whole image is selected.",
        )
        options_form.addRow(self.mask_invert_checkbox)
        self.add_form_row(
            options_form,
            "Grow/shrink",
            self.grow_control,
            "Grow the selected area by this many full-resolution pixels, or "
            "shrink it with a negative value.",
        )
        self.add_form_row(
            options_form,
            "Blur",
            self.blur_control,
            "Gaussian blur of the mask, which feathers its edges: the standard "
            "deviation in full-resolution pixels. The slider's scale favors "
            "small values; type a value for exact control.",
        )
        self.add_form_row(
            options_form,
            "Strength",
            self.strength_control,
            "How strongly the curves apply where the mask is fully on. Lower "
            "values blend the result with the original.",
        )
        self.options_section = CollapsibleSection(
            "Mask options", "Show or hide how the mask sources combine and are refined."
        )
        self.options_section.set_content_layout(options_form)

        left = QVBoxLayout()
        left.addWidget(identity)
        left.addWidget(self.input_note)
        left.addWidget(self.curves_section)
        left.addWidget(self.luminance_section)
        left.addWidget(self.color_section)
        left.addWidget(self.file_section)
        left.addWidget(self.painted_section)
        left.addWidget(self.gradient_section)
        left.addWidget(self.options_section)
        left.addSpacing(6)
        left.addLayout(
            self.button_row(
                self.reset_button, self.reset_saved_button, self.save_settings_button
            )
        )
        left.addStretch(1)
        left_widget = QWidget()
        left_widget.setLayout(left)
        # Size hints are only accurate once the style has polished the
        # widgets (fonts, margins), so polish the panel before measuring it.
        left_widget.ensurePolished()
        label_width = max(label.sizeHint().width() for label in self._form_labels)
        for label in self._form_labels:
            label.setMinimumWidth(label_width)
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setWidget(left_widget)
        left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # Wide enough for every section expanded, plus a vertical scroll bar,
        # so nothing is ever clipped. Collapsed sections do not count toward
        # size hints, so measure with them briefly expanded.
        sources = (
            self.luminance_section,
            self.color_section,
            self.file_section,
            self.painted_section,
            self.gradient_section,
        )
        for section in sources:
            section.set_expanded(True)
        panel_width = max(
            400,
            left_widget.minimumSizeHint().width()
            + left_scroll.verticalScrollBar().sizeHint().width(),
        )
        for section in sources:
            section.set_expanded(False)
        left_scroll.setMinimumWidth(panel_width)
        left_scroll.setMaximumWidth(max(panel_width, 460))

        toolbar = QHBoxLayout()
        toolbar.addWidget(self.fit_button)
        toolbar.addWidget(self.preview_resolution_combo)
        toolbar.addWidget(self.show_original_button)
        toolbar.addSpacing(8)
        toolbar.addWidget(self.show_mask_checkbox)
        toolbar.addWidget(self.mask_style_combo)
        toolbar.addWidget(self.save_mask_button)
        toolbar.addStretch(1)

        actions = QHBoxLayout()
        actions.addWidget(self.steps_label, 1)
        actions.addWidget(self.undo_apply_button)
        actions.addWidget(self.apply_button)
        actions.addSpacing(12)
        actions.addWidget(self.close_button)
        actions.addWidget(self.push_button)

        viewer_column = QVBoxLayout()
        viewer_column.addLayout(toolbar)
        viewer_column.addWidget(self.viewer, 1)
        viewer_column.addWidget(self.pixel_readout)
        viewer_column.addLayout(actions)

        root = QHBoxLayout()
        root.addWidget(left_scroll, 0)
        root.addLayout(viewer_column, 1)
        central = QWidget()
        central.setLayout(root)
        self.setCentralWidget(central)

        # Create the status bar up front so status messages do not shift the
        # layout when they first appear.
        self.shortcut_hint = SecondaryLabel(
            "Space: show original  ·  M: show mask  ·  Shift-click: add curve "
            "point  ·  Double-click: fit  ·  Wheel: zoom  ·  Cmd/Ctrl-drag: pan"
        )
        self.shortcut_hint.setContentsMargins(0, 0, 6, 0)
        self.statusBar().addPermanentWidget(self.shortcut_hint)

    def mask_setting_controls(self) -> tuple:
        """Controls whose changes alter the mask."""
        return (
            self.luminance_checkbox,
            self.luminance_low_control,
            self.luminance_high_control,
            self.luminance_transition_control,
            self.luminance_invert_checkbox,
            self.color_checkbox,
            self.hue_control,
            self.hue_width_control,
            self.hue_transition_control,
            self.min_saturation_control,
            self.color_invert_checkbox,
            self.painted_checkbox,
            self.painted_invert_checkbox,
            self.file_checkbox,
            self.file_invert_checkbox,
            self.gradient_checkbox,
            self.gradient_shape_combo,
            self.gradient_inner_control,
            self.gradient_invert_checkbox,
            self.combine_combo,
            self.mask_invert_checkbox,
            self.grow_control,
            self.blur_control,
            self.strength_control,
        )

    def _connect_signals(self) -> None:
        for control in self.mask_setting_controls():
            if isinstance(control, QComboBox):
                control.currentIndexChanged.connect(self.schedule_preview)
            elif isinstance(control, QCheckBox):
                control.toggled.connect(self.schedule_preview)
            else:
                control.valueChanged.connect(self.schedule_preview)
        for checkbox in (
            self.luminance_checkbox,
            self.color_checkbox,
            self.painted_checkbox,
            self.file_checkbox,
            self.gradient_checkbox,
        ):
            checkbox.toggled.connect(self.on_source_toggled)
        self.gradient_shape_combo.currentIndexChanged.connect(self.update_gradient_controls)
        self.gradient_inner_control.valueChanged.connect(self.update_gradient_guide)
        self.gradient_edit_button.toggled.connect(self.on_gradient_edit_toggled)
        self.gradient_checkbox.toggled.connect(self.on_gradient_toggled)
        self.clear_gradient_button.clicked.connect(self.clear_gradient)
        self.hue_control.valueChanged.connect(self.update_hue_swatch)
        self.pick_hue_button.toggled.connect(self.on_pick_hue_toggled)
        self.load_file_button.clicked.connect(self.on_load_mask_file)

        self.channel_combo.currentIndexChanged.connect(self.on_channel_changed)
        self.reset_channel_button.clicked.connect(self.reset_channel)
        self.reset_curves_button.clicked.connect(self.reset_all_curves)
        self.curve_editor.pointsChanged.connect(self.on_curve_edited)
        self.curve_editor.hovered.connect(self.on_curve_hovered)

        self.viewer.stroke_committed_callback = self.on_mask_stroke
        self.viewer.stroke_withdrawn_callback = self.undo_mask_edit
        self.viewer.click_callback = self.on_viewer_click
        self.viewer.pointer_callback = self.on_viewer_pointer
        self.viewer.gradient_changed_callback = self.on_gradient_changed
        self.viewer.gradient_inner_callback = (
            lambda fraction: self.gradient_inner_control.setValue(round(fraction * 100.0))
        )
        self.mask_tool_group.buttonToggled.connect(self.on_mask_tool_toggled)
        self.mask_tool_group.buttonClicked.connect(
            lambda _button: self.gradient_edit_button.setChecked(False)
        )
        self.erase_button.toggled.connect(self.viewer.set_erase_mode)
        self.brush_size_control.valueChanged.connect(self.update_brush_size)
        self.undo_mask_button.clicked.connect(self.undo_mask_edit)
        self.clear_mask_button.clicked.connect(self.clear_mask)
        QShortcut(QKeySequence.StandardKey.Undo, self).activated.connect(
            self.on_undo_shortcut
        )
        QShortcut(QKeySequence("["), self).activated.connect(
            lambda: self.step_brush_size(1.0 / BRUSH_SIZE_STEP)
        )
        QShortcut(QKeySequence("]"), self).activated.connect(
            lambda: self.step_brush_size(BRUSH_SIZE_STEP)
        )
        QShortcut(QKeySequence("M"), self).activated.connect(self.show_mask_checkbox.toggle)

        self.preview_resolution_combo.currentIndexChanged.connect(
            self.update_preview_resolution
        )
        self.show_original_button.toggled.connect(self.update_show_original)
        self.show_mask_checkbox.toggled.connect(self.on_mask_view_changed)
        self.mask_style_combo.currentIndexChanged.connect(self.on_mask_view_changed)
        # Only a style the user chooses turns the mask on.
        self.mask_style_combo.activated.connect(
            lambda _index: self.show_mask_checkbox.setChecked(True)
        )
        self.fit_button.clicked.connect(self.viewer.fit_to_viewer)
        self.reset_button.clicked.connect(lambda: self.reset_controls(DEFAULT_SETTINGS))
        self.reset_saved_button.clicked.connect(
            lambda: self.reset_controls(self.saved_settings)
        )
        self.save_settings_button.clicked.connect(self.save_current_settings)
        self.save_mask_button.clicked.connect(self.on_save_mask)
        self.apply_button.clicked.connect(self.apply_step)
        self.undo_apply_button.clicked.connect(self.undo_step)
        self.push_button.clicked.connect(self.push_to_siril)
        self.close_button.clicked.connect(self.close)

    # ----- window events -------------------------------------------------------

    def closeEvent(self, event) -> None:
        if self.stages:
            count = len(self.stages)
            answer = QMessageBox.question(
                self,
                APP_TITLE,
                f"{count} applied step{'' if count == 1 else 's'} "
                f"{'has' if count == 1 else 'have'} not been sent to Siril. "
                "Close and discard "
                f"{'it' if count == 1 else 'them'}?",
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Discard:
                event.ignore()
                return
        QApplication.instance().removeEventFilter(self)
        self.worker.stop()
        super().closeEvent(event)

    def eventFilter(self, watched, event) -> bool:
        """
        Hold Space to show the original image. The key is consumed while this
        window is active so it never also presses a focused button, toggles a
        checkbox or edits a value box.

        Holding the pan key (Command on macOS, Ctrl elsewhere) is passed to
        the viewer, wherever keyboard focus is, so its cursor shows the pan
        hand. The key still reaches its target, so shortcuts such as Cmd+Z
        keep working.

        Tooltips of this window's widgets are shown wrapped (see
        wrap_tooltip).
        """
        etype = event.type()
        if (
            etype == QEvent.Type.ToolTip
            and isinstance(watched, QWidget)
            and watched.toolTip()
            and watched.window() is self
        ):
            QToolTip.showText(
                event.globalPos(),
                wrap_tooltip(watched.toolTip()),
                watched,
                QRect(),
                watched.toolTipDuration(),
            )
            return True
        if (
            etype in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease)
            and event.key() == Qt.Key.Key_Space
            and self.isActiveWindow()
            and QApplication.activePopupWidget() is None
        ):
            if not event.isAutoRepeat():
                if etype == QEvent.Type.KeyPress:
                    self.begin_original_peek()
                else:
                    self.end_original_peek()
            return True
        if (
            etype in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease)
            and event.key() == Qt.Key.Key_Control
            and self.isActiveWindow()
        ):
            self.viewer.set_pan_key_held(etype == QEvent.Type.KeyPress)
        if (
            etype in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease)
            and event.key() == Qt.Key.Key_Shift
            and self.isActiveWindow()
        ):
            self.viewer.set_pick_key_held(etype == QEvent.Type.KeyPress)
        if etype == QEvent.Type.WindowDeactivate and watched is self:
            # Key releases go elsewhere once the window loses focus.
            self.end_original_peek()
            self.viewer.set_pan_key_held(False)
            self.viewer.set_pick_key_held(False)
        return super().eventFilter(watched, event)

    def begin_original_peek(self) -> None:
        if self._space_restore_view is not None:
            return
        self._space_restore_view = self.show_original_button.isChecked()
        self.show_original_button.setChecked(True)

    def end_original_peek(self) -> None:
        if self._space_restore_view is None:
            return
        restore_view = self._space_restore_view
        self._space_restore_view = None
        self.show_original_button.setChecked(restore_view)

    # ----- image -----------------------------------------------------------------

    def set_original(self, raw_hwc: np.ndarray) -> None:
        """Use ``raw_hwc`` (top-down rows, the image's own data type) as the original."""
        self.raw_hwc = raw_hwc
        self.base_full, self.scale = normalize_image(raw_hwc)

    # ----- curves ----------------------------------------------------------------

    def current_channel(self) -> str:
        return str(self.channel_combo.currentData())

    def channel_color(self, key: str) -> QColor:
        return QColor(*CHANNEL_COLORS[key])

    def show_channel(self) -> None:
        """Show the current channel's curve in the editor."""
        key = self.current_channel()
        self.curve_editor.set_points(self.curves[key], self.channel_color(key))
        self.curve_editor.set_markers([])
        self.show_curve_readout(None)

    def on_channel_changed(self, *_args) -> None:
        self.show_channel()
        # The histogram is computed for the channel shown.
        self.schedule_preview()

    def on_curve_edited(self) -> None:
        self.curves[self.current_channel()] = self.curve_editor.points()
        self.curves_changed()

    def curves_changed(self) -> None:
        self.update_channel_labels()
        self.update_action_buttons()
        self.schedule_preview()

    def update_channel_labels(self) -> None:
        """Mark channels whose curve changes something with a dot."""
        for index in range(self.channel_combo.count()):
            key = self.channel_combo.itemData(index)
            label = CHANNEL_LABELS[key] if self.color else MONO_CHANNEL_LABEL
            if not is_identity_curve(self.curves[key]):
                label += "  •"
            self.channel_combo.setItemText(index, label)

    def reset_channel(self) -> None:
        self.curves[self.current_channel()] = IDENTITY_POINTS
        self.show_channel()
        self.curves_changed()

    def reset_all_curves(self) -> None:
        self.curves = {key: IDENTITY_POINTS for key, _label in CHANNELS}
        self.show_channel()
        self.curves_changed()

    def has_active_curves(self) -> bool:
        return bool(active_channels(self.curves, self.color))

    def on_curve_hovered(self, values) -> None:
        self.show_curve_readout(values)

    def show_curve_readout(self, values) -> None:
        if values is None:
            point = self.curve_editor.selected_point()
            if point is None:
                self.curve_readout.setText(
                    "Click to add a point · Right-click a point to remove it"
                )
                return
            values = point
        x, y = values
        self.curve_readout.setText(f"Input {x:.3f}  →  Output {y:.3f}")

    # ----- mask sources ------------------------------------------------------------

    def mask_settings(self) -> MaskSettings:
        """The mask settings shown, in full-resolution units."""
        luminance_source = None
        if self.luminance_checkbox.isChecked():
            luminance_source = LuminanceRange(
                self.luminance_low_control.value(),
                self.luminance_high_control.value(),
                self.luminance_transition_control.value(),
                self.luminance_invert_checkbox.isChecked(),
            )
        color_source = None
        if self.color and self.color_checkbox.isChecked():
            color_source = ColorRange(
                self.hue_control.value(),
                self.hue_width_control.value(),
                self.hue_transition_control.value(),
                self.min_saturation_control.value(),
                self.color_invert_checkbox.isChecked(),
            )
        painted_source = None
        if self.painted_checkbox.isChecked():
            painted_source = PaintedMask(
                self.mask_strokes, self.painted_invert_checkbox.isChecked()
            )
        file_source = None
        if self.file_checkbox.isChecked() and self.file_mask is not None:
            file_source = (self.file_mask, self.file_invert_checkbox.isChecked())
        gradient_source = None
        if self.gradient_checkbox.isChecked() and self.gradient_points is not None:
            start, end = self.gradient_points
            gradient_source = GradientMask(
                str(self.gradient_shape_combo.currentData()),
                start,
                end,
                self.gradient_inner_control.value() / 100.0,
                self.gradient_invert_checkbox.isChecked(),
            )
        return MaskSettings(
            luminance=luminance_source,
            color=color_source,
            painted=painted_source,
            gradient=gradient_source,
            file=file_source,
            combine=str(self.combine_combo.currentData()),
            invert=self.mask_invert_checkbox.isChecked(),
            grow=self.grow_control.value(),
            blur=self.blur_control.value(),
            strength=self.strength_control.value() / 100.0,
        )

    def restore_mask_settings(self, settings: MaskSettings) -> None:
        """
        Show ``settings`` in the controls. The parameters of a source not in
        use are left as they are.
        """
        luminance_source = settings.luminance
        self.luminance_checkbox.setChecked(luminance_source is not None)
        if luminance_source is not None:
            self.luminance_low_control.setValue(luminance_source.low)
            self.luminance_high_control.setValue(luminance_source.high)
            self.luminance_transition_control.setValue(luminance_source.transition)
            self.luminance_invert_checkbox.setChecked(luminance_source.invert)
        color_source = settings.color
        if self.color:
            self.color_checkbox.setChecked(color_source is not None)
        if color_source is not None:
            self.hue_control.setValue(color_source.hue)
            self.hue_width_control.setValue(color_source.width)
            self.hue_transition_control.setValue(color_source.transition)
            self.min_saturation_control.setValue(color_source.min_saturation)
            self.color_invert_checkbox.setChecked(color_source.invert)
        painted_source = settings.painted
        self.painted_checkbox.setChecked(painted_source is not None)
        if painted_source is not None:
            if painted_source.strokes != self.mask_strokes:
                self._mask_history.append(self.mask_strokes)
                self.mask_strokes = painted_source.strokes
                self.viewer.clear_pending_strokes()
                self.update_mask_buttons()
            self.painted_invert_checkbox.setChecked(painted_source.invert)
        gradient_source = settings.gradient
        self.gradient_checkbox.setChecked(gradient_source is not None)
        if gradient_source is not None:
            self.set_gradient_points((gradient_source.start, gradient_source.end))
            self.gradient_shape_combo.setCurrentIndex(
                self.gradient_shape_combo.findData(gradient_source.shape)
            )
            self.gradient_inner_control.setValue(gradient_source.inner * 100.0)
            self.gradient_invert_checkbox.setChecked(gradient_source.invert)
        file_source = settings.file
        if file_source is not None:
            self.set_file_mask(file_source[0])
            self.file_invert_checkbox.setChecked(file_source[1])
        self.file_checkbox.setChecked(file_source is not None)
        self.combine_combo.setCurrentIndex(self.combine_combo.findData(settings.combine))
        self.mask_invert_checkbox.setChecked(settings.invert)
        self.grow_control.setValue(settings.grow)
        self.blur_control.setValue(settings.blur)
        self.strength_control.setValue(settings.strength * 100.0)

    def source_sections(self) -> tuple:
        """(checkbox, section) of every mask source."""
        return (
            (self.luminance_checkbox, self.luminance_section),
            (self.color_checkbox, self.color_section),
            (self.file_checkbox, self.file_section),
            (self.painted_checkbox, self.painted_section),
            (self.gradient_checkbox, self.gradient_section),
        )

    def on_source_toggled(self, checked: bool) -> None:
        """Using a source opens its section."""
        sender = self.sender()
        for checkbox, section in self.source_sections():
            if checkbox is sender and checked:
                section.set_expanded(True)
        self.update_source_controls()

    def update_source_controls(self) -> None:
        """
        Gray out the controls of sources not in use. The painted areas are
        kept while Painted is off, and the Pan tool is chosen; the gradient
        is kept while Gradient is off, and editing it stops.
        """
        for checkbox, section in self.source_sections():
            section.content.setEnabled(checkbox.isChecked())
        # A mask file can be loaded before the source is in use; loading it
        # puts it in use.
        self.file_section.content.setEnabled(True)
        self.file_invert_checkbox.setEnabled(self.file_checkbox.isChecked())
        if not self.color:
            self.color_checkbox.setEnabled(False)
        if not self.painted_checkbox.isChecked():
            self.pan_button.setChecked(True)
        if not self.gradient_checkbox.isChecked():
            self.gradient_edit_button.setChecked(False)

    # ----- gradient ----------------------------------------------------------------

    def update_gradient_controls(self, *_args) -> None:
        """Solid center applies to radial gradients only."""
        radial = self.gradient_shape_combo.currentData() == "radial"
        self.gradient_inner_control.setEnabled(radial)
        self.update_gradient_guide()

    def update_gradient_guide(self, *_args) -> None:
        """Show the gradient in the viewer, for the Edit tool."""
        radial = self.gradient_shape_combo.currentData() == "radial"
        points = None
        if self.gradient_points is not None:
            ratio = self.displayed_scale()
            points = tuple(QPointF(x * ratio, y * ratio) for x, y in self.gradient_points)
        self.viewer.set_gradient(
            str(self.gradient_shape_combo.currentData()),
            self.gradient_inner_control.value() / 100.0 if radial else 0.0,
            points,
        )

    def default_gradient_points(self) -> tuple:
        """A radial gradient centered on the image, with a radius of a third
        of the shorter side, in full-resolution pixels."""
        height, width = self.base_full.shape[:2]
        return (
            (width / 2.0, height / 2.0),
            (width / 2.0, height / 2.0 + min(height, width) / 3.0),
        )

    def set_gradient_points(self, points: tuple | None) -> None:
        """Set the gradient in full-resolution pixels, or None for no gradient."""
        self.gradient_points = points
        self.clear_gradient_button.setEnabled(points is not None)
        self.update_gradient_guide()
        self.schedule_preview()

    def on_gradient_toggled(self, checked: bool) -> None:
        """Using the gradient with none placed places one in the middle."""
        if checked and self.gradient_points is None:
            self.set_gradient_points(self.default_gradient_points())

    def clear_gradient(self) -> None:
        self.set_gradient_points(None)
        if self.gradient_edit_button.isChecked():
            self.show_gradient_edit_hint()

    def show_gradient_edit_hint(self) -> None:
        if self.gradient_points is None:
            message = "Drag on the preview to draw a gradient."
        elif self.gradient_shape_combo.currentData() == "radial":
            message = (
                "Center: move · Edge: resize · Dashed circle: solid center · "
                "Elsewhere: redraw"
            )
        else:
            message = "Filled dot: move · Hollow dot: resize · Elsewhere: redraw"
        self.statusBar().showMessage(message, 8000)

    def on_gradient_edit_toggled(self, checked: bool) -> None:
        if checked:
            self.viewer.set_tool("gradient")
            self.show_gradient_edit_hint()
        else:
            self.viewer.set_tool(self.mask_tool_group.checkedButton().property("tool_name"))
            self.statusBar().clearMessage()

    def on_gradient_changed(self, points) -> None:
        """The gradient being edited, in the pixels of the image on screen, or None."""
        if points is not None:
            inverse = 1.0 / self.displayed_scale()
            points = tuple((x * inverse, y * inverse) for x, y in points)
        self.gradient_points = points
        self.clear_gradient_button.setEnabled(points is not None)
        self.schedule_preview()

    def update_hue_swatch(self, *_args) -> None:
        color = QColor.fromHsvF((self.hue_control.value() % 360.0) / 360.0, 0.85, 0.95)
        self.hue_swatch.setStyleSheet(
            f"QLabel {{ background-color: {color.name()}; "
            "border: 1px solid palette(mid); border-radius: 3px; }"
        )

    def on_pick_hue_toggled(self, checked: bool) -> None:
        self.viewer.set_pick_armed(checked)
        if checked:
            self.statusBar().showMessage("Click the preview to pick a hue.")
        else:
            self.statusBar().clearMessage()

    def pick_hue(self, x: int, y: int) -> None:
        """Set the hue from the average color around preview pixel (x, y)."""
        r = HUE_PICK_RADIUS
        patch = self.preview_working[
            max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1
        ].reshape(-1, 3)
        mean = patch.mean(axis=0).reshape(1, 1, 3)
        _value, saturation = value_saturation(mean)
        if float(saturation[0, 0]) <= 0.0:
            self.statusBar().showMessage("That pixel is gray; it has no hue.", 5000)
            return
        self.hue_control.setValue(round(float(hue_degrees(mean)[0, 0])) % 360)
        self.color_checkbox.setChecked(True)

    # ----- mask file -------------------------------------------------------------

    def on_load_mask_file(self) -> None:
        folder = ""
        with contextlib.suppress(Exception):
            folder = self.siril.get_siril_wd() or ""
        path, _file_filter = QFileDialog.getOpenFileName(
            self, "Load mask image", folder, MASK_FILE_FILTER
        )
        if path:
            self.load_mask_file(path)

    def load_mask_file(self, path: str) -> bool:
        """Load the image at ``path`` as the mask file and use it."""
        try:
            image = self.siril.load_image_from_file(path)
            if image is None or image.data is None:
                raise ValueError("Siril could not read the file.")
            data = mask_from_image_data(image.data, self.base_full.shape[:2])
        except Exception as exc:
            QMessageBox.warning(
                self, APP_TITLE, f"Could not load the mask image:\n\n{exc}"
            )
            return False
        self.set_file_mask(FileMask(data, os.path.basename(path)), path)
        self.file_checkbox.setChecked(True)
        self.schedule_preview()
        return True

    def set_file_mask(self, file_mask: FileMask, path: str | None = None) -> None:
        if file_mask is self.file_mask:
            return
        self.file_mask = file_mask
        self.file_name_label.setText(file_mask.name)
        self.file_name_label.setToolTip(path or file_mask.name)

    # ----- painted mask ----------------------------------------------------------

    def on_mask_stroke(
        self, kind: str, points: list[tuple[float, float]], erase: bool
    ) -> None:
        # Strokes arrive in the pixels of the image on screen, which lags the
        # Preview resolution setting until the new preview is ready; store
        # them in full-resolution coordinates.
        inverse = 1.0 / self.displayed_scale()
        stroke = MaskStroke(
            kind=kind,
            points=tuple((x * inverse, y * inverse) for x, y in points),
            erase=erase,
            diameter=self.brush_size_control.value() if kind == "brush" else 0.0,
        )
        self.apply_mask_edit(self.mask_strokes + (stroke,))

    def apply_mask_edit(self, strokes: tuple[MaskStroke, ...]) -> None:
        self._mask_history.append(self.mask_strokes)
        self.mask_strokes = strokes
        self.painted_changed()

    def undo_mask_edit(self) -> None:
        if not self._mask_history:
            return
        self.mask_strokes = self._mask_history.pop()
        self.viewer.clear_pending_strokes()
        self.painted_changed()

    def on_undo_shortcut(self) -> None:
        if self.painted_checkbox.isChecked():
            self.undo_mask_edit()

    def clear_mask(self) -> None:
        if self.mask_strokes:
            self.apply_mask_edit(())

    def painted_changed(self) -> None:
        """Preview the painted edit at once; pending strokes show until it arrives."""
        self.update_mask_buttons()
        self.timer.stop()
        self.request_preview()
        self._clear_strokes_at_job = self._preview_job_id

    def update_mask_buttons(self) -> None:
        self.undo_mask_button.setEnabled(bool(self._mask_history))
        self.clear_mask_button.setEnabled(bool(self.mask_strokes))

    def on_mask_tool_toggled(self, button: QPushButton, checked: bool) -> None:
        # While the gradient is being edited, the painting tool takes over
        # when Edit is turned off.
        if checked and not self.gradient_edit_button.isChecked():
            self.viewer.set_tool(button.property("tool_name"))

    def displayed_scale(self) -> float:
        """Pixels of the image on screen per full-resolution pixel."""
        shown = self.viewer.source_image
        if shown.isNull():
            return self.preview_scale
        return shown.width() / self.base_full.shape[1]

    def update_brush_size(self, *_args) -> None:
        self.viewer.set_brush_diameter(
            self.brush_size_control.value() * self.displayed_scale()
        )

    def step_brush_size(self, factor: float) -> None:
        if not self.painted_checkbox.isChecked():
            return
        self.brush_size_control.setValue(
            float(
                np.clip(
                    round(self.brush_size_control.value() * factor),
                    self.brush_size_control.spin.minimum(),
                    self.brush_size_control.spin.maximum(),
                )
            )
        )

    # ----- viewer input ----------------------------------------------------------

    def preview_pixel(self, point: QPointF) -> tuple[int, int]:
        """Column and row in the preview image of a point on the image shown."""
        ratio = self.preview_scale / self.displayed_scale()
        height, width = self.preview_base.shape[:2]
        x = int(np.clip(point.x() * ratio, 0, width - 1))
        y = int(np.clip(point.y() * ratio, 0, height - 1))
        return x, y

    def channel_value(self, pixel: np.ndarray, key: str) -> float:
        """A single pixel's value in a channel; RGB/K uses its luminance."""
        rgb = pixel.reshape(1, 1, -1)
        if key == "k":
            return float(luminance(rgb)[0, 0])
        return float(channel_values(rgb, key)[0, 0])

    def on_viewer_click(self, point: QPointF, modifiers) -> bool:
        """Pick a hue, or with Shift add a curve point at the pixel's value."""
        x, y = self.preview_pixel(point)
        if self.pick_hue_button.isChecked():
            self.pick_hue_button.setChecked(False)
            self.pick_hue(x, y)
            return True
        if modifiers & Qt.KeyboardModifier.ShiftModifier:
            value = self.channel_value(self.preview_working[y, x], self.current_channel())
            self.curve_editor.add_point_at(value)
            return True
        return False

    def on_viewer_pointer(self, point: QPointF | None) -> None:
        """Read out the pixel under the pointer and mark it on the curve."""
        if point is None:
            self.pixel_readout.setText("")
            self.curve_editor.set_markers([])
            return
        x, y = self.preview_pixel(point)
        pixel = self.preview_working[y, x]
        rgb = pixel.reshape(1, 1, -1)
        parts = []
        if self.color:
            parts.append(f"R {pixel[0]:.3f}  G {pixel[1]:.3f}  B {pixel[2]:.3f}")
            parts.append(f"Luminance {float(luminance(rgb)[0, 0]):.3f}")
            _value, saturation = value_saturation(rgb)
            if float(saturation[0, 0]) > 0.0:
                parts.append(f"Hue {float(hue_degrees(rgb)[0, 0]):.0f}°")
            parts.append(f"Saturation {float(saturation[0, 0]):.2f}")
        else:
            parts.append(f"Value {pixel[0]:.3f}")
        mask = self.preview_mask
        if mask is None:
            parts.append("Mask 1.00")
        elif mask.shape == self.preview_base.shape[:2]:
            parts.append(f"Mask {float(mask[y, x]):.2f}")
        self.pixel_readout.setText("  ·  ".join(parts))

        key = self.current_channel()
        if key == "k" and self.color:
            markers = [
                (float(pixel[index]), self.channel_color(channel))
                for index, channel in enumerate("rgb")
            ]
        else:
            markers = [(self.channel_value(pixel, key), self.channel_color(key))]
        self.curve_editor.set_markers(markers)

    # ----- settings ----------------------------------------------------------------

    def numeric_setting_controls(self) -> dict[str, NumericControl]:
        """The slider controls of the saved settings, by setting name."""
        return {
            "luminance_low": self.luminance_low_control,
            "luminance_high": self.luminance_high_control,
            "luminance_transition": self.luminance_transition_control,
            "hue": self.hue_control,
            "hue_width": self.hue_width_control,
            "hue_transition": self.hue_transition_control,
            "min_saturation": self.min_saturation_control,
            "brush_size": self.brush_size_control,
            "gradient_inner": self.gradient_inner_control,
            "grow": self.grow_control,
            "blur": self.blur_control,
            "strength": self.strength_control,
        }

    def current_settings(self) -> dict:
        """The control values that are saved between sessions."""
        settings = {
            key: control.value() for key, control in self.numeric_setting_controls().items()
        }
        settings["preview_resolution"] = int(self.preview_resolution_combo.currentData())
        settings["show_mask"] = self.show_mask_checkbox.isChecked()
        settings["mask_style"] = str(self.mask_style_combo.currentData())
        settings["combine_mode"] = str(self.combine_combo.currentData())
        settings["gradient_shape"] = str(self.gradient_shape_combo.currentData())
        return settings

    def apply_settings(self, settings: dict) -> None:
        """Set the saved controls; numeric values are clamped to their ranges."""
        for key, control in self.numeric_setting_controls().items():
            control.setValue(settings[key])
        self.preview_resolution_combo.setCurrentIndex(
            self.preview_resolution_combo.findData(settings["preview_resolution"])
        )
        self.mask_style_combo.setCurrentIndex(
            self.mask_style_combo.findData(settings["mask_style"])
        )
        self.show_mask_checkbox.setChecked(settings["show_mask"])
        self.combine_combo.setCurrentIndex(
            self.combine_combo.findData(settings["combine_mode"])
        )
        self.gradient_shape_combo.setCurrentIndex(
            self.gradient_shape_combo.findData(settings["gradient_shape"])
        )

    def set_reset_values(self, settings: dict) -> None:
        """Make double-clicking each slider restore its value in ``settings``."""
        for key, control in self.numeric_setting_controls().items():
            control.setResetValue(settings[key])

    def save_current_settings(self) -> None:
        settings = self.current_settings()
        if save_settings(self.settings_store, settings):
            self.saved_settings = settings
            self.set_reset_values(settings)
            self.statusBar().showMessage("Settings saved.", 4000)
        else:
            message = f"Could not save the settings to {self.settings_store.fileName()}."
            self.siril.log(f"{APP_TITLE}: {message}")
            self.statusBar().showMessage(message, 8000)

    def reset_controls(self, settings: dict) -> None:
        """
        Apply ``settings`` and stop using the mask sources and Invert. The
        curves, applied steps, painted areas, gradient position and loaded
        mask file are kept.
        """
        self.apply_settings(settings)
        for checkbox in (
            self.luminance_checkbox,
            self.color_checkbox,
            self.painted_checkbox,
            self.file_checkbox,
            self.gradient_checkbox,
            self.luminance_invert_checkbox,
            self.color_invert_checkbox,
            self.painted_invert_checkbox,
            self.file_invert_checkbox,
            self.gradient_invert_checkbox,
            self.mask_invert_checkbox,
        ):
            checkbox.setChecked(False)
        for _checkbox, section in self.source_sections():
            section.set_expanded(False)
        self.pan_button.setChecked(True)
        self.add_button.setChecked(True)
        self.show_original_button.setChecked(False)
        self.schedule_preview()

    # ----- preview ---------------------------------------------------------------

    def mask_view(self) -> str:
        """How the preview shows the mask: "hidden", "overlay" or "mask"."""
        if not self.show_mask_checkbox.isChecked():
            return "hidden"
        return str(self.mask_style_combo.currentData())

    def schedule_preview(self, *_args) -> None:
        self.timer.start()

    def on_worker_status(self, message: str) -> None:
        if message:
            self.statusBar().showMessage(message)
        else:
            self.statusBar().clearMessage()

    def set_preview_base(self, requested: int) -> None:
        """
        Build the preview image for a Preview resolution choice: the longest
        side in pixels, or 0 for full resolution.
        """
        max_side = max(self.base_full.shape[:2]) if requested == 0 else requested
        shape = preview_shape(self.base_full.shape[:2], max_side)
        self.preview_base = resample(self.base_full, shape)
        # The preview image with the applied steps, which the curves apply
        # to; it follows each preview.
        self.preview_working = self.preview_base
        self.preview_scale = self.preview_base.shape[1] / self.base_full.shape[1]
        self._original_image = to_qimage(self.preview_base)
        self._processed_image = None
        self._preview_resolution = requested

    def update_preview_resolution(self, *_args) -> None:
        requested = int(self.preview_resolution_combo.currentData())
        if requested == self._preview_resolution:
            return
        self.set_preview_base(requested)
        # The viewer keeps the current image, and the view, until the new
        # preview is ready; the original appears at once if it is showing.
        if self.show_original_button.isChecked():
            self.show_current_view()
        self.schedule_preview()

    def update_show_original(self, checked: bool) -> None:
        self.show_original_button.setText(
            "Showing original" if checked else "Show original"
        )
        self.show_current_view()

    def on_mask_view_changed(self, *_args) -> None:
        self.build_mask_images()
        self.show_current_view()

    def display_mask(self) -> np.ndarray:
        """The latest preview mask, with None shown as fully selected."""
        if self.preview_mask is not None:
            return self.preview_mask
        return np.ones(self.preview_base.shape[:2], dtype=np.float32)

    def build_mask_images(self) -> None:
        """Build the display image the mask view needs from the latest mask."""
        view = self.mask_view()
        self._overlay_image = (
            mask_overlay_image(self.display_mask()) if view == "overlay" else None
        )
        self._mask_image = (
            to_qimage(self.display_mask()[..., None]) if view == "mask" else None
        )

    def show_current_view(self) -> None:
        """
        Show the original, the mask or the latest processed preview, with the
        overlay if chosen. Until a processed preview exists at the current
        resolution, the original stands in.
        """
        original = self.show_original_button.isChecked()
        view = self.mask_view()
        overlay = None
        if original or self._processed_image is None:
            image = self._original_image
        elif view == "mask" and self._mask_image is not None:
            image = self._mask_image
        else:
            image = self._processed_image
            if view == "overlay":
                overlay = self._overlay_image
        self.viewer.set_source_image(image)
        self.viewer.set_overlay(overlay)

    def request_preview(self) -> None:
        self._preview_job_id += 1
        self.worker.submit_preview(
            self._preview_job_id,
            dict(
                base=self.preview_base,
                stages=tuple(self.stages),
                scale=self.preview_scale,
                curves=dict(self.curves),
                mask=self.mask_settings(),
                channel=self.current_channel(),
            ),
        )

    def on_preview_done(
        self, job_id: int, result: np.ndarray, mask, histogram, working: np.ndarray
    ) -> None:
        if job_id != self._preview_job_id:
            return
        self.preview_working = working
        self.preview_mask = mask
        self._processed_image = to_qimage(result)
        self.build_mask_images()
        self.curve_editor.set_histogram(histogram)
        self.show_current_view()
        if self._clear_strokes_at_job is not None and job_id >= self._clear_strokes_at_job:
            self.viewer.clear_pending_strokes()
            self._clear_strokes_at_job = None

    def on_preview_failed(self, job_id: int, message: str) -> None:
        if job_id != self._preview_job_id:
            return
        self.viewer.clear_pending_strokes()
        self.statusBar().showMessage(f"Preview error: {message}")

    # ----- applied steps ---------------------------------------------------------

    def update_action_buttons(self) -> None:
        """Enable the step, send and save buttons for the current state."""
        active = self.has_active_curves()
        count = len(self.stages)
        idle = not self._busy
        self.apply_button.setEnabled(active and idle)
        self.apply_button.setToolTip(
            "Apply the curves through the current mask to the working image, "
            "then reset the curves for the next step, which can use a "
            "different mask. Nothing is sent to Siril until Send to Siril."
            if active
            else "Edit a curve first: every curve is a straight line, which "
            "changes nothing."
        )
        self.undo_apply_button.setEnabled(count > 0 and idle)
        self.save_mask_button.setEnabled(idle)
        self.push_button.setEnabled((active or count > 0) and idle)
        if active or count:
            self.push_button.setToolTip(
                "Apply the applied steps and the curves being edited at full "
                "resolution and send the result to Siril as one undoable step."
            )
        else:
            self.push_button.setToolTip(
                "Edit a curve first: every curve is a straight line, which "
                "changes nothing."
            )
        if count:
            self.steps_label.setText(
                f"{count} step{'' if count == 1 else 's'} applied, not yet sent to Siril"
            )
        else:
            self.steps_label.setText("")

    def reset_curves_for_next_step(self) -> None:
        self.curves = {key: IDENTITY_POINTS for key, _label in CHANNELS}
        self.show_channel()
        self.update_channel_labels()

    def apply_step(self) -> None:
        """Keep the curves, through the current mask, as an applied step."""
        if self._busy or not self.has_active_curves():
            return
        self.stages.append(Stage.create(self.curves, self.mask_settings()))
        # The preview on screen already shows the step applied; the next one
        # starts from it with straight curves.
        self.reset_curves_for_next_step()
        self.update_action_buttons()
        self.timer.stop()
        self.request_preview()
        self.statusBar().showMessage(
            f"Step {len(self.stages)} applied. The curves are reset for the next "
            "step; Undo apply steps back.",
            8000,
        )

    def undo_step(self) -> None:
        """Remove the last applied step and show its curves and mask for editing."""
        if self._busy or not self.stages:
            return
        stage = self.stages.pop()
        self.curves = {key: IDENTITY_POINTS for key, _label in CHANNELS}
        self.curves.update(stage.curve_dict())
        self.restore_mask_settings(stage.mask)
        self.show_channel()
        self.update_channel_labels()
        self.update_action_buttons()
        self.timer.stop()
        self.request_preview()
        self.statusBar().showMessage(
            f"Step {len(self.stages) + 1} removed. Its curves and mask are back "
            "for editing.",
            8000,
        )

    def step_summary(self, stage: Stage) -> str:
        channels = ", ".join(
            CHANNEL_LABELS[key] if self.color else MONO_CHANNEL_LABEL
            for key in active_channels(stage.curve_dict(), self.color)
        )
        sources = stage.mask.sources()
        mask = ", ".join(sources) if sources else "whole image"
        return f"curves {channels}; mask {mask}"

    # ----- save mask ---------------------------------------------------------------

    def on_save_mask(self) -> None:
        """
        Ask for a file and a file type, confirm replacing an existing file,
        and save the mask. Declining to replace reopens the dialog.
        """
        if self._busy:
            return
        folder = ""
        with contextlib.suppress(Exception):
            folder = self.siril.get_siril_wd() or ""
        formats = ("image", "single") if self.base_full.shape[2] == 3 else ("single",)
        remembered = str(self.settings_store.value(MASK_FORMAT_SETTING, formats[0]))
        chosen = remembered if remembered in formats else formats[0]
        suggested = os.path.join(folder, "mask.fit")
        while True:
            # The window asks before replacing a file once the extension is
            # settled, so the dialog's own check is turned off.
            path, chosen_filter = QFileDialog.getSaveFileName(
                self,
                "Save mask",
                suggested,
                ";;".join(MASK_SAVE_FILTERS[key] for key in formats),
                MASK_SAVE_FILTERS[chosen],
                QFileDialog.Option.DontConfirmOverwrite,
            )
            if not path:
                return
            if not path.lower().endswith(FITS_EXTENSIONS):
                path += ".fit"
            chosen = next(
                (key for key in formats if MASK_SAVE_FILTERS[key] == chosen_filter), chosen
            )
            if not os.path.exists(path) or self.confirm_replace(path):
                break
            suggested = path
        if len(formats) > 1:
            self.settings_store.setValue(MASK_FORMAT_SETTING, chosen)
            self.settings_store.sync()
        self.save_mask(path, single_channel=chosen == "single")

    def confirm_replace(self, path: str) -> bool:
        """Ask whether to replace the existing file at ``path``."""
        answer = QMessageBox.question(
            self,
            APP_TITLE,
            f"“{os.path.basename(path)}” already exists in "
            f"{os.path.dirname(path) or os.getcwd()}.\n\nReplace it?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def save_mask(self, path: str, single_channel: bool = False) -> None:
        """
        Build the current mask at full resolution and write it to ``path``,
        with one channel or with the image's number of channels.
        """
        if self._busy:
            return
        self._busy = True
        self.update_action_buttons()
        self.worker.submit_full(
            dict(
                kind="mask",
                path=path,
                single_channel=single_channel,
                base=self.base_full,
                stages=tuple(self.stages),
                mask=self.mask_settings(),
            )
        )

    def on_mask_saved(self, path: str) -> None:
        self._busy = False
        self.update_action_buttons()
        self.siril.log(f"{APP_TITLE}: saved the mask to {path}.")
        self.statusBar().showMessage(f"Mask saved to {path}.", 10000)

    def on_mask_save_failed(self, message: str) -> None:
        self._busy = False
        self.update_action_buttons()
        self.siril.log(f"{APP_TITLE} error: could not save the mask: {message}")
        QMessageBox.warning(self, APP_TITLE, f"Could not save the mask:\n\n{message}")

    # ----- send to Siril -----------------------------------------------------------

    def push_to_siril(self) -> None:
        if self._busy or not (self.has_active_curves() or self.stages):
            return
        self._busy = True
        self.update_action_buttons()
        self.push_button.setText("Applying at full resolution…")
        settings = self.mask_settings()
        self._pushed_steps = list(self.stages)
        if self.has_active_curves():
            self._pushed_steps.append(Stage.create(self.curves, settings))
        self.worker.submit_full(
            dict(
                kind="send",
                raw=self.raw_hwc,
                base=self.base_full,
                scale=self.scale,
                stages=tuple(self.stages),
                curves=dict(self.curves),
                mask=settings,
            )
        )

    def pass_summary(self) -> str:
        """What was sent, for Siril's log."""
        steps = self._pushed_steps
        if len(steps) == 1:
            return self.step_summary(steps[0])
        return f"{len(steps)} steps: " + " | ".join(
            f"{index}) {self.step_summary(stage)}" for index, stage in enumerate(steps, 1)
        )

    def on_push_done(self, output_hwc: np.ndarray) -> None:
        try:
            # Return to Siril's bottom-up row order.
            output = restore_layout(np.flipud(output_hwc), self.layout)
            with self.siril.image_lock():
                shape = self.siril.get_image_shape()
                expected = (self.raw_hwc.shape[2],) + self.raw_hwc.shape[:2]
                if shape is None or tuple(shape) != expected:
                    raise RuntimeError(
                        f"The image loaded in Siril changed while {APP_TITLE} was open."
                    )
                self.siril.undo_save_state(UNDO_LABEL)
                self.siril.set_image_pixeldata(np.ascontiguousarray(output))
            self.siril.log(f"{APP_TITLE}: applied {self.pass_summary()}.")
        except Exception as exc:
            self.siril.log(f"{APP_TITLE} error: {exc}")
            QMessageBox.critical(self, APP_TITLE, f"Could not send the result:\n\n{exc}")
        else:
            self.start_next_pass(output_hwc)
        finally:
            self._busy = False
            self.push_button.setText(self.SEND_LABEL)
            self.update_action_buttons()

    def start_next_pass(self, output_hwc: np.ndarray) -> None:
        """
        Keep the result sent to Siril as the new original, clear the applied
        steps and reset the curves. The mask settings stay; masks computed
        from the image follow the new original.
        """
        self.set_original(np.ascontiguousarray(output_hwc))
        self.set_preview_base(self._preview_resolution)
        self.stages = []
        self.reset_curves_for_next_step()
        self.show_current_view()
        self.statusBar().showMessage(
            "Sent to Siril as one step; Undo in Siril reverts it. The curves are "
            "reset for another pass.",
            10000,
        )
        self.schedule_preview()

    def on_push_failed(self, message: str) -> None:
        self.siril.log(f"{APP_TITLE} error: {message}")
        QMessageBox.critical(self, APP_TITLE, f"Could not compute the result:\n\n{message}")
        self._busy = False
        self.push_button.setText(self.SEND_LABEL)
        self.update_action_buttons()


def main() -> int:
    siril = s.SirilInterface()
    try:
        siril.connect()
        siril.cmd("requires", "1.4.0")

        # Siril 1.4 runs scripts in their own process, so this script always
        # owns the Qt event loop.
        app = QApplication.instance()
        if app is None:
            app = QApplication(sys.argv)

        window = MaskedCurvesWindow(siril)
        window.show()
        window.raise_()
        window.activateWindow()

        return app.exec()

    except Exception as exc:
        message = f"{exc}\n\n{traceback.format_exc()}"
        try:
            siril.error_messagebox(f"{APP_TITLE}: {message[:1000]}")
        except Exception:
            print(message, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
