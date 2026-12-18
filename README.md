# Masked Curves

A Python script for [Siril](https://siril.org/) that applies tone curves to an
image through a mask. You build the mask from a luminance range, a color range,
painted areas and a mask file, in any combination, faded by an optional
gradient. You adjust the curves against a live preview, apply them as steps in
the window, each through its own mask, and send the result back to Siril as a
single undoable step.

![The Masked Curves window: the RGB/K curve over the image's histogram, the mask source sections, and a live preview of a spiral galaxy](docs/images/masked-curves-window.jpg)

## Features

- Curves for **RGB/K**, **red**, **green**, **blue**, **lightness** (CIE L*,
  which brightens or darkens without shifting color) and **saturation**. Curves
  pass smoothly through their points without overshooting them, and moving an
  end point inward clips the shadows or highlights.
- Four mask sources, usable together:
  - **Luminance range**: pixels within a brightness range, with a soft
    transition.
  - **Color range**: pixels near a hue and above a minimum saturation, with a
    picker that takes the hue from the image.
  - **Painted**: areas drawn with a lasso or a resizable brush, with erase and
    undo.
  - **Mask file**: any image Siril can open, such as a star mask.
- Each source can be inverted. Sources combine by intersection or union, and
  the combined mask can be inverted, grown or shrunk, blurred (Gaussian, up to
  1000 px) and scaled by a strength.
- A **linear or radial gradient**, dragged on the preview, fades the mask, or
  is the mask on its own.
- **Save mask** writes the mask at full resolution to a FITS file, for
  PixelMath or to load again later.
- The curve editor shows the current channel's histogram, with the pixels under
  the mask highlighted. Hovering over the preview marks the pixel's value on the
  curve and reads out its color, luminance, hue, saturation and mask values.
  Shift-click the preview to add a curve point at that pixel's value.
- Preview with wheel zoom, panning and double-click to fit, and Space to
  compare with the original. **Show mask** (or M) displays the mask as a green
  overlay or on its own.
- **Apply** bakes the curves, through the current mask, into the window's
  working image and resets the curves for the next step, which can use a
  different mask. **Undo apply** steps back and puts the step's curves and mask
  back for editing.
- **Send to Siril** applies every step at full resolution as one undo step in
  Siril. The window keeps the result as its new original for further work.
- Pixels the curves leave unchanged, including every pixel outside the mask,
  go back to Siril bit-identical.
- Saves the mask and preview settings on request and opens with them next time.

## Requirements

- Siril 1.4.0 or later, with Python scripting (sirilpy).
- scipy and PyQt6. The script installs both into Siril's Python environment on
  first run.
- A mono or RGB image, 16-bit or 32-bit. Curves are meant for stretched images;
  the window notes when an image looks linear.

## Installation

### Download

Download `Masked_Curves.py` from the
[latest release](https://github.com/damienstuart/Siril-Masked-Curves/releases/latest),
or directly with this link:
[Masked_Curves.py](https://github.com/damienstuart/Siril-Masked-Curves/releases/latest/download/Masked_Curves.py).

From a terminal:

```sh
curl -LO https://github.com/damienstuart/Siril-Masked-Curves/releases/latest/download/Masked_Curves.py
```

The [releases page](https://github.com/damienstuart/Siril-Masked-Curves/releases)
lists every version and its changes.

To run the development version instead, clone the repository. The `main`
branch can contain changes that are not yet released.

```sh
git clone https://github.com/damienstuart/Siril-Masked-Curves.git
```

### Install in Siril

1. Put `Masked_Curves.py` in a folder listed under **Preferences → Scripts** in
   Siril, or add the cloned repository's folder to that list.
2. Refresh the scripts list.
3. Run **Masked_Curves** from the **Scripts** menu.

To update, replace `Masked_Curves.py` with the file from a newer release. Saved
settings are stored separately and are kept.

## Usage

1. Load a stretched image in Siril and run Masked Curves.
2. Build the mask. Tick **Use** on one or more mask sources and adjust them.
   Click **Show mask** above the preview, or press M, to see what the mask
   selects: **As overlay** tints the selected areas green, and **Mask only**
   shows the mask itself, white where the curves apply fully and black where
   they have no effect. Click it or press M again to hide the mask. The readout
   under the preview shows the mask value of the pixel under the pointer. With
   no source in use, the curves apply to the whole image.
3. Shape the curves. Pick a channel, click the curve to add points and drag
   them. Shift-click the preview to add a point at the value of a feature you
   want to change. While Shift is held, the pointer over the preview is a
   crosshair, whatever the tool, marking the pixel a click picks.
4. Hold **Space** to compare with the original.
5. Click **Apply** to keep this step. The curves reset, and the next step
   starts from the result: change the mask, shape new curves and apply again.
   **Undo apply** removes the last step and puts its curves and mask back, so
   you can adjust and apply it again. Masks built from the image, such as a
   luminance range, use the image as the earlier steps left it.
6. Click **Send to Siril**. Every applied step, plus any curves still being
   edited, is applied at full resolution and sent as one step; **Undo** in
   Siril reverts it. The window stays open with the result as its new
   original.
7. Click **Close** when done. If applied steps have not been sent, the window
   asks before discarding them.

To use the mask elsewhere, click **Save mask…** above the preview. It writes
the current mask at full resolution, as **Mask only** shows it, to a 32-bit FITS
file (1 where the curves apply fully, 0 where they have no effect). For a color
image, pick the file type in the save dialog's format menu:

- **FITS, 3 channels like the image, for PixelMath** repeats the mask in each
  color channel. PixelMath only accepts images that match in width, height and
  channel count, so use this one next to color images.
- **FITS, 1 channel** writes the mask once, a third of the size, for other uses.

A mono image's mask always has one channel. The dialog remembers the file type
you chose last, and the window asks before replacing an existing file. Save the
mask in Siril's working directory to use it in PixelMath, for example
`I1 * (1 - I3) + I2 * I3` to blend two versions of the image through the mask,
or load it later as a **Mask file**.

## How the mask is built

Each source gives every pixel a value from 0 (not selected) to 1 (fully
selected), computed from the working image (the original with the applied
steps):

- **Luminance range** selects pixels whose luminance, the Rec. 709 weighted sum
  of their red, green and blue values, lies between **Low** and **High**. The
  selection fades to nothing over **Transition** beyond either end.
- **Color range** selects pixels whose HSV hue is within half of **Width** of
  **Hue**, fading out over **Transition** degrees. Pixels less saturated than
  **Min. saturation** are selected partially and gray pixels not at all, since
  nearly gray pixels have no reliable hue.
- **Mask file** selects pixels by the mask image's brightness (its luminance,
  for a color image). The mask image must show the same frame and crop; a binned
  or drizzled copy with the same aspect ratio is resized to fit.
- **Painted** selects the painted areas. With nothing painted, nothing is
  selected.

**Invert** on a source selects the opposite. The sources in use then combine:

- **Intersect** multiplies them, so a pixel is selected only as far as every
  source selects it. Use it to narrow a selection, such as bright pixels that
  are also red.
- **Union** takes the largest, so a pixel is selected as far as any source
  selects it.

Then the combined mask is refined, in this order: **Invert mask**,
**Grow/shrink** (in full-resolution pixels), **Blur** (a Gaussian blur, which
feathers the mask's edges; the standard deviation in full-resolution pixels),
the **Gradient**, and **Strength**, which scales the whole mask. The Blur
slider's scale favors small values; type a value for exact control.

The **Gradient** multiplies the mask, fading it out across the image. With no
source in use, the gradient alone is the mask. Ticking **Use** places a radial
gradient in the middle of the image.

- **Radial**: the mask is kept in full within **Solid center** (a percentage
  of the radius) and fades to nothing at the edge circle.
- **Linear**: the mask is kept in full before the start line and fades to
  nothing at the end line. The gradient runs across the whole image.

Click **Edit** to adjust the gradient on the preview, where its outline is
drawn:

- Drag the **filled dot** (the center, or a linear gradient's start) to move
  the gradient.
- Drag the **hollow dot**, or anywhere on a radial gradient's edge circle, to
  resize it.
- Drag a radial gradient's **dashed circle** to set **Solid center**. When
  Solid center is 0% there is no dashed circle: Option/Alt-drag the center dot
  outward to start one.
- Drag anywhere else to draw a new gradient: radial from its center to its
  edge, linear from where the mask is kept in full to where it has faded out.

The part under the pointer is highlighted and the cursor changes over it.
Click Edit again, or choose a painting tool, to stop editing. **Clear** removes
the gradient, so it no longer fades the mask; with Edit on, drag to draw a new
one. **Invert** reverses the gradient.

The curves blend into the image in proportion to the mask:
`result = original + mask × (curved − original)`.

## Curves

- Curves apply in this order: **Red**, **Green** and **Blue**, then **RGB/K**
  (to each color channel), **Lightness** and **Saturation**. A dot in the
  channel list marks channels with a curve.
- **Lightness** changes each pixel's CIE L* and keeps its a* and b*, taking the
  pixel values as sRGB display values. Colors pushed outside the RGB range are
  clipped.
- **Saturation** changes each pixel's HSV saturation and keeps its hue and its
  largest channel. Gray pixels are left unchanged.
- Mono images have a single **K** curve.

In the curve editor:

| Action | Effect |
| --- | --- |
| Click an empty spot | Add a point there and drag it |
| Drag a point | Move it; points can't pass their neighbors |
| Right-click or double-click a point | Remove it (end points stay) |
| Arrow keys | Nudge the selected point; Shift for larger steps |
| Delete | Remove the selected point |

**Reset** returns the channel shown to a straight line; **Reset all** resets
every channel.

## Saved settings

**Save settings** stores the mask source parameters, the gradient's shape and
solid center, Combine, Grow/shrink, Blur, Strength, the brush size, the preview
resolution, and whether and how the mask is shown. The window opens with them
next time. Which sources are in use, Invert, the curves, the applied steps, the
painted areas, the gradient's position and the mask file belong to the image
and are not saved.

**Reset to defaults** and **Reset to saved** restore those settings and stop
using the mask sources. The curves, the applied steps, the painted areas, the
gradient's position and the loaded mask file are kept. Double-clicking a slider resets it to its saved value.

The settings file is `~/.config/MaskedCurves/settings.ini` on macOS and Linux,
and `%APPDATA%\MaskedCurves\settings.ini` on Windows.

## Keyboard and mouse

| Input | Effect |
| --- | --- |
| Space (hold) | Show the original image |
| M | Show or hide the mask |
| Shift-click the preview | Add a curve point at the pixel's value (the pointer is a crosshair while Shift is held) |
| Mouse wheel | Zoom about the pointer |
| Drag (Pan tool), middle-drag, or Cmd/Ctrl-drag | Pan |
| Drag (gradient Edit) | Move, resize or draw the gradient, or set its solid center |
| Option/Alt-drag the gradient's center (Edit) | Set the solid center |
| Double-click the preview | Fit the image to the viewer |
| Option/Alt while starting a stroke | Erase instead of add, or the reverse |
| [ and ] | Shrink or enlarge the brush |
| Cmd/Ctrl+Z | Undo the last painted edit |

## Running the tests

The tests run outside Siril. They use a stand-in for `sirilpy` and render Qt
offscreen, so they need neither Siril nor a display.

```bash
python3 -m venv .venv
.venv/bin/pip install -r tests/requirements.txt
.venv/bin/python -m pytest tests
```

- `tests/test_engine.py` covers the curves, the lightness and saturation
  curves, each mask source, gradients, combining and refining masks, replaying
  applied steps, the saved mask file, and bit-identical output.
- `tests/test_window.py` operates the window with simulated mouse and keyboard
  input: curve editing, painting, drawing gradients, mask files, the hue
  picker, showing and saving the mask, applying and undoing steps, settings,
  and sending to Siril.

[docs/design.md](docs/design.md) describes the processing in more detail.

## License

Copyright (C) 2026 Damien Stuart.

Licensed under the GNU General Public License v3.0 or later. See
[LICENSE](LICENSE).
