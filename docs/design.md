# Masked Curves: design

This document describes how Masked Curves processes an image: the data flow,
the curve and mask math, and the guarantees the result keeps. The code is a
single file, `Masked_Curves.py`, so it installs like any other Siril script.

## Data flow

1. **Read.** The window reads the image from Siril once, under
   `image_lock()`. sirilpy hands over color images as channels × rows ×
   columns with rows bottom-up (FITS order). The script converts them to
   rows × columns × channels, top-down, so the preview, the painted mask and
   picked pixels match what Siril shows.
2. **Normalize.** Pixel values are converted linearly to float32 in Siril's
   0..1 range: 16-bit images are divided by 65535, float images are used as
   they are. Float values outside 0..1 are clipped for processing only.
3. **Preview.** The preview image is the original reduced to the chosen
   longest side. Reductions by two or more are area-averaged by the whole
   factor first, so small stars keep their brightness, then resized
   bilinearly to the exact size.
4. **Compute.** A worker thread replays the applied steps on the preview
   image, builds the mask from the result (the working image) and applies the
   curves to it. Preview requests coalesce: only the newest is computed, so
   dragging a curve point never builds a backlog. The worker keeps the latest
   mask and histogram, and reuses them while only the curves change.
5. **Apply.** Apply records a step: the curves and the mask settings, frozen.
   The curves reset and the next step starts from the working image. Undo
   apply removes the last step and puts its curves and mask settings back in
   the controls. See [Applied steps](#applied-steps).
6. **Send.** Send to Siril replays every step at full resolution, applies the
   curves still being edited, converts the result back to the image's data
   type and layout, and sends it with `undo_save_state()` and
   `set_image_pixeldata()` under `image_lock()`, as one undo step. Before
   writing, the script checks that the image in Siril still has the shape it
   read.
7. **Next pass.** The result becomes the window's new original, the steps
   clear and the curves reset. Mask settings stay, so sources computed from
   the image (luminance and color ranges) follow the new original.

## Curves

Each channel has a list of control points, sorted by input and at least 0.01
apart. Between the end points the curve is a monotone cubic Hermite spline
(PCHIP, `scipy.interpolate.PchipInterpolator`). PCHIP passes through every
point with a continuous first derivative and never overshoots between points,
so monotone points give a monotone curve and the curve stays within 0..1
without ringing. Beyond the end points the curve is flat: moving the black end
point to the right clips the shadows to its output, and moving the white end
point left clips the highlights.

A curve is evaluated through a 65 536-entry lookup table, one entry per 16-bit
level, with linear interpolation between entries for float data. Curves that
leave every value unchanged (all points on the diagonal, end points at (0, 0)
and (1, 1)) are skipped entirely.

Curves apply in a fixed order:

1. **Red, Green, Blue**: each to its own channel.
2. **RGB/K**: to every channel.
3. **Lightness**: to CIE L*.
4. **Saturation**: to HSV saturation.

### Lightness

The pixel values are taken as sRGB-encoded display values, which is what a
stretched image is. Each pixel is converted to CIE XYZ (D65) and then to the
L*a*b* companding values f(X/Xn), f(Y/Yn), f(Z/Zn). L* = 116 f(Y) − 16, so the
curve gives a target f(Y). Because a* = 500 (f(X) − f(Y)) and
b* = 200 (f(Y) − f(Z)), keeping a* and b* fixed means moving f(X) and f(Z) by
the same amount as f(Y). The new values are converted back to sRGB. Colors
pushed outside the RGB range are clipped, which can desaturate very saturated
colors that are brightened strongly.

### Saturation

HSV saturation is S = (V − min) / V, where V is the largest channel. The curve
gives a target S′, and each channel moves toward or away from V:
c′ = V − (V − c) · S′ / S. This keeps V and the hue exactly, never produces
negative values, and leaves gray pixels (S = 0) unchanged.

## Masks

Every source gives each pixel a value from 0 to 1, computed from the working
image: the original with the applied steps, never with the curves being
edited.

- **Luminance range**: luminance is the Rec. 709 weighted sum of the pixel
  values (a mono image's own value). Values in [Low, High] get 1. Below Low and
  above High the value falls to 0 over Transition, following a smoothstep
  (3t² − 2t³), so the edge has no visible step.
- **Color range**: the angular distance between the pixel's HSV hue and Hue,
  wrapped to 0..180°, gets 1 within half of Width and falls to 0 over
  Transition, again by smoothstep. The result is multiplied by
  smoothstep(S / Min. saturation), so gray pixels, whose hue is meaningless,
  are not selected.
- **Mask file**: the image is loaded with sirilpy's `load_image_from_file`,
  which reads every format Siril reads and leaves the loaded image alone.
  Color images use their luminance. A mask of another size is resized only
  when its aspect ratio matches the image's within 1%.
- **Painted**: lasso and brush strokes are stored in full-resolution
  coordinates and replayed in order, each adding or erasing, whenever a mask
  is needed. The mask at every resolution is rendered from the strokes, so it
  never drifts from resampling a bitmap, and the full-resolution mask is
  exact.

Each source can be inverted (1 − m). The sources in use then combine:
**intersect** multiplies them and **union** takes their maximum. With no source
in use, every pixel is selected.

The combined mask is then refined in this order:

1. **Invert mask**: 1 − m. With no source in use, nothing is selected.
2. **Grow/shrink**: grey dilation with a disk of the given radius; shrinking
   is dilation of the inverted mask, inverted back. Radii above 3 pixels are
   dilated on a copy reduced by block maximum, so the cost doesn't grow with
   the radius; the result is enlarged bilinearly and combined with the
   original by maximum, which keeps full-resolution detail. The grown edge is
   accurate to about a third of the radius.
3. **Blur**: Gaussian blur with the given standard deviation, up to 1000
   pixels. Sigmas above 8 pixels are blurred on a copy reduced by block mean
   and enlarged again, which is indistinguishable at those sizes and keeps
   the cost constant as the sigma grows.
4. **Gradient**: the mask is multiplied by the gradient (with no source in
   use, the gradient is the mask). Applying it after the blur keeps the blur
   from softening the gradient's own falloff. The gradient is defined by two
   points in full-resolution pixel coordinates and sampled at pixel centers:
   - *Linear*: the position t of each pixel projected onto the line from the
     start to the end point, 0 at the start and 1 at the end, gives
     1 − smoothstep(t). Pixels before the start line get 1, past the end
     line 0.
   - *Radial*: the distance d from the start point, as a fraction of the
     radius |end − start|, gives 1 − smoothstep((d − c) / (1 − c)), where c
     is Solid center as a fraction.

   Invert on the gradient uses 1 − g. Coincident points select everything.
5. **Strength**: the mask is multiplied by the strength.

A mask that selects every pixel fully is represented as "no mask", which skips
the blend.

### Preview and full resolution

Sizes and positions (grow, blur, brush diameter, painted strokes, gradient
points) are in full-resolution pixels and scaled to the preview's resolution. Luminance and color ranges are
computed per pixel, on the preview image itself, so they match the
full-resolution mask except in detail finer than a preview pixel, such as
small stars. Choosing **Preview: Full resolution** shows exactly the mask and
result Send to Siril produces.

### Saving the mask

Save mask builds the current mask at full resolution on the working image,
exactly as Send to Siril would use it, with "no mask" written as all ones. It
is written as a single-image FITS file, 32-bit float (BITPIX −32), in the
script's own writer, so saving needs no extra package. For a color image the
save dialog offers two file types: the same plane three times (NAXIS3 = 3),
matching the image, or one plane. PixelMath accepts only images that match in
width, height and channel count, so the three-plane file is the one to use
next to color images; it is the default until another type is chosen, and the
last choice is remembered under its own settings key, apart from Save
settings. A mono image's mask is always one plane. The writer streams the
plane once per channel rather than building the three-plane array, so a
three-plane mask costs no extra memory, only file size (288 MB at 24 MP
against 96 MB).

The window confirms replacing an existing file itself, after adding the
`.fit` extension to a name typed without one, and turns off the file dialog's
own check, so the question is asked once and covers the name actually
written. Declining reopens the dialog on that name. Rows are stored
bottom-up with `ROWORDER = 'BOTTOM-UP'`, the order Siril uses, so the file
lines up with the image in Siril and in PixelMath. A mask file whose color
planes are identical is read as that plane rather than its luminance, so
loading a saved mask back reproduces it exactly.

## Applied steps

A step is the pair (curves, mask settings), immutable: painted strokes,
gradient points and the loaded mask file are captured by value or reference
and are unaffected by later edits. Step *n*'s mask is built from the image
as steps 1 … *n*−1 left it, so a luminance range in a later step selects
by the brightness the earlier steps produced.

The preview replays the steps on the preview image. The worker keeps the
preview image after each step, up to 512 MB in total (the latest is always
kept), keyed by the steps themselves: applying a step computes only that
step, and undoing one reuses the image before it. If earlier images were
dropped from the cache, replay resumes from the latest one kept.

Send to Siril replays the steps at full resolution in float32. Each step's
mask is built over the whole working image first, then the curves are applied
in blocks of 256 rows. The full-resolution working image is kept while the
steps stay the same, so Save mask followed by Send replays only once.

Steps compose in float32, so a pixel changed by several steps is rounded to
the image's data type only once, at the end.

## Pointer feedback

The preview's cursor shows what a left-click or drag will do: a closed hand
while panning or dragging part of the gradient, an open hand where a drag
would pan or over the gradient's center, a pointing hand over its other
handles, and a crosshair elsewhere. While a click would pick a pixel (Shift
held, or **Pick from image** armed for Color range) the cursor is a
crosshair whatever the tool, and the brush outline and gradient handle
highlights are hidden, so the point under the crosshair is the one picked.
The pan key takes precedence, since a Cmd/Ctrl-click pans.

Every cursor is one macOS provides natively (arrow, crosshair, open, closed
and pointing hands). Qt draws other shapes from images on macOS, and
converting those images can crash the script's process inside Siril.

## Blending and bit identity

The curves blend into the image in proportion to the mask:

    result = base + mask × (curved − base)

where the mask is 0, or the curves change nothing, `result` equals `base`
exactly in floating point. When converting back to the image's data type,
pixel values where `result == base` are taken from the original data instead
of being converted. With applied steps, `base` is the original and `result`
the final image, so pixels no step changed are kept the same way. Those pixels go back to Siril bit-identical, including
float values outside 0..1. Changed values in 16-bit images are rounded to the
nearest level.

## Performance

Measured on a 6000 × 4000 RGB 16-bit image (Apple silicon, numpy 2.4,
scipy 1.17):

- Preview at 1600 px: an RGB/K curve change takes about 20 ms with the mask
  cached; Lightness and Saturation curves together about 170 ms. Rebuilding a
  mask with luminance, color and painted sources plus grow and blur takes
  about 150 ms. Applying a step adds about 110 ms, once.
- Full resolution: a radial gradient takes 0.05 s; a blur takes about 0.2 s
  at any sigma from 20 to 1000 pixels.
- Send to Siril with all of the above: about 4 seconds. Each applied step
  adds about 0.7 to 1 second (three steps with luminance and gradient masks:
  2.6 seconds). Writing a mask file: about 0.01 seconds.

## Limitations

- Linear images: the curves apply to the data as it is. On linear data,
  nearly everything sits at the bottom of the curve; stretch the image first.
- Lightness can clip strongly brightened saturated colors (see above).
- A mask file must show the same frame and crop as the image.
- Applied steps live in the window until sent. Closing the window discards
  them, after asking.
