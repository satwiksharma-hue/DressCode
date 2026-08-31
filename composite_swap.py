"""Swap the garment in a portrait for the company uniform, by compositing.

No API and no GPU. A segmentation model labels each pixel as hair, skin, clothing
or background, which is the distinction that matters here: the person's own pixels
are kept untouched and only the clothing is replaced, so identity is preserved by
construction rather than by asking a generative model nicely.

    1. segment both the target and a reference uniform photo
    2. scale the reference so its neck matches the target's
    3. erase the target's clothing, then paint the reference's clothing in its place
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

from segmentation import segment

SAMPLE_DIR = Path("Sample")
OUTPUT_DIR = Path("outputs")

FEATHER = 2.0      # gaussian radius used to soften composited edges
EDGE_GROW = 2      # dilation on the person mask, to catch anti-aliased hair strands

MIN_COVERAGE = 0.75       # uniform must cover this much of the old garment
MIN_GARMENT_SHARE = 0.25  # below this the crop is too tight to dress convincingly

MIN_ASPECT = 0.70         # how far the vertical scale may drift from the horizontal
MAX_ASPECT = 2.20
MIN_COLLAR = 0.95         # how far the shoulder scale may drift from the neck scale
MAX_COLLAR = 1.75


@dataclass
class NeckAnchor:
    y: int
    center: int
    width: int


def neck_anchor(person: np.ndarray) -> NeckAnchor:
    """The neck is the narrowest row of the person between the head and the shoulders."""
    widths = person.sum(axis=1)
    rows = np.where(widths > 0)[0]
    top, bottom = int(rows[0]), int(rows[-1])
    span = bottom - top

    lo, hi = top + int(span * 0.35), top + int(span * 0.85)
    band = widths[lo:hi]
    y = int(lo + np.argmin(np.where(band > 0, band, band.max() + 1)))

    columns = np.where(person[y])[0]
    center = int((columns[0] + columns[-1]) // 2) if columns.size else person.shape[1] // 2
    return NeckAnchor(y=y, center=center, width=max(int(widths[y]), 1))


def shoulder_width(clothes: np.ndarray) -> int:
    """Typical width of the garment across its lowest rows - i.e. at the shoulders.

    Measured near the bottom of the frame rather than at the widest single row, so
    one stray row of segmentation noise cannot set the scale for the whole photo.
    """
    widths = clothes.sum(axis=1)
    rows = np.where(widths > 0)[0]
    if rows.size == 0:
        return 1
    lowest = rows[rows >= rows[0] + (rows[-1] - rows[0]) * 0.6]
    return max(int(np.median(widths[lowest])), 1)


def extend_fabric(pixels: np.ndarray, fabric: np.ndarray) -> np.ndarray:
    """Extend the uniform past its own edges so it can be sampled anywhere.

    A shirt continues straight down, so each column is extended from its own hem
    and shoulder. That reads as fabric; pulling in the nearest pixel in any
    direction smears it sideways into visible streaks.
    """
    height, width = fabric.shape
    rows = np.arange(height)[:, None]
    columns = np.arange(width)

    top = np.where(fabric, rows, height).min(axis=0)
    hem = np.where(fabric, rows, -1).max(axis=0)
    dressed = hem >= 0

    extended = pixels.copy()
    for edge, region in (
        (hem, (rows > hem[None, :]) & dressed[None, :]),
        (top, (rows < top[None, :]) & dressed[None, :]),
    ):
        edge_colour = pixels[np.clip(edge, 0, height - 1), columns]
        extended[region] = edge_colour[None, :, :].repeat(height, axis=0)[region]

    # Columns the uniform never reached at all borrow from the nearest one that did.
    if not dressed.all() and dressed.any():
        source = np.repeat(dressed[None, :], height, axis=0)
        nearest = ndimage.distance_transform_edt(
            ~source, return_distances=False, return_indices=True
        )
        blank = np.repeat(~dressed[None, :], height, axis=0)
        extended[blank] = extended[nearest[0], nearest[1]][blank]

    return extended


def soften(mask: np.ndarray, radius: float = FEATHER) -> np.ndarray:
    blurred = Image.fromarray((mask * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(radius)
    )
    return np.asarray(blurred).astype(np.float32)[:, :, None] / 255.0


def _place(source: np.ndarray, size: tuple[int, int], scale: tuple[float, float],
           offset: tuple[int, int], fill) -> np.ndarray:
    """Scale an array by (sx, sy) and paste it into a canvas of the target's size."""
    is_mask = source.dtype == bool
    image = Image.fromarray((source * 255).astype(np.uint8) if is_mask else source.astype(np.uint8))
    resized = image.resize(
        (max(round(image.width * scale[0]), 1), max(round(image.height * scale[1]), 1)),
        Image.NEAREST if is_mask else Image.LANCZOS,
    )

    canvas = Image.new(resized.mode, size, fill)
    canvas.paste(resized, offset)
    array = np.asarray(canvas)
    return array > 127 if is_mask else array


@dataclass
class SwapReport:
    """Numbers a reviewer can sort on, so 1778 photos need not all be eyeballed."""
    person_pixels: int
    old_garment_pixels: int
    new_garment_pixels: int

    @property
    def coverage(self) -> float:
        """How much of the old outfit the uniform actually covered."""
        return self.new_garment_pixels / max(self.old_garment_pixels, 1)

    @property
    def needs_review(self) -> bool:
        # Too little old garment means a crop so tight there are no shoulders to
        # dress; poor coverage means the uniform did not reach the edges of it.
        tight_crop = self.old_garment_pixels < self.person_pixels * MIN_GARMENT_SHARE
        return tight_crop or self.coverage < MIN_COVERAGE


def swap(target_path: Path, reference_path: Path) -> Image.Image:
    return swap_with_report(target_path, reference_path)[0]


def swap_with_report(target_path: Path, reference_path: Path) -> tuple[Image.Image, SwapReport]:
    target = Image.open(target_path).convert("RGB")
    reference = Image.open(reference_path).convert("RGB")

    target_seg = segment(target_path)
    reference_seg = segment(reference_path)

    target_neck = neck_anchor(target_seg.person)
    reference_neck = neck_anchor(reference_seg.person)

    # Fit the uniform to the frame, not to the neck. Necks vary little between
    # people, so scaling on neck width leaves the uniform too narrow for broad
    # shoulders or a tight crop, and the erased shirt shows through as white wedges.
    # Width is set by the shoulders and height by the distance from neck to frame
    # bottom, which is what actually has to be filled.
    scale_x = shoulder_width(target_seg.clothes) / shoulder_width(reference_seg.clothes)

    # A very wide crop can drive the shoulder scale far past the person themselves,
    # which inflates the collar until it swamps the head. Keep it tethered to the
    # neck, which is a direct measure of how big this person is in frame.
    neck_scale = target_neck.width / reference_neck.width
    scale_x = float(np.clip(scale_x, neck_scale * MIN_COLLAR, neck_scale * MAX_COLLAR))
    scale_y = (target.height - target_neck.y) / max(reference.height - reference_neck.y, 1)

    # Independent axes distort the garment, which is invisible on a work shirt in
    # small doses and obvious past that, so keep the two within sight of each other.
    scale_y = float(np.clip(scale_y, scale_x * MIN_ASPECT, scale_x * MAX_ASPECT))
    scale = (scale_x, scale_y)

    offset = (
        target_neck.center - round(reference_neck.center * scale_x),
        target_neck.y - round(reference_neck.y * scale_y),
    )

    ref_pixels = _place(np.asarray(reference), target.size, scale, offset, "white")
    ref_clothes = _place(reference_seg.clothes, target.size, scale, offset, 0)

    # The person always wins. Growing the mask slightly keeps the soft hair strands
    # at the outline, which the segmenter tends to clip.
    protect = ndimage.binary_dilation(target_seg.person, iterations=EDGE_GROW)

    # Repaint exactly where this person's own clothing was, rather than stamping the
    # reference's outline on. Their shoulders keep their real shape, and because the
    # region painted is the same region cleared, a white gap cannot open up.
    dress = target_seg.clothes & ~protect

    # Sampling needs a valid uniform pixel for every pixel of that region, including
    # any part the scaled reference does not physically cover.
    fabric = extend_fabric(ref_pixels.astype(np.float32), ref_clothes)

    result = np.asarray(target).astype(np.float32)
    alpha = soften(dress)
    alpha[protect] = 0.0
    result = result * (1 - alpha) + fabric * alpha

    report = SwapReport(
        person_pixels=int(target_seg.person.sum()),
        old_garment_pixels=int(dress.sum()),
        new_garment_pixels=int((dress & ref_clothes).sum()),
    )
    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8)), report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--reference", type=Path, default=SAMPLE_DIR / "Sample_03.jpg")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)
    result = swap(args.target, args.reference)

    stem = f"{args.target.stem}_composite_{args.reference.stem}"
    result.save(OUTPUT_DIR / f"{stem}.jpg", quality=95)

    original = Image.open(args.target).convert("RGB")
    compare = Image.new("RGB", (original.width * 2, original.height), "white")
    compare.paste(original, (0, 0))
    compare.paste(result, (original.width, 0))
    compare.save(OUTPUT_DIR / f"{stem}_compare.jpg", quality=95)
    print(f"Saved outputs/{stem}.jpg")


if __name__ == "__main__":
    main()
