# DressCode

Replaces the garment in ID/passport photos with the company uniform, keeping the
person unchanged.

## Approach

Generative editing (Gemini) was the first choice, but image generation is
**paid-tier only** - a free-tier key reports `limit: 0` on every Gemini image
model. The working pipeline therefore uses segmentation and compositing, which
needs no API, no GPU and no per-image cost.

1. **Retrieve** (`uniform_ref.py`) - rank the uniform photos in `Sample/` by how
   closely their pose matches the target, using the subject's silhouette width
   profile. This keeps the uniform consistent across the whole dataset instead of
   varying photo by photo.
2. **Segment** (`segmentation.py`) - MediaPipe's multiclass selfie segmenter
   labels every pixel as hair, skin, clothing or background. This is the step that
   makes the swap reliable: colour alone cannot separate dark hair from a dark
   suit, or a beige sweater from skin.
3. **Composite** (`composite_swap.py`) - fit the reference to the target's
   shoulders and frame, then repaint **the target's own clothing region** with the
   uniform's fabric. Painting the region that was cleared, rather than stamping the
   reference's outline on, means each person keeps their real shoulder shape and no
   white gap can open up. Pixels the segmenter calls "person" are never written to,
   so the face is preserved exactly rather than approximately.

Measured on a 60-photo random sample: **0 person pixels altered on any photo**,
median coverage 0.98, ~2.3 s per photo, ~67 minutes for the full 1778.

## Usage

```bash
pip install pillow numpy scipy mediapipe

# one photo
python composite_swap.py 90015776_Photo.jpg --reference Sample/Sample_03.jpg

# the whole dataset (resumable - rerun to continue after an interruption)
python batch_swap.py --source Datasets --dest Uniformed
```

`batch_swap.py` writes `outputs/batch_report.csv` with a `needs_review` column.
`coverage` is the share of the dressed area painted with real uniform fabric
rather than fabric extended past the reference's edges; on the sample the median
was 0.98 and 2 of 60 fell below 0.75. Around 2% flag as too tightly cropped to
dress convincingly.

## Known limits

- The uniform is fitted and repainted, not re-draped: fabric is stretched to the
  person's outline rather than folded around their build, so it will not fall
  quite like real cloth on unusual poses.
- How much purple panel versus light blue a person ends up wearing depends on how
  the uniform scaled onto them, so the design is not identical across the set.
- The chest logo is transplanted pixels, so it is only as sharp as the reference.
  A flat, high-resolution logo file would let it be composited crisply.
- Tight square crops (204 in the dataset) often lack shoulders entirely.

## Gemini path

`dress_swap.py` implements the reference-conditioned generative edit and works as
soon as billing is enabled - roughly $70 (flash) to $240 (pro) for 1778 photos.
It would fit garments to each person's actual build. The prompt in `EDIT_PROMPT`
can also be pasted into aistudio.google.com, which is free, to compare quality by
hand before committing to that spend.
