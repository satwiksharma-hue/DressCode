"""Reference retrieval: pick the uniform sample whose subject pose best matches the target.

Passport photos sit on a near-white background, so the subject silhouette can be
recovered with a simple luminance threshold - no extra dependencies needed.
The silhouette's per-row width profile encodes head size, neck position and
shoulder slope, which is exactly what we want to match on.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

PROFILE_BINS = 64
BACKGROUND_THRESHOLD = 235


def silhouette_profile(image: Image.Image, bins: int = PROFILE_BINS) -> np.ndarray:
    """Normalised subject width per vertical band, from the top of the head down."""
    gray = np.asarray(image.convert("L").resize((256, 256), Image.BILINEAR))
    subject = gray < BACKGROUND_THRESHOLD

    rows = np.where(subject.any(axis=1))[0]
    if rows.size == 0:
        return np.zeros(bins, dtype=np.float32)

    subject = subject[rows[0] : rows[-1] + 1]
    widths = subject.sum(axis=1).astype(np.float32)

    # Resample to a fixed length so images of different heights stay comparable.
    positions = np.linspace(0, len(widths) - 1, bins)
    profile = np.interp(positions, np.arange(len(widths)), widths)

    peak = profile.max()
    return profile / peak if peak else profile


@dataclass
class ReferenceMatch:
    path: Path
    score: float


def rank_references(target: Path, sample_dir: Path) -> list[ReferenceMatch]:
    """Rank uniform samples by pose similarity to the target photo (1.0 = identical)."""
    target_profile = silhouette_profile(Image.open(target))

    matches = []
    for path in sorted(sample_dir.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        candidate = silhouette_profile(Image.open(path))
        distance = float(np.abs(target_profile - candidate).mean())
        matches.append(ReferenceMatch(path=path, score=1.0 - distance))

    return sorted(matches, key=lambda m: m.score, reverse=True)
