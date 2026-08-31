"""Semantic segmentation of a portrait into person and clothing.

Colour and brightness cannot separate dark hair from a dark suit, or a beige
sweater from skin. A segmentation model can, because it classifies by meaning
rather than by pixel value. MediaPipe's multiclass selfie segmenter runs on CPU
in a few hundred milliseconds and needs no network access once its weights are
downloaded.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = Path("models/selfie_multiclass_256x256.tflite")

BACKGROUND, HAIR, BODY_SKIN, FACE_SKIN, CLOTHES, ACCESSORIES = range(6)


@lru_cache(maxsize=1)
def _segmenter() -> vision.ImageSegmenter:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing {MODEL_PATH}. Download selfie_multiclass_256x256.tflite from "
            "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
            "selfie_multiclass_256x256/float32/latest/"
        )
    options = vision.ImageSegmenterOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        output_category_mask=True,
    )
    return vision.ImageSegmenter.create_from_options(options)


@dataclass
class Segmentation:
    categories: np.ndarray  # (H, W) of category indices

    @property
    def person(self) -> np.ndarray:
        """Hair and skin - everything that is the human being, not their outfit."""
        return np.isin(self.categories, (HAIR, BODY_SKIN, FACE_SKIN))

    @property
    def clothes(self) -> np.ndarray:
        return np.isin(self.categories, (CLOTHES, ACCESSORIES))

    @property
    def foreground(self) -> np.ndarray:
        return self.categories != BACKGROUND


def segment(path: Path) -> Segmentation:
    image = mp.Image.create_from_file(str(path))
    result = _segmenter().segment(image)

    # numpy_view() is a view onto MediaPipe's internal buffer, which is reused by the
    # next segment() call. Copy it, or segmenting the reference silently corrupts the
    # mask already taken for the target.
    return Segmentation(np.array(np.squeeze(result.category_mask.numpy_view()), copy=True))
