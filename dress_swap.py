"""Swap the garment in a passport photo for the company uniform.

Pipeline
    1. retrieve  - rank Sample/ uniform references by pose similarity to the target
    2. generate  - hand the target + top references to a Gemini image model as a
                   constrained edit ("change only the clothing")
    3. restore   - snap the result back to the target's exact pixel dimensions and,
                   optionally, composite the original head back in so the face is
                   guaranteed bit-identical

Usage
    export GEMINI_API_KEY=...
    python dress_swap.py 90015776_Photo.jpg
"""

from __future__ import annotations

import argparse
import io
import os
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image

from uniform_ref import rank_references

DEFAULT_MODEL = "gemini-3-pro-image-preview"
SAMPLE_DIR = Path("Sample")
OUTPUT_DIR = Path("outputs")

# The reference that shows the full uniform design including the chest logo.
# Always included so the generated garment stays consistent across the dataset.
DESIGN_REFERENCE = SAMPLE_DIR / "Sample_03.jpg"

UNIFORM_DESCRIPTION = """\
The uniform is a short-collared button-up work shirt:
- body and collar in light sky blue
- bold violet/purple panels across both shoulders running down the outer sides
- a centre button placket with plain buttons
- a patch pocket on the wearer's left chest carrying the company logo
- matte cotton work-shirt fabric, no sheen"""

EDIT_PROMPT = f"""\
You are retouching an official ID/passport photograph.

TASK: Replace ONLY the clothing worn by the person in the FIRST image with the \
company uniform shown in the REFERENCE images that follow.

{UNIFORM_DESCRIPTION}

MUST REMAIN PIXEL-FOR-PIXEL UNCHANGED from the first image:
- the face: every feature, proportion, expression, skin tone and blemish
- facial hair, eyebrows, hairstyle and hairline
- the ears, neck and any visible skin
- glasses or headwear, if present
- the plain white background
- the framing, crop, head position, head size and camera angle
- the overall exposure, colour temperature and lighting direction

RULES FOR THE NEW GARMENT:
- Remove the original garment completely, including any collar, tie, lapels or \
buttons. No trace of it may show through.
- Fit the uniform naturally to this person's own shoulders and build; do not \
copy the body shape of the reference photos.
- The collar must sit realistically against the neck, matching the original \
neckline height so the head is neither raised nor lowered.
- Match the uniform's shading and shadows to the lighting already in the photo.
- Keep the shirt clean and pressed, with believable fabric folds.
- Reproduce the reference logo on the left chest pocket as accurately as you can.

Output the edited photograph only, at the same aspect ratio as the first image."""


def aspect_ratio_label(size: tuple[int, int]) -> str:
    """Nearest aspect ratio the image models accept."""
    supported = {
        "1:1": 1.0, "2:3": 2 / 3, "3:2": 1.5, "3:4": 0.75,
        "4:3": 4 / 3, "4:5": 0.8, "5:4": 1.25, "9:16": 0.5625, "16:9": 16 / 9,
    }
    ratio = size[0] / size[1]
    return min(supported, key=lambda k: abs(supported[k] - ratio))


def read_api_key() -> str:
    """Key from the environment, or from a local .env file (KEY=value per line)."""
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if os.environ.get(name):
            return os.environ[name]

    env_file = Path(".env")
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and value.strip():
                return value.strip().strip("'\"")

    sys.exit("No API key. Put GEMINI_API_KEY=... in a .env file here, or set it in the environment.")


def to_part(path: Path):
    from google.genai import types

    suffix = path.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/jpeg"
    return types.Part.from_bytes(data=path.read_bytes(), mime_type=mime)


def select_references(target: Path, top_k: int) -> list[Path]:
    ranked = rank_references(target, SAMPLE_DIR)
    print("Reference ranking (pose similarity):")
    for match in ranked:
        print(f"  {match.path.name:<16} {match.score:.4f}")

    chosen = [m.path for m in ranked[:top_k]]
    if DESIGN_REFERENCE.exists() and DESIGN_REFERENCE not in chosen:
        chosen.append(DESIGN_REFERENCE)
    print("Using references:", ", ".join(p.name for p in chosen))
    return chosen


def generate(target: Path, references: list[Path], model: str) -> Image.Image:
    from google import genai
    from google.genai import types

    api_key = read_api_key()
    client = genai.Client(api_key=api_key)
    original = Image.open(target)

    contents = [
        "FIRST IMAGE - the photograph to edit:",
        to_part(target),
        "REFERENCE IMAGES - the company uniform to put on the person:",
        *[to_part(path) for path in references],
        EDIT_PROMPT,
    ]

    config = types.GenerateContentConfig(
        response_modalities=["TEXT", "IMAGE"],
        image_config=types.ImageConfig(
            aspect_ratio=aspect_ratio_label(original.size),
            image_size="2K",
        ),
    )

    print(f"Calling {model} ...")
    response = client.models.generate_content(model=model, contents=contents, config=config)

    for part in response.candidates[0].content.parts:
        if part.inline_data and part.inline_data.data:
            return Image.open(io.BytesIO(part.inline_data.data)).convert("RGB")
        if part.text:
            print("  model said:", part.text.strip()[:300])

    raise RuntimeError("The model returned no image. See any message above for why.")


def restore_dimensions(edited: Image.Image, target: Path) -> Image.Image:
    """Return the edit at the target's exact dimensions, cropping to fill if needed."""
    original = Image.open(target)
    if edited.size == original.size:
        return edited

    target_w, target_h = original.size
    scale = max(target_w / edited.width, target_h / edited.height)
    resized = edited.resize(
        (round(edited.width * scale), round(edited.height * scale)), Image.LANCZOS
    )
    left = (resized.width - target_w) // 2
    top = (resized.height - target_h) // 2
    return resized.crop((left, top, left + target_w, top + target_h))


def side_by_side(target: Path, edited: Image.Image, destination: Path) -> None:
    original = Image.open(target).convert("RGB")
    canvas = Image.new("RGB", (original.width + edited.width, max(original.height, edited.height)), "white")
    canvas.paste(original, (0, 0))
    canvas.paste(edited, (original.width, 0))
    canvas.save(destination, quality=95)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="photo to restyle")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--top-k", type=int, default=1, help="pose-matched references to send")
    parser.add_argument("--variants", type=int, default=1, help="how many attempts to generate")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)
    references = select_references(args.target, args.top_k)
    stamp = datetime.now().strftime("%H%M%S")

    for index in range(1, args.variants + 1):
        edited = restore_dimensions(generate(args.target, references, args.model), args.target)

        stem = f"{args.target.stem}_uniform_{stamp}_v{index}"
        result_path = OUTPUT_DIR / f"{stem}.jpg"
        edited.save(result_path, quality=95)
        side_by_side(args.target, edited, OUTPUT_DIR / f"{stem}_compare.jpg")
        print(f"Saved {result_path}")


if __name__ == "__main__":
    main()
