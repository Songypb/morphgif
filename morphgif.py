#!/usr/bin/env python3
"""
morphgif - Turn a single photo into an animated GIF with different actions.

Two modes:
  AI mode (default)   Generate different poses / expressions via Replicate SDXL
  Transform mode      Pure PIL geometric + color transforms, no API required

Usage:
  python morphgif.py input.jpg -o output.gif
  python morphgif.py input.jpg --transform -o output.gif
  python morphgif.py input.jpg --actions "smiling,winking,looking up" -o output.gif
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps

# ── helpers ──────────────────────────────────────────────────────────


def _center_crop_square(img: Image.Image, size: int = 1024) -> Image.Image:
    w, h = img.size
    edge = min(w, h)
    left = (w - edge) // 2
    top = (h - edge) // 2
    return img.crop((left, top, left + edge, top + edge)).resize(
        (size, size), Image.LANCZOS
    )


def _resize_to_gif(
    frames: list[Image.Image], max_size: int = 800
) -> list[Image.Image]:
    if not frames:
        return frames
    w, h = frames[0].size
    scale = min(max_size / w, max_size / h, 1.0)
    if scale >= 1.0:
        return frames
    nw, nh = int(w * scale), int(h * scale)
    return [f.resize((nw, nh), Image.LANCZOS) for f in frames]


# ── Transform Mode ───────────────────────────────────────────────────


def _transforms_pipeline(img: Image.Image) -> list[Image.Image]:
    """Generate a sequence of PIL-only frames: rotate → zoom → color → blur → tilt."""
    if img.mode != "RGB":
        img = img.convert("RGB")

    frames: list[Image.Image] = []
    w, h = img.size

    # 1. Rotate oscillation  ── left ↔ right
    for deg in range(-6, 7, 2):
        frames.append(img.rotate(deg, expand=False, fillcolor=(255, 255, 255)))
    for deg in range(4, -6, -2):
        frames.append(img.rotate(deg, expand=False, fillcolor=(255, 255, 255)))

    # 2. Zoom breathe  ── 100 % → 108 % → 100 %
    cx, cy = w // 2, h // 2
    for pct in range(100, 109, 2):
        nw, nh = int(w * pct / 100), int(h * pct / 100)
        cropped = img.crop((cx - nw // 2, cy - nh // 2, cx + nw // 2, cy + nh // 2))
        frames.append(cropped.resize((w, h), Image.LANCZOS))
    for pct in range(106, 99, -2):
        nw, nh = int(w * pct / 100), int(h * pct / 100)
        cropped = img.crop((cx - nw // 2, cy - nh // 2, cx + nw // 2, cy + nh // 2))
        frames.append(cropped.resize((w, h), Image.LANCZOS))

    # 3. Color temperature shift  ── warm ↔ cool
    intensities = [15, 8, 0, -8, -15, -8, 0, 8]
    for shift in intensities:
        frames.append(img.point(lambda p, s=shift: max(0, min(255, p - s))))

    # 4. Blur pulse  ── in → out
    for r in range(0, 5):
        frames.append(img.filter(ImageFilter.GaussianBlur(radius=r)))
    for r in range(3, 0, -1):
        frames.append(img.filter(ImageFilter.GaussianBlur(radius=r)))

    # 5. Perspective tilt  ── lean left → lean right
    from math import tan, radians

    for tilt_x in range(-20, 25, 10):
        src = [(0, 0), (w, 0), (w, h), (0, h)]
        dst = [
            (max(0, tilt_x), 0),
            (w + min(0, tilt_x), 0),
            (w + min(0, tilt_x), h),
            (max(0, tilt_x), h),
        ]
        coeffs = _persp_coeffs(src, dst)
        frames.append(
            img.transform((w, h), Image.PERSPECTIVE, coeffs, Image.BICUBIC)
        )
    for tilt_x in range(20, -25, -10):
        src = [(0, 0), (w, 0), (w, h), (0, h)]
        dst = [
            (max(0, tilt_x), 0),
            (w + min(0, tilt_x), 0),
            (w + min(0, tilt_x), h),
            (max(0, tilt_x), h),
        ]
        coeffs = _persp_coeffs(src, dst)
        frames.append(
            img.transform((w, h), Image.PERSPECTIVE, coeffs, Image.BICUBIC)
        )

    return frames


def _persp_coeffs(src, dst):
    """Solve 8-DoF perspective coefficients for two sets of 4 points."""
    import numpy as np

    A = np.zeros((8, 8), dtype=float)
    b = np.zeros(8, dtype=float)
    for i, ((xs, ys), (xd, yd)) in enumerate(zip(src, dst)):
        A[2 * i] = [xs, ys, 1, 0, 0, 0, -xd * xs, -xd * ys]
        A[2 * i + 1] = [0, 0, 0, xs, ys, 1, -yd * xs, -yd * ys]
        b[2 * i] = xd
        b[2 * i + 1] = yd
    return np.linalg.solve(A, b).tolist()


def run_transform(input_path: str, out_path: str) -> str:
    """PIL-only transform pipeline → animated GIF."""
    img = Image.open(input_path)
    frames = _transforms_pipeline(img)
    frames = _resize_to_gif(frames, max_size=800)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=80,
        loop=0,
        optimize=True,
    )
    return out_path


# ── AI Mode (Replicate SDXL img2img) ────────────────────────────────


def _load_replicate():
    try:
        import replicate  # type: ignore[import-untyped]
    except ImportError:
        print(
            "The 'replicate' package is required for AI mode.\n"
            "  pip install replicate\n"
            "  or use --transform for a no-API mode.",
            file=sys.stderr,
        )
        sys.exit(1)
    token = os.environ.get("REPLICATE_API_TOKEN")
    if not token:
        print(
            "REPLICATE_API_TOKEN not set.\n"
            "  Get a token at https://replicate.com/account/api-tokens\n"
            "  Then: set REPLICATE_API_TOKEN=<your-token>",
            file=sys.stderr,
        )
        sys.exit(1)
    return replicate


def run_ai(
    input_path: str,
    out_path: str,
    actions: list[str] | None = None,
) -> str:
    """Generate image variants via Replicate img2img, then compose a GIF."""
    replicate = _load_replicate()

    if actions is None:
        actions = [
            "looking straight at camera, neutral expression",
            "smiling warmly, head slightly tilted",
            "laughing, joyful expression",
            "looking to the left, thoughtful",
            "looking to the right, curious",
            "winking playfully",
            "surprised, raised eyebrows",
        ]

    src = Image.open(input_path)
    square = _center_crop_square(src, 1024)

    with tempfile.TemporaryDirectory(prefix="morphgif_") as tmp:
        src_path = os.path.join(tmp, "source.png")
        square.save(src_path, "PNG")

        generated = []
        for i, action in enumerate(actions):
            prompt = (
                f"portrait photo of a person {action}, "
                f"same person, same clothing, same background, "
                f"photorealistic, consistent identity, sharp focus"
            )
            print(f"  [{i + 1}/{len(actions)}] {action} ...", end=" ", flush=True)

            output = replicate.run(
                "stability-ai/stable-diffusion-3.5-large",
                input={
                    "prompt": prompt,
                    "image": open(src_path, "rb"),
                    "num_outputs": 1,
                    "guidance_scale": 5.5,
                    "num_inference_steps": 25,
                    "width": 1024,
                    "height": 1024,
                },
            )
            img_url = output[0] if isinstance(output, list) else output
            generated.append(_download_img(img_url, os.path.join(tmp, f"frame_{i}.png")))
            print("done")

    pil_frames = [Image.open(p) for p in generated]
    pil_frames = _resize_to_gif(pil_frames, max_size=800)
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=120,
        loop=0,
        optimize=True,
    )
    return out_path


def _download_img(url: str, dest: str) -> str:
    import requests

    resp = requests.get(url, stream=True, timeout=120)
    resp.raise_for_status()
    with open(dest, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
    return dest


# ── CLI ──────────────────────────────────────────────────────────────


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="morphgif — Turn a photo into an animated GIF.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  morphgif me.jpg                           AI mode (default actions)\n"
            "  morphgif me.jpg --transform                PIL-only transforms\n"
            "  morphgif me.jpg --actions smile,frown      custom AI prompts\n"
            "  morphgif me.jpg -o art.gif                 specify output\n"
        ),
    )
    p.add_argument("input", help="Path to source image")
    p.add_argument("-o", "--output", default=None, help="Output GIF path")
    p.add_argument(
        "--transform",
        action="store_true",
        help="PIL transforms only (no API key needed)",
    )
    p.add_argument(
        "--actions",
        default=None,
        help="Comma-separated action descriptions for AI mode",
    )
    return p


def main() -> None:
    args = _build_parser().parse_args()
    input_path = args.input

    if not os.path.isfile(input_path):
        print(f"File not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    out = args.output
    if out is None:
        stem = Path(input_path).stem
        suffix = "_trans" if args.transform else "_ai"
        out = f"{stem}{suffix}.gif"

    print(f"morphgif  --  {input_path}")
    if args.transform:
        print("  Mode: PIL transforms")
        result = run_transform(input_path, out)
    else:
        actions_list = args.actions.split(",") if args.actions else None
        n = len(actions_list) if actions_list else 7
        print(f"  Mode: AI (SDXL img2img)  |  Actions: {n}")
        result = run_ai(input_path, out, actions=actions_list)

    print(f"Done  →  {result}")


if __name__ == "__main__":
    main()
