"""Make the installer and shortcut images in ``app/logo/`` (see ``app/logo/README.md`` for credits and licences).

Usage: ``python tools/make_installer_images.py <split_denoise.png>``, the image
``fig1/source_data/panel_a/split_denoise.png`` of CellMigrationLab/cellbio-ai-guide (CC BY 4.0): a low-SNR acquisition
(left half) and its CARE restoration (right half).

The icon is a variation of the U-Net "hourglass" of the ZeroCostDL4Mic logo (MIT), redrawn: the encoder bars are filled
with the noisy pixels, the decoder bars with the restored ones (in purple, the colour of the ZeroCostDL4Mic logo).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
DARK = (0.07, 0.08, 0.09)


def _texture(source: np.ndarray, width: int, height: int, tint: tuple[float, float, float]) -> np.ndarray:
    """Return *source* resized to a bar and tinted."""
    pixels = Image.fromarray(source.astype(np.uint8)).resize((width, height), Image.BILINEAR)
    values = 0.25 + 0.75 * np.asarray(pixels, np.float32) / 255
    return np.stack([values * channel for channel in tint], -1)


def _bars(size: int) -> list[tuple[str, float, float, float, float]]:
    """Return the hourglass bars (side, x, y, width, height): 4 encoder bars, a bottleneck, 4 decoder bars."""
    pad = size * 0.12
    width, height = size - 2 * pad, size - 2 * pad
    bar, gap = width * 0.088, width * 0.016
    bars = []
    for index, fraction in enumerate((1.0, 1.0, 0.68, 0.36)):
        bar_height = height * fraction
        top = pad + (height - bar_height) / 2
        bars.append(("L", pad + index * (bar + gap), top, bar, bar_height))
        bars.append(("R", size - pad - (index + 1) * bar - index * gap, top, bar, bar_height))
    start, end = pad + 4 * (bar + gap), size - pad - 4 * (bar + gap)
    bars.append(("M", start, pad + height / 2 - bar * 0.45, end - start, bar * 0.9))
    return bars


def hourglass(split: np.ndarray, size: int = 1024, rounded: bool = True) -> Image.Image:
    """Return the icon: the hourglass on a dark square, noisy encoder bars and restored decoder bars."""
    noisy, clean = split[:, : split.shape[1] // 2], split[:, split.shape[1] // 2 :]
    image = np.zeros((size, size, 3), np.float32)
    image[:] = DARK
    for side, x, y, w, h in _bars(size):
        x, y, w, h = round(x), round(y), max(1, round(w)), max(1, round(h))
        if side == "L":
            image[y : y + h, x : x + w] = _texture(noisy, w, h, (0.85, 0.85, 0.85))
        elif side == "R":
            image[y : y + h, x : x + w] = _texture(clean, w, h, (0.82, 0.38, 1.0))
        else:
            image[y : y + h, x : x + w] = (0.7, 0.55, 0.8)
    icon = Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8)).convert("RGBA")
    if rounded:
        mask = Image.new("L", (size, size), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, size - 1, size - 1], radius=size // 7, fill=255)
        icon.putalpha(mask)
    return icon


def main(source: Path) -> None:
    """Write the icon (png, ico, icns), the banner and the header into ``app/logo``."""
    out = ROOT / "app" / "logo"
    out.mkdir(parents=True, exist_ok=True)
    split = np.asarray(Image.open(source).convert("L"), np.float32)
    big = hourglass(split)
    icon = big.resize((256, 256), Image.LANCZOS)
    icon.save(out / "labconstrictor_careamics.png")
    icon.save(out / "labconstrictor_careamics.ico", sizes=[(s, s) for s in (16, 32, 48, 64, 128, 256)])
    big.save(out / "labconstrictor_careamics.icns")

    def font(size: int) -> ImageFont.FreeTypeFont:
        return ImageFont.truetype(FONT, size)

    banner = Image.new("RGB", (164, 314), (18, 20, 22))
    centre = split.shape[1] // 2
    banner.paste(Image.open(source).convert("RGB").crop((centre - 82, 40, centre + 82, 220)), (0, 0))
    draw = ImageDraw.Draw(banner)
    draw.text((40, 186), "noisy", fill=(200, 200, 200), font=font(11), anchor="mm")
    draw.text((124, 186), "restored", fill=(205, 150, 255), font=font(11), anchor="mm")
    banner.paste(hourglass(split, rounded=False).resize((84, 84), Image.LANCZOS).convert("RGB"), (40, 200))
    draw.text((82, 298), "Noise2Void · CARE", fill=(255, 255, 255), font=font(13), anchor="mm")
    banner.save(out / "labconstrictor_careamics_banner.png")
    header = Image.new("RGB", (150, 57), (255, 255, 255))
    small = big.resize((49, 49), Image.LANCZOS)
    header.paste(small, (97, 4), small)
    draw = ImageDraw.Draw(header)
    draw.text((5, 15), "LabConstrictor", fill=(40, 40, 40), font=font(10))
    draw.text((5, 29), "CAREamics", fill=(110, 30, 140), font=font(14))
    header.save(out / "labconstrictor_careamics_header.png")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
