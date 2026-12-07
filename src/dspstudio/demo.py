"""A reproducible synthetic video: temporal and spatial aliasing plus motion."""
from fractions import Fraction
from pathlib import Path

import numpy as np

from .media.video import VideoWriter


def generate(path: Path | str, seconds: float = 6, rate: int = 60,
             width: int = 480, height: int = 320) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    y, x = np.ogrid[:height, :width]
    xx, yy = (x - width / 2) / width, (y - height / 2) / height
    radius = np.hypot(xx, yy)
    angle = np.arctan2(yy, xx)
    with VideoWriter(path, width, height, Fraction(rate)) as writer:
        for i in range(round(seconds * rate)):
            t = i / rate
            stripes = 0.5 + 0.32 * np.sin(2 * np.pi * (0.1875 * x - 18 * t))
            checker = 0.5 + 0.27 * np.sin(2 * np.pi * (0.16 * x + 0.12 * y - 3 * t))
            wheel = 0.5 + 0.35 * np.cos(10 * angle - 2 * np.pi * 12 * t)
            base = np.broadcast_to(stripes, (height, width)).copy()
            base[y[:, 0] >= height // 2] = checker[height // 2:]
            base = np.where(radius < 0.22, wheel, base)
            ball = (xx - 0.30 * np.sin(2 * np.pi * t / 3)) ** 2 + (yy + 0.3) ** 2 < 0.045 ** 2
            red = np.where(ball, 0.95, base)
            green = np.where(ball, 0.25, 0.85 * base + 0.075)
            blue = np.where(ball, 0.15, 0.7 * base + 0.15)
            writer.write(np.rint(np.stack((red, green, blue), axis=-1) * 255).astype(np.uint8))
    return path
