"""Bounded three-dimensional spectral analysis on aligned video ROIs."""
from itertools import islice
from pathlib import Path
import json

import numpy as np
from scipy import fft

from .operators.analysis import luminance
from .video import inspect, uniform_frames


def _cube(path, rate, first, count, bounds):
    x, y, width, height = bounds
    frames = uniform_frames(path, rate)
    try:
        values = np.empty((count, height, width), dtype=np.float32)
        length = 0
        for _, frame in islice(frames, first, first + count):
            values[length] = luminance(frame[y:y+height, x:x+width])
            values[length] /= 255
            length += 1
    finally:
        frames.close()
    if not length:
        raise ValueError("选定的频谱分析窗口超出视频范围。")
    return values[:length]


def _project(values, rate, spacing):
    values -= values.mean()
    windows = [np.hanning(n).astype(np.float32) if n > 2 else np.ones(n, dtype=np.float32)
               for n in values.shape]
    for axis, window in enumerate(windows):
        shape = [1] * values.ndim
        shape[axis] = len(window)
        values *= window.reshape(shape)
    normalizer = float(np.prod([w.sum(dtype=np.float64) for w in windows]))
    # Hermitian symmetry permits exact maximum projections from half the 3D spectrum.
    # Reconstruct only the two projected planes, never the missing 3D half.
    nt, ny, nx = values.shape
    transformed = fft.rfftn(values)
    magnitude = np.abs(transformed)
    del transformed
    magnitude /= max(normalizer, 1.0)
    neg_t, neg_y = (-np.arange(nt)) % nt, (-np.arange(ny)) % ny
    positive = magnitude.max(axis=1)
    missing = positive[neg_t, 1:(nx+1)//2][:, ::-1]
    tx = np.concatenate((positive, missing), axis=1)
    ty = magnitude.max(axis=2)
    if nx > 2:
        interior = magnitude[:, :, 1:(nx+1)//2].max(axis=2)
        np.maximum(ty, interior[np.ix_(neg_t, neg_y)], out=ty)
    ft = fft.fftshift(fft.fftfreq(nt, 1 / rate))
    fy = fft.fftshift(fft.fftfreq(ny, spacing))
    fx = fft.fftshift(fft.fftfreq(nx, spacing))
    return {"ft": ft, "fy": fy, "fx": fx,
            "tx": fft.fftshift(tx), "ty": fft.fftshift(ty)}


def analyze(directory: str | Path, frames: int = 128, roi: int = 96,
            start_seconds: float = 0.0):
    """Measure a bounded 3D FFT, projecting magnitude over the omitted axis."""
    root = Path(directory)
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    source, result = summary["source"]["path"], root / "processed.mp4"
    original_info, result_info = inspect(source), inspect(result)
    ms, mt = summary["config"]["spatial_factor"], summary["config"]["temporal_factor"]
    if frames < 2 or roi < 2 or start_seconds < 0:
        raise ValueError("请选择有效的时空窗口及区域尺寸。")
    first_out = min(round(start_seconds * float(original_info.rate) / mt),
                    max(0, summary["output_frames"] - 2))
    first = first_out * mt
    # Choose exactly the same physical image region on both sample lattices.
    w = min(result_info.width, max(1, roi // ms))
    h = min(result_info.height, max(1, roi // ms))
    x, y = (result_info.width - w) // 2, (result_info.height - h) // 2
    width = min(w * ms, original_info.width - x * ms)
    height = min(h * ms, original_info.height - y * ms)
    count = min(frames, summary["input_frames"] - first)
    a = _cube(source, original_info.rate, first, count, (x*ms, y*ms, width, height))
    original_shape = list(a.shape)
    arrays = {f"original_{key}": value for key, value in _project(a, float(original_info.rate), 1).items()}
    del a
    b = _cube(result, result_info.rate, first_out, (original_shape[0]+mt-1)//mt, (x, y, w, h))
    processed_shape = list(b.shape)
    arrays.update({f"processed_{key}": value for key, value in _project(b, float(result_info.rate), ms).items()})
    del b
    np.savez_compressed(root / "spatiotemporal.npz", **arrays)
    metadata = {"original_shape": original_shape, "processed_shape": processed_shape,
                "start_seconds": first / float(original_info.rate),
                "roi_original_xywh": [x*ms, y*ms, width, height],
                "projection": "Maximum magnitude over the omitted spatial axis; separable Hann window",
                "domain": "decoded RGB luminance; Hz and cycles per original pixel"}
    (root / "spatiotemporal.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
