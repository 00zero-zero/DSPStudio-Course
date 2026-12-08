"""Domain structures: sampling coordinates, video metadata and experiment parameters."""
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import fft

SPATIAL_FILTERS = (
    "Direct", "Ideal", "Mean", "Gaussian", "Rectangular", "Hann",
    "Hamming", "Blackman", "Kaiser", "Equiripple", "Butterworth",
    "Chebyshev I", "Chebyshev II", "Elliptic",
)
TEMPORAL_FILTERS = ("Direct", "Mean", "Gaussian", "Hann", "Hamming", "Kaiser")
NOISES = ("None", "Gaussian", "Salt and pepper", "Periodic")
DENOISERS = ("None", "Gaussian", "Median", "Wiener", "Notch", "FIR", "IIR", "Neural", "Bilateral", "Nonlocal means", "Wavelet", "Adaptive median")
RECONSTRUCTIONS = ("Nearest", "Linear", "Cubic", "Lanczos", "Sinc")
TIME_DENOISERS = ("None", "Mean", "Gaussian", "Median", "Wiener", "Motion compensated")


@dataclass(frozen=True, slots=True)
class SamplingAxis:
    """A uniform axis; spacing is expressed in unit, not frequency units."""

    name: str
    spacing: float
    unit: str

    @property
    def sampling_rate(self) -> float:
        return 1.0 / self.spacing

    @property
    def nyquist_frequency(self) -> float:
        return self.sampling_rate / 2

    def frequencies(self, size: int) -> np.ndarray:
        return fft.fftshift(fft.fftfreq(size, self.spacing))

    def decimated(self, factor: int) -> "SamplingAxis":
        return SamplingAxis(self.name, self.spacing * factor, self.unit)


@dataclass(frozen=True, slots=True)
class VideoInfo:
    path: str
    width: int
    height: int
    rate: Fraction
    duration: float
    frames: int
    codec: str
    time_base: Fraction
    rotation: int = 0

    def as_dict(self) -> dict:
        result = asdict(self)
        result["rate"] = str(self.rate)
        result["fps"] = float(self.rate)
        result["time_base"] = str(self.time_base)
        return result


@dataclass(frozen=True, slots=True)
class Experiment:
    spatial_factor: int = 1
    temporal_factor: int = 1
    spatial_filter: str = "Kaiser"
    temporal_filter: str = "Gaussian"
    noise: str = "None"
    strength: float = 0.08
    denoiser: str = "None"
    sigma: float = 1.0
    median_size: int = 3
    cutoff: float = 0.15
    periodic_fx: float = 0.1875
    periodic_fy: float = 0.125
    notch_width: float = 0.012
    seed: int = 2026
    memory_mib: int = 256
    model: str = ""
    compute_ssim: bool = True
    reconstruction: str = "Linear"
    time_denoiser: str = "None"
    time_window: int = 5
    bit_depth: int = 8
    auto_noise: bool = False

    def __post_init__(self) -> None:
        if self.spatial_factor < 1 or self.temporal_factor < 1 or self.memory_mib < 1:
            raise ValueError("抽取倍数与缓存预算必须为正数。")
        if self.spatial_filter not in SPATIAL_FILTERS or self.temporal_filter not in TEMPORAL_FILTERS:
            raise ValueError("不支持所选采样滤波器。")
        if self.noise not in NOISES or self.denoiser not in DENOISERS:
            raise ValueError("不支持所选噪声或去噪方法。")
        if not 0 < self.cutoff < 0.5 or self.strength < 0 or self.sigma < 0:
            raise ValueError("滤波器或噪声参数无效。")
        if self.median_size < 1 or self.median_size % 2 == 0 or self.notch_width <= 0:
            raise ValueError("中值窗口须为正奇数，陷波宽度须为正数。")
        if self.reconstruction not in RECONSTRUCTIONS or self.time_denoiser not in TIME_DENOISERS:
            raise ValueError("不支持所选重建或时间滤波方法。")
        if self.time_window < 1 or self.time_window % 2 == 0 or not 1 <= self.bit_depth <= 8:
            raise ValueError("时间窗口须为正奇数，量化位数须为 1 至 8。")
        if self.denoiser == "Neural" and not Path(self.model).is_file():
            raise ValueError("请选择训练好的神经网络模型文件。")

    def as_dict(self) -> dict:
        return asdict(self)
