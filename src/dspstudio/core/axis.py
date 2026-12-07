"""Coordinates of a uniformly sampled signal."""
from dataclasses import dataclass

import numpy as np
from scipy import fft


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
