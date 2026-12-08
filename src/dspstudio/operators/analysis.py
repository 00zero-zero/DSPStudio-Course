"""Spectral axes, energy metrics and luminance statistics."""
import numpy as np
from scipy import fft, ndimage

from dspstudio.model import SamplingAxis

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def luminance(rgb: np.ndarray) -> np.ndarray:
    return np.einsum("...c,c->...", rgb, LUMA)


def spatial_spectrum(rgb: np.ndarray, spacing: float = 1.0):
    values = luminance(rgb).astype(np.float32, copy=False)
    if rgb.dtype == np.uint8:
        values /= 255
    values -= values.mean()
    spectrum = fft.fftshift(fft.fft2(values)) / values.size
    axis = SamplingAxis("space", spacing, "px")
    return axis.frequencies(values.shape[1]), axis.frequencies(values.shape[0]), spectrum


def temporal_spectrum(values: np.ndarray, rate: float):
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return np.empty(0), np.empty(0)
    window = np.hanning(len(values)) if len(values) > 2 else np.ones(len(values))
    centered = (values - values.mean()) * window
    amplitude = abs(fft.rfft(centered)) / max(window.sum(), 1)
    if len(amplitude) > 1:
        amplitude[1:] *= 2
        if len(values) % 2 == 0:
            amplitude[-1] *= 0.5
    return fft.rfftfreq(len(values), 1 / rate), amplitude


def identical_metrics(ssim: bool) -> dict:
    return {"mse": 0.0, "psnr": None, "snr": None, **({"ssim": 1.0} if ssim else {})}


def _smooth(values):
    return ndimage.gaussian_filter(values, 1.5, mode="reflect")


class ReferenceMetrics:
    """Reuse full-reference signal energy and luminance moments across comparisons."""

    __slots__ = ("reference", "ssim", "power", "moments")

    def __init__(self, reference: np.ndarray, ssim: bool):
        self.reference, self.ssim = reference, ssim
        self.power = self.moments = None

    def compare(self, estimate: np.ndarray) -> dict:
        if self.reference is estimate:
            return identical_metrics(self.ssim)
        difference = np.subtract(self.reference, estimate)
        np.square(difference, out=difference)
        error = float(np.mean(difference, dtype=np.float64))
        if error == 0:
            return identical_metrics(self.ssim)
        if self.power is None:
            self.power = float(np.mean(np.square(self.reference), dtype=np.float64))
        result = {"mse": error, "psnr": float(-10 * np.log10(error)),
                  "snr": float(10 * np.log10(self.power / error)) if self.power else None}
        if self.ssim:
            if self.moments is None:
                x = luminance(self.reference)
                mx = _smooth(x)
                self.moments = x, mx, _smooth(x*x) - mx*mx
            x, mx, vx = self.moments
            y = luminance(estimate)
            my = _smooth(y)
            vy = _smooth(y*y) - my*my
            cxy = _smooth(x*y) - mx*my
            c1, c2 = 0.01**2, 0.03**2
            result["ssim"] = float(np.mean(((2*mx*my+c1)*(2*cxy+c2)) /
                                           ((mx*mx+my*my+c1)*(vx+vy+c2))))
        return result


def metrics(reference: np.ndarray, estimate: np.ndarray, ssim: bool = True) -> dict:
    return ReferenceMetrics(reference, ssim).compare(estimate)
