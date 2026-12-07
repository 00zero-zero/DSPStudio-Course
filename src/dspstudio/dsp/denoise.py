"""Deterministic noise injection and spatial denoising operators."""
from functools import lru_cache

import numpy as np
from scipy import fft, ndimage, signal

from dspstudio.core.config import Experiment
from .sampling import Filter, gaussian_kernel


@lru_cache(maxsize=16)
def periodic_pattern(shape: tuple[int, int], fx: float, fy: float) -> np.ndarray:
    y, x = np.ogrid[:shape[0], :shape[1]]
    return np.sin(2 * np.pi * (fx * x + fy * y)).astype(np.float32)


def add_noise(rgb: np.ndarray, config: Experiment, rng: np.random.Generator) -> np.ndarray:
    if config.noise == "None" or config.strength == 0:
        return rgb
    if config.noise == "Gaussian":
        result = rng.standard_normal(rgb.shape, dtype=np.float32)
        result *= config.strength
        result += rgb
    elif config.noise == "Salt and pepper":
        mask = rng.random(rgb.shape[:2], dtype=np.float32)
        result = rgb.copy()
        result[mask < config.strength / 2] = 0
        result[mask > 1 - config.strength / 2] = 1
    else:
        result = rgb + config.strength * periodic_pattern(rgb.shape[:2], config.periodic_fx,
                                                         config.periodic_fy)[..., None]
    return np.clip(result, 0, 1, out=result)


@lru_cache(maxsize=16)
def lowpass(kind: str, cutoff: float) -> Filter:
    if kind == "FIR":
        transition = min(cutoff, 0.5 - cutoff) * 0.4
        taps, beta = signal.kaiserord(45, 2 * transition)
        kernel = signal.firwin(taps | 1, cutoff, fs=1, window=("kaiser", beta)).astype(np.float32)
        return Filter(kind, "fir", kernel, len(kernel) - 1)
    sos = signal.butter(4, cutoff, fs=1, output="sos")
    return Filter(kind, "iir", sos, 4)


@lru_cache(maxsize=16)
def notch_response(shape: tuple[int, int], fx: float, fy: float, width: float) -> np.ndarray:
    x = fft.fftfreq(shape[1])[None, :]
    y = fft.fftfreq(shape[0])[:, None]
    response = np.ones(shape, dtype=np.float32)
    for sign in (-1, 1):
        dx, dy = (x - sign * fx + 0.5) % 1 - 0.5, (y - sign * fy + 0.5) % 1 - 0.5
        response *= 1 - np.exp(-(dx * dx + dy * dy) / (2 * width ** 2))
    return response


def denoise(rgb: np.ndarray, config: Experiment, neural=None) -> np.ndarray:
    method = config.denoiser
    if method == "None":
        return rgb
    if method == "Neural":
        result = neural(rgb)
    elif method in ("Bilateral", "Nonlocal means", "Wavelet"):
        from skimage.restoration import denoise_bilateral, denoise_nl_means, denoise_wavelet, estimate_sigma
        sigma = float(np.mean(estimate_sigma(rgb,channel_axis=-1))) if config.auto_noise else config.strength
        if method=="Bilateral":
            result=denoise_bilateral(rgb,sigma_color=max(sigma,1e-6),sigma_spatial=max(config.sigma,1e-6),channel_axis=-1)
        elif method=="Nonlocal means":
            result=denoise_nl_means(rgb,h=max(0.8*sigma,1e-6),sigma=sigma,
                                    patch_size=config.median_size,fast_mode=True,channel_axis=-1)
        else:
            result=denoise_wavelet(rgb,sigma=sigma,channel_axis=-1,convert2ycbcr=True,rescale_sigma=True)
    elif method == "Adaptive median":
        result = rgb.copy()
        unresolved = np.ones(rgb.shape,dtype=bool)
        for size in range(3,max(3,config.median_size)+1,2):
            window=(size,size,1)
            lo=ndimage.minimum_filter(rgb,size=window,mode="mirror")
            hi=ndimage.maximum_filter(rgb,size=window,mode="mirror")
            med=ndimage.median_filter(rgb,size=window,mode="mirror")
            valid=(med>lo)&(med<hi)
            replace=unresolved & valid & ((rgb<=lo)|(rgb>=hi))
            result[replace]=med[replace]
            unresolved &= ~valid
            if not unresolved.any():break
        result[unresolved]=med[unresolved]
    elif method == "Median":
        result = ndimage.median_filter(rgb, size=(config.median_size, config.median_size, 1),
                                       mode="mirror")
    elif method == "Gaussian":
        kernel = gaussian_kernel(config.sigma)
        result = ndimage.convolve1d(ndimage.convolve1d(rgb, kernel, axis=0, mode="mirror"),
                                    kernel, axis=1, mode="mirror")
    elif method in ("FIR", "IIR"):
        filt = lowpass(method, config.cutoff)
        result = filt.apply_axis(filt.apply_axis(rgb, 0), 1)
    else:
        height, width = rgb.shape[:2]
        transformed = fft.rfft2(rgb, axes=(0, 1))
        half = transformed.shape[1]
        if method == "Notch":
            response = notch_response((height, width), config.periodic_fx, config.periodic_fy,
                                      config.notch_width)[:, :half, None]
        else:
            if config.auto_noise:
                from skimage.restoration import estimate_sigma
                variance = float(np.mean(estimate_sigma(rgb, channel_axis=-1))) ** 2
            else:
                variance = config.strength ** 2
            if variance == 0:
                return rgb
            # The PSD smoothing remains periodic on the full frequency lattice.
            # Hermitian symmetry reconstructs its real-valued missing half, not a second FFT.
            power = np.abs(transformed)
            np.square(power, out=power)
            power /= height * width
            psd = np.empty(rgb.shape, dtype=np.float32)
            psd[:, :half] = power
            psd[:, half:] = power[(-np.arange(height)) % height, 1:(width+1)//2][:, ::-1]
            ndimage.gaussian_filter(psd, sigma=(2, 2, 0), mode="wrap", output=psd)
            response = psd[:, :half]
            response -= variance
            np.maximum(response, 0, out=response)
            response /= response + variance + np.finfo(np.float32).tiny
            response[0, 0, :] = 1
        transformed *= response
        result = fft.irfft2(transformed, s=(height, width), axes=(0, 1))
    return np.clip(result, 0, 1, out=result).astype(np.float32, copy=False)
