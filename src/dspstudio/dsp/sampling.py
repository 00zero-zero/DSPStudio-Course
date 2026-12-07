"""Separable multirate DSP, generalized from the course project's 2D core."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import fft, ndimage, signal


def gaussian_kernel(sigma: float) -> np.ndarray:
    if sigma == 0:
        return np.ones(1, dtype=np.float32)
    radius = int(np.ceil(4 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    return (kernel / kernel.sum()).astype(np.float32)


@dataclass(frozen=True, slots=True)
class Filter:
    name: str
    kind: str
    coefficients: np.ndarray | float | None
    order: int

    def response(self, frequencies: np.ndarray) -> np.ndarray:
        if self.kind == "direct":
            return np.ones_like(frequencies)
        if self.kind == "ideal":
            return (np.abs(frequencies) <= self.coefficients).astype(float)
        if self.kind == "fir":
            return np.abs(signal.freqz(self.coefficients, worN=2 * np.pi * frequencies)[1])
        return np.abs(signal.sosfreqz(self.coefficients, worN=2 * np.pi * frequencies)[1]) ** 2

    def apply_axis(self, values: np.ndarray, axis: int) -> np.ndarray:
        if self.kind == "direct":
            return values
        if self.kind == "fir":
            return ndimage.convolve1d(values, self.coefficients, axis=axis, mode="mirror")
        if self.kind == "iir":
            pad = min(values.shape[axis] - 1, 3 * (2 * len(self.coefficients) + 1))
            if pad < 1:
                return values
            return signal.sosfiltfilt(self.coefficients, values, axis=axis, padtype="even",
                                      padlen=pad).astype(np.float32, copy=False)
        frequencies = fft.fftfreq(values.shape[axis])
        shape = [1] * values.ndim
        shape[axis] = frequencies.size
        return fft.ifft(fft.fft(values, axis=axis) *
                        self.response(frequencies).astype(np.float32).reshape(shape),
                        axis=axis).real

    def decimate_axis(self, values: np.ndarray, axis: int, factor: int) -> np.ndarray:
        if factor == 1:
            return values
        if self.kind == "fir":
            return polyphase(values, self.coefficients, factor, axis)
        slices = [slice(None)] * values.ndim
        slices[axis] = slice(None, None, factor)
        return self.apply_axis(values, axis)[tuple(slices)]


@lru_cache(maxsize=128)
def design(name: str, factor: int, rp: float = 1.0, rs: float = 40.0) -> Filter:
    if name == "Direct" or factor == 1:
        return Filter("Direct", "direct", None, 0)
    fp, fs = 0.7 / (2 * factor), 1 / (2 * factor)
    fc = (fp + fs) / 2
    if name == "Ideal":
        return Filter(name, "ideal", fc, 0)
    if name == "Mean":
        kernel = np.ones(factor | 1, dtype=np.float32) / (factor | 1)
    elif name == "Gaussian":
        kernel = gaussian_kernel(0.8 * factor)
    elif name in ("Butterworth", "Chebyshev I", "Chebyshev II", "Elliptic"):
        family = dict(zip(("Butterworth", "Chebyshev I", "Chebyshev II", "Elliptic"),
                          ("butter", "cheby1", "cheby2", "ellip")))[name]
        sos = signal.iirdesign(fp, fs, rp / 2, rs / 2, ftype=family, output="sos", fs=1)
        sos[0, :3] /= abs(signal.sosfreqz(sos, worN=[0])[1][0])
        return Filter(name, "iir", sos, len(sos) * 2)
    else:
        taps, beta = signal.kaiserord(rs + 5, 2 * (fs - fp))
        taps |= 1
        windows = {"Rectangular": "boxcar", "Hann": "hann", "Hamming": "hamming",
                   "Blackman": "blackman", "Kaiser": ("kaiser", beta)}
        if name == "Equiripple":
            dp, ds = 1 - 10 ** (-rp / 20), 10 ** (-rs / 20)
            # Use the Kaiser estimate as the starting order, increasing only if needed.
            for count in range(taps, taps * 2 + 1, 2):
                try:
                    candidate = signal.remez(count, [0, fp, fs, 0.5], [1, 0],
                                             weight=[1 / dp, 1 / ds], fs=1)
                except ValueError:
                    continue
                f, h = signal.freqz(candidate, worN=8192, fs=1)
                magnitude = np.abs(h)
                if (magnitude[f <= fp].min() >= 10 ** (-rp / 20)
                        and magnitude[f <= fp].max() <= 10 ** (rp / 20)
                        and magnitude[f >= fs].max() <= ds):
                    kernel = candidate
                    break
            else:
                raise RuntimeError("等波纹滤波器未达到指定频率响应要求。")
        else:
            kernel = signal.firwin(taps, fc, window=windows[name], fs=1)
    kernel = np.asarray(kernel, dtype=np.float32)
    kernel.setflags(write=False)
    return Filter(name, "fir", kernel, len(kernel) - 1)


def polyphase(values: np.ndarray, kernel: np.ndarray, factor: int, axis: int) -> np.ndarray:
    """Output-only FIR decimation, aligned to indices 0, M, 2M, ..."""
    radius = len(kernel) // 2
    lead = (-radius) % factor
    phased = np.pad(kernel, (lead, 0)) if lead else kernel
    result = signal.upfirdn(phased, values, down=factor, axis=axis,
                            mode="reflect" if values.shape[axis] > 1 else "edge")
    start = (radius + lead) // factor
    slices = [slice(None)] * values.ndim
    slices[axis] = slice(start, start + (values.shape[axis] + factor - 1) // factor)
    return result[tuple(slices)]


def decimate(values: np.ndarray, factors: tuple[int, ...], axes: tuple[int, ...],
             method: str) -> np.ndarray:
    """Apply the same operator to arbitrary sampled axes, never to color."""
    # Reduce the largest dimensions first; ties favor contiguous spatial rows.
    for axis, factor in sorted(zip(axes, factors, strict=True), key=lambda pair: (pair[1], pair[0]), reverse=True):
        values = design(method, factor).decimate_axis(values, axis, factor)
    return np.ascontiguousarray(values, dtype=np.float32)


@lru_cache(maxsize=32)
def interpolation_axis(length: int, samples: int, factor: int):
    coordinates = np.arange(length, dtype=np.intp)
    lower = np.minimum(coordinates // factor, samples - 1)
    upper = np.minimum(lower + 1, samples - 1)
    weight = (coordinates % factor).astype(np.float32) / factor
    return lower, upper, 1 - weight, weight


def reconstruct(values: np.ndarray, shape: tuple[int, int], factor: int, method: str = "Linear") -> np.ndarray:
    """Separable linear interpolation on the original sample lattice, O(HWC)."""
    if factor == 1:
        return values
    if method in ("Nearest", "Cubic"):
        return ndimage.affine_transform(values, np.array([1/factor,1/factor,1.0]),
            output_shape=(*shape, values.shape[-1]), order=0 if method=="Nearest" else 3,
            mode="nearest", prefilter=method=="Cubic").astype(np.float32,copy=False)
    if method in ("Lanczos", "Sinc"):
        for axis, length in ((1,shape[1]),(0,shape[0])):
            indices, weights = sinc_axis(length,values.shape[axis],factor,3 if method=="Lanczos" else 8)
            out_shape=list(values.shape);out_shape[axis]=length
            out=np.zeros(out_shape,dtype=np.float32)
            for idx, weight in zip(indices.T,weights.T):
                part=np.take(values,idx,axis=axis)
                dims=[1]*values.ndim;dims[axis]=length
                part*=weight.reshape(dims)
                out+=part
            values=out
        return values
    x0, x1, ax, bx = interpolation_axis(shape[1], values.shape[1], factor)
    y0, y1, ay, by = interpolation_axis(shape[0], values.shape[0], factor)
    horizontal = np.take(values, x0, axis=1)
    horizontal *= ax[None, :, None]
    right = np.take(values, x1, axis=1)
    right *= bx[None, :, None]
    horizontal += right
    result = np.take(horizontal, y0, axis=0)
    result *= ay[:, None, None]
    lower = np.take(horizontal, y1, axis=0)
    lower *= by[:, None, None]
    result += lower
    return result


@lru_cache(maxsize=32)
def sinc_axis(length, samples, factor, radius):
    """Windowed sinc interpolation on the physical sampling lattice."""
    x=np.arange(length,dtype=np.float64)/factor
    indices=np.floor(x).astype(np.intp)[:,None]+np.arange(1-radius,radius+1)
    d=x[:,None]-indices
    weights=np.sinc(d)*np.sinc(d/radius)
    weights/=weights.sum(axis=1,keepdims=True)
    return np.clip(indices,0,samples-1),weights.astype(np.float32)
