"""将降采样图像插值重建到原始像素网格。"""
from functools import lru_cache

import numpy as np
from scipy import ndimage


@lru_cache(maxsize=32)
def interpolation_axis(length: int, samples: int, factor: int):
    coordinates = np.arange(length, dtype=np.intp)
    lower = np.minimum(coordinates // factor, samples - 1)
    upper = np.minimum(lower + 1, samples - 1)
    weight = (coordinates % factor).astype(np.float32) / factor
    return lower, upper, 1 - weight, weight


def reconstruct(values: np.ndarray, shape: tuple[int, int], factor: int, method: str = "Linear") -> np.ndarray:
    """在原始采样网格上执行可分离线性插值，时间复杂度为 O(HWC)。"""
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
    """在实际采样坐标上执行加窗 sinc 插值。"""
    x=np.arange(length,dtype=np.float64)/factor
    indices=np.floor(x).astype(np.intp)[:,None]+np.arange(1-radius,radius+1)
    d=x[:,None]-indices
    weights=np.sinc(d)*np.sinc(d/radius)
    weights/=weights.sum(axis=1,keepdims=True)
    return np.clip(indices,0,samples-1),weights.astype(np.float32)
