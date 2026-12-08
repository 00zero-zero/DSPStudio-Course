"""信号幅值表示转换与均匀量化。"""
import numpy as np


def normalize(raw):
    values = raw.astype(np.float32)
    values /= 255
    return values


def quantize(values, bits):
    if bits == 8:
        return values
    levels=(1<<bits)-1
    return np.rint(np.clip(values,0,1)*levels)/levels


def to_uint8(values):
    scaled = np.clip(values, 0, 1)
    scaled *= 255
    np.rint(scaled, out=scaled)
    return scaled.astype(np.uint8)
