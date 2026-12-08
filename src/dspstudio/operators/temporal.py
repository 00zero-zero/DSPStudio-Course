"""采用有界缓存的时间轴中心 FIR 滤波与抽取。"""
from pathlib import Path

import numpy as np


def reflect(index: int, length: int) -> int:
    if length == 1:
        return 0
    period = 2 * (length - 1)
    index %= period
    return min(index, period - index)


class TemporalDecimator:
    """仅计算保留帧，使用内存或磁盘支持的环形缓存。"""

    def __init__(self, kernel: np.ndarray, factor: int, budget: int, path: Path, method="FIR", variance=0.0):
        self.kernel = kernel
        self.method, self.variance = method, variance
        self.factor = factor
        self.radius = len(kernel) // 2
        self.capacity = len(kernel)
        self.budget = budget
        self.path = path
        self.storage = None
        self.index = -1
        self.center = 0
        self.offsets = np.arange(-self.radius, self.radius+1, dtype=np.intp)
        self.weights = np.empty(self.capacity, dtype=np.float32)

    def _allocate(self, frame):
        shape = (self.capacity, *frame.shape)
        size = self.capacity * frame.nbytes
        self.storage = (np.empty(shape, dtype=np.float32) if size <= self.budget
                        else np.memmap(self.path, mode="w+", shape=shape, dtype=np.float32))

    def _emit(self, length: int):
        center = self.center
        valid = min(length, self.capacity)
        positions = center + self.offsets
        if length == 1:
            slots = np.zeros(self.capacity, dtype=np.intp)
        else:
            period = 2 * (length - 1)
            folded = positions % period
            slots = np.minimum(folded, period - folded) % self.capacity
        if self.method=="Motion compensated":
            from skimage.registration import phase_cross_correlation
            from scipy import ndimage
            from .analysis import luminance
            reference=self.storage[center%self.capacity]
            lum=luminance(reference)
            output=np.zeros_like(reference)
            self.weights.fill(0)
            np.add.at(self.weights,slots,self.kernel)
            for slot in np.flatnonzero(self.weights):
                frame=self.storage[slot]
                if slot==center%self.capacity or min(lum.shape)<2:
                    output+=self.weights[slot]*frame
                else:
                    moving=luminance(frame)
                    if np.std(lum)<1e-7 or np.std(moving)<1e-7:
                        displacement=(0,0)
                    else:
                        displacement,_,_=phase_cross_correlation(lum,moving,normalization=None)
                    aligned=ndimage.shift(frame,(*displacement,0),order=1,mode="mirror",prefilter=False)
                    output+=self.weights[slot]*aligned
            self.center+=self.factor
            return center,output
        if self.method in ("Median","Wiener"):
            # 按有限大小的列块处理时间窗口，避免复制整个视频数据块。
            flat=self.storage.reshape(self.capacity,-1)
            output=np.empty(flat.shape[1],dtype=np.float32)
            tile=max(1,self.budget//max(1,4*self.capacity*3))
            for start in range(0,len(output),tile):
                block=flat[slots,start:start+tile]
                if self.method=="Median":
                    output[start:start+tile]=np.median(block,axis=0)
                else:
                    mean=block.mean(axis=0);var=block.var(axis=0)
                    gain=np.maximum(var-self.variance,0)/np.maximum(var,np.finfo(np.float32).tiny)
                    output[start:start+tile]=mean+gain*(flat[center%self.capacity,start:start+tile]-mean)
            self.center+=self.factor
            return center,output.reshape(self.storage.shape[1:])
        self.weights.fill(0)
        np.add.at(self.weights, slots, self.kernel)
        # 将重复的边界采样合并到对应权重中，再一次性完成加权求和。
        output = np.einsum("t,t...->...", self.weights[:valid], self.storage[:valid], optimize=False)
        self.center += self.factor
        return center, output

    def push(self, frame):
        if self.radius == 0:
            self.index += 1
            if self.index == self.center:
                self.center += self.factor
                yield self.index, frame
            return
        if self.storage is None:
            self._allocate(frame)
        self.index += 1
        self.storage[self.index % self.capacity] = frame
        while self.center + self.radius <= self.index:
            yield self._emit(self.index + 1)

    def process_frames(self, frames):
        """按顺序处理连续视频帧，并在输入结束时计算剩余边界帧。"""
        for frame in frames:
            yield from self.push(frame)
        yield from self.finish()

    def finish(self):
        while self.center <= self.index:
            yield self._emit(self.index + 1)

    def close(self):
        if isinstance(self.storage, np.memmap):
            self.storage._mmap.close()
        self.storage = None
        if self.path.exists():
            self.path.unlink()
