"""Timestamp-aware streaming decoder and encoder."""
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np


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


def inspect(path: Path | str) -> VideoInfo:
    path = Path(path).resolve()
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("所选文件不包含视频流。")
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.guessed_rate or stream.base_rate
        if not rate or rate <= 0:
            raise ValueError("无法确定视频标称帧率。")
        duration = float(stream.duration * stream.time_base) if stream.duration else (
            container.duration / av.time_base if container.duration else 0)
        first = next(container.decode(stream), None)
        if first is None:
            raise ValueError("视频没有可解码帧。")
        rotation = int(first.rotation or 0) % 360
        if rotation % 90:
            raise ValueError("仅支持直角倍数的视频显示旋转。")
        width, height = first.width, first.height
        if rotation in (90, 270):
            width, height = height, width
        return VideoInfo(str(path), width, height, Fraction(rate),
                         duration, stream.frames, stream.codec_context.name,
                         Fraction(stream.time_base), rotation)


def frame_rgb(frame, rotation: int | None = None) -> np.ndarray:
    array = frame.to_ndarray(format="rgb24")
    rotation = int(frame.rotation or 0) % 360 if rotation is None else rotation
    return np.ascontiguousarray(np.rot90(array, rotation // 90)) if rotation else array


def uniform_frames(path: Path | str, rate: Fraction, *, threads: int | None = None):
    """Nearest timestamp resampling onto a uniform grid, including VFR inputs."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        if threads is not None:
            stream.codec_context.thread_count = threads
        previous = None
        previous_time = Fraction(0)
        origin = None
        rotation = 0
        index = 0
        for number, frame in enumerate(container.decode(stream)):
            stamp = Fraction(frame.pts) * frame.time_base if frame.pts is not None else None
            if origin is None:
                origin = stamp if stamp is not None else Fraction(0)
                rotation = int(frame.rotation or 0) % 360
            time = stamp - origin if stamp is not None else Fraction(number, 1) / rate
            if previous is not None:
                midpoint = (previous_time + time) / 2
                if Fraction(index, 1) / rate <= midpoint:
                    rgb = frame_rgb(previous, rotation)
                    while Fraction(index, 1) / rate <= midpoint:
                        yield index, rgb
                        index += 1
            previous = frame
            previous_time = time
        if previous is not None:
            if Fraction(index, 1) / rate < previous_time + Fraction(1, 2) / rate:
                rgb = frame_rgb(previous, rotation)
                while Fraction(index, 1) / rate < previous_time + Fraction(1, 2) / rate:
                    yield index, rgb
                    index += 1


class VideoWriter:
    def __init__(self, path: Path, width: int, height: int, rate: Fraction, *, threads: int | None = None):
        self.container = av.open(str(path), "w")
        self.stream = self.container.add_stream("libx264", rate=rate)
        self.stream.width, self.stream.height = width, height
        self.stream.pix_fmt = "yuv420p" if width % 2 == height % 2 == 0 else "yuv444p"
        self.stream.options = {"crf": "16", "preset": "fast"}
        if threads is not None:
            self.stream.codec_context.thread_count = threads
        self.rate = rate
        self.index = 0

    def write(self, rgb: np.ndarray) -> None:
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb, dtype=np.uint8), format="rgb24")
        frame.pts = self.index
        frame.time_base = 1 / self.rate
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.index += 1

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        try:
            if kind is None:
                for packet in self.stream.encode():
                    self.container.mux(packet)
        finally:
            self.container.close()


class PreviewReader:
    """One decoder per stream; advance incrementally or seek to a requested time."""

    def __init__(self, path: str):
        self.container = av.open(path)
        self.stream = self.container.streams.video[0]
        self.stream.thread_type = "AUTO"
        from os import cpu_count
        from math import isqrt
        self.stream.codec_context.thread_count = max(1, isqrt(cpu_count() or 1))
        self.iterator = iter(self.container.decode(self.stream))
        first = next(self.iterator)
        self.origin = float(first.pts * first.time_base) if first.pts is not None else 0.0
        self.current = first
        self.following = next(self.iterator, None)
        self.current_time = 0.0
        self.rotation = int(first.rotation or 0) % 360
        self.cached = frame_rgb(first, self.rotation)
        self.cache_frame = first

    def timestamp(self, frame) -> float:
        return float(frame.pts * frame.time_base) - self.origin if frame.pts is not None else self.current_time

    def at(self, seconds: float, *, nearest=False) -> np.ndarray:
        if seconds < self.current_time or seconds - self.current_time > 2:
            offset = int((seconds + self.origin) / float(self.stream.time_base))
            self.container.seek(offset, stream=self.stream, backward=True, any_frame=False)
            self.iterator = iter(self.container.decode(self.stream))
            first = next(self.iterator, None)
            if first is None:
                return self.cached
            self.current = first
            self.current_time = self.timestamp(self.current)
            self.following = next(self.iterator, None)
        while self.following is not None and self.timestamp(self.following) <= seconds:
            self.current = self.following
            self.current_time = self.timestamp(self.current)
            self.following = next(self.iterator, None)
        selected=self.current
        if nearest and self.following is not None and abs(self.timestamp(self.following)-seconds)<abs(self.current_time-seconds):
            selected=self.following
        if self.cache_frame is not selected:
            self.cached=frame_rgb(selected,self.rotation)
            self.cache_frame=selected
        return self.cached

    def close(self):
        self.container.close()
