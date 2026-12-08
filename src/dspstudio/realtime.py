"""实时处理、有限延迟时间滤波及带时间戳的本地录制。"""
import csv
import json
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from fractions import Fraction
from math import sqrt
from pathlib import Path
from time import perf_counter

import numpy as np

from .model import Experiment
from .operators.amplitude import quantize, to_uint8
from .operators.analysis import ReferenceMetrics, spatial_spectrum
from .operators.frame import spatial_stages
from .operators.reconstruction import reconstruct
from .operators.sampling import design
from .pipeline import create_temporal_filters
from .video import VideoWriter


@dataclass(frozen=True, slots=True)
class Recording:
    directory: Path
    raw: bool
    processed: bool
    rate: Fraction
    device: str
    format: str


class LiveProcessor:
    """复用离线时间滤波器，输出与中心参考帧严格对齐。"""
    def __init__(self, config: Experiment):
        self.config = config
        self.work = tempfile.TemporaryDirectory(prefix="dspstudio-live-")
        spec = design(config.temporal_filter, config.temporal_factor)
        kernel = spec.coefficients if spec.kind == "fir" else np.ones(1, dtype=np.float32)
        self.restore, self.sample = create_temporal_filters(config, kernel, Path(self.work.name))
        self.references = {}
        self.index = 0
        self.neural = None
        if config.denoiser == "Neural":
            from .neural import load_model
            self.neural = load_model(config.model, config.memory_mib)

    def push(self, frame):
        config = self.config
        index = self.index
        self.index += 1
        clean, _, _, samples = spatial_stages(frame.rgb, frame.index, config, self.neural)
        if index % config.temporal_factor == 0:
            self.references[index] = (frame, clean)
        for _, restored in self.restore.push(samples):
            for center, output in self.sample.push(restored):
                yield self.output(center, output)

    def output(self, index, values):
        frame, clean = self.references.pop(index)
        samples = quantize(values, self.config.bit_depth)
        estimate = reconstruct(samples, clean.shape[:2], self.config.spatial_factor, self.config.reconstruction)
        metrics = ReferenceMetrics(clean, self.config.compute_ssim).compare(np.clip(estimate, 0, 1))
        return frame, to_uint8(samples), metrics

    def finish(self):
        for _, restored in self.restore.finish():
            for center, output in self.sample.push(restored):
                yield self.output(center, output)
        for center, output in self.sample.finish():
            yield self.output(center, output)

    def close(self):
        self.restore.close()
        self.sample.close()
        self.work.cleanup()


def spectrum(rgb, spacing):
    fx, fy, values = spatial_spectrum(rgb, spacing)
    return fx, fy, 20 * np.log10(np.maximum(np.abs(values), 1e-6))


class LiveRecording:
    """记录每个接收帧的原始时间戳；视频采用实际到达时间轴。"""
    def __init__(self, spec, frame, config):
        self.spec = spec
        self.origin = frame.arrival
        self.device_origin = frame.device_us
        self.device_last = frame.device_us
        self.last_stamp = -1.0
        self.last_arrival = None
        self.intervals = self.mean = self.m2 = 0
        self.first_output = self.last_output = None
        self.delay_sum = self.delay_max = 0.0
        self.fallback_frames = 0
        self.stamps = {}
        self.stack = ExitStack()
        self.raw = self.processed = None
        self.captured = self.outputs = 0
        self.directory = spec.directory
        self.directory.mkdir(parents=True, exist_ok=False)
        try:
            h, w = frame.rgb.shape[:2]
            s = config.spatial_factor
            if spec.raw:
                self.raw = self.stack.enter_context(VideoWriter(
                    self.directory / "original.mp4", w, h, spec.rate, timestamped=True))
            if spec.processed:
                self.processed = self.stack.enter_context(VideoWriter(
                    self.directory / "processed.mp4", (w+s-1)//s, (h+s-1)//s,
                    spec.rate / config.temporal_factor, timestamped=True))
            self.capture_log = self.log("capture.csv", ("index", "arrival_s", "device_us", "video_time_s", "config"))
            self.output_log = self.log("processed.csv", ("index", "arrival_s", "device_us", "video_time_s", "processing_latency_ms", "mse", "psnr", "snr", "ssim"))
        except BaseException:
            self.stack.close()
            raise

    def log(self, name, fields):
        stream = self.stack.enter_context((self.directory / name).open("w", newline="", encoding="utf8"))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        return writer

    def input(self, frame, config):
        arrival = frame.arrival - self.origin
        if self.last_arrival is not None:
            self.intervals += 1
            interval = arrival - self.last_arrival
            delta = interval - self.mean
            self.mean += delta / self.intervals
            self.m2 += delta * (interval - self.mean)
        self.last_arrival = arrival
        if self.device_origin >= 0 and frame.device_us >= self.device_origin and (
                not self.captured or frame.device_us > self.device_last):
            stamp = (frame.device_us - self.device_origin) / 1e6
        else:
            stamp = arrival
            self.fallback_frames += 1
        self.device_last = frame.device_us
        stamp = max(self.last_stamp + 1e-6, stamp)
        self.last_stamp = stamp
        self.stamps[frame.index] = stamp
        if self.raw:
            self.raw.write(frame.rgb, timestamp=stamp)
        self.capture_log.writerow(dict(index=frame.index, arrival_s=arrival, device_us=frame.device_us,
                                      video_time_s=stamp, config=json.dumps(config.as_dict(), ensure_ascii=False)))
        self.captured += 1

    def output(self, frame, rgb, metrics):
        stamp = self.stamps.pop(frame.index)
        # 抽取后无需保存此前未保留的时间戳。
        while self.stamps:
            index = next(iter(self.stamps))
            if index > frame.index:
                break
            del self.stamps[index]
        if self.processed:
            self.processed.write(rgb, timestamp=stamp)
        delay = (perf_counter() - frame.arrival) * 1000
        self.delay_sum += delay
        self.delay_max = max(self.delay_max, delay)
        if self.first_output is None:
            self.first_output = stamp
        self.last_output = stamp
        self.output_log.writerow(dict(index=frame.index, arrival_s=frame.arrival-self.origin,
                                      device_us=frame.device_us, video_time_s=stamp,
                                      processing_latency_ms=delay, **metrics))
        self.outputs += 1

    def close(self, reason="正常结束"):
        try:
            self.stack.close()
        finally:
            (self.directory / "capture.json").write_text(json.dumps({
                "device": self.spec.device, "format": self.spec.format,
                "nominal_fps": float(self.spec.rate), "captured": self.captured,
                "processed_outputs": self.outputs, "raw_saved": self.spec.raw,
                "processed_saved": self.spec.processed, "end_reason": reason,
                "timestamp_source": "device_us when monotonic; host arrival fallback",
                "timestamp_fallback_frames": self.fallback_frames,
                "capture_fps": (self.captured-1)/self.last_arrival if self.last_arrival else 0.0,
                "video_input_fps": (self.captured-1)/self.last_stamp if self.last_stamp > 0 else 0.0,
                "video_output_fps": (self.outputs-1)/(self.last_output-self.first_output)
                    if self.outputs > 1 and self.last_output > self.first_output else 0.0,
                "arrival_jitter_ms": 1000*sqrt(self.m2/self.intervals) if self.intervals else 0.0,
                "mean_processing_latency_ms": self.delay_sum/self.outputs if self.outputs else 0.0,
                "max_processing_latency_ms": self.delay_max,
            }, ensure_ascii=False, indent=2), encoding="utf8")
