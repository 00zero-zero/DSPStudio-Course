"""图形界面后台任务；视频预览仅保留最新一帧待显示数据。"""
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import os
from threading import Condition, Event
from pathlib import Path

import numpy as np
from PySide6.QtCore import QThread, Signal

from ..operators.analysis import spatial_spectrum
from ..video import PreviewReader
from ..execution import Cancelled, ExecutionPlan
from ..pipeline import process


class Job(QThread):
    progress = Signal(int, int)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, source, destination, config):
        super().__init__()
        self.source, self.destination, self.config = source, destination, config
        self.cancel = Event()

    def run(self):
        try:
            result = process(self.source, self.destination, self.config,
                             self.progress.emit, self.cancel)
            self.completed.emit(result)
        except Cancelled:
            self.failed.emit("实验已取消。")
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class Task(QThread):
    completed = Signal(object)
    failed = Signal(str)
    progress = Signal(int,int)

    def __init__(self, operation, cancellable=False):
        super().__init__()
        self.operation = operation
        self.cancel = Event() if cancellable else None

    def run(self):
        try:
            value=self.operation(self.cancel,self.progress.emit) if self.cancel is not None else self.operation()
            self.completed.emit(value)
        except Cancelled:
            self.failed.emit("实验已取消。")
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class Playback(QThread):
    frame_ready = Signal()
    failed = Signal(str)

    def __init__(self, source: str, processed: str | None, factor: int, reconstruction="Linear"):
        super().__init__()
        self.source, self.processed, self.factor = source, processed, factor
        self.reconstruction=reconstruction
        self.condition = Condition()
        self.pending = None
        self.latest = None
        self.notification_pending = False
        self.stopping = False

    def request(self, seconds: float, spectrum: bool = False, stages: bool = False):
        with self.condition:
            if self.stopping:
                return
            if self.pending is not None:
                spectrum = spectrum or self.pending[1]
            self.pending = (seconds, spectrum, stages)
            self.condition.notify()

    def stop(self):
        with self.condition:
            self.stopping = True
            self.pending = self.latest = None
            self.condition.notify()

    def take_latest(self):
        """界面线程读取最新解码帧，尚未显示的旧帧将被替换。"""
        with self.condition:
            data = self.latest
            self.latest = None
            self.notification_pending = False
            return data

    def publish(self, data):
        with self.condition:
            if self.stopping:
                return
            if self.latest is not None and "spectra" not in data and "spectra" in self.latest:
                data["spectra"] = self.latest["spectra"]
                data["spectrum_time"] = self.latest["spectrum_time"]
            self.latest = data
            notify = not self.notification_pending
            self.notification_pending = True
        if notify:
            self.frame_ready.emit()

    def run(self):
        try:
            with ExitStack() as stack:
                original = PreviewReader(self.source)
                stack.callback(original.close)
                processed = PreviewReader(self.processed) if self.processed else None
                if processed:
                    stack.callback(processed.close)
                noisy_path=Path(self.processed).with_name("noisy.mp4") if self.processed else None
                noisy=PreviewReader(str(noisy_path)) if noisy_path and noisy_path.is_file() else None
                if noisy:stack.callback(noisy.close)
                cache = [None, None]
                while True:
                    with self.condition:
                        self.condition.wait_for(lambda: self.stopping or self.pending is not None)
                        if self.stopping:
                            return
                        seconds, analyze, stages = self.pending
                        self.pending = None
                    if stages and processed:
                        rate=float(processed.stream.average_rate or processed.stream.guessed_rate)
                        seconds=int(seconds*rate+1e-8)/rate
                    a = original.at(seconds,nearest=stages)
                    b = processed.at(seconds) if processed else None
                    data = {"time": seconds, "original": a, "processed": b}
                    if stages:
                        data["noisy"]=noisy.at(seconds) if noisy else None
                        if b is not None:
                            from ..operators.reconstruction import reconstruct
                            from ..operators.analysis import luminance
                            aligned=reconstruct(b.astype(np.float32)/255,a.shape[:2],self.factor,self.reconstruction)
                            data["difference"]=np.abs(luminance(a)/255-luminance(np.clip(aligned,0,1)))
                    if analyze:
                        spectra = []
                        for i, (frame, spacing) in enumerate(((a, 1), (b, self.factor))):
                            if frame is None:
                                break
                            entry = cache[i]
                            if entry is None or entry[0] is not frame:
                                fx, fy, spec = spatial_spectrum(frame, spacing)
                                magnitude = abs(spec)
                                np.maximum(magnitude, 1e-8, out=magnitude)
                                np.log10(magnitude, out=magnitude)
                                magnitude *= 20
                                entry = (frame, (fx, fy, magnitude))
                                cache[i] = entry
                            spectra.append(entry[1])
                        data["spectra"] = spectra
                        data["spectrum_time"] = seconds
                    self.publish(data)
        except Exception as exc:
            with self.condition:
                stopped = self.stopping
            if not stopped:
                self.failed.emit(f"{type(exc).__name__}: {exc}")


class LiveWorker(QThread):
    """预览只保留最新待处理帧；录制队列不覆盖任何已接收帧。"""
    frame_ready = Signal()
    failed = Signal(str)
    recording_finished = Signal(object)

    def __init__(self):
        super().__init__()
        from collections import deque
        self.condition = Condition()
        self.queue = deque()
        self.bytes = 0
        self.skipped = self.processed = self.outputs = self.display_skipped = 0
        self.latest = None
        self.pending_notification = False
        self.stopping = False
        self.reason = "正常结束"

    def submit(self, frame, config, recording):
        with self.condition:
            if self.stopping:
                return False
            if recording is None and self.queue and self.queue[-1][0] is not None and self.queue[-1][2] is None:
                old, _, _ = self.queue.pop()
                self.bytes -= old.rgb.nbytes
                self.skipped += 1
            if recording is not None and self.bytes + frame.rgb.nbytes > config.memory_mib * 2**20:
                return False
            self.queue.append((frame, config, recording))
            self.bytes += frame.rgb.nbytes
            self.condition.notify()
            return True

    def end_recording(self):
        with self.condition:
            self.queue.append((None, None, None))
            self.condition.notify()

    def stop(self, reason="正常结束"):
        with self.condition:
            self.stopping = True
            self.reason = reason
            self.condition.notify()

    def take_latest(self):
        with self.condition:
            value, self.latest = self.latest, None
            self.pending_notification = False
            return value

    def publish(self, data):
        with self.condition:
            if self.latest is not None:
                self.display_skipped += 1
            self.latest = data
            notify = not self.pending_notification
            self.pending_notification = True
        if notify:
            self.frame_ready.emit()

    def run(self):
        from time import perf_counter
        from ..realtime import LiveProcessor, LiveRecording, spectrum

        processor = recording = None
        pool = None
        workers = 1
        spec = config = None
        previous = -1
        last_spectrum = 0.0
        last_spectra = None

        def emit(output):
            nonlocal last_spectrum, last_spectra
            frame, rgb, metrics = output
            if recording is not None:
                recording.output(frame, rgb, metrics)
            self.outputs += 1
            now = perf_counter()
            if now - last_spectrum >= 0.15 or last_spectra is None:
                original_spectrum = spectrum(frame.rgb, 1)
                last_spectra = (original_spectrum, original_spectrum if rgb is frame.rgb
                                else spectrum(rgb, config.spatial_factor))
                last_spectrum = now
            self.publish((frame.rgb, rgb, last_spectra, metrics, perf_counter() - frame.arrival))

        def flush():
            nonlocal processor
            if processor is not None:
                try:
                    for output in processor.finish():
                        emit(output)
                finally:
                    processor.close()
                    processor = None

        def close_recording(reason):
            nonlocal recording
            if recording is not None:
                current, recording = recording, None
                current.close(reason)
                self.recording_finished.emit(current.directory)

        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.queue or self.stopping)
                    if not self.queue:
                        break
                    frame, settings, target = self.queue.popleft()
                    if frame is not None:
                        self.bytes -= frame.rgb.nbytes
                if frame is None:
                    flush()
                    close_recording("正常结束")
                    spec = config = None
                    previous = -1
                    continue
                discontinuity = frame.index != previous + 1 and (
                    settings.temporal_factor > 1 or settings.time_denoiser != "None")
                if target != spec or settings != config or discontinuity:
                    flush()
                    if target != spec:
                        close_recording("正常结束")
                        spec = target
                    config = settings
                    processor = LiveProcessor(config)
                    height, width = frame.rgb.shape[:2]
                    workers = ExecutionPlan.choose(SimpleNamespace(width=width, height=height), config).workers
                    last_spectra = None
                if spec is not None and recording is None:
                    recording = LiveRecording(spec, frame, config)
                batch = [frame]
                # 只消费已到达且同配置的连续帧，不为了凑批等待新输入。
                # 并行度沿用离线执行计划；时间窗口与编码保持严格输入顺序。
                if not processor.identity and workers > 1:
                    with self.condition:
                        while self.queue and len(batch) < workers:
                            upcoming, settings, target = self.queue[0]
                            if (upcoming is None or settings != config or target != spec
                                    or upcoming.index != batch[-1].index + 1):
                                break
                            self.queue.popleft()
                            self.bytes -= upcoming.rgb.nbytes
                            batch.append(upcoming)
                if len(batch) == 1:
                    prepared = (processor.prepare(frame, processor.index),)
                else:
                    if pool is None:
                        pool = ThreadPoolExecutor(max_workers=os.cpu_count() or 1, thread_name_prefix="dsp-live")
                    prepared = pool.map(processor.prepare, batch, range(processor.index, processor.index + len(batch)))
                for current, data in zip(batch, prepared, strict=True):
                    if recording is not None:
                        recording.input(current, config)
                    self.processed += 1
                    previous = current.index
                    for output in processor.push_prepared(current, data):
                        emit(output)
            flush()
            close_recording(self.reason)
        except Exception as exc:
            if processor is not None:
                processor.close()
            try:
                close_recording(f"处理失败：{exc}")
            finally:
                self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
