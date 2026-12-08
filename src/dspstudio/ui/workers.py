"""Bounded GUI workers; media delivery uses a single latest-frame mailbox."""
from contextlib import ExitStack
from threading import Condition, Event
from pathlib import Path

import numpy as np
from PySide6.QtCore import QThread, Signal

from ..operators.analysis import spatial_spectrum
from ..video import PreviewReader
from ..execution import Cancelled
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
        """GUI thread consumes the most recent decoded frame; old frames are replaced."""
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
