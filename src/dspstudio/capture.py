"""Qt 摄像头采集与时间戳统计。"""
from dataclasses import dataclass
from math import sqrt
from time import perf_counter

import numpy as np
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QImage
from PySide6.QtMultimedia import QCamera, QMediaCaptureSession, QMediaDevices, QVideoSink


@dataclass(slots=True)
class CapturedFrame:
    index: int
    arrival: float
    device_us: int
    rgb: np.ndarray


class CameraCapture(QObject):
    frame = Signal(object)
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.session = QMediaCaptureSession(self)
        self.sink = QVideoSink(self)
        self.session.setVideoSink(self.sink)
        self.sink.videoFrameChanged.connect(self.receive)
        self.camera = None
        self.reset()

    @staticmethod
    def devices():
        return QMediaDevices.videoInputs()

    def reset(self):
        self.count = self.gaps = self.intervals = 0
        self.first = self.last = self.mean = self.m2 = 0.0
        self.device_last = -1
        self.rate = 0.0

    def start(self, device, video_format):
        self.stop()
        self.reset()
        self.rate = video_format.maxFrameRate()
        self.camera = QCamera(device, self)
        self.camera.setCameraFormat(video_format)
        self.camera.errorOccurred.connect(lambda _, message: self.failed.emit(message))
        self.session.setCamera(self.camera)
        self.camera.start()

    def stop(self):
        if self.camera is not None:
            camera, self.camera = self.camera, None
            camera.stop()
            self.session.setCamera(None)
            camera.deleteLater()

    def receive(self, video):
        if self.camera is None or not video.isValid():
            return
        now = perf_counter()
        device_us = video.startTime()
        image = video.toImage().convertToFormat(QImage.Format.Format_RGB888)
        if image.isNull():
            self.failed.emit("无法转换摄像头帧。")
            return
        rgb = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(
            image.height(), image.bytesPerLine())[:, :image.width() * 3].reshape(
            image.height(), image.width(), 3).copy()
        if not self.count:
            self.first = now
        else:
            interval = now - self.last
            self.intervals += 1
            delta = interval - self.mean
            self.mean += delta / self.intervals
            self.m2 += delta * (interval - self.mean)
            if self.rate and self.device_last >= 0 and device_us > self.device_last:
                # 设备时间戳不连续只能用于估计，不等同于硬件丢帧计数。
                self.gaps += max(0, round((device_us - self.device_last) * self.rate / 1e6) - 1)
        self.last = now
        self.device_last = device_us
        packet = CapturedFrame(self.count, now, device_us, rgb)
        self.count += 1
        self.frame.emit(packet)

    def statistics(self):
        return {
            "captured": self.count,
            "capture_fps": (self.count - 1) / (self.last - self.first) if self.count > 1 else 0.0,
            "jitter_ms": 1000 * sqrt(self.m2 / self.intervals) if self.intervals else 0.0,
            "timestamp_gap_estimate": self.gaps,
        }
