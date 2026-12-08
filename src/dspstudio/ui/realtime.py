"""实时工作区：设备选择、信号处理、频谱、录制与离线交接。"""
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout,
    QLabel, QMessageBox, QPushButton, QScrollArea, QSplitter, QVBoxLayout, QWidget, QFrame,
)

from ..capture import CameraCapture
from ..model import DENOISERS, NOISES, SPATIAL_FILTERS, TEMPORAL_FILTERS, Experiment, RECONSTRUCTIONS, TIME_DENOISERS
from ..realtime import Recording
from .theme import SPECTRUM_LEVELS
from .workers import LiveWorker


class RealtimeView(QWidget):
    import_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.capture = CameraCapture(self)
        self.capture.frame.connect(self.receive)
        self.capture.failed.connect(self.failure)
        self.worker = self.recording = self.last_directory = self.latest = None
        self.displayed = 0
        self.started = 0.0
        self.build()
        self.refresh_devices()
        self.timer = QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self.statistics)

    def build(self):
        from .window import panel, combo, integer, decimal, image_view, spectrum_view, stat_tile
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(8)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter)
        self.control_panel = QWidget()
        self.control_panel.setMinimumWidth(290)
        self.control_panel.setMaximumWidth(410)
        left = QVBoxLayout(self.control_panel)
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(8)
        devices, content = panel("01  采集设备")
        form = QFormLayout()
        self.device = QComboBox()
        self.format = QComboBox()
        self.device.currentIndexChanged.connect(self.refresh_formats)
        form.addRow("摄像头", self.device)
        form.addRow("分辨率 / 帧率", self.format)
        content.addLayout(form)
        self.refresh_button = QPushButton("刷新")
        self.refresh_button.clicked.connect(self.refresh_devices)
        self.start_button = QPushButton("开始采集")
        self.start_button.clicked.connect(self.toggle_capture)
        self.start_button.setObjectName("primary")
        actions = QHBoxLayout()
        actions.addWidget(self.refresh_button)
        actions.addWidget(self.start_button, 1)
        content.addLayout(actions)
        left.addWidget(devices)
        settings, content = panel("02  实时信号处理")
        form = self.settings_form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.widgets = {
            "spatial_factor": integer(1, 16, 1),
            "temporal_factor": integer(1, 16, 1),
            "spatial_filter": combo(SPATIAL_FILTERS, "Kaiser"),
            "temporal_filter": combo(TEMPORAL_FILTERS, "Gaussian"),
            "noise": combo(NOISES, "None"),
            "strength": decimal(0, 1, 0.08, 0.01),
            "denoiser": combo(tuple(v for v in DENOISERS if v != "Neural"), "None"),
            "sigma": decimal(0.1, 10, 1, 0.1),
            "median_size": integer(1, 31, 3),
            "cutoff": decimal(0.001, 0.499, 0.15, 0.01),
            "periodic_fx": decimal(0, 0.5, 0.1875, 0.01, 4),
            "periodic_fy": decimal(0, 0.5, 0.125, 0.01, 4),
            "notch_width": decimal(0.001, 0.5, 0.012, 0.005),
            "time_denoiser": combo(TIME_DENOISERS, "None"),
            "time_window": integer(1, 31, 5),
            "reconstruction": combo(RECONSTRUCTIONS, "Linear"),
            "bit_depth": integer(1, 8, 8),
        }
        for key in ("median_size", "time_window"):
            self.widgets[key].setSingleStep(2)
        labels = ("空间抽取", "时间抽取", "空间抗混叠", "时间抗混叠", "噪声类型", "噪声强度",
                  "去噪方法", "高斯 σ", "中值窗口", "截止频率", "周期噪声 fx", "周期噪声 fy",
                  "陷波宽度", "时间去噪", "时间窗口", "重建插值", "量化位数")
        for label, widget in zip(labels, self.widgets.values(), strict=True):
            form.addRow(label, widget)
            if isinstance(widget, QComboBox):
                widget.currentIndexChanged.connect(self.update_config)
            else:
                widget.valueChanged.connect(self.update_config)
        self.ssim = QCheckBox("计算 SSIM（增加处理耗时）")
        self.ssim.toggled.connect(self.update_config)
        self.auto_noise = QCheckBox("自动估计噪声强度")
        self.auto_noise.toggled.connect(self.update_config)
        content.addLayout(form)
        content.addWidget(self.auto_noise)
        content.addWidget(self.ssim)
        self.update_config()
        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.addWidget(settings)
        controls_layout.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(controls)
        left.addWidget(scroll, 1)
        recording, content = panel("03  本地录制")
        self.raw_check = QCheckBox("保存原始视频")
        self.raw_check.setChecked(True)
        self.processed_check = QCheckBox("保存处理后视频")
        self.processed_check.setChecked(True)
        self.record_button = QPushButton("开始录制")
        self.record_button.setObjectName("recordAction")
        self.record_button.clicked.connect(self.toggle_record)
        self.record_button.setEnabled(False)
        self.snapshot_button = QPushButton("保存当前图像")
        self.snapshot_button.clicked.connect(self.snapshot)
        self.snapshot_button.setEnabled(False)
        self.import_button = QPushButton("将录像导入离线实验")
        self.import_button.clicked.connect(self.import_recording)
        self.import_button.setEnabled(False)
        choices = QHBoxLayout()
        choices.addWidget(self.raw_check)
        choices.addWidget(self.processed_check)
        content.addLayout(choices)
        actions = QHBoxLayout()
        actions.addWidget(self.record_button, 1)
        actions.addWidget(self.snapshot_button)
        content.addLayout(actions)
        content.addWidget(self.import_button)
        left.addWidget(recording)
        splitter.addWidget(self.control_panel)

        workspace = QWidget()
        right = QVBoxLayout(workspace)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(8)
        stat_row = QHBoxLayout()
        stat_row.setSpacing(7)
        self.stat_values = {}
        for key, label in (("capture", "采集帧率"), ("process", "处理帧率"),
                           ("output", "输出帧率"), ("display", "显示帧率"),
                           ("delay", "处理延迟")):
            tile, value = stat_tile(label)
            stat_row.addWidget(tile, 1)
            self.stat_values[key] = value
        right.addLayout(stat_row)
        self.status = QLabel("请选择摄像头与采集格式。")
        self.status.setWordWrap(True)
        self.status.setObjectName("state")
        self.stats = QLabel("等待采集 · 所有数据均在本地处理")
        self.stats.setWordWrap(True)
        self.stats.setObjectName("muted")
        right.addWidget(self.status)
        grid = QGridLayout()
        self.views = []
        self.view_captions = []
        self.spectra = []
        for column, title in enumerate(("原始画面", "处理后画面")):
            box, content = panel(title)
            widget, view, item = image_view()
            content.addWidget(widget, 1)
            caption = QLabel("等待采集")
            caption.setObjectName("muted")
            content.addWidget(caption)
            self.view_captions.append(caption)
            grid.addWidget(box, 0, column)
            self.views.append((view, item))
            widget, item = spectrum_view(title + " · 空间幅度谱")
            grid.addWidget(widget, 1, column)
            self.spectra.append((widget, item))
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        right.addLayout(grid, 1)
        right.addWidget(self.stats)
        splitter.addWidget(workspace)
        splitter.setSizes([325, 1050])
        self.shapes = [None, None]
        self.spectrum_shapes = [None, None]
        self.spectrum_data = [None, None]

    def update_config(self, *_):
        values = {key: widget.currentData() if isinstance(widget, QComboBox) else widget.value()
                  for key, widget in self.widgets.items()}
        for key in ("median_size", "time_window"):
            values[key] |= 1
        self.config = Experiment(**values, compute_ssim=self.ssim.isChecked(), auto_noise=self.auto_noise.isChecked())
        config = self.config
        method, noise = config.denoiser, config.noise
        estimate = method in ("Wiener", "Bilateral", "Nonlocal means", "Wavelet")
        visible = {
            "spatial_filter": config.spatial_factor > 1, "temporal_filter": config.temporal_factor > 1,
            "strength": noise != "None" or estimate,
            "sigma": method in ("Gaussian", "Bilateral"),
            "median_size": method in ("Median", "Adaptive median", "Nonlocal means"),
            "cutoff": method in ("FIR", "IIR"),
            "periodic_fx": noise == "Periodic" or method == "Notch",
            "periodic_fy": noise == "Periodic" or method == "Notch",
            "notch_width": method == "Notch",
            "time_window": config.time_denoiser != "None",
            "reconstruction": config.spatial_factor > 1,
        }
        for key, show in visible.items():
            self.settings_form.setRowVisible(self.widgets[key], show)
        self.auto_noise.setVisible(estimate)

    def refresh_devices(self):
        if self.worker:
            return
        self.device.clear()
        for device in self.capture.devices():
            self.device.addItem(device.description(), device)
        self.refresh_formats()

    def refresh_formats(self, *_):
        self.format.clear()
        device = self.device.currentData()
        if device is None:
            return
        formats = sorted(device.videoFormats(), key=lambda f: (
            f.resolution().width() * f.resolution().height(), f.maxFrameRate()), reverse=True)
        for f in formats:
            size = f.resolution()
            self.format.addItem(f"{size.width()} × {size.height()} · {f.maxFrameRate():.3g} fps · {f.pixelFormat().name}", f)
        for index, f in enumerate(formats):
            if f.resolution().width() <= 640 and f.resolution().height() <= 480 and f.maxFrameRate() >= 25:
                self.format.setCurrentIndex(index)
                break

    def toggle_capture(self):
        if self.worker is not None:
            self.stop()
            return
        device, video_format = self.device.currentData(), self.format.currentData()
        if device is None or video_format is None:
            self.status.setText("没有可用摄像头或采集格式。")
            return
        self.worker = LiveWorker()
        self.worker.frame_ready.connect(self.render)
        self.worker.failed.connect(self.failure)
        self.worker.recording_finished.connect(self.recording_done)
        self.worker.finished.connect(self.worker_done)
        self.worker.start()
        self.displayed = 0
        self.latest = None
        self.snapshot_button.setEnabled(False)
        self.started = perf_counter()
        self.delay = 0.0
        self.metrics = {}
        self.device.setEnabled(False)
        self.format.setEnabled(False)
        self.refresh_button.setEnabled(False)
        self.start_button.setText("停止采集")
        self.record_button.setEnabled(True)
        self.status.setText("正在采集；时间滤波使用有限延迟中心窗口。")
        self.timer.start()
        self.capture.start(device, video_format)

    def receive(self, frame):
        if self.worker and not self.worker.submit(frame, self.config, self.recording):
            self.failure("录制处理队列达到内存预算，已停止采集；已接收的录制帧将继续写入。")

    def toggle_record(self):
        if self.recording:
            self.worker.end_recording()
            self.recording = None
            self.record_button.setText("开始录制")
            self.record_button.setProperty("recording", False)
            self.record_button.style().unpolish(self.record_button)
            self.record_button.style().polish(self.record_button)
            self.record_button.setEnabled(False)
            self.status.setText("正在完成已接收录像帧。")
            return
        if not self.raw_check.isChecked() and not self.processed_check.isChecked():
            self.status.setText("请至少选择一种录像。")
            return
        directory = QFileDialog.getExistingDirectory(self, "选择录像保存目录", str(Path.cwd()))
        if not directory:
            return
        self.recording = Recording(
            Path(directory) / datetime.now().strftime("capture-%Y%m%d-%H%M%S-%f"),
            self.raw_check.isChecked(), self.processed_check.isChecked(),
            Fraction(self.format.currentData().maxFrameRate()).limit_denominator(1001),
            self.device.currentText(), self.format.currentText())
        self.record_button.setText("停止录制")
        self.raw_check.setEnabled(False)
        self.processed_check.setEnabled(False)
        self.record_button.setProperty("recording", True)
        self.record_button.style().unpolish(self.record_button)
        self.record_button.style().polish(self.record_button)
        self.import_button.setEnabled(False)
        for key in ("spatial_factor", "temporal_factor"):
            self.widgets[key].setEnabled(False)
        self.status.setText("正在录制；固定抽取倍率，其余处理参数仍可即时调整。")

    def recording_done(self, directory):
        self.last_directory = directory
        self.raw_check.setEnabled(True)
        self.processed_check.setEnabled(True)
        self.import_button.setEnabled((directory / "original.mp4").is_file())
        self.record_button.setEnabled(self.worker is not None and not self.worker.stopping)
        for key in ("spatial_factor", "temporal_factor"):
            self.widgets[key].setEnabled(True)
        import json
        summary = json.loads((directory / "capture.json").read_text(encoding="utf8"))
        self.status.setText(f"录像已保存：{directory} · {summary['end_reason']}")

    def import_recording(self):
        if self.last_directory:
            self.import_requested.emit(str(self.last_directory / "original.mp4"))

    def render(self):
        worker = self.sender()
        if worker is not self.worker:
            return
        data = worker.take_latest()
        if data is None:
            return
        original, processed, spectra, metrics, delay = data
        self.latest = original, processed
        if not self.snapshot_button.isEnabled():
            self.snapshot_button.setEnabled(True)
        self.displayed += 1
        self.delay = delay
        self.metrics = metrics
        for index, (image, (view, item)) in enumerate(zip(self.latest, self.views)):
            item.setImage(image, autoLevels=False, levels=(0, 255))
            if self.shapes[index] != image.shape:
                self.shapes[index] = image.shape
                self.view_captions[index].setText(f"{image.shape[1]} × {image.shape[0]}  ·  RGB")
                item.setRect(QRectF(0, 0, original.shape[1], original.shape[0]))
                view.autoRange()
        for index, ((fx, fy, magnitude), (widget, item)) in enumerate(zip(spectra, self.spectra)):
            if self.spectrum_data[index] is not magnitude:
                self.spectrum_data[index] = magnitude
                item.setImage(magnitude, autoLevels=False, levels=SPECTRUM_LEVELS)
            dx = float(fx[1] - fx[0]) if len(fx) > 1 else 1
            dy = float(fy[1] - fy[0]) if len(fy) > 1 else 1
            shape = len(fx), len(fy), dx, dy
            if shape != self.spectrum_shapes[index]:
                self.spectrum_shapes[index] = shape
                item.setRect(QRectF(float(fx[0])-dx/2, float(fy[0])-dy/2, len(fx)*dx, len(fy)*dy))
                widget.setRange(xRange=(-0.5, 0.5), yRange=(-0.5, 0.5), padding=0.02)

    def statistics(self):
        worker = self.worker
        if worker is None:
            return
        stat = self.capture.statistics()
        elapsed = max(perf_counter() - self.started, 1e-6)
        metrics = getattr(self, "metrics", {})
        quality = " · ".join(f"{key.upper()} {value:.4g}" for key, value in metrics.items() if value is not None)
        rates = {"capture": stat["capture_fps"], "process": worker.processed / elapsed,
                 "output": worker.outputs / elapsed, "display": self.displayed / elapsed}
        for key, value in rates.items():
            self.stat_values[key].setText(f"{value:.1f} fps")
        self.stat_values["delay"].setText(f"{1000 * getattr(self, 'delay', 0):.1f} ms")
        self.stats.setText(
            f"到达抖动 {stat['jitter_ms']:.1f} ms · 标称间隔缺采样估计 {stat['timestamp_gap_estimate']} "
            f"（非硬件丢帧） · 过期预览 {worker.skipped} · 显示覆盖 {worker.display_skipped}\n{quality}")

    def snapshot(self):
        if self.latest is None:
            return
        directory = QFileDialog.getExistingDirectory(self, "选择图像保存目录")
        if directory:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            for name, rgb in zip(("original", "processed"), self.latest):
                h, w = rgb.shape[:2]
                image = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888)
                image.save(str(Path(directory) / f"{stamp}-{name}.png"))

    def failure(self, message):
        self.status.setText(message)
        self.stop(message)

    def stop(self, reason="正常结束"):
        self.capture.stop()
        if self.worker:
            self.recording = None
            self.worker.stop(reason)
            self.start_button.setEnabled(False)
            self.record_button.setEnabled(False)

    def worker_done(self):
        self.statistics()
        self.timer.stop()
        worker, self.worker = self.worker, None
        if self.status.text().startswith("正在采集"):
            self.status.setText("采集已停止。")
        if worker:
            worker.deleteLater()
        self.recording = None
        self.raw_check.setEnabled(True)
        self.processed_check.setEnabled(True)
        self.device.setEnabled(True)
        self.format.setEnabled(True)
        self.refresh_button.setEnabled(True)
        self.start_button.setEnabled(True)
        self.start_button.setText("开始采集")
        self.record_button.setEnabled(False)
        self.record_button.setText("开始录制")
        self.record_button.setProperty("recording", False)
        self.record_button.style().unpolish(self.record_button)
        self.record_button.style().polish(self.record_button)
        for key in ("spatial_factor", "temporal_factor"):
            self.widgets[key].setEnabled(True)

    def shutdown(self):
        self.stop()
        if self.worker:
            self.worker.wait()
