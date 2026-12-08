"""桌面实验主窗口，提供同步视频播放与实验控制。"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, QRectF, QSignalBlocker, Slot, QUrl, QTranslator, QLibraryInfo
from PySide6.QtGui import QCloseEvent, QDesktopServices, QShortcut, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QBoxLayout, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QProgressBar, QPushButton, QScrollArea,
    QSizePolicy, QSlider, QSpinBox, QSplitter, QTabWidget, QVBoxLayout, QWidget,
)

from ..model import DENOISERS, NOISES, SPATIAL_FILTERS, TEMPORAL_FILTERS, Experiment, RECONSTRUCTIONS, TIME_DENOISERS
from ..video import inspect
from ..presentation import ALGORITHMS, STAGES, metric_label, algorithm_label
from .workers import Job, Playback, Task
from .course import CourseView, HistoryView, FrequencyView, TheoryView

from .theme import ACCENT, SECOND, AMBER, SPECTRUM_LEVELS, configure, theme_colors


def panel(title: str):
    box = QFrame()
    box.setObjectName("panel")
    layout = QVBoxLayout(box)
    layout.setContentsMargins(12, 9, 12, 9)
    layout.setSpacing(6)
    heading = QLabel(title)
    heading.setObjectName("heading")
    layout.addWidget(heading)
    return box, layout


def stat_tile(title):
    tile = QFrame()
    tile.setObjectName("stat")
    layout = QVBoxLayout(tile)
    layout.setContentsMargins(11, 7, 11, 7)
    layout.setSpacing(2)
    heading = QLabel(title)
    heading.setObjectName("statTitle")
    value = QLabel("—")
    value.setObjectName("statValue")
    layout.addWidget(heading)
    layout.addWidget(value)
    return tile, value


def combo(values, default):
    widget = QComboBox()
    for value in values:
        widget.addItem(algorithm_label(value), value)
    widget.setCurrentIndex(widget.findData(default))
    return widget


def integer(minimum, maximum, value):
    widget = QSpinBox()
    widget.setRange(minimum, maximum)
    widget.setValue(value)
    return widget


def decimal(minimum, maximum, value, step, decimals=3):
    widget = QDoubleSpinBox()
    widget.setDecimals(decimals)
    widget.setRange(minimum, maximum)
    widget.setSingleStep(step)
    widget.setValue(value)
    return widget


def image_view():
    widget = pg.GraphicsLayoutWidget()
    view = widget.addViewBox(lockAspect=True, invertY=True, enableMenu=False)
    item = pg.ImageItem(axisOrder="row-major", autoDownsample=True)
    view.addItem(item)
    return widget, view, item


def plot(title, x, y, units=None):
    widget = pg.PlotWidget(title=title, enableMenu=False)
    widget.setLabel("bottom", x, units=units)
    widget.setLabel("left", y)
    widget.showGrid(x=True, y=True, alpha=0.13)
    widget.getAxis("bottom").enableAutoSIPrefix(False)
    widget.getAxis("left").enableAutoSIPrefix(False)
    return widget


def spectrum_view(title):
    widget = plot(title, "水平空间频率", "垂直空间频率", "周期/像素")
    widget.setLabel("left", "垂直空间频率", units="周期/像素")
    widget.setAspectLocked(False)
    widget.getAxis("bottom").enableAutoSIPrefix(False)
    widget.getAxis("left").enableAutoSIPrefix(False)
    item = pg.ImageItem(axisOrder="row-major", autoDownsample=True)
    color_map = pg.colormap.get("viridis")
    widget.addItem(item)
    colorbar = pg.ColorBarItem(values=SPECTRUM_LEVELS, colorMap=color_map, label="dB", interactive=False, width=11)
    colorbar.setImageItem(item, insert_in=widget.getPlotItem())
    return widget, item


class Studio(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DSPStudio · 数字信号处理课程设计")
        self.setAcceptDrops(True)
        self.resize(1440, 930)
        self.setMinimumSize(1000, 660)
        self.source = None
        self.info = None
        self.result = None
        self.destination = None
        self.job = None
        self.aux = None
        self.playback = None
        self.retired_playback = set()
        self.task_callback = None
        self.quality = None
        self.preview_frames = [None, None]
        self.spectrum_shapes = [None, None]
        self.spectrum_data = [None, None]
        self.playing = False
        self.position = self.anchor_position = self.anchor_time = 0.0
        self.last_analysis = -1.0
        self.preview_shapes = [None, None]
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self.tick)
        self.build()
        self.set_controls()

    def build(self):
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 8, 0, 0)
        root.setSpacing(9)
        toolbar, source_line = self.build_header()
        commandbar = QFrame()
        commandbar.setObjectName("commandbar")
        self.command_layout = QBoxLayout(QBoxLayout.Direction.TopToBottom, commandbar)
        self.command_layout.setContentsMargins(10, 7, 10, 7)
        self.command_layout.setSpacing(9)
        self.command_toolbar = QWidget()
        toolbar.setContentsMargins(0, 0, 0, 0)
        self.command_toolbar.setLayout(toolbar)
        self.command_source = QWidget()
        source_line.setContentsMargins(0, 0, 0, 0)
        self.command_source.setLayout(source_line)
        self.command_layout.addWidget(self.command_toolbar)
        self.command_layout.addWidget(self.command_source, 1)
        root.addWidget(commandbar)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self.build_controls())
        splitter.addWidget(self.build_workspace())
        splitter.setSizes([335, 1100])
        root.addWidget(splitter, 1)
        from .realtime import RealtimeView
        self.channels = QTabWidget()
        self.channels.setObjectName("channels")
        self.channels.tabBar().setObjectName("channelBar")
        self.channels.tabBar().setExpanding(False)
        self.realtime = RealtimeView(self)
        self.channels.addTab(self.realtime, "实时处理")
        self.channels.addTab(central, "离线处理")
        self.channels.setCurrentIndex(1)
        self.channels.currentChanged.connect(self.channel_changed)
        self.realtime.import_requested.connect(self.import_capture)
        shell = QWidget()
        shell.setObjectName("shell")
        shell_layout = QVBoxLayout(shell)
        shell_layout.setContentsMargins(14, 10, 14, 9)
        shell_layout.setSpacing(8)
        brand_box = QWidget()
        brand_layout = QHBoxLayout(brand_box)
        brand_layout.setContentsMargins(0, 0, 16, 0)
        brand_layout.setSpacing(9)
        brand = QLabel("DSPStudio")
        brand.setObjectName("brand")
        brand.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        subtitle = QLabel("数字信号处理 · 视频实验台")
        subtitle.setObjectName("subtitle")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        brand_layout.addWidget(brand)
        brand_layout.addWidget(subtitle)
        tools_box = QWidget()
        tools_layout = QHBoxLayout(tools_box)
        tools_layout.setContentsMargins(12, 0, 0, 0)
        tools_layout.addWidget(self.theme_button)
        tools_layout.addWidget(self.presentation_button)
        self.channels.setCornerWidget(brand_box, Qt.Corner.TopLeftCorner)
        self.channels.setCornerWidget(tools_box, Qt.Corner.TopRightCorner)
        shell_layout.addWidget(self.channels, 1)
        self.setCentralWidget(shell)
        self.statusBar().showMessage("就绪")
        self.refresh_parameters()
        self.reflow_commandbar()

    def reflow_commandbar(self):
        required = (self.command_toolbar.minimumSizeHint().width()
                    + self.state_label.sizeHint().width()
                    + self.source_label.fontMetrics().horizontalAdvance(self.source_label.text()) + 76)
        direction = (QBoxLayout.Direction.LeftToRight if self.width() >= required
                     else QBoxLayout.Direction.TopToBottom)
        if self.command_layout.direction() != direction:
            self.command_layout.setDirection(direction)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "command_layout") and hasattr(self, "channels"):
            self.reflow_commandbar()

    def channel_changed(self, index):
        if index == 0:
            self.pause()

    def import_capture(self, path):
        if self.job or self.aux:
            self.statusBar().showMessage("请等待当前离线实验完成。")
            return
        if self.set_source(path):
            self.channels.setCurrentIndex(1)

    def build_header(self):
        top = QHBoxLayout()
        self.open_button = QPushButton("打开视频")
        self.open_button.clicked.connect(self.open_source)
        self.demo_button = QPushButton("生成演示")
        self.demo_button.clicked.connect(self.create_demo)
        self.compare_button = QPushButton("标准对照")
        self.compare_button.clicked.connect(self.standard_comparison)
        self.load_button = QPushButton("打开实验")
        self.load_button.clicked.connect(self.open_result)
        self.export_button = QPushButton("保存截图")
        self.export_button.clicked.connect(self.export_view)
        self.report_button = QPushButton("导出报告")
        self.report_button.clicked.connect(self.export_report)
        self.folder_button = QPushButton("结果目录")
        self.folder_button.clicked.connect(self.open_folder)
        self.theme_button=QPushButton("浅色主题")
        self.theme_button.clicked.connect(self.switch_theme)
        self.light=False
        self.presentation_button=QPushButton("课堂演示")
        self.presentation_button.clicked.connect(self.toggle_presentation)
        self.fullscreen_shortcut=QShortcut(QKeySequence("F11"),self)
        self.fullscreen_shortcut.activated.connect(self.toggle_presentation)
        for button in (self.open_button, self.demo_button, self.compare_button, self.load_button, self.export_button, self.report_button, self.folder_button):
            top.addWidget(button)

        top.addStretch()
        self.source_label = QLabel("请选择本地视频，开始数字信号处理实验。")
        self.source_label.setWordWrap(True)
        self.source_label.setObjectName("muted")
        source_line = QHBoxLayout()
        self.state_label = QLabel("就绪")
        self.state_label.setObjectName("state")
        source_line.addWidget(self.state_label)
        source_line.addWidget(self.source_label, 1)

        return top, source_line

    def build_controls(self):
        left = QScrollArea()
        left.setWidgetResizable(True)
        left.setFrameShape(QFrame.Shape.NoFrame)
        left.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        control = QWidget()
        controls = QVBoxLayout(control)
        controls.setContentsMargins(0, 0, 8, 0)
        controls.setSpacing(7)
        presets, preset_layout = panel("实验预设")
        self.presets = {
            "自定义": {},
            "直接降采样 · 4倍": {"spatial_factor":4,"temporal_factor":4,"spatial_filter":"Direct","temporal_filter":"Direct"},
            "抗混叠降采样 · 4倍": {"spatial_factor":4,"temporal_factor":4},
            "高斯噪声 · 维纳滤波": {"noise":"Gaussian","denoiser":"Wiener"},
            "椒盐噪声 · 中值滤波": {"noise":"Salt and pepper","denoiser":"Median"},
            "周期噪声 · 陷波滤波": {"noise":"Periodic","denoiser":"Notch"},
        }
        self.preset = combo(tuple(self.presets), "自定义")
        preset_layout.addWidget(self.preset)
        controls.addWidget(presets)

        sampling, sampling_layout = panel("01  采样与混叠")
        sampling_form = QFormLayout()
        sampling_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.spatial = integer(1, 16, 1)
        self.spatial.setToolTip("空间抽取 M：输出宽高向上取整除以 M，奈奎斯特频率 1/(2M) 周期/原始像素。")
        self.temporal = integer(1, 16, 1)
        self.temporal.setToolTip("时间抽取 M：输出帧率 f/M，奈奎斯特频率 f/(2M)。")
        self.spatial_filter = combo(SPATIAL_FILTERS, "Kaiser")
        self.temporal_filter = combo(TEMPORAL_FILTERS, "Gaussian")
        sampling_form.addRow("空间抽取倍数", self.spatial)
        sampling_form.addRow("时间抽取倍数", self.temporal)
        sampling_form.addRow("空间抗混叠", self.spatial_filter)
        sampling_form.addRow("时间抗混叠", self.temporal_filter)
        self.reconstruction=combo(RECONSTRUCTIONS,"Linear")
        sampling_form.addRow("重建插值",self.reconstruction)
        self.bits=integer(1,8,8)
        self.bits.setToolTip("B 位对应 2^B 个均匀量化级。8 位为原有编码前浮点基线；低于 8 位时测量附加量化误差。")
        sampling_form.addRow("量化位深",self.bits)
        self.sampling_form = sampling_form
        sampling_layout.addLayout(sampling_form)
        self.plan_label = QLabel("导入视频后显示输出采样参数。")
        self.plan_label.setObjectName("muted")
        self.plan_label.setWordWrap(True)
        sampling_layout.addWidget(self.plan_label)
        controls.addWidget(sampling)

        noise, noise_layout = panel("02  噪声生成")
        noise_form = QFormLayout()
        noise_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.noise = combo(NOISES, "None")
        self.strength = decimal(0, 1, 0.08, 0.01)
        self.fx = decimal(-0.5, 0.5, 0.1875, 0.005, 4)
        self.fy = decimal(-0.5, 0.5, 0.125, 0.005, 4)
        self.seed = integer(0, 2**31 - 1, 2026)
        for label, field in (("噪声类型", self.noise), ("噪声强度", self.strength),
                             ("水平频率 fx", self.fx), ("垂直频率 fy", self.fy),
                             ("随机种子", self.seed)):
            noise_form.addRow(label, field)
        self.noise_form = noise_form
        noise_layout.addLayout(noise_form)
        controls.addWidget(noise)

        filtering, filter_layout = panel("03  数字滤波")
        filter_form = QFormLayout()
        filter_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.denoiser = combo(DENOISERS, "None")
        self.sigma = decimal(0, 20, 1, 0.1)
        self.median = integer(1, 31, 3)
        self.median.setSingleStep(2)
        self.cutoff = decimal(0.001, 0.499, 0.15, 0.01)
        self.notch = decimal(0.001, 0.25, 0.012, 0.001)
        self.model = QLineEdit()
        self.model.setPlaceholderText("选择训练好的 .pt 模型")
        choose_model = QPushButton("浏览")
        choose_model.clicked.connect(self.choose_model)
        model_row = QHBoxLayout()
        model_row.addWidget(self.model)
        model_row.addWidget(choose_model)
        for label, field in (("滤波方法", self.denoiser), ("高斯标准差", self.sigma),
                             ("中值窗口", self.median), ("低通截止频率", self.cutoff),
                             ("陷波宽度", self.notch)):
            filter_form.addRow(label, field)
        filter_form.addRow("神经网络模型", model_row)
        self.time_denoiser=combo(TIME_DENOISERS,"None")
        self.time_window=integer(1,31,5);self.time_window.setSingleStep(2)
        self.time_window.setToolTip("中心时间窗口；高斯窗口按此参数确定标准差。运动补偿估计全局平移。")
        self.auto_noise=QCheckBox("自动估计噪声")
        filter_form.addRow("时间滤波",self.time_denoiser)
        filter_form.addRow("时间窗口",self.time_window)
        filter_form.addRow(self.auto_noise)
        self.filter_form, self.model_row = filter_form, model_row
        self.filter_hint = QLabel()
        self.filter_hint.setWordWrap(True)
        self.filter_hint.setObjectName("muted")
        filter_layout.addLayout(filter_form)
        filter_layout.addWidget(self.filter_hint)
        controls.addWidget(filtering)

        options, options_layout = panel("04  实验设置")
        option_form = QFormLayout()
        option_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.memory = integer(32, 4096, 256)
        self.memory.setSuffix(" MiB")
        self.ssim = QCheckBox("计算结构相似度 SSIM")
        self.ssim.setChecked(True)
        option_form.addRow("工作缓存", self.memory)
        self.memory.setToolTip("控制时间滤波缓存和并行帧缓冲的估算预算，不是进程总内存上限。")
        option_form.addRow(self.ssim)
        options_layout.addLayout(option_form)
        self.run_button = QPushButton("运行实验")
        self.run_button.setObjectName("primary")
        self.run_button.clicked.connect(self.start_job)
        self.cancel_button = QPushButton("取消")
        self.cancel_button.clicked.connect(self.cancel_job)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFormat("%p%")
        controls.addWidget(options)
        controls.addStretch()
        self.config_widgets = {
            "reconstruction":self.reconstruction,"bit_depth":self.bits,
            "time_denoiser":self.time_denoiser,"time_window":self.time_window,
            "auto_noise":self.auto_noise,
            "spatial_factor":self.spatial, "temporal_factor":self.temporal,
            "spatial_filter":self.spatial_filter, "temporal_filter":self.temporal_filter,
            "noise":self.noise, "strength":self.strength, "denoiser":self.denoiser,
            "sigma":self.sigma, "median_size":self.median, "cutoff":self.cutoff,
            "periodic_fx":self.fx, "periodic_fy":self.fy, "notch_width":self.notch,
            "seed":self.seed, "memory_mib":self.memory, "model":self.model,
            "compute_ssim":self.ssim,
        }
        for widget in self.config_widgets.values():
            if isinstance(widget, QComboBox):
                widget.currentTextChanged.connect(self.refresh_parameters)
            elif isinstance(widget, QCheckBox):
                widget.toggled.connect(self.refresh_parameters)
            elif isinstance(widget, QLineEdit):
                widget.textChanged.connect(self.refresh_parameters)
            else:
                widget.valueChanged.connect(self.refresh_parameters)
        self.preset.currentTextChanged.connect(self.apply_preset)

        left.setWidget(control)
        left_shell = QWidget()
        self.control_panel=left_shell
        left_shell.setMinimumWidth(300)
        left_shell.setMaximumWidth(400)
        left_layout = QVBoxLayout(left_shell)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)
        left_layout.addWidget(left, 1)
        actions = QHBoxLayout()
        actions.addWidget(self.run_button, 1)
        actions.addWidget(self.cancel_button)
        left_layout.addLayout(actions)
        left_layout.addWidget(self.progress)
        return left_shell

    def build_workspace(self):
        workspace = QWidget()
        workspace_layout = QVBoxLayout(workspace)
        workspace_layout.setContentsMargins(0, 0, 0, 0)
        workspace_layout.setSpacing(8)
        previews = self.build_previews()
        stats = self.build_stats()
        playback = self.build_playback_controls()
        self.build_analysis_tabs()
        vertical = QSplitter(Qt.Orientation.Vertical)
        vertical.setChildrenCollapsible(False)
        vertical.addWidget(previews)
        vertical.addWidget(self.tabs)
        vertical.setSizes([380, 350])
        workspace_layout.addLayout(stats)
        workspace_layout.addWidget(vertical, 1)
        workspace_layout.addLayout(playback)
        return workspace

    def build_previews(self):
        previews = QSplitter(Qt.Orientation.Horizontal)
        self.preview_items, self.preview_views, self.preview_labels = [], [], []
        for name in ("原始视频", "处理后视频"):
            box, layout = panel(name)
            widget, view, item = image_view()
            caption = QLabel("未导入视频")
            caption.setObjectName("muted")
            layout.addWidget(widget, 1)
            layout.addWidget(caption)
            previews.addWidget(box)
            self.preview_items.append(item)
            self.preview_views.append(view)
            self.preview_labels.append(caption)
        previews.setSizes([500, 500])
        self.preview_views[1].setXLink(self.preview_views[0])
        self.preview_views[1].setYLink(self.preview_views[0])
        return previews

    def build_stats(self):
        stats = QHBoxLayout()
        stats.setSpacing(7)
        self.stats = {}
        for key, label in (("size","输出分辨率"),("rate","输出帧率"),
                           ("psnr","峰值信噪比"),("ssim","结构相似度"),("wall","处理耗时")):
            tile, value = stat_tile(label)
            stats.addWidget(tile,1)
            self.stats[key] = value
        return stats

    def build_playback_controls(self):
        playback = QHBoxLayout()
        self.play_button = QPushButton("播放")
        self.play_button.clicked.connect(self.toggle_play)
        self.time_slider = QSlider(Qt.Orientation.Horizontal)
        self.time_slider.setRange(0, 0)
        self.time_slider.sliderPressed.connect(self.pause)
        self.time_slider.valueChanged.connect(self.seek)
        self.time_label = QLabel("0.000 / 0.000 s")
        self.previous_button = QPushButton("‹ 上一帧")
        self.previous_button.clicked.connect(lambda: self.step(-1))
        self.next_button = QPushButton("下一帧 ›")
        self.next_button.clicked.connect(lambda: self.step(1))
        self.speed = combo(("0.25x","0.5x","1x","1.5x","2x"),"1x")
        self.speed.currentTextChanged.connect(self.change_speed)
        self.reset_view_button = QPushButton("适应窗口")
        self.reset_view_button.clicked.connect(self.fit_previews)
        self.time_label.setMinimumWidth(140)
        playback.addWidget(self.previous_button)
        playback.addWidget(self.play_button)
        playback.addWidget(self.next_button)
        playback.addWidget(self.time_slider, 1)
        playback.addWidget(self.time_label)
        playback.addWidget(self.speed)
        playback.addWidget(self.reset_view_button)
        return playback

    def build_analysis_tabs(self):
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.spectrum_items = []
        spatial_page = QWidget()
        spatial_root = QVBoxLayout(spatial_page)
        spatial_root.setContentsMargins(5,5,5,5)
        spatial_toolbar = QHBoxLayout()
        note = QLabel("幅度谱 · 固定 −80 至 0 dB · 周期/原始像素")
        note.setObjectName("muted")
        self.common_axes = QCheckBox("统一频率坐标")
        self.common_axes.setChecked(True)
        self.common_axes.toggled.connect(self.set_frequency_ranges)
        spatial_toolbar.addWidget(note)
        spatial_toolbar.addStretch()
        spatial_toolbar.addWidget(self.common_axes)
        spatial_root.addLayout(spatial_toolbar)
        spatial_layout = QHBoxLayout()
        spatial_root.addLayout(spatial_layout,1)
        self.spectrum_readout=QLabel("点击空间频谱读取频率、幅度与局部频带峰值。")
        self.spectrum_readout.setObjectName("muted")
        spatial_root.addWidget(self.spectrum_readout)
        for title in ("原始空间幅度谱（dB）", "处理后空间幅度谱（dB）"):
            widget, item = spectrum_view(title)
            spatial_layout.addWidget(widget)
            self.spectrum_items.append((widget, item))
            widget.scene().sigMouseClicked.connect(lambda event,w=widget,img=item:self.spectrum_click(event,w,img))
        self.tabs.addTab(spatial_page, "空间频谱")
        self.tabs.currentChanged.connect(self.tab_changed)
        self.temporal_plot = plot("固定采样点的时间频谱", "频率", "幅值", "Hz")
        self.temporal_plot.addLegend()
        self.tabs.addTab(self.temporal_plot, "时间频谱")
        cube_page = QWidget()
        cube_layout = QVBoxLayout(cube_page)
        cube_controls = QHBoxLayout()
        cube_controls.addWidget(QLabel("窗口帧数"))
        self.cube_frames = integer(8, 512, 128)
        cube_controls.addWidget(self.cube_frames)
        cube_controls.addWidget(QLabel("区域尺寸（像素）"))
        self.cube_roi = integer(8, 256, 96)
        cube_controls.addWidget(self.cube_roi)
        self.cube_projection = combo(("f_t / f_x", "f_t / f_y"), "f_t / f_x")
        self.cube_projection.currentIndexChanged.connect(self.show_cube)
        cube_controls.addWidget(self.cube_projection)
        self.cube_button = QPushButton("从游标分析")
        self.cube_button.clicked.connect(self.compute_cube)
        cube_controls.addWidget(self.cube_button)
        cube_controls.addStretch()
        cube_layout.addLayout(cube_controls)
        cube_views = QHBoxLayout()
        self.cube_items = []
        for label in ("原始时空频谱", "处理后时空频谱"):
            widget = plot(label, "水平空间频率", "时间频率", "周期/像素")
            widget.setLabel("left", "时间频率", units="Hz")
            widget.getAxis("bottom").enableAutoSIPrefix(False)
            widget.getAxis("left").enableAutoSIPrefix(False)
            item = pg.ImageItem(axisOrder="row-major")
            widget.addItem(item)
            colorbar = pg.ColorBarItem(values=SPECTRUM_LEVELS, colorMap=pg.colormap.get("viridis"),
                                       label="dB", interactive=False, width=11)
            colorbar.setImageItem(item, insert_in=widget.getPlotItem())
            cube_views.addWidget(widget)
            self.cube_items.append((widget,item))
        cube_layout.addLayout(cube_views,1)
        self.cube_note = QLabel("运行实验后，选择对齐的时空分析窗口。")
        self.cube_note.setObjectName("muted")
        self.cube_note.setWordWrap(True)
        cube_layout.addWidget(self.cube_note)
        self.tabs.addTab(cube_page, "三维时空频谱")
        self.response_plot = plot("线性滤波器频率响应", "归一化输入频率", "幅度（dB）",
                                  "周期/采样点")
        self.response_plot.addLegend()
        self.tabs.addTab(self.response_plot, "滤波响应")
        self.metrics_plot = plot("编码前全参考 PSNR", "时间", "PSNR（dB）", "s")
        self.metrics_plot.addLegend()
        quality_page = QWidget()
        quality_layout = QVBoxLayout(quality_page)
        quality_layout.setContentsMargins(5,5,5,5)
        quality_controls = QHBoxLayout()
        quality_controls.addWidget(QLabel("指标"))
        self.quality_metric = combo(("PSNR","SSIM","SNR","MSE"),"PSNR")
        self.quality_metric.currentTextChanged.connect(self.draw_quality)
        quality_controls.addWidget(self.quality_metric)
        quality_controls.addStretch()
        quality_controls.addWidget(QLabel("全参考指标 · 编码前"))
        quality_layout.addLayout(quality_controls)
        quality_layout.addWidget(self.metrics_plot,1)
        self.tabs.addTab(quality_page, "质量评价")
        self.summary_label = QLabel("运行实验后查看分析结果。")
        self.summary_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.summary_label.setWordWrap(True)
        summary_scroll = QScrollArea()
        summary_scroll.setWidgetResizable(True)
        summary_scroll.setWidget(self.summary_label)
        self.tabs.addTab(summary_scroll, "实验记录")
        self.course=CourseView(self,image_view)
        self.tabs.addTab(self.course,"分阶段与误差")
        self.frequency=FrequencyView(self,plot,integer,decimal)
        self.tabs.addTab(self.frequency,"混叠与时频")
        self.history=HistoryView(self)
        self.tabs.addTab(self.history,"实验历史")
        self.theory=TheoryView(self,plot)
        self.tabs.addTab(self.theory,"滤波理论")

    def toggle_presentation(self):
        if self.isFullScreen():
            if self._presentation_maximized:
                self.showMaximized()
            else:
                self.showNormal()
            self.control_panel.show()
            self.realtime.control_panel.show()
            self.presentation_button.setText("课堂演示")
        else:
            self._presentation_maximized = self.isMaximized()
            self.control_panel.hide()
            self.realtime.control_panel.hide()
            self.showFullScreen()
            self.presentation_button.setText("退出演示")

    def switch_theme(self):
        self.light=not self.light
        configure(QApplication.instance(),light=self.light)
        self.theme_button.setText("深色主题" if self.light else "浅色主题")
        colors = theme_colors(self.light)
        background, foreground = colors["plot"], colors["text"]
        for widget in self.findChildren(pg.GraphicsView):
            widget.setBackground(background)
        scenes = {widget.scene() for widget in self.findChildren(pg.GraphicsView) if widget.scene() is not None}
        for scene in scenes:
            for item in scene.items():
                if isinstance(item, pg.AxisItem):
                    item.setPen(foreground)
                    item.setTextPen(foreground)
                    if item.labelText or item.labelUnits:
                        item.setLabel(text=item.labelText, units=item.labelUnits,
                                      unitPrefix=item.labelUnitPrefix, **(item.labelStyle | {"color": foreground}))
                elif isinstance(item, pg.LabelItem):
                    item.setText(item.text, color=foreground)
                elif isinstance(item, pg.LegendItem):
                    item.setLabelTextColor(foreground)

    def choose_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择训练好的模型", "", "PyTorch 模型 (*.pt *.pth)")
        if path:
            self.model.setText(path)

    def create_demo(self):
        path, _ = QFileDialog.getSaveFileName(self, "生成合成演示视频",
                                              "demo.mp4", "MP4 视频 (*.mp4)")
        if path:
            from ..demo import generate
            self.start_task(lambda: generate(path), lambda value: self.set_source(str(value)))

    def compute_cube(self):
        if self.destination:
            from ..spatiotemporal import analyze
            directory = self.destination
            frames, roi, position = self.cube_frames.value(), self.cube_roi.value(), self.position
            self.start_task(lambda: analyze(directory, frames, roi, position),
                            lambda _: self.show_cube())

    def show_cube(self, *_):
        if not self.destination:
            return
        datafile = self.destination / "spatiotemporal.npz"
        if not datafile.is_file():
            return
        with np.load(datafile, allow_pickle=False) as data:
            for (widget, item), label in zip(self.cube_items, ("original", "processed"), strict=True):
                component = "x" if self.cube_projection.currentIndex() == 0 else "y"
                fx, ft = data[f"{label}_f{component}"], data[f"{label}_ft"]
                widget.setTitle(f"{STAGES[label]} f_t / f_{component}")
                widget.setLabel("bottom", "水平空间频率" if component == "x" else "垂直空间频率",
                                units="周期/像素")
                dx = fx[1]-fx[0] if len(fx)>1 else 1
                dt = ft[1]-ft[0] if len(ft)>1 else 1
                item.setImage(20*np.log10(np.maximum(data[f"{label}_t{component}"], 1e-8)),
                              autoLevels=False, levels=(-80,0))
                item.setRect(QRectF(float(fx[0]-dx/2), float(ft[0]-dt/2),
                                    float(len(fx)*dx), float(len(ft)*dt)))
                widget.autoRange()
        meta = json.loads((self.destination / "spatiotemporal.json").read_text(encoding="utf8"))
        self.cube_note.setText(f"起始 {meta['start_seconds']:.3f} 秒 | 区域 {meta['roi_original_xywh']}   |   "
                               f"Original {meta['original_shape']} → 处理后 {meta['processed_shape']}")
        self.statusBar().showMessage("时空频谱分析完成。")

    def export_report(self):
        if self.destination:
            from ..reporting import export
            directory = self.destination
            self.start_task(lambda: export(directory),
                            lambda value: self.statusBar().showMessage(f"报告已导出：{value}"))

    def start_task(self, operation, completed, cancellable=False):
        if self.job or self.aux:
            return
        self.pause()
        self.aux = Task(operation,cancellable)
        self.job_started=time.monotonic()
        self.aux.progress.connect(self.update_progress)
        self.task_callback = completed
        self.aux.completed.connect(self.task_completed)
        self.aux.failed.connect(self.error)
        self.aux.finished.connect(self.task_finished)
        self.aux.start()
        self.set_controls()
        self.statusBar().showMessage("正在处理…")

    @Slot(object)
    def task_completed(self, result):
        if self.sender() is self.aux and self.task_callback:
            try:
                self.task_callback(result)
            except Exception as exc:
                self.error(str(exc))

    @Slot()
    def task_finished(self):
        if self.aux:
            self.aux.deleteLater()
            self.aux = None
            self.task_callback = None
        self.set_controls()

    def request_preview(self,seconds,analyze=False):
        if self.playback:
            stages=self.tabs.currentWidget() is self.course
            self.playback.request(seconds,analyze,stages)

    def tab_changed(self, index):
        if hasattr(self,"course") and self.tabs.currentWidget() is self.course:
            self.course.preview_mode=False
            self.request_preview(self.position)
        if hasattr(self,"history") and self.tabs.currentWidget() is self.history:
            self.history.refresh()
        if index == 0 and self.playback:
            self.request_preview(self.position, True)

    def set_controls(self):
        busy = self.job is not None or self.aux is not None
        self.state_label.setText("实验运行中" if self.job else "处理中" if self.aux else
                                 "实验完成" if self.result else "就绪")
        self.reflow_commandbar()
        self.run_button.setEnabled(self.info is not None and not busy)
        self.folder_button.setEnabled(self.destination is not None)
        for widget in self.config_widgets.values():
            widget.setEnabled(not busy)
        self.preset.setEnabled(not busy)
        self.cancel_button.setEnabled(self.job is not None or (self.aux is not None and self.aux.cancel is not None))
        self.demo_button.setEnabled(not busy)
        self.compare_button.setEnabled(self.info is not None and not busy)
        self.report_button.setEnabled(self.result is not None and not busy)
        self.cube_button.setEnabled(self.result is not None and not busy)
        self.open_button.setEnabled(not busy)
        self.load_button.setEnabled(not busy)
        self.play_button.setEnabled(self.info is not None)
        self.time_slider.setEnabled(self.info is not None)
        self.previous_button.setEnabled(self.info is not None)
        self.next_button.setEnabled(self.info is not None)
        self.speed.setEnabled(self.info is not None)

    def stop_playback(self):
        self.pause()
        if self.playback:
            worker = self.playback
            self.playback = None
            self.retired_playback.add(worker)
            worker.stop()

    @Slot()
    def reap_playback(self):
        worker = self.sender()
        self.retired_playback.discard(worker)
        if worker is self.playback:
            self.playback = None
        worker.deleteLater()

    @Slot(str)
    def playback_error(self, message):
        if self.sender() is self.playback:
            self.pause()
            self.error(message)

    def open_folder(self):
        if self.destination:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.destination.resolve())))

    def dragEnterEvent(self, event):
        if not self.job and not self.aux and event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if len(urls) == 1 and urls[0].isLocalFile():
                event.acceptProposedAction()

    def dropEvent(self, event):
        if not self.job and not self.aux and event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if len(urls) == 1 and urls[0].isLocalFile():
                if self.set_source(urls[0].toLocalFile()):
                    self.channels.setCurrentIndex(1)
                    event.acceptProposedAction()

    def standard_comparison(self):
        if self.job or self.aux or not self.source:
            self.statusBar().showMessage("请先导入视频并结束当前实验。")
            return
        folder = QFileDialog.getExistingDirectory(self, "选择对照实验保存目录", str(Path.cwd()))
        if not folder:
            return
        from ..experiments import compare
        destination = Path(folder) / datetime.now().strftime("comparison-%Y%m%d-%H%M%S-%f")
        source = self.source
        self.start_task(lambda cancel, progress: compare(source, destination, progress=progress, cancel=cancel),
                        lambda _: QDesktopServices.openUrl(QUrl.fromLocalFile(str(destination))), cancellable=True)

    def open_source(self):
        path, _ = QFileDialog.getOpenFileName(self, "打开视频", str(Path(self.source).parent if self.source else Path.cwd() / "assets"), "视频文件 (*.mp4 *.mkv *.avi *.mov *.webm *.m4v);;所有文件 (*)")
        if path:
            self.set_source(path)

    def set_source(self, path: str, *, preview=True):
        try:
            info = inspect(path)
        except Exception as exc:
            QMessageBox.critical(self, "无法打开视频", str(exc))
            return False
        self.stop_playback()
        self.source, self.info = info.path, info
        self.destination = self.result = None
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.clear_analysis()
        self.summary_label.setText("设置采样、噪声和滤波参数后运行实验。")
        self.preview_labels[0].setText(f"{info.width} x {info.height}  |  {float(info.rate):.4g} fps  |  {info.codec}")
        self.preview_labels[1].setText("暂无处理结果")
        self.source_label.setText(f"{Path(path).name}   /   {info.width} x {info.height}   /   "
                                  f"{float(info.rate):.4g} fps   /   {info.duration:.3f} s   /   {info.codec}")
        self.reflow_commandbar()
        self.duration = max(info.duration, 1 / float(info.rate))
        self.refresh_parameters()
        self.refresh_stats()
        if preview:
            self.start_preview()
        self.set_controls()
        return True

    def clear_analysis(self):
        self.quality = None
        self.course.clear()
        self.cube_note.setText("运行实验后，选择对齐的时空分析窗口。")
        self.spectrum_shapes = [None, None]
        for _, item in self.spectrum_items:
            item.clear()
        for _, item in self.cube_items:
            item.clear()
        for widget in (self.temporal_plot, self.response_plot, self.metrics_plot):
            widget.clear()
            if widget.plotItem.legend:
                widget.plotItem.legend.clear()

    def start_preview(self):
        self.stop_playback()
        self.position = self.anchor_position = 0
        self.last_analysis = -1
        self.preview_shapes = [None, None]
        self.preview_frames = [None, None]
        self.spectrum_shapes = [None, None]
        for item in self.preview_items:
            item.clear()
        self.time_slider.blockSignals(True)
        self.time_slider.setRange(0, max(0, round(self.duration * 1000)))
        self.time_slider.setValue(0)
        self.time_slider.blockSignals(False)
        result_file = str(self.destination / "processed.mp4") if self.destination else None
        self.playback = Playback(self.source, result_file,
                                 self.result["config"]["spatial_factor"] if self.result else 1,
                                 self.result["config"].get("reconstruction","Linear") if self.result else "Linear")
        self.playback.frame_ready.connect(self.receive_frame)
        self.playback.failed.connect(self.playback_error)
        self.playback.finished.connect(self.reap_playback)
        self.playback.start()
        self.request_preview(0, self.tabs.currentIndex()==0)

    @Slot()
    def receive_frame(self):
        worker = self.sender()
        data = worker.take_latest()
        if worker is not self.playback or data is None:
            return
        for i, image in enumerate((data["original"], data["processed"])):
            if image is None:
                if self.preview_frames[i] is not None:
                    self.preview_items[i].clear()
                self.preview_frames[i] = None
                continue
            if image is self.preview_frames[i]:
                continue
            self.preview_frames[i] = image
            self.preview_items[i].setImage(image, autoLevels=False, levels=(0,255))
            if image.shape != self.preview_shapes[i]:
                # 两幅图像使用相同的原始视野以及平移、缩放坐标。
                self.preview_items[i].setRect(QRectF(0,0,self.info.width,self.info.height))
                self.preview_shapes[i] = image.shape
                if i == 0:
                    self.fit_previews()
        if "spectra" in data:
            changed = False
            for i, (widget, item) in enumerate(self.spectrum_items):
                if i >= len(data["spectra"]):
                    item.clear()
                    self.spectrum_shapes[i] = None
                    self.spectrum_data[i] = None
                    continue
                fx, fy, magnitude = data["spectra"][i]
                widget.setTitle(f"{'原始' if i == 0 else '处理后'} 幅度谱（dB）· {data['spectrum_time']:.3f} s")
                dx = fx[1]-fx[0] if len(fx)>1 else 1
                dy = fy[1]-fy[0] if len(fy)>1 else 1
                if self.spectrum_data[i] is not magnitude:
                    self.spectrum_data[i] = magnitude
                    item.setImage(magnitude, autoLevels=False, levels=SPECTRUM_LEVELS)
                signature = (len(fx),len(fy),float(dx),float(dy))
                if self.spectrum_shapes[i] != signature:
                    self.spectrum_shapes[i] = signature
                    item.setRect(QRectF(float(fx[0]-dx/2),float(fy[0]-dy/2),
                                        float(len(fx)*dx),float(len(fy)*dy)))
                    changed = True
            if changed:
                self.set_frequency_ranges()
        if "noisy" in data:
            self.course.actual(data)
        self.time_label.setText(f"{data['time']:.3f} / {self.duration:.3f} s")

    def spectrum_click(self,event,widget,item):
        if item.image is None or not widget.sceneBoundingRect().contains(event.scenePos()):
            return
        point=item.mapFromScene(event.scenePos())
        x,y=int(point.x()),int(point.y())
        image=item.image
        if not (0<=x<image.shape[1] and 0<=y<image.shape[0]):return
        position=widget.getPlotItem().vb.mapSceneToView(event.scenePos())
        # 点击频谱时仅搜索局部频率邻域，不遍历整张图像。
        region=image[max(0,y-2):y+3,max(0,x-2):x+3]
        self.spectrum_readout.setText(f"水平 {position.x():.4f}，垂直 {position.y():.4f} 周期/原始像素；"
                                      f"幅值 {image[y,x]:.2f} dB；邻域峰值 {region.max():.2f} dB")

    def set_frequency_ranges(self, *_):
        for widget, item in self.spectrum_items:
            if self.common_axes.isChecked():
                widget.setRange(xRange=(-0.5,0.5),yRange=(-0.5,0.5),padding=0.02)
            else:
                widget.autoRange()

    def fit_previews(self):
        if self.info:
            self.preview_views[0].setRange(rect=QRectF(0,0,self.info.width,self.info.height),padding=0.015)

    def step(self, direction):
        if not self.info:
            return
        self.pause()
        frame = round(self.position * float(self.info.rate)) + direction
        seconds = min(self.duration,max(0,frame / float(self.info.rate)))
        self.time_slider.setValue(round(seconds*1000))

    def playback_speed(self):
        return float(self.speed.currentText().removesuffix("x"))

    def change_speed(self, *_):
        self.anchor_position, self.anchor_time = self.position, time.monotonic()
        if self.info:
            refresh = self.screen().refreshRate() if self.screen() else 60
            refresh = refresh if refresh > 0 else 60
            rate = min(refresh,float(self.info.rate)*self.playback_speed())
            self.timer.setInterval(max(1,round(1000/rate)))

    def pause(self):
        self.playing = False
        self.timer.stop()
        self.play_button.setText("播放")

    def toggle_play(self):
        if self.playing:
            self.pause()
            if self.playback:
                self.request_preview(self.position, True)
            return
        if self.position >= self.duration:
            self.position = 0
        self.anchor_position, self.anchor_time = self.position, time.monotonic()
        self.playing = True
        self.play_button.setText("暂停")
        self.change_speed()
        self.timer.start()

    def tick(self):
        self.position = min(self.duration, self.anchor_position + (time.monotonic() - self.anchor_time) * self.playback_speed())
        self.time_slider.blockSignals(True)
        self.time_slider.setValue(round(self.position * 1000))
        self.time_slider.blockSignals(False)
        analyze = self.tabs.currentIndex() == 0 and (self.position - self.last_analysis >= 0.5 or self.position >= self.duration)
        if analyze:
            self.last_analysis = self.position
        if self.playback:
            self.request_preview(self.position, analyze)
        if self.position >= self.duration:
            self.pause()

    def seek(self, value):
        self.position = value / 1000
        self.anchor_position, self.anchor_time = self.position, time.monotonic()
        self.last_analysis = self.position
        if self.playback:
            self.request_preview(self.position, self.tabs.currentIndex()==0)

    def configuration(self):
        values = {}
        for name, widget in self.config_widgets.items():
            if isinstance(widget,QComboBox):
                values[name] = widget.currentData()
            elif isinstance(widget,QCheckBox):
                values[name] = widget.isChecked()
            elif isinstance(widget,QLineEdit):
                values[name] = widget.text()
            else:
                values[name] = widget.value()
        return Experiment(**values)

    def apply_settings(self, settings):
        settings=Experiment().as_dict() | settings
        for name, widget in self.config_widgets.items():
            with QSignalBlocker(widget):
                value = settings[name]
                if isinstance(widget,QComboBox):
                    widget.setCurrentIndex(widget.findData(value))
                elif isinstance(widget,QCheckBox):
                    widget.setChecked(value)
                elif isinstance(widget,QLineEdit):
                    widget.setText(value)
                else:
                    widget.setValue(value)
        self.refresh_parameters()

    def apply_preset(self, name):
        if name != "自定义":
            self.apply_settings(Experiment().as_dict() | self.presets[name])

    def refresh_parameters(self, *args):
        if args:
            with QSignalBlocker(self.preset):
                self.preset.setCurrentText("自定义")
        noise = self.noise.currentData()
        method = self.denoiser.currentData()
        self.sampling_form.setRowVisible(self.spatial_filter, self.spatial.value()>1)
        self.sampling_form.setRowVisible(self.temporal_filter, self.temporal.value()>1)
        self.noise_form.setRowVisible(self.strength, noise!="None" or method in ("Wiener","Bilateral","Nonlocal means","Wavelet"))
        self.noise_form.setRowVisible(self.fx, noise=="Periodic" or method=="Notch")
        self.noise_form.setRowVisible(self.fy, noise=="Periodic" or method=="Notch")
        self.noise_form.setRowVisible(self.seed, noise!="None")
        for widget, visible in ((self.sigma,method=="Gaussian"),(self.median,method=="Median"),
                                (self.cutoff,method in ("FIR","IIR")),(self.notch,method=="Notch")):
            self.filter_form.setRowVisible(widget,visible)
        self.filter_form.setRowVisible(self.model_row,method=="Neural")
        hints = {
            "None":"不进行去噪，保留注入的噪声。",
            "Gaussian":"可分离低通平滑；标准差越大，细节损失越明显。",
            "Median":"适合椒盐噪声的非线性排序统计滤波，使用奇数窗口。",
            "Wiener":"由观测频谱和噪声方差估计信号功率谱密度。",
            "Notch":"抑制噪声设置中指定的正负周期频率。",
            "FIR":"基于凯泽窗设计的有限冲激响应低通滤波器。",
            "IIR":"巴特沃思二阶节双向滤波，离线零相位处理。",
            "Neural":"加载已训练的残差卷积网络，需要安装 neural 可选依赖。",
        }
        self.filter_hint.setText(hints.get(method,{
            "Bilateral":"根据空间距离和颜色差异加权，保持边缘。",
            "Nonlocal means":"利用相似图块的加权平均抑制噪声。",
            "Wavelet":"在小波域对细节系数进行阈值收缩。",
            "Adaptive median":"按窗口局部极值自适应扩大中值滤波范围。",
        }.get(method,method)))
        self.filter_form.setRowVisible(self.time_window,self.time_denoiser.currentData()!="None")
        self.filter_form.setRowVisible(self.auto_noise,method in ("Wiener","Wavelet","Bilateral","Nonlocal means"))
        self.filter_form.setRowVisible(self.sigma,method in ("Gaussian","Bilateral"))
        self.filter_form.setRowVisible(self.median,method in ("Median","Adaptive median","Nonlocal means"))
        self.sampling_form.setRowVisible(self.reconstruction,self.spatial.value()>1)
        if hasattr(self,"course"):
            self.course.schedule()
        if self.info:
            ms,mt=self.spatial.value(),self.temporal.value()
            width=(self.info.width+ms-1)//ms
            height=(self.info.height+ms-1)//ms
            rate=float(self.info.rate)/mt
            self.plan_label.setText(f"预计输出： {width} × {height}  ·  {rate:.4g} fps\n"
                                    f"奈奎斯特频率： {0.5/ms:.4g} 周期/像素 · {rate/2:.4g} Hz")

    def refresh_stats(self):
        result = self.result
        values = dict.fromkeys(self.stats,"—")
        if result:
            values["size"]=f"{result['output_width']} × {result['output_height']}"
            values["rate"]=f"{result['output_fps']:.4g} fps"
            m=result["metrics"]
            for key,unit in (("psnr"," dB"),("ssim","")):
                value=m.get("output_"+key)
                if value is not None:
                    values[key]=f"{value:.3f}{unit}"
                elif key=="psnr" and m.get("output_mse")==0:
                    values[key]="完全一致"
            values["wall"]=f"{result['elapsed_seconds']:.2f} s"
        for key,value in values.items():
            self.stats[key].setText(value)

    def draw_quality(self,*_):
        widget=self.metrics_plot
        widget.clear()
        if widget.plotItem.legend:
            widget.plotItem.legend.clear()
        if self.quality is None:
            return
        key=self.quality_metric.currentText().lower()
        label={"psnr":"PSNR（dB）","ssim":"SSIM","snr":"SNR（dB）","mse":"MSE"}[key]
        widget.setLabel("left",label)
        widget.setTitle(f"编码前全参考 {label}")
        for stage,color in (("noisy",AMBER),("denoised",ACCENT),("output",SECOND)):
            name=f"{stage}_{key}"
            if name not in self.quality.dtype.names:
                continue
            values=self.quality[name]
            if not np.any(np.isfinite(values)):
                continue
            widget.plot(self.quality["time_s"],values,pen=pg.mkPen(color,width=2),
                        name=STAGES[stage],connect="finite")
        widget.autoRange()

    def start_job(self):
        if not self.info or self.job:
            return
        try:
            config = self.configuration()
        except ValueError as exc:
            QMessageBox.warning(self, "参数无效", str(exc))
            return
        parent = QFileDialog.getExistingDirectory(self, "选择实验结果的保存目录",
                                                   str(Path(self.source).parent))
        if not parent:
            return
        directory = Path(parent) / ("dsp-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        self.run_experiment(directory, config)

    def run_experiment(self, directory: Path, config: Experiment):
        self.pause()
        self.progress.setValue(0)
        self.job_started = time.monotonic()
        self.job = Job(self.source, directory, config)
        self.job.progress.connect(self.update_progress)
        self.job.completed.connect(self.job_completed)
        self.job.failed.connect(self.error)
        self.job.finished.connect(self.job_finished)
        self.job.start()
        self.set_controls()
        self.statusBar().showMessage("正在处理实验…")

    def cancel_job(self):
        if self.job:
            self.job.cancel.set()
        elif self.aux and self.aux.cancel is not None:
            self.aux.cancel.set()

    @Slot(int,int)
    def update_progress(self, done, total):
        self.progress.setRange(0, max(total, done) if total else 0)
        if total:
            self.progress.setValue(done)
        if self.aux and self.aux.cancel is not None:
            self.statusBar().showMessage(f"批量实验进度：{100*done/max(1,total):.1f}%")
            return
        elapsed=max(time.monotonic()-self.job_started,1e-6)
        self.statusBar().showMessage(f"已处理 {done:,} / {max(done,total):,} 帧 · {done/elapsed:.1f} 帧/秒 · 耗时 {elapsed:.1f} 秒")

    @Slot()
    def job_finished(self):
        if self.job:
            self.job.deleteLater()
            self.job = None
        self.set_controls()

    @Slot(object)
    def job_completed(self,result):
        if self.sender() is self.job:
            try:
                self.complete(self.job.destination,result)
            except Exception as exc:
                self.error(str(exc))

    def complete(self, directory, result):
        self.progress.setRange(0, 100)
        self.progress.setValue(100)
        self.load_result(directory, result)
        self.statusBar().showMessage(f"实验完成：{directory}")

    @Slot(str)
    def error(self, message):
        self.statusBar().showMessage(message)
        if message != "实验已取消。":
            QMessageBox.critical(self, "DSPStudio", message)

    def open_result(self):
        path, _ = QFileDialog.getOpenFileName(self, "打开实验记录", str(self.destination or Path.cwd() / "runs"), "实验记录 (summary.json)")
        if not path:
            return
        try:
            directory = Path(path).parent
            result = json.loads(Path(path).read_text(encoding="utf-8"))
            source = result["source"]["path"]
            if not Path(source).is_file():
                source, _ = QFileDialog.getOpenFileName(self, "定位原始视频")
            if source and self.set_source(source,preview=False):
                self.load_result(directory, result)
        except Exception as exc:
            self.error(str(exc))

    def load_result(self, directory, result):
        directory = Path(directory)
        self.destination, self.result = directory, result
        self.progress.setRange(0, 100)
        self.progress.setValue(100)
        self.apply_settings(result["config"])
        with QSignalBlocker(self.preset):
            self.preset.setCurrentText("自定义")
        self.refresh_stats()
        self.preview_labels[1].setText(f"{result['output_width']} x {result['output_height']}  |  "
                                      f"{result['output_fps']:.4g} fps  |  {result['output_frames']} 帧")
        self.clear_analysis()
        spectrum = np.genfromtxt(directory / "temporal_spectrum.csv", delimiter=",", names=True,
                                 dtype=None, encoding="utf-8")
        spectrum = np.atleast_1d(spectrum)
        for label, color in (("original", ACCENT), ("processed", SECOND)):
            data = spectrum[spectrum["signal"] == label]
            self.temporal_plot.plot(data["frequency_hz"], data["amplitude"],
                                    pen=pg.mkPen(color, width=2), name=STAGES[label])
        response = np.genfromtxt(directory / "filter_response.csv", delimiter=",", names=True)
        for key, label, color in (("spatial_gain", "空间抗混叠", ACCENT), ("temporal_gain", "时间抗混叠", SECOND), ("denoiser_gain", "去噪滤波", "#e6b678")):
            if key not in response.dtype.names or not np.any(np.isfinite(response[key])):
                continue
            self.response_plot.plot(response["cycles_per_input_sample"],
                                    20 * np.log10(np.maximum(response[key], 1e-6)),
                                    pen=pg.mkPen(color, width=2), name=label)
        for factor, name, color in ((result["config"]["spatial_factor"], "空间奈奎斯特频率", ACCENT),
                                    (result["config"]["temporal_factor"], "时间奈奎斯特频率", SECOND)):
            if factor > 1:
                marker = pg.InfiniteLine(pos=0.5/factor, angle=90,
                    pen=pg.mkPen(color,style=Qt.PenStyle.DashLine),label=name,
                    labelOpts={"position":0.85 if name.startswith("空间") else 0.65})
                self.response_plot.addItem(marker)
        self.quality = np.atleast_1d(np.genfromtxt(directory / "metrics.csv",delimiter=",",names=True))
        with QSignalBlocker(self.quality_metric):
            self.quality_metric.clear()
            self.quality_metric.addItems([label for label in ("PSNR","SSIM","SNR","MSE")
                                          if "output_"+label.lower() in self.quality.dtype.names])
        self.draw_quality()
        lines = [
            f"输入：{result['input_frames']} 帧，{result['source']['width']} x {result['source']['height']}",
            f"输出：{result['output_frames']} 帧，{result['output_width']} x {result['output_height']}",
            f"输出帧率：{result['output_fps']:.4g} fps",
            f"处理耗时：{result['elapsed_seconds']:.3f} s",
            "", "逐帧指标的有限值平均：",
        ]
        for key, value in result["metrics"].items():
            lines.append(f"  {metric_label(key)}: {value:.5g}" if value is not None else
                         f"  {metric_label(key)}: 未定义或误差为零")
        lines.extend(["", "指标在编码前计算；空间输出插值对齐原始网格。", "按标称帧率对齐视频时间戳，再进行时间抽取。", "", str(directory)])
        self.summary_label.setText("\n".join(lines))
        self.start_preview()
        self.show_cube()
        self.set_controls()

    def export_view(self):
        path, _ = QFileDialog.getSaveFileName(self, "保存当前界面", "dspstudio.png", "PNG 图像 (*.png)")
        if path:
            self.grab().save(path, "PNG")

    def closeEvent(self, event: QCloseEvent):
        self.realtime.shutdown()
        self.stop_playback()
        for worker in tuple(self.retired_playback):
            worker.stop()
            worker.wait()
        if self.job:
            self.job.cancel.set()
            self.job.wait()
        if self.aux:
            if self.aux.cancel is not None:self.aux.cancel.set()
            self.aux.wait()
        event.accept()


def application():
    app = QApplication.instance() or QApplication(sys.argv[:1])
    translator = QTranslator(app)
    if translator.load("qtbase_zh_CN", QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
        app.installTranslator(translator)
    return configure(app)


def launch():
    app = application()
    window = Studio()
    window.show()
    return app.exec()
