"""Additional course views backed by the existing experiment pipeline."""
from pathlib import Path
import json
from dataclasses import replace

import numpy as np
from scipy import signal
import pyqtgraph as pg
from PySide6.QtCore import QRectF, QTimer
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QGridLayout,QLabel,QPushButton,
                               QComboBox,QFileDialog,QTableWidget,QTableWidgetItem,QHeaderView,QPlainTextEdit,QDialog,QDialogButtonBox,QScrollArea,QAbstractItemView)

from ..operators.frame import spatial_stages
from ..operators.amplitude import to_uint8, quantize
from ..operators.sampling import design
from ..operators.reconstruction import reconstruct
from ..operators.analysis import luminance
from ..video import PreviewReader
from ..presentation import algorithm_label


class CourseView(QWidget):
    """Aligned intermediate stages, residual and a single-frame parameter preview."""

    def __init__(self, studio, make_image):
        super().__init__()
        self.studio=studio
        self.items=[]
        layout=QVBoxLayout(self)
        bar=QHBoxLayout()
        self.live=QPushButton("当前参数预览")
        self.live.clicked.connect(self.preview)
        self.note=QLabel("运行含噪实验后，查看同一时刻的实际中间结果。")
        self.note.setWordWrap(True)
        bar.addWidget(self.live);bar.addWidget(self.note,1)
        layout.addLayout(bar)
        grid=QGridLayout()
        for i,title in enumerate(("原始视频","加噪视频","最终输出","绝对误差（亮度）")):
            box=QVBoxLayout()
            box.addWidget(QLabel(title))
            widget,view,item=make_image()
            if i==3:
                item.setLookupTable(pg.colormap.get("inferno").getLookupTable())
            if self.items:
                view.setXLink(self.items[0][0]);view.setYLink(self.items[0][0])
            self.items.append((view,item))
            box.addWidget(widget,1)
            grid.addLayout(box,i//2,i%2)
        layout.addLayout(grid,1)
        self.timer=QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(350)
        self.timer.timeout.connect(self.preview)
        self.preview_mode=False
        self.last_shape=None

    def clear(self):
        self.preview_mode=False
        self.timer.stop()
        self.last_shape=None
        for _,item in self.items:item.clear()

    def schedule(self):
        if self.preview_mode and self.isVisible():
            self.timer.start()

    def show_frames(self,original,noisy,output,seconds,difference=None,preview=False):
        h,w=original.shape[:2]
        for i,(_,item) in enumerate(self.items):
            frame=(original,noisy,output,difference)[i]
            if frame is None:
                item.clear();continue
            item.setImage(frame,autoLevels=False,levels=(0,1) if i==3 else (0,255))
            item.setRect(QRectF(0,0,w,h))
        if self.last_shape!=(h,w):
            self.items[0][0].setRange(rect=QRectF(0,0,w,h),padding=.02)
            self.last_shape=(h,w)
        self.note.setText(f"{seconds:.3f} 秒 · "+("单帧空间处理预览；不包含时间滤波" if preview else
                          "同一保留时刻的解码画面；误差图基于解码亮度，范围 0–1"))

    def preview(self):
        s=self.studio
        if not s.source or s.job or s.aux:return
        try:config=s.configuration()
        except ValueError as e:s.error(str(e));return
        self.preview_mode=True
        path=s.source
        index=round(s.position*float(s.info.rate));seconds=index/float(s.info.rate)
        def operation():
            reader=PreviewReader(path)
            try:raw=reader.at(seconds,nearest=True)
            finally:reader.close()
            neural=None
            if config.denoiser=="Neural":
                from ..neural import load_model
                neural=load_model(config.model,config.memory_mib)
            clean,noisy,filtered,samples=spatial_stages(raw,index,config,neural)
            output=to_uint8(quantize(samples,config.bit_depth))
            restored=reconstruct(output.astype(np.float32)/255,raw.shape[:2],config.spatial_factor,config.reconstruction)
            diff=np.abs(luminance(raw)/255-luminance(np.clip(restored,0,1)))
            return raw,to_uint8(noisy),output,diff
        def complete(values):
            self.show_frames(*values[:3],seconds,values[3],preview=True)
        s.start_task(operation,complete)

    def actual(self,data):
        if self.preview_mode or not self.isVisible():return
        output=data["processed"]
        self.show_frames(data["original"],data.get("noisy"),output,data["time"],data.get("difference"))


class HistoryView(QWidget):
    """Local experiment browser; selection opens the original saved result."""

    def __init__(self, studio):
        super().__init__()
        self.studio=studio
        self.paths=[]
        layout=QVBoxLayout(self)
        bar=QHBoxLayout()
        for label,callback in (("刷新实验列表",self.refresh),("选择结果目录",self.choose),
                               ("打开选中实验",self.open),("对比选中实验",self.compare),("参数扫描",self.scan)):
            button=QPushButton(label);button.clicked.connect(callback);bar.addWidget(button)
        bar.addStretch();layout.addLayout(bar)
        self.table=QTableWidget(0,6)
        self.table.setHorizontalHeaderLabels(["实验目录","素材","滤波","PSNR（dB）","SSIM","耗时（秒）"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table,1)
        self.chart=pg.PlotWidget(title="所选实验的输出质量对比",enableMenu=False)
        self.chart.setLabel("left","PSNR（dB）");self.chart.setLabel("bottom","实验序号")
        layout.addWidget(self.chart,1)
        self.root=Path.cwd()/"runs"
        self.gallery=QScrollArea();self.gallery.setWidgetResizable(True)
        self.gallery_content=QWidget();self.gallery_layout=QHBoxLayout(self.gallery_content)
        self.gallery.setWidget(self.gallery_content);layout.addWidget(self.gallery,1)

    def choose(self):
        path=QFileDialog.getExistingDirectory(self,"选择结果根目录",str(self.root))
        if path:self.root=Path(path);self.refresh()

    def refresh(self):
        paths=sorted(self.root.rglob("summary.json"),key=lambda p:p.stat().st_mtime,reverse=True) if self.root.exists() else []
        self.paths=[];self.table.setRowCount(0)
        for path in paths:
            try:
                s=json.loads(path.read_text(encoding="utf8"));m=s["metrics"]
                values=[path.parent.name,Path(s["source"]["path"]).name,algorithm_label(s["config"]["denoiser"]),
                        m.get("output_psnr"),m.get("output_ssim"),s["elapsed_seconds"]]
            except (ValueError,KeyError,OSError):continue
            self.paths.append((path,s));i=self.table.rowCount();self.table.insertRow(i)
            for j,value in enumerate(values):
                self.table.setItem(i,j,QTableWidgetItem(f"{value:.4g}" if isinstance(value,float) else
                                                       str(value) if value is not None else "—"))

    def selected(self):
        return sorted({item.row() for item in self.table.selectedItems()})

    def open(self):
        s=self.studio
        rows=self.selected()
        if rows and not s.job and not s.aux:
            path,result=self.paths[rows[0]]
            if s.set_source(result["source"]["path"],preview=False):
                s.load_result(path.parent,result)

    def scan(self):
        s=self.studio
        if not s.source or s.aux or s.job:return
        dialog=QDialog(self);dialog.setWindowTitle("参数网格扫描")
        layout=QVBoxLayout(dialog)
        layout.addWidget(QLabel("编辑 JSON 参数网格；每种组合均执行一次完整实验。"))
        editor=QPlainTextEdit()
        config=s.configuration().as_dict()
        editor.setPlainText(json.dumps({"base":config,"axes":{"spatial_factor":[2,4],
                     "spatial_filter":["Direct","Kaiser"]}},ensure_ascii=False,indent=2))
        layout.addWidget(editor)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept);buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons);dialog.resize(640,560)
        if not dialog.exec():return
        try:grid=json.loads(editor.toPlainText())
        except ValueError as exc:s.error(str(exc));return
        parent=QFileDialog.getExistingDirectory(self,"选择参数扫描结果目录",str(self.root))
        if not parent:return
        from datetime import datetime
        directory=Path(parent)/("sweep-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        from ..experiments import sweep
        source=s.source
        def complete(rows):
            self.root=Path(parent);self.refresh()
            s.statusBar().showMessage(f"扫描完成：{len(rows)} 组实验 · {directory}")
        s.start_task(lambda cancel,progress:sweep(source,directory,grid,progress,cancel),complete,cancellable=True)

    def compare(self):
        rows=self.selected()
        self.chart.clear()
        values=[(i,self.paths[row][1]["metrics"]["output_psnr"]) for i,row in enumerate(rows,1)]
        values=[(i,v) for i,v in values if v is not None]
        if values:
            x,y=zip(*values)
            self.chart.addItem(pg.BarGraphItem(x=x,height=y,width=.6,brush="#68c9df"))
        self.chart.setTitle("所选实验 PSNR（跨不同素材时仅供描述，不是严格配对比较）")
        s=self.studio
        if not rows or s.job or s.aux:return
        selected=[self.paths[row] for row in rows]
        seconds=s.position
        def snapshots():
            result=[]
            for path,summary in selected:
                reader=PreviewReader(str(path.parent/"processed.mp4"))
                try:frame=reader.at(min(seconds,(summary["output_frames"]-1)/summary["output_fps"]))
                finally:reader.close()
                result.append((path.parent.name,frame))
            return result
        def render(frames):
            while self.gallery_layout.count():
                item=self.gallery_layout.takeAt(0)
                if item.widget():item.widget().deleteLater()
            for name,frame in frames:
                panel=QWidget();layout=QVBoxLayout(panel);layout.addWidget(QLabel(name))
                view=pg.GraphicsLayoutWidget();vb=view.addViewBox(lockAspect=True,invertY=True,enableMenu=False)
                image=pg.ImageItem(frame,axisOrder="row-major",autoDownsample=True,levels=(0,255))
                vb.addItem(image);vb.autoRange()
                layout.addWidget(view,1);panel.setMinimumWidth(220);self.gallery_layout.addWidget(panel,1)
        s.start_task(snapshots,render)


class FrequencyView(QWidget):
    """Interactive aliasing and temporal spectrum estimation on saved traces."""

    def __init__(self, studio, make_plot, make_integer, make_decimal):
        super().__init__()
        self.studio=studio
        layout=QVBoxLayout(self)
        bar=QHBoxLayout()
        self.rate=make_decimal(1,240,60,1)
        self.freq=make_decimal(0,120,18,1)
        self.factor=make_integer(2,32,4)
        for title,widget in (("原始采样率（Hz）",self.rate),("信号频率（Hz）",self.freq),("抽取倍数",self.factor)):
            bar.addWidget(QLabel(title));bar.addWidget(widget)
            widget.valueChanged.connect(self.alias)
        layout.addLayout(bar)
        self.alias_plot=make_plot("正弦混叠","时间","幅值","s")
        layout.addWidget(self.alias_plot,1)
        self.alias_note=QLabel();layout.addWidget(self.alias_note)
        controls=QHBoxLayout()
        self.estimation=QComboBox()
        self.estimation.addItems(["Welch 功率谱","短时傅里叶变换"])
        self.estimation.currentIndexChanged.connect(self.update_estimation)
        controls.addWidget(self.estimation)
        button=QPushButton("分析当前实验");button.clicked.connect(self.update_estimation)
        controls.addWidget(button);controls.addStretch();layout.addLayout(controls)
        self.estimate_plot=make_plot("时间频谱估计","频率","功率","Hz")
        layout.addWidget(self.estimate_plot,1)
        self.alias()

    def alias(self,*_):
        fs,f,m=self.rate.value(),self.freq.value(),self.factor.value()
        reduced=fs/m
        alias=abs((f+reduced/2)%reduced-reduced/2)
        signed=(f+reduced/2)%reduced-reduced/2
        x=np.linspace(0,1,2048)
        t=np.arange(int(reduced)+1)/reduced
        self.alias_plot.clear()
        self.alias_plot.plot(x,np.sin(2*np.pi*f*x),pen=pg.mkPen("#788c9a",width=1))
        self.alias_plot.plot(x,np.sin(2*np.pi*signed*x),pen=pg.mkPen("#e7b987",width=2))
        self.alias_plot.plot(t,np.sin(2*np.pi*f*t),pen=None,symbol="o",symbolBrush="#68c9df")
        self.alias_note.setText(f"输出采样率 {reduced:.3g} Hz；奈奎斯特频率 {reduced/2:.3g} Hz；混叠频率 {alias:.3g} Hz")

    def update_estimation(self,*_):
        s=self.studio
        if not s.destination:return
        path=s.destination/"temporal_trace.npz"
        if not path.is_file():
            self.estimate_plot.setTitle("请重新运行实验以保存时域采样序列");return
        with np.load(path,allow_pickle=False) as data:
            values=data["original"];rate=float(data["original_rate"])
        from ..theory import spectral_estimates
        estimate=spectral_estimates(values,rate)
        self.estimate_plot.clear()
        if estimate is None:return
        f,p,fs,t,z=estimate
        if self.estimation.currentIndex()==0:
            self.estimate_plot.setLabel("bottom","频率",units="Hz")
            self.estimate_plot.setLabel("left","功率谱密度（dB/Hz）")
            self.estimate_plot.plot(f,10*np.log10(np.maximum(p,1e-12)),pen=pg.mkPen("#68c9df",width=2))
        else:
            f=fs
            item=pg.ImageItem(20*np.log10(np.maximum(abs(z),1e-8)),axisOrder="row-major")
            item.setLookupTable(pg.colormap.get("viridis").getLookupTable());item.setLevels((-80,0))
            self.estimate_plot.addItem(item)
            dt=t[1]-t[0] if len(t)>1 else 1/rate;df=f[1]-f[0]
            item.setRect(QRectF(float(t[0]-dt/2),float(f[0]-df/2),len(t)*dt,len(f)*df))
            self.estimate_plot.setLabel("bottom","时间",units="s")
            self.estimate_plot.setLabel("left","频率",units="Hz")
        self.estimate_plot.autoRange()


class TheoryView(QWidget):
    def __init__(self,studio,make_plot):
        super().__init__()
        self.studio=studio
        layout=QVBoxLayout(self)
        button=QPushButton("分析所选滤波器")
        button.clicked.connect(self.compute)
        layout.addWidget(button)
        row=QHBoxLayout()
        self.roots=make_plot("单次滤波器零极点","实部","虚部")
        self.roots.setAspectLocked(True)
        self.response=make_plot("二维可分离频率响应","水平频率","垂直频率","周期/采样点")
        self.response.setAspectLocked(True)
        row.addWidget(self.roots,1);row.addWidget(self.response,1)
        layout.addLayout(row,1)
        self.note=QLabel("零极点对应单次滤波器；双向 IIR 的响应为单次幅值的平方。")
        self.note.setWordWrap(True);layout.addWidget(self.note)
        self.response.scene().sigMouseMoved.connect(self.cursor)
        self.data=None

    def compute(self):
        s=self.studio
        if s.job or s.aux:return
        try:cfg=s.configuration()
        except ValueError as e:s.error(str(e));return
        from ..theory import filter_geometry
        s.start_task(lambda:filter_geometry(cfg),self.render)

    def render(self,data):
        self.data=data
        self.roots.clear();self.response.clear()
        t=np.linspace(0,2*np.pi,257)
        self.roots.plot(np.cos(t),np.sin(t),pen=pg.mkPen("#8796a7"))
        for key,symbol,color in (("zeros","o","#68c9df"),("poles","x","#e7b987")):
            z=data[key]
            if len(z):self.roots.plot(z.real,z.imag,pen=None,symbol=symbol,symbolPen=color,symbolBrush=None)
        f=data["f"];item=pg.ImageItem(data["surface"],axisOrder="row-major")
        item.setLookupTable(pg.colormap.get("viridis").getLookupTable());item.setLevels((0,1))
        self.response.addItem(item)
        delta=f[1]-f[0];item.setRect(QRectF(float(f[0]-delta/2),float(f[0]-delta/2),len(f)*delta,len(f)*delta))
        self.roots.autoRange();self.response.autoRange()
        self.note.setText(f"{algorithm_label(data['name'])}：{len(data['zeros'])} 个零点，{len(data['poles'])} 个极点；移动鼠标读取二维响应。")

    def cursor(self,pos):
        if self.data is None or not self.response.sceneBoundingRect().contains(pos):return
        p=self.response.getPlotItem().vb.mapSceneToView(pos)
        f=self.data["f"];x,y=p.x(),p.y()
        if not f[0]<=x<=f[-1] or not f[0]<=y<=f[-1]:return
        gain=self.data["surface"][int(np.argmin(abs(f-y))),int(np.argmin(abs(f-x)))]
        self.note.setText(f"水平频率 {x:.4f}，垂直频率 {y:.4f} 周期/采样点；幅值 {gain:.6g}")
