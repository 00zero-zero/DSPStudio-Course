"""中文实验报告与图表；直接使用流水线保存的真实测量值。"""
import json
from pathlib import Path

import numpy as np

from .presentation import STAGES, METRICS, algorithm_label, metric_label, chart_font


def _save(fig, directory, name):
    fig.savefig(directory / f"{name}.png")
    # PNG 渲染时已完成约束布局，矢量图沿用确定的几何位置。
    fig.set_layout_engine("none")
    fig.savefig(directory / f"{name}.pdf")
    import matplotlib.pyplot as plt
    plt.close(fig)


def _extent(x, y):
    dx = x[1] - x[0] if len(x) > 1 else 1
    dy = y[1] - y[0] if len(y) > 1 else 1
    return (x[0]-dx/2, x[-1]+dx/2, y[0]-dy/2, y[-1]+dy/2)


def _legend(ax):
    if ax.get_legend_handles_labels()[0]:
        ax.legend()
    else:
        ax.text(0.5, 0.5, "无有限指标值", transform=ax.transAxes, ha="center", va="center")


def export(directory: str | Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {"font.family": chart_font(), "font.size": 10,
             "axes.unicode_minus": False, "axes.grid": True, "grid.alpha": 0.16,
             "figure.dpi": 180, "pdf.fonttype": 3}
    with plt.rc_context(style):
        return _export(Path(directory), plt)


def _export(root, plt):
    from .operators.analysis import spatial_spectrum
    from .video import PreviewReader
    from .spatiotemporal import analyze

    summary = json.loads((root / "summary.json").read_text(encoding="utf8"))
    config, source = summary["config"], summary["source"]
    output = root / "figures"
    output.mkdir(exist_ok=True)
    colors = ("#317795", "#b7734e", "#39836a")
    # 选择实际保留的输出帧时刻进行对比。
    index = summary["output_frames"] // 2
    t = index / summary["output_fps"]
    a, b = PreviewReader(source["path"]), PreviewReader(str(root / "processed.mp4"))
    try:
        frames = [a.at(t,nearest=True), b.at(t)]
    finally:
        a.close()
        b.close()
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for i, (frame, spacing, label) in enumerate(zip(frames,
            (1, config["spatial_factor"]), ("原始视频", "处理后视频"), strict=True)):
        axes[0, i].imshow(frame)
        axes[0, i].set_title(f"{label}（{t:.3f} 秒）")
        axes[0, i].axis("off")
        fx, fy, magnitude = spatial_spectrum(frame, spacing)
        image = axes[1, i].imshow(20*np.log10(np.maximum(abs(magnitude),1e-8)),
            origin="lower", extent=_extent(fx,fy), cmap="viridis", vmin=-80, vmax=0)
        axes[1, i].set(xlabel="水平频率（周期/原始像素）", ylabel="垂直频率（周期/原始像素）",
                       xlim=(-0.5,0.5), ylim=(-0.5,0.5), title=f"{label}的空间频谱")
    fig.colorbar(image, ax=axes[1,:], label="幅度（dB）", shrink=0.75)
    _save(fig, output, "spatial_comparison")

    data = np.atleast_1d(np.genfromtxt(root/"temporal_spectrum.csv",delimiter=",",
                                      names=True,dtype=None,encoding="utf8"))
    fig, ax = plt.subplots(figsize=(8,4),layout="constrained")
    for color,key in zip(colors,("original","processed")):
        rows = data[data["signal"]==key]
        ax.plot(rows["frequency_hz"],rows["amplitude"],label=STAGES[key],color=color)
    ax.set(xlabel="时间频率（Hz）",ylabel="单边幅值",title="固定采样点的时间频谱")
    _legend(ax)
    _save(fig,output,"temporal_spectrum")

    data = np.atleast_1d(np.genfromtxt(root/"filter_response.csv",delimiter=",",names=True))
    fig, ax = plt.subplots(figsize=(8,4),layout="constrained")
    for color,key,label in zip(colors,("spatial_gain","temporal_gain","denoiser_gain"),
                              ("空间抗混叠","时间抗混叠","去噪滤波")):
        if key in data.dtype.names and np.any(np.isfinite(data[key])):
            ax.plot(data["cycles_per_input_sample"],20*np.log10(np.maximum(data[key],1e-6)),
                    color=color,label=label)
    for factor,label,color in ((config["spatial_factor"],"空间奈奎斯特频率",colors[0]),
                               (config["temporal_factor"],"时间奈奎斯特频率",colors[1])):
        if factor>1:
            ax.axvline(0.5/factor,ls="--",color=color,alpha=0.65,label=label)
    ax.set(xlabel="归一化输入频率（周期/采样点）",ylabel="幅度（dB）",title="线性滤波器频率响应")
    _legend(ax)
    _save(fig,output,"filter_response")

    data = np.atleast_1d(np.genfromtxt(root/"metrics.csv",delimiter=",",names=True))
    keys = [key for key in ("psnr","ssim","snr","mse") if f"output_{key}" in data.dtype.names]
    fig, axes = plt.subplots((len(keys)+1)//2,2,figsize=(10,3.4*((len(keys)+1)//2)),layout="constrained")
    for ax,key in zip(np.asarray(axes).flat,keys):
        for color,stage in zip(colors,("noisy","denoised","output")):
            values = data[f"{stage}_{key}"]
            if np.any(np.isfinite(values)):
                ax.plot(data["time_s"],values,label=STAGES[stage],color=color)
        ax.set(xlabel="时间（秒）",ylabel="dB" if key in ("psnr","snr") else "数值",
               title=METRICS[key])
        _legend(ax)
    for ax in list(np.asarray(axes).flat)[len(keys):]:
        ax.axis("off")
    _save(fig,output,"quality_metrics")

    if (root/"spatiotemporal.npz").is_file() and (root/"spatiotemporal.json").is_file():
        cube_info = json.loads((root/"spatiotemporal.json").read_text(encoding="utf8"))
    else:
        cube_info = analyze(root)
    with np.load(root/"spatiotemporal.npz",allow_pickle=False) as data:
        fig,axes = plt.subplots(2,2,figsize=(9,6.5),layout="constrained")
        for col,label in enumerate(("original","processed")):
            for row,component in enumerate(("x","y")):
                fspace,ft = data[f"{label}_f{component}"],data[f"{label}_ft"]
                mag=data[f"{label}_t{component}"]
                image=axes[row,col].imshow(20*np.log10(np.maximum(mag,1e-8)),origin="lower",
                    extent=_extent(fspace,ft),aspect="auto",cmap="viridis",vmin=-80,vmax=0)
                axes[row,col].set(title=f"{STAGES[label]}：时间—{'水平' if component=='x' else '垂直'}频率",
                                  xlabel="空间频率（周期/原始像素）",ylabel="时间频率（Hz）")
        fig.colorbar(image,ax=axes,label="幅度（dB）",shrink=0.8)
        _save(fig,output,"spatiotemporal")

    notch_file=root/"notch_response.npy"
    if notch_file.is_file():
        from scipy import fft
        response=fft.fftshift(np.load(notch_file,allow_pickle=False))
        fx,fy=fft.fftshift(fft.fftfreq(response.shape[1])),fft.fftshift(fft.fftfreq(response.shape[0]))
        fig,ax=plt.subplots(figsize=(7,5),layout="constrained")
        image=ax.imshow(20*np.log10(np.maximum(response,1e-6)),origin="lower",
                        extent=_extent(fx,fy),cmap="viridis",vmin=-60,vmax=0)
        ax.set(xlabel="水平频率（周期/原始像素）",ylabel="垂直频率（周期/原始像素）",title="二维对称陷波器频率响应")
        fig.colorbar(image,ax=ax,label="幅度（dB）")
        _save(fig,output,"notch_response")

    lines=["# 数字信号处理课程设计实验记录","","## 一、设计题目","",
           "视频信号采集、时空采样、频谱分析与数字滤波。","","## 二、实验目的","",
           "比较不同采样率下的信号失真、混叠和信息丢失，分析时空频谱，并测量噪声与滤波的影响。",
           "","## 三、实验原理","",
           "空间和时间维度分别按照整数倍率抽取；抗混叠方法先低通滤波再抽取。"
           "频谱由离散傅里叶变换获得，评价指标在编码前计算。详细公式参见项目 README。",
           "","## 四、实验步骤","",
           "导入原始视频 → 按标称帧率构造均匀时间网格 → 注入噪声 → 去噪 → 空间与时间抽取 → 输出视频与实验数据。",
           "","## 五、实验记录","","| 项目 | 数值 |","|---|---|",
           f"| 原始文件 | {Path(source['path']).name} |",
           f"| 原始分辨率 | {source['width']} × {source['height']} |",
           f"| 标称帧率 | {source['fps']:.8g} 帧/秒 |",
           f"| 均匀网格采样数 | {summary['input_frames']} |",
           f"| 空间/时间抽取倍率 | {config['spatial_factor']} / {config['temporal_factor']} |",
           f"| 空间抗混叠 | {algorithm_label(config['spatial_filter'])} |",
           f"| 时间抗混叠 | {algorithm_label(config['temporal_filter'])} |",
           f"| 噪声类型 | {algorithm_label(config['noise'])} |",
           f"| 噪声强度 / 随机种子 | {config['strength']} / {config['seed']} |",
           f"| 去噪方法 | {algorithm_label(config['denoiser'])} |",
           f"| 输出 | {summary['output_width']} × {summary['output_height']}，{summary['output_fps']:.8g} 帧/秒，{summary['output_frames']} 帧 |",
           f"| 实际处理耗时 | {summary['elapsed_seconds']:.3f} 秒 |",
           "","## 六、实验结果及分析","","### 1. 采样与频谱对比","",
           "![原始与处理后视频及空间频谱](figures/spatial_comparison.png)","",
           "![时间频谱](figures/temporal_spectrum.png)","",
           "![三维时空频谱投影](figures/spatiotemporal.png)","",
           f"时空分析起点：{cube_info['start_seconds']:.3f} 秒；原始区域：{cube_info['roi_original_xywh']}；"
           f"原始/输出窗口形状：{cube_info['original_shape']} / {cube_info['processed_shape']}。",
           "","![滤波器响应](figures/filter_response.png)","",
           "### 2. 定量评价","","| 指标 | 逐帧平均值 |","|---|---:|"]
    for key,value in summary["metrics"].items():
        lines.append(f"| {metric_label(key)} | {value:.6g} |" if value is not None else
                     f"| {metric_label(key)} | 未定义或误差为零 |")
    if notch_file.is_file():
        lines.extend(["","![二维陷波器响应](figures/notch_response.png)"])
    lines.extend(["","![质量指标曲线](figures/quality_metrics.png)","",
                  "### 3. 分析说明","",
                  "空间降采样后的输出在原始采样坐标上按选定方法重建；时间评价仅针对保留帧。"
                  "逐帧 PSNR 平均排除无限或未定义值。图像频谱基于解码后的亮度信号，"
                  "质量指标基于编码前的归一化 RGB 信号。","",""
                  "应结合输出频谱、奈奎斯特频率及具体噪声类型讨论混叠、噪声抑制与细节损失，"
                  "不能仅凭单一指标判断所有滤波方法的优劣。","",""
                  "原始测量数据见 metrics.csv、temporal_spectrum.csv、filter_response.csv 和 summary.json。"
                  "采集设备、时间及环境由实验者按实际素材补充。"])
    from .theory import export_details
    export_details(root,summary,plt,_save)
    lines.extend(["","### 4. 滤波器结构及扩展分析","",
                  "![零极点与二维频率响应](figures/filter_geometry.png)","",
                  "重建插值："+algorithm_label(config.get("reconstruction","Linear"))+"；"
                  "时间滤波："+algorithm_label(config.get("time_denoiser","None"))+"；"
                  "输出量化位深："+str(config.get("bit_depth",8))+" 位。"])
    if (output/"spectral_estimation.png").is_file():
        lines.extend(["","![Welch 与短时傅里叶变换](figures/spectral_estimation.png)"])
    if (root/"quantization.npz").is_file():
        with np.load(root/"quantization.npz",allow_pickle=False) as q:
            lines.extend(["",f"量化误差 MSE：{float(q['mse']):.6g}；量化信噪比：{float(q['sqnr']):.4g} dB。","",
                          "![量化误差分布](figures/quantization.png)"])
    (root/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    from .word_report import export_word
    export_word(root)
    return root/"report.md"
