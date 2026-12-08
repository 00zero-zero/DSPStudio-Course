# 项目代码说明

DSPStudio 是一个用于数字信号处理课程实验的桌面软件，支持本地视频导入、降采样、加噪、数字滤波、频谱分析、质量评价及报告导出。

## 1. 处理流程

```text
读取视频 → 归一化 → 加噪 → 空间去噪 → 空间抗混叠与降采样
        → 时间去噪 → 时间抗混叠与降帧率 → 量化 → 视频保存
```

处理时同时记录原始视频和处理后视频的频谱、质量指标及实验参数。质量评价时将输出图像插值到原始尺寸，并比较相同时间位置的画面；插值结果不会替代低分辨率输出视频。三维时空频谱可在实验完成后单独计算。

## 2. 主要代码文件

| 文件 | 功能 |
|---|---|
| model.py | 视频信息、采样参数及实验配置 |
| video.py | 视频读取、时间对齐、预览和编码保存 |
| operators/amplitude.py | 幅值归一化及量化 |
| operators/noise.py | 高斯噪声、椒盐噪声和周期噪声 |
| operators/denoise.py | 空间去噪算法 |
| operators/sampling.py | 滤波器设计、抗混叠与降采样 |
| operators/reconstruction.py | 图像插值重建 |
| operators/temporal.py | 时间滤波与降帧率 |
| operators/analysis.py | 亮度计算、频谱及质量指标 |
| operators/frame.py | 单帧图像处理 |
| experiment.py | 单帧处理与参考图像评价 |
| pipeline.py | 完整视频处理流程 |
| execution.py | 并行处理、线程数与缓存预算 |
| results.py | 输出视频、统计数据及实验记录 |
| neural.py | 神经网络训练与去噪 |
| spatiotemporal.py、theory.py | 时空频谱与滤波器分析 |
| experiments.py、aliasing.py、demo.py | 参数扫描、混叠实验和演示视频 |
| reporting.py、word_report.py | 图表和实验报告导出 |
| ui/ | 图形界面及后台任务 |

## 3. 视频处理过程

```mermaid
flowchart TD
    A[读取原始视频] --> B[单帧空间处理]
    C[实验参数] --> B
    B --> D[时间去噪]
    D --> E[时间抗混叠与抽取]
    E --> F[量化与视频保存]
    A --> G[参考图像与频谱统计]
    B --> G
    F --> G
    G --> H[实验记录与报告]
```

`pipeline.process()` 是正式实验的统一入口。它使用 `FrameProcessor` 处理单帧，调用时间滤波模块处理连续帧，最后由 `ResultWriter` 保存视频和各项指标。关闭时间滤波时直接处理需要保留的帧，避免无效计算。

## 4. 性能优化

视频逐帧读取，不需要将整个视频一次性加载到内存。空间处理采用有界线程池并保持帧顺序；时间滤波仅缓存当前窗口所需的帧，必要时使用磁盘缓存。滤波器采用多相 FIR 抽取、可分离卷积和实值 FFT 等方法，重复使用滤波系数、插值参数和已加载的神经网络模型。

缓存预算用于估算处理资源，不是整个进程的内存硬上限。

## 5. 图形界面

`ui/window.py` 中的 `Studio` 是主窗口，主要包括顶部工具栏、实验参数区、视频预览区、播放控件和分析标签页。

`ui/workers.py` 中的 `Job` 执行正式实验，`Task` 执行报告生成等辅助工作，`Playback` 负责视频预览。后台线程将结果通知主窗口，使处理视频时界面仍可响应操作。

`ui/course.py` 提供分阶段对比、实验历史、混叠与时频分析、滤波理论页面。

## 6. 程序入口

```text
dspstudio
  ├── gui      启动图形界面（默认）
  ├── process  处理单个视频
  ├── compare  对照实验
  ├── sweep    参数扫描
  ├── alias    混叠实验
  ├── spectrum3d 三维时空频谱
  ├── report   导出报告
  └── train    训练去噪模型
```

建议先阅读 README 中的安装和使用说明，再根据负责的实验内容查看相应模块。图形界面和命令行使用同一套处理代码。
