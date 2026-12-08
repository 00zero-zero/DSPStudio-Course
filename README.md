# DSPStudio · 数字信号处理课程设计

**多媒体信号的采集与处理——以视频信号为研究对象**

本项目是数字信号处理课程设计的配套实验软件，支持摄像头实时采集与本地视频离线实验，完成视频采样参数记录、空间与时间降采样、混叠分析、频谱分析、人工加噪、数字滤波及定量评价。通过原始与处理后视频的同步对比，将课程中的采样定理、傅里叶变换、FIR/IIR 滤波及多速率信号处理理论落实到可操作的实验中。

[中文实验指南](docs/course-guide.md) · [实验结果](docs/results.md) · [猫咪视频素材](docs/cat-inputs.md) · [性能分析](docs/performance.md)

## 完整操作演示

[![点击观看 DSPStudio 完整演示](docs/interface.png)](assets/DSPStudio-demo.mp4)

**[观看完整演示（MP4，55 秒）](https://github.com/00zero-zero/DSPStudio-Course/raw/refs/heads/main/assets/DSPStudio-demo.mp4)** · [浅色界面](docs/interface-light.png) · [实时工作区](docs/interface-realtime.png)

演示为 Windows 上实际操作窗口的录制，分为离线素材导入、播放与定位、采样与滤波配置、双视频对比、十个分析页面、主题与全屏、报告导出、九组标准对照、实时参数调整、录制与离线回导等章节。实时演示使用有明确标识的猫咪素材回放，真实摄像头另行实测，公开录像不含私人摄像头画面。素材取自 [猫咪喝水原片](docs/cat-inputs.md)，原始作者及许可证见素材说明。

默认实时路径在 640 × 480 的实际摄像头测试中达到约 30 fps，最新帧处理延迟约 1.84 ms。时空各两倍抽取、高斯加噪及去噪、同时录制两路视频的实际测试平均处理延迟约 332 ms，原始 91 帧和处理后 46 帧均可完整解码。详细测试口径见 [性能分析](docs/performance.md)。

本版本为既有课程设计项目的独立导入版，由 00zero-zero 维护。

## 一、课程设计目标

| 课程要求 | 对应实验 |
|---|---|
| 采集多媒体信号并记录参数 | 摄像头实时采集与录制、时间戳及帧率统计；本地视频导入与参数读取 |
| 降低采样率并分析混叠或信息丢失 | 独立改变空间抽取倍数与时间抽取倍数，对比直接抽取及抗混叠滤波 |
| 进行频谱分析 | 一维时间频谱、二维空间频谱、三维联合时空频谱 |
| 人工加噪并设计滤波方法 | 高斯、椒盐、周期噪声；高斯、中值、维纳、陷波、FIR、IIR 滤波 |
| 分析实际实验结果 | 双视频同步显示、滤波响应、MSE、PSNR、SNR、SSIM、报告与图表导出 |

残差卷积神经网络去噪为扩展对照实验，不替代课程要求的传统数字滤波。

## 二、安装与运行

项目使用 Python 3.12 和 uv 管理依赖。主要在 Windows 上开发和实测；依赖锁定文件同时考虑 Linux。视频解码与编码通过 PyAV 调用 FFmpeg 库，实验流程不需要手动配置独立的 FFmpeg 命令行程序。

~~~powershell
git clone https://github.com/00zero-zero/DSPStudio-Course.git
cd DSPStudio-Course
uv sync --locked
uv run --locked dspstudio
~~~

如需使用神经网络模块：

~~~powershell
uv sync --locked --extra neural
uv run --locked --extra neural dspstudio
~~~

虚拟环境位于项目的 .venv 目录。uv.lock 固定依赖版本，其他同学可使用相同命令重建实验环境。安装和运行均不需要 Docker。

可双击 Windows 根目录中的 start.cmd 启动（需先安装 uv）；使用 start.cmd neural 启动可选神经网络版本。

## 三、实验台使用方法

1. 点击「打开视频」，或将单个本地视频拖入窗口。也可点击「生成演示」，生成包含周期纹理、旋转图案和运动目标的合成视频。
2. 在左侧选择实验预设，或独立设置空间抽取倍数、时间抽取倍数、抗混叠滤波器、噪声类型及去噪算法。
3. 检查预计输出分辨率、帧率及奈奎斯特频率，点击「运行实验」并选择结果目录。
4. 通过统一时间轴播放、暂停、逐帧定位、变速播放，比较原始与处理后视频。
5. 切换空间频谱、时间频谱、三维时空频谱、滤波响应及质量评价标签页。
6. 点击「导出报告」，生成中文实验记录、PNG 和 PDF 图表；可用「结果目录」直接打开全部数据。
7. 下次使用「打开实验」，选择已有结果目录中的 summary.json，恢复当次参数与视频对比。

### 界面布局

| 区域 | 内容 |
|---|---|
| 顶部工具栏 | 导入视频、生成演示、打开实验、保存截图、导出报告、结果目录 |
| 左侧实验控制区 | 采样与混叠、噪声生成、数字滤波、实验设置 |
| 输出指标区 | 输出分辨率、输出帧率、峰值信噪比、结构相似度和处理耗时 |
| 双视频区 | 原始/处理后视频、关联缩放、统一视场 |
| 下方分析区 | 空间、时间、三维频谱及滤波响应、质量评价、实验记录 |

仅显示当前算法需要的参数。频谱采用一致的 dB 色标，并提供统一空间频率坐标，以便直观观察采样范围的缩小。

<details>
<summary>展开查看其他实验界面</summary>

**滤波器频率响应**

![滤波器频率响应](docs/filter-analysis.png)

**三维时空频谱**

![三维时空频谱](docs/spatiotemporal-analysis.png)

**质量评价曲线**

![质量评价曲线](docs/quality-analysis.png)

上述截图来自合成演示信号的实际运行，未使用外部素材帧作为仓库展示图。

</details>

### 扩展实验页面

![分阶段与误差对比](docs/stage-comparison.png)

- **分阶段与误差**：原始、实际加噪、最终输出及亮度绝对误差四幅画面共享视场；噪声画面来自同次实验保存的 noisy.mp4。点击当前参数预览并调整参数，可按需更新单帧空间处理预览。预览不包含时间滤波。
- **混叠与时频**：交互改变正弦频率、采样率和抽取倍数，观察折叠频率；从实际保存的时间序列计算 Welch 功率谱、短时傅里叶变换。
- **滤波理论**：绘制所选滤波器的零极点、二维可分离幅频响应，读取局部频率和增益；报告另含三维响应曲面。
- **实验历史**：查找本地实验，恢复参数，选择多项结果并比较 PSNR 和同一游标时刻的输出帧；跨不同视频仅作描述性比较。
- **参数扫描**：编辑参数网格后使用后台任务逐组运行，支持取消当前运行，保存已经完成的结果。
- **课堂演示**：浅/深色主题；F11 全屏隐藏参数区，便于投影。

![浅色滤波理论界面](docs/filter-theory-light.png)

## 四、实验素材

本地素材目录建议为 assets/。已经选取六段具有明确来源和许可证的猫咪视频，包含走动、舔毛、饮水、玩耍、互动和跳跃等不同运动模式，总时长约 133.54 秒，原始帧率为 24–30 FPS。六段原始视频可从 [猫咪视频素材 Release](https://github.com/00zero-zero/DSPStudio-Course/releases/tag/cat-samples) 下载，保存至 `assets/cats/`。视频不进入 Git 历史。

| 素材 | 主要分析内容 |
|---|---|
| 黑猫走路 | 暗部纹理、运动边缘、帧率降低 |
| 虎斑猫舔毛 | 毛发细节、高空间频率 |
| 猫咪喝水 | 局部周期运动、噪声滤波 |
| 猫咪玩耍 | 运动细节与时空联合采样 |
| 两只猫互动 | 多目标运动及纹理变化 |
| 猫咪跳跃 | 快速运动及原片慢动作片段 |

下载地址、作者、许可证、实际分辨率、帧数及 SHA-256 哈希见[素材清单](docs/cat-inputs.md)。这些视频为公开授权的外部素材，不属于小组自主拍摄。课程若要求自主采集，需另行拍摄并记录设备、日期、环境和参数。

## 五、实验一：视频采样与混叠

### 5.1 信号的数学表示

视频可视为三个离散采样轴与一个颜色通道轴组成的信号：

$$
x[n_t,n_y,n_x,c],\qquad c\in\{R,G,B\}.
$$

其中 $n_t$ 表示时间索引，$n_y,n_x$ 表示垂直和水平方向的空间索引。颜色通道不参与时空抽取。采样间隔为 $\Delta$ 时，采样率与奈奎斯特频率分别为：

$$
f_s=\frac{1}{\Delta},\qquad f_N=\frac{f_s}{2}.
$$

时间采样间隔以秒为单位，空间采样间隔以原始像素为单位。对非均匀帧率的视频，程序依据实际呈现时间戳构造标称帧率的均匀时间网格。均匀采样数不必等于原始解码帧数。

### 5.2 直接抽取

设空间抽取倍数为 $M_s$，时间抽取倍数为 $M_t$：

$$
y[m_t,m_y,m_x,c]=x[M_tm_t,M_sm_y,M_sm_x,c].
$$

原始视频尺寸为 $H\times W$，帧率为 $f_t$，则输出尺寸及帧率为：

$$
H'=\left\lceil H/M_s\right\rceil,\quad
W'=\left\lceil W/M_s\right\rceil,\quad
f'_t=f_t/M_t.
$$

空间频率和时间频率的奈奎斯特上限分别变为 $1/(2M_s)$ 周期/原始像素和 $f_t/(2M_t)$ Hz。超出新奈奎斯特频率的信号分量会折叠到基带：

$$
f_{\mathrm{alias}}=\left|\left((f+f'_s/2)\bmod f'_s\right)-f'_s/2\right|.
$$

### 5.3 抗混叠抽取

先沿待抽取的轴执行低通滤波，再保留整数倍索引。对一维 FIR 滤波器：

$$
y[m]=\sum_{k}h[k]x[Mm-k].
$$

空间处理为两个可分离的一维滤波器组合；时间处理采用中心对齐 FIR 窗口。FIR 边界使用反射延拓，理想频域滤波采用周期延拓，IIR 使用前向/反向二阶节滤波。

| 滤波器 | 空间轴 | 时间轴 | 原理 |
|---|:---:|:---:|---|
| 直接抽取 | ✓ | ✓ | 不进行预滤波 |
| 理想低通 | ✓ | — | 频域矩形响应 |
| 均值、高斯 | ✓ | ✓ | 平滑低通 |
| 矩形窗、布莱克曼窗 | ✓ | — | 加窗 sinc FIR |
| 汉宁窗、汉明窗、凯泽窗 | ✓ | ✓ | 加窗 sinc FIR |
| 等波纹 | ✓ | — | Remez 最小最大误差设计 |
| 巴特沃思 | ✓ | — | IIR，通带幅频特性平滑 |
| 切比雪夫Ⅰ型、Ⅱ型 | ✓ | — | IIR，通带或阻带等波纹 |
| 椭圆滤波 | ✓ | — | IIR，通带与阻带均有波纹 |

抗混叠设计的归一化通带边缘为 $0.7/(2M)$，阻带边缘为 $1/(2M)$。不同窗函数及启发式平滑方法不具有相同的阻带衰减保证。双向 IIR 的实际幅频响应为单次响应幅值的平方。

### 5.4 操作与分析

分别以抽取倍数 2、4（也可尝试 8）运行直接抽取与抗混叠实验，使用相同输入和参数。观察纹理锯齿、运动不连续、频谱折叠及细节丢失。抗混叠后的画面可能更平滑，这是去除超出新采样能力的频率所致，不能仅凭 PSNR 判定抗混叠好坏。

## 六、实验二：频谱分析

二维空间 DFT 对亮度图像 $x[n_y,n_x]$ 进行变换：

$$
X[k_y,k_x]=\sum_{n_y,n_x}x[n_y,n_x]e^{-j2\pi(k_yn_y/H+k_xn_x/W)}.
$$

程序去除均值，将零频移至频谱中心，幅度除以采样总数，并用 $20\log_{10}|X|$ 显示 dB 值。空间频率单位统一为周期/原始像素。

时间频谱取对齐的固定采样点亮度序列，使用汉宁窗减少谱泄漏，再按相干增益归一化单边幅度谱。采样率由视频的时间网格决定。

三维联合频谱在同一物理空间区域及对齐的时间窗口上计算：

$$
X[k_t,k_y,k_x]=\sum_{n_t,n_y,n_x}
x[n_t,n_y,n_x]w_t[n_t]w_y[n_y]w_x[n_x]
e^{-j2\pi(k_tn_t/T+k_yn_y/H+k_xn_x/W)}.
$$

界面支持时间—水平频率和时间—垂直频率两种最大幅度投影。这是三维联合变换的投影，不是将多帧二维 FFT 简单堆叠。报告复用已保存的分析窗口；未分析时自动生成默认窗口。

## 七、实验三：噪声与数字滤波

### 7.1 噪声模型

| 模型 | 表达与参数 |
|---|---|
| 高斯噪声 | $y=x+n,\ n\sim\mathcal N(0,\sigma^2)$，强度为标准差 |
| 椒盐噪声 | 以指定概率将像素置为 0 或 1 |
| 周期噪声 | $y=x+A\sin[2\pi(f_xn_x+f_yn_y)]$，指定幅度与二维频率 |

输入 RGB 归一化为 [0,1]。注入噪声后限制至此范围。种子与帧索引共同确定噪声，实现不同算法之间的同噪声对照。

### 7.2 滤波方法

- 高斯滤波：可分离低通卷积，抑制噪声但可能模糊细节。
- 中值滤波：窗口内排序统计，适合稀疏椒盐噪声。
- 维纳滤波：从平滑观测周期图估计信号功率谱密度，考虑信号与噪声的能量关系。
- 陷波滤波：在正负指定周期频率处构造对称衰减区域。
- FIR 低通：凯泽窗有限冲激响应滤波。
- IIR 低通：巴特沃思二阶节双向滤波。
- 神经网络：可选残差卷积去噪，用于与传统滤波比较。

维纳滤波的估计响应为：

$$
\widehat S_x(f)=\max(\widehat S_y(f)-\sigma^2,0),\qquad
H(f)=\frac{\widehat S_x(f)}{\widehat S_x(f)+\sigma^2}.
$$

新增空间方法：双边滤波在空间邻域和颜色差异上联合加权；非局部均值利用相似图块；小波去噪对细节系数进行阈值收缩；自适应中值根据局部极值扩大奇数窗口。空间维纳及上述统计类方法可选自动估计噪声标准差。

### 7.3 时间与联合时空滤波

每个空间输出位置形成时间序列。先进行空间处理，再进行时间去噪，最后执行独立的时间抗混叠和抽取。时间均值、高斯与中值分别对应局部加权平均和时间排序统计；时间维纳以局部均值、方差与噪声方差计算增益。运动补偿采用相位相关估计邻帧相对于中心帧的全局平移，对齐后平均，适合整体平移，不是稠密光流，也不保证改善存在非刚性运动的画面。

### 7.4 重建与量化

最近邻、双线性、双三次、Lanczos 和宽窗 sinc 近似均在原始物理网格上重建。带限插值使用有限窗近似而非无限长度理想 sinc。低位深量化采用 $Q_B(x)=\operatorname{round}((2^B-1)x)/(2^B-1)$，其中 $B=1,\ldots,7$；8 位保持既有编码前浮点评价基线。量化操作在最终采样后执行，保存量化误差直方图、MSE 和 SQNR，不把有损编码误差计入量化统计。

为了单独评价去噪性能，将空间与时间倍率均设为 1，固定原始视频、噪声强度和种子，比较无滤波与对应滤波结果。中值及神经网络为非线性方法，不存在统一的固定线性频率响应。

## 八、质量评价指标

在编码前的归一化 RGB 信号上计算：

$$
\mathrm{MSE}=\frac1N\sum_i(x_i-\hat x_i)^2,
\qquad
\mathrm{PSNR}=-10\log_{10}(\mathrm{MSE}),
$$

$$
\mathrm{SNR}=10\log_{10}\frac{\frac1N\sum_ix_i^2}{\mathrm{MSE}}.
$$

SSIM 根据亮度图像的高斯局部均值、方差及协方差计算：

$$
\mathrm{SSIM}=\frac{(2\mu_x\mu_y+C_1)(2\sigma_{xy}+C_2)}
{(\mu_x^2+\mu_y^2+C_1)(\sigma_x^2+\sigma_y^2+C_2)}.
$$

空间降采样结果在原始采样坐标上按所选插值方法重建后进行全参考比较；时间指标只针对保留输出帧。PSNR 无限值及未定义值以 JSON null 或 CSV 空值表示，逐帧均值只统计有限值。评价结果与有损编码后的画面应区分。

## 九、实际实验结果

### 9.1 真实视频去噪

从猫咪喝水视频无损保存 37 帧 1280×720、25 FPS 片段，注入标准差 0.08 的高斯噪声，采用维纳滤波。

| 指标 | 加噪后 | 滤波后 |
|---|---:|---:|
| MSE | 0.006226 | 0.000498 |
| PSNR（dB） | 22.058 | 33.057 |
| SNR（dB） | 15.989 | 26.989 |
| SSIM | 0.3698 | 0.8978 |

峰值信噪比提升约 11 dB，均方误差下降约 92%。这是选定真实片段上的实际结果。

### 9.2 合成信号对照实验

| 实验 | 加噪后 PSNR | 滤波后 PSNR |
|---|---:|---:|
| 高斯噪声 + 高斯滤波 | 21.948 | 20.849 |
| 高斯噪声 + 维纳滤波 | 21.948 | 30.793 |
| 椒盐噪声 + 中值滤波 | 16.414 | 24.213 |
| 周期噪声 + 陷波滤波 | 24.950 | 39.806 |

高频纹理丰富的合成信号经高斯平滑后，PSNR 下降，说明简单低通并非总能提高重建质量。陷波实验使用已知注入频率，不能视为盲噪声识别。

四倍抽取时，空间 0.1875 周期/原始像素的正弦分量折叠至 0.0625，凯泽 FIR 实测混叠幅度衰减 61.626 dB；60 FPS 下 18 Hz 的正弦分量在 15 FPS 时折叠至 3 Hz，高斯滤波实测衰减 116.195 dB。这是特定正弦频率的有限记录实验，不是全阻带指标。

完整数据见[实验结果](docs/results.md)。

## 十、命令行复现实验

桌面界面和命令行使用同一个数值处理核心。命令、选项名及算法标识采用稳定的英文接口，中文界面显示对应术语。

~~~powershell
uv run --locked dspstudio --help
uv run --locked dspstudio demo runs/demo.mp4 --seconds 6 --rate 60 --width 480 --height 320
uv run --locked dspstudio inspect runs/demo.mp4
uv run --locked dspstudio process runs/demo.mp4 runs/direct --spatial 4 --temporal 4 --spatial-filter Direct --temporal-filter Direct
uv run --locked dspstudio process runs/demo.mp4 runs/antialias --spatial 4 --temporal 4 --spatial-filter Kaiser --temporal-filter Gaussian
uv run --locked dspstudio compare runs/demo.mp4 runs/comparison
uv run --locked dspstudio alias runs/aliasing --factor 4 --rate 60
uv run --locked dspstudio spectrum3d runs/comparison/sampling_antialias --frames 128 --roi 96 --start 0
uv run --locked dspstudio report runs/comparison/periodic_notch
~~~

| 参数 | 意义 | 默认值 |
|---|---|---|
| --spatial / --temporal | 空间/时间抽取倍数 | 1 / 1 |
| --spatial-filter / --temporal-filter | 抗混叠算法 | Kaiser / Gaussian |
| --noise | 噪声类型 | None |
| --strength | 标准差、脉冲概率或周期幅度 | 0.08 |
| --denoiser | 去噪算法 | None |
| --sigma | 高斯滤波标准差 | 1.0 |
| --median-size | 中值窗口 | 3 |
| --cutoff | 低通截止频率（周期/输入采样点） | 0.15 |
| --periodic-fx / --periodic-fy | 周期噪声二维频率 | 0.1875 / 0.125 |
| --notch-width | 陷波宽度 | 0.012 |
| --seed | 随机种子 | 2026 |
| --memory-mib | 工作缓存估算预算 | 256 MiB |
| --model | 训练好的网络权重 | 空 |
| --no-ssim | 跳过 SSIM 计算 | 默认不启用 |

### 扩展实验参数

| 参数 | 含义 |
|---|---|
| --reconstruction | Nearest / Linear / Cubic / Lanczos / Sinc |
| --time-denoiser | None / Mean / Gaussian / Median / Wiener / Motion compensated |
| --time-window | 奇数时间窗口（默认 5） |
| --bit-depth | 1–8 位量化设置 |
| --auto-noise | 从观测信号估计空间噪声 |

例如联合滤波与量化：

~~~powershell
uv run --locked dspstudio process runs/demo.mp4 runs/extended --noise Gaussian --denoiser Wavelet --time-denoiser Median --time-window 3 --spatial 2 --temporal 2 --reconstruction Lanczos --bit-depth 5
uv run --locked dspstudio report runs/extended
~~~

参数扫描：创建 grid.json（参数字段与 summary.json 的 config 一致），例如：

~~~json
{
  "base": {"noise":"Gaussian","strength":0.08,"compute_ssim":true},
  "axes": {"denoiser":["None","Gaussian","Wiener"],"spatial_factor":[1,2]}
}
~~~

~~~powershell
uv run --locked dspstudio sweep runs/demo.mp4 runs/grid grid.json
~~~

扫描保存全部实验目录、sweep.csv、ranking.csv、pareto.json、误差–耗时图和各参数敏感性图。排名依据平均 MSE，前沿最小化误差与耗时；敏感性图对其他参数组合取有限 PSNR 平均。比较应固定输入素材及噪声种子，不能把排名视为不同目标下的通用最优算法。

### 神经网络扩展

~~~powershell
uv run --locked --extra neural dspstudio train runs/demo.mp4 runs/model.pt --epochs 5 --patches 512 --sigma 0.08
uv run --locked --extra neural dspstudio process assets/input.mp4 runs/neural --noise Gaussian --strength 0.08 --denoiser Neural --model runs/model.pt
~~~

残差网络以三层卷积学习噪声残差 $\hat x=y-R_\theta(y)$，使用均方误差和 AdamW 训练，并保留时间上分离的验证帧。推理缓存当前模型，并按带感受野重叠边缘的等尺寸图块分批执行，减少激活内存。当前为 CPU 教学基线，并非预训练通用去噪模型。

## 十一、软件架构与性能

~~~mermaid
flowchart TD
    A["本地视频"] --> B["时间戳读取与均匀时间网格"]
    U["中文桌面界面 / 命令行"] --> C["统一实验配置与处理流水线"]
    B --> C
    C --> D["有界并行帧处理"]
    D --> E["噪声生成与滤波"]
    E --> F["空间多速率处理"]
    F --> G["时间抽取"]
    G --> H["输出视频"]
    G --> I["指标及频谱分析"]
    H --> J["同步预览与实验报告"]
    I --> J
~~~

[项目代码说明](docs/architecture.md)

| 模块 | 职责 |
|---|---|
| model.py | 采样坐标、视频元数据与实验参数结构 |
| operators/ | 幅值处理、加噪、去噪、采样、重建与频谱分析 |
| experiment.py | 单帧图像处理与质量评价 |
| pipeline.py | 视频处理流程与实验管理 |
| execution.py | 并行处理、线程管理与缓存预算 |
| results.py | 观测统计、编码及实验结果持久化 |
| video.py | 时间戳对齐、视频解码与编码 |
| spatiotemporal.py / theory.py | 联合时空频谱与滤波理论分析 |
| neural.py | 神经网络去噪与训练 |
| experiments.py / aliasing.py / demo.py | 批量实验、混叠实验与信号生成 |
| reporting.py / word_report.py | 图表与报告表示 |
| presentation.py / ui/ | 显示术语、组件树及事件驱动交互 |

后端采用多相 FIR 输出抽取、反射边界直接计算、可分离重建、实值 FFT 半频谱、参考指标中间量复用及有界帧并行，避免全视频驻留内存。前端只传递最新预览帧，频谱按需计算。

| 真实工作负载 | 初始耗时 | 上一轮优化耗时 | 加速比 |
|---|---:|---:|---:|
| 720p 四倍时空抗混叠 | 52.27 s | 19.86 s | 2.63× |
| 1080p 四倍直接抽取 | 46.60 s | 10.69 s | 4.36× |
| 720p 维纳去噪及 SSIM | 18.21 s | 10.08 s | 1.81× |

这些为实际单次运行的比较结果，并非隔离环境下的重复统计基准。三组输出平均 PSNR 的绝对差均小于 0.000001 dB。三维实值频谱投影的独立 128³ 样本基准为 44.235 ms → 18.698 ms（五次平均）。完整性能口径见[性能分析](docs/performance.md)。

## 十二、实验输出与课程报告

~~~text
runs/某次实验/
  processed.mp4           处理后视频
  noisy.mp4               有噪声时保存的实际加噪保留帧
  summary.json            采样参数、实验设置与统计结果
  metrics.csv             逐帧质量指标
  temporal_spectrum.csv   时间频谱
  temporal_trace.npz      固定采样点时域序列
  quantization.npz        低位深量化统计
  filter_response.csv     线性滤波器频率响应
  notch_response.npy      可选二维陷波响应
  spatiotemporal.npz      可选时空频谱投影
  spatiotemporal.json     时空窗口及区域信息
  report.md               中文实验报告
  report.docx             同内容的可编辑 Word 报告
  figures/                PNG 与 PDF 图表
~~~

报告额外包含 Welch/STFT、零极点、频率响应曲面及低位深量化误差图。报告按设计题目、实验目的、实验原理、实验步骤、实验记录、实验结果及分析六部分生成。实验者需要根据实际采集环境、参数设置及观察补充讨论。保留原始视频和完整结果目录，以便再次打开及复现实验。

## 十三、项目范围

本项目聚焦课程设计所需的离线视频信号处理，不包含实时摄像、音频处理和在线服务。神经网络为可选扩展，主要计算使用 CPU；不包含独立 CUDA 后端及独立免安装 EXE。Windows 启动包基于 uv 环境复现。视频、模型权重、实验输出和虚拟环境均不推送至 GitHub。

[返回实验指南](docs/course-guide.md)

## 实时采集与离线实验

主窗口提供实时处理和离线处理两个独立通道。实时通道通过 Qt Multimedia 选择摄像头、分辨率与帧率，复用原有采样、噪声、滤波、量化、频谱和评价算法。时间滤波采用有限延迟中心窗口；预览过期帧可覆盖，录制不覆盖已接收帧，队列达到内存预算时停止并记录原因。录像优先使用设备时间戳并保留应用到达时间戳，并分别保存原始和处理后视频及 CSV/JSON 采集记录。录制期间固定抽取倍率以保持视频尺寸和标称帧率，其余参数可实时调整。原始录像可直接导入离线工作区；所有素材均在本地处理。离线通道保留完整实验与报告，并增加标准对照按钮。
