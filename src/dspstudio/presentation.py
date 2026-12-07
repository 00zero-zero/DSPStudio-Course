"""Chinese presentation vocabulary; internal experiment identifiers stay stable."""
ALGORITHMS = {
    "None": "无", "Direct": "直接抽取", "Ideal": "理想低通",
    "Mean": "均值滤波", "Gaussian": "高斯", "Rectangular": "矩形窗",
    "Hann": "汉宁窗", "Hamming": "汉明窗", "Blackman": "布莱克曼窗",
    "Kaiser": "凯泽窗", "Equiripple": "等波纹", "Butterworth": "巴特沃思",
    "Chebyshev I": "切比雪夫Ⅰ型", "Chebyshev II": "切比雪夫Ⅱ型",
    "Elliptic": "椭圆滤波", "Salt and pepper": "椒盐", "Periodic": "周期正弦",
    "Median": "中值滤波", "Wiener": "维纳滤波", "Notch": "陷波滤波",
    "FIR": "有限冲激响应（FIR）", "IIR": "无限冲激响应（IIR）",
    "Neural": "残差卷积神经网络", "Bilateral":"双边滤波",
    "Nonlocal means":"非局部均值", "Wavelet":"小波去噪", "Adaptive median":"自适应中值",
    "Nearest":"最近邻", "Linear":"双线性", "Cubic":"双三次", "Lanczos":"Lanczos 插值",
    "Sinc":"宽窗带限近似", "Motion compensated":"运动补偿均值",
}
STAGES = {"original": "原始", "processed": "处理后", "noisy": "加噪后",
          "denoised": "去噪后", "output": "最终输出"}
METRICS = {"mse": "均方误差（MSE）", "psnr": "峰值信噪比（PSNR）",
           "snr": "信噪比（SNR）", "ssim": "结构相似度（SSIM）"}


def metric_label(key: str) -> str:
    stage, metric = key.split("_", 1)
    return f"{STAGES[stage]} · {METRICS[metric]}"


def algorithm_label(key: str) -> str:
    return ALGORITHMS.get(key, key)


def chart_font():
    """Use installed CJK fonts; never redistribute font binaries."""
    from matplotlib import font_manager
    import os
    from pathlib import Path

    candidates = ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "WenQuanYi Zen Hei")
    known = {font.name for font in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in known:
            return name
    path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc"
    if path.is_file():
        font_manager.fontManager.addfont(str(path))
        return font_manager.FontProperties(fname=str(path)).get_name()
    return "sans-serif"
