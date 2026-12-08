"""使用相同视频素材和随机种子进行可复现的对照实验。"""
import csv
from dataclasses import replace
from pathlib import Path

from .model import Experiment
from .pipeline import process


def compare(source: str, directory: str, base: Experiment | None = None, *, progress=lambda *_: None, cancel=None) -> list[dict]:
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    base = base or Experiment(compute_ssim=True)
    configurations = [
        ("sampling_direct", replace(base, spatial_factor=4, temporal_factor=4,
                                    spatial_filter="Direct", temporal_filter="Direct")),
        ("sampling_antialias", replace(base, spatial_factor=4, temporal_factor=4,
                                       spatial_filter="Kaiser", temporal_filter="Gaussian")),
        ("gaussian_noisy", replace(base, noise="Gaussian", denoiser="None")),
        ("gaussian_filtered", replace(base, noise="Gaussian", denoiser="Gaussian")),
        ("gaussian_wiener", replace(base, noise="Gaussian", denoiser="Wiener")),
        ("impulse_noisy", replace(base, noise="Salt and pepper", denoiser="None")),
        ("impulse_median", replace(base, noise="Salt and pepper", denoiser="Median")),
        ("periodic_noisy", replace(base, noise="Periodic", denoiser="None")),
        ("periodic_notch", replace(base, noise="Periodic", denoiser="Notch")),
    ]
    rows = []
    for index, (name, config) in enumerate(configurations):
        print(f"Running {name}", flush=True)
        result = process(source, root / name, config,
                         progress=lambda done, total: progress(index*100 + int(100*done/max(1,total)), len(configurations)*100),
                         cancel=cancel)
        progress((index+1)*100, len(configurations)*100)
        rows.append({"experiment": name, "frames": result["output_frames"],
                     "fps": result["output_fps"], "width": result["output_width"],
                     "height": result["output_height"], "elapsed_seconds": result["elapsed_seconds"],
                     **result["metrics"]})
        with (root / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def sweep(source, directory, grid, progress=lambda *_:None, cancel=None):
    """复用统一的视频处理流程，遍历参数组合并记录实测结果。"""
    import itertools
    import json
    from dataclasses import replace
    from .presentation import chart_font
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root=Path(directory)
    root.mkdir(parents=True,exist_ok=False)
    base=Experiment(**grid.get("base",{}))
    axes=grid["axes"]
    names=list(axes)
    from math import prod
    total=prod(len(axes[n]) for n in names)
    combinations=itertools.product(*(axes[n] for n in names))
    rows=[]
    for index,values in enumerate(combinations):
        params=dict(zip(names,values,strict=True))
        config=replace(base,**params)
        def frame_progress(done,count):
            progress(index*100+int(100*done/max(1,count)),total*100)
        result=process(source,root/f"case-{index:04d}",config,progress=frame_progress,cancel=cancel)
        rows.append({"case":index,**params,"elapsed_seconds":result["elapsed_seconds"],
                     **result["metrics"]})
        with (root/"sweep.csv").open("w",newline="",encoding="utf8") as f:
            table=csv.DictWriter(f,fieldnames=list(rows[0]))
            table.writeheader();table.writerows(rows)
        progress((index+1)*100,total*100)
    (root/"grid.json").write_text(json.dumps(grid,ensure_ascii=False,indent=2),encoding="utf8")
    finite=[r for r in rows if r["output_psnr"] is not None]
    comparable=[r for r in rows if r["output_mse"] is not None]
    # 按耗时从小到大排序，仅保留质量进一步改善的实验。
    frontier=[];best=np.inf
    for r in sorted(comparable,key=lambda r:(r["elapsed_seconds"],r["output_mse"])):
        if r["output_mse"]<best:
            frontier.append(r);best=r["output_mse"]
    (root/"pareto.json").write_text(json.dumps(frontier,ensure_ascii=False,indent=2),encoding="utf8")
    ranking=sorted(rows,key=lambda r:(r["output_mse"] is None,r["output_mse"] or 0))
    with (root/"ranking.csv").open("w",newline="",encoding="utf8") as f:
        if ranking:
            table=csv.DictWriter(f,fieldnames=list(ranking[0]));table.writeheader();table.writerows(ranking)
    with plt.rc_context({"font.family":chart_font(),"axes.unicode_minus":False}):
        fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
        ax.scatter([r["elapsed_seconds"] for r in comparable],[r["output_mse"] for r in comparable],label="全部实验")
        ax.plot([r["elapsed_seconds"] for r in frontier],[r["output_mse"] for r in frontier],"o-",label="误差–耗时前沿")
        ax.set(xlabel="耗时（秒）",ylabel="平均 MSE",title="参数扫描与误差–耗时比较（越低越好）")
        ax.legend();ax.grid(alpha=.2)
        fig.savefig(root/"pareto.png",dpi=180);plt.close(fig)
        for name in names:
            levels=axes[name]
            groups=[[r["output_psnr"] for r in finite if r[name]==level] for level in levels]
            averages=[float(np.mean(group)) if group else np.nan for group in groups]
            fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
            ax.plot(range(len(levels)),averages,"o-")
            ax.set_xticks(range(len(levels)),[str(v) for v in levels],rotation=15)
            ax.set(xlabel=name,ylabel="平均 PSNR（dB）",title="参数敏感性（对其余组合取平均）")
            ax.grid(alpha=.2);fig.savefig(root/f"sensitivity-{name}.png",dpi=180);plt.close(fig)
    return rows
