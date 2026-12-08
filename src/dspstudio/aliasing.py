"""Controlled sinusoidal experiments distinguish alias suppression from reconstruction error."""
import csv
import json
from pathlib import Path

import numpy as np

from .operators.sampling import design


def measure(directory: str | Path, factor: int = 4, rate: float = 60.0):
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    if factor < 2:
        raise ValueError("混叠实验的抽取倍数必须至少为 2。")
    samples = 4096 * factor
    n = np.arange(samples, dtype=np.float64)
    rows = []
    for domain, input_rate, method in (("spatial", 1.0, "Kaiser"), ("temporal", rate, "Gaussian")):
        source_frequency = (0.75 / factor if domain == "spatial" else min(1.2 / factor, 0.45)) * input_rate
        output_rate = input_rate / factor
        alias = abs((source_frequency + output_rate / 2) % output_rate - output_rate / 2)
        values = np.sin(2 * np.pi * source_frequency * n / input_rate).astype(np.float32)
        filt = design(method, factor)
        direct = values[::factor]
        filtered = filt.decimate_axis(values, 0, factor)
        # Exclude finite-record edge transients. Regress on the exact alias frequency.
        trim = (filt.order + factor - 1) // factor + 1
        t = n[::factor][trim:-trim] / input_rate
        basis = np.column_stack((np.sin(2 * np.pi * alias * t), np.cos(2 * np.pi * alias * t)))
        amplitude = lambda a: float(np.linalg.norm(np.linalg.lstsq(basis, a[trim:-trim], rcond=None)[0]))
        raw, clean = amplitude(direct), amplitude(filtered)
        rows.append({"domain": domain, "unit": "Hz" if domain == "temporal" else "cycles/input_pixel",
                     "factor": factor, "source_frequency": source_frequency,
                     "output_nyquist": output_rate / 2, "predicted_alias": alias,
                     "direct_amplitude": raw, "filtered_amplitude": clean,
                     "suppression_db": float(20 * np.log10(raw / max(clean, np.finfo(float).tiny))),
                     "filter": method, "theoretical_gain": float(filt.response(
                         np.array([source_frequency / input_rate]))[0])})
    with (root / "aliasing.csv").open("w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    (root / "aliasing.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .presentation import chart_font, algorithm_label
    plt.rcParams.update({"font.family": chart_font(), "axes.unicode_minus": False, "pdf.fonttype": 42})

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for ax, row in zip(axes, rows, strict=True):
        ax.bar(["直接抽取", algorithm_label(row["filter"])], [row["direct_amplitude"], row["filtered_amplitude"]],
               color=["#b97561", "#377c92"], width=0.55)
        ax.set_yscale("log")
        ax.set_ylabel("混叠正弦幅值")
        ax.set_title(f"{('空间' if row['domain']=='spatial' else '时间')}  |  {row['suppression_db']:.2f} dB 抑制")
        ax.set_xlabel(f"混叠频率 = {row['predicted_alias']:.5g} {row['unit']}")
        ax.grid(axis="y", alpha=0.2)
    for extension in ("png", "pdf"):
        fig.savefig(root / f"aliasing.{extension}", dpi=180)
    plt.close(fig)
    return rows
