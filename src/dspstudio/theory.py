"""滤波器理论分析与可复用频谱估计。"""
import numpy as np
from scipy import signal

from .operators.sampling import design
from .operators.denoise import lowpass


def filter_geometry(config):
    filt=design(config.spatial_filter,config.spatial_factor)
    if config.spatial_factor==1 and config.denoiser in ("FIR","IIR"):
        filt=lowpass(config.denoiser,config.cutoff)
    if filt.kind=="fir":
        b=np.asarray(filt.coefficients)
        zeros=np.roots(b) if len(b)>1 else np.empty(0)
        poles=np.zeros(max(0,len(b)-1))
    elif filt.kind=="iir":
        zeros,poles,_=signal.sos2zpk(filt.coefficients)
    else:
        zeros=poles=np.empty(0)
    f=np.linspace(-.5,.5,129)
    gain=filt.response(np.abs(f))
    return {"name":filt.name,"kind":filt.kind,"f":f,"gain":gain,
            "surface":gain[:,None]*gain[None,:],"zeros":zeros,"poles":poles}


def spectral_estimates(values,rate):
    values=np.asarray(values,dtype=np.float32)
    n=min(len(values),128)
    if n<2:return None
    f,p=signal.welch(values,fs=rate,nperseg=n)
    fs,t,z=signal.stft(values,fs=rate,nperseg=n,noverlap=n//2)
    return f,p,fs,t,z


def export_details(root,summary,plt,save):
    from pathlib import Path
    from .model import Experiment
    from .presentation import algorithm_label
    root=Path(root);out=root/"figures"
    cfg=Experiment(**summary["config"])
    data=filter_geometry(cfg)
    fig=plt.figure(figsize=(10,4.5),layout="constrained")
    ax=fig.add_subplot(121)
    t=np.linspace(0,2*np.pi,257)
    ax.plot(np.cos(t),np.sin(t),":",color="#8796a7")
    if len(data["zeros"]):
        ax.scatter(data["zeros"].real,data["zeros"].imag,facecolors="none",edgecolors="#317795",label="零点")
    if len(data["poles"]):
        ax.scatter(data["poles"].real,data["poles"].imag,marker="x",color="#b7734e",label="极点")
    if ax.get_legend_handles_labels()[0]:ax.legend()
    else:ax.text(0,0,"无有理传递函数零极点",ha="center")
    ax.set(xlabel="实部",ylabel="虚部",title="单次滤波器零极点")
    ax.set_aspect("equal",adjustable="datalim")
    ax=fig.add_subplot(122,projection="3d")
    x,y=np.meshgrid(data["f"],data["f"])
    ax.plot_surface(x,y,data["surface"],cmap="viridis",linewidth=0,antialiased=True)
    ax.set(xlabel="水平频率",ylabel="垂直频率",zlabel="幅值",
           title=f"{algorithm_label(data['name'])}的二维可分离响应")
    save(fig,out,"filter_geometry")
    trace=root/"temporal_trace.npz"
    if trace.is_file():
        with np.load(trace,allow_pickle=False) as arrays:
            values=arrays["original"];rate=float(arrays["original_rate"])
        estimate=spectral_estimates(values,rate)
        if estimate:
            f,p,fs,t,z=estimate
            fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
            axes[0].plot(f,10*np.log10(np.maximum(p,1e-12)),color="#317795")
            axes[0].set(xlabel="频率（Hz）",ylabel="功率谱密度（dB/Hz）",title="Welch 功率谱")
            image=axes[1].pcolormesh(t,fs,20*np.log10(np.maximum(abs(z),1e-8)),
                                    shading="auto",cmap="viridis",vmin=-80,vmax=0)
            axes[1].set(xlabel="时间（秒）",ylabel="频率（Hz）",title="短时傅里叶变换")
            fig.colorbar(image,ax=axes[1],label="幅度（dB）")
            save(fig,out,"spectral_estimation")
    path=root/"quantization.npz"
    if path.is_file():
        with np.load(path,allow_pickle=False) as arrays:
            edges=arrays["edges"];counts=arrays["counts"]
            bits=int(arrays["bits"]);mse=float(arrays["mse"])
        fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
        ax.stairs(counts/counts.sum(),edges,fill=True,color="#317795")
        ax.set(xlabel="量化误差",ylabel="相对频数",title=f"{bits} 位量化误差分布 · MSE={mse:.4g}")
        save(fig,out,"quantization")
