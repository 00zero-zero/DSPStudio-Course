"""One ordered, bounded-memory offline runner shared by CLI and desktop."""
import csv
import json
import os
import shutil
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Event

import numpy as np

from .core.config import Experiment
from .dsp.analysis import ReferenceMetrics, identical_metrics, luminance, temporal_spectrum
from .dsp.denoise import add_noise, denoise, lowpass, notch_response
from .dsp.sampling import Filter, decimate, design, gaussian_kernel, reconstruct
from .dsp.temporal import TemporalDecimator
from contextlib import ExitStack
from .media.video import VideoWriter, inspect, uniform_frames


class Cancelled(Exception):
    pass


def available_memory():
    """Read host memory without introducing another runtime dependency."""
    if os.name == "nt":
        import ctypes
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
                (name, ctypes.c_uint64) for name in ("total", "available", "page_total",
                                                    "page_available", "virtual_total",
                                                    "virtual_available", "extended_available")]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.available
    else:
        try:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError, AttributeError):
            pass
    return None


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    workers: int
    codec_threads: int
    frame_bytes: int

    @classmethod
    def choose(cls, info, config):
        cpu = os.cpu_count() or 1
        pixels = info.width * info.height
        # Charge for full RGB arrays and the intermediate/statistics arrays used by
        # the selected operators. The user cache setting limits in-flight work.
        buffers = 4 + (2 if config.noise != "None" else 0)
        buffers += 4 if config.denoiser in ("Wiener", "Notch") else 1
        buffers += 3 if config.compute_ssim else 0
        working_bytes = max(1, pixels * 3 * 4 * buffers)
        budget = config.memory_mib * 2**20
        available = available_memory()
        if available is not None:
            budget = min(budget, available // 2)
        workers = min(max(1, cpu - 2), max(1, budget // working_bytes))
        # Torch owns its own compute pool/device memory. Keep inference single-flight.
        if config.denoiser == "Neural":
            workers = 1
        return cls(workers, max(1, (cpu - workers) // 2), working_bytes)


def ordered_map(function, items, workers):
    """Bounded ordered execution; no unbounded executor submission or polling."""
    if workers == 1:
        for item in items:
            yield function(item)
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="dsp-frame") as pool:
        pending = deque()
        try:
            for item in items:
                pending.append(pool.submit(function, item))
                if len(pending) >= workers:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()


@dataclass(slots=True)
class PreparedFrame:
    index: int
    samples: np.ndarray
    reference: np.ndarray | None
    row: dict | None
    noisy: np.ndarray | None = None


def normalize(raw):
    values = raw.astype(np.float32)
    values /= 255
    return values


def spatial_stages(raw,index,config,neural=None):
    clean=normalize(raw)
    noisy=(clean if config.noise=="None" or config.strength==0 else
           add_noise(clean,config,np.random.default_rng(np.random.SeedSequence([config.seed,index]))))
    filtered=denoise(noisy,config,neural)
    samples=decimate(filtered,(config.spatial_factor,)*2,(0,1),config.spatial_filter)
    return clean,noisy,filtered,samples


def quantize(values, bits):
    if bits == 8:
        return values
    levels=(1<<bits)-1
    return np.rint(np.clip(values,0,1)*levels)/levels


def to_uint8(values):
    return np.rint(np.clip(values,0,1)*255).astype(np.uint8)


def process(source: Path | str, destination: Path | str, config: Experiment,
            progress=lambda done, total: None, cancel: Event | None = None) -> dict:
    info = inspect(source)
    target = Path(destination).resolve()
    if target.exists():
        raise FileExistsError(f"请选择尚未存在的实验目录：{target}")
    started = time.perf_counter()
    spatial, temporal = config.spatial_factor, config.temporal_factor
    width, height = (info.width + spatial - 1) // spatial, (info.height + spatial - 1) // spatial
    spatial_design = design(config.spatial_filter, spatial)
    temporal_design = design(config.temporal_filter, temporal)
    kernel = (temporal_design.coefficients if temporal_design.kind == "fir"
              else np.ones(1, dtype=np.float32))
    temporal_active = len(kernel) > 1 or config.time_denoiser != "None"
    time_kernel = (gaussian_kernel(max(config.time_window/6,0.5)) if config.time_denoiser=="Gaussian"
                   else np.ones(config.time_window,dtype=np.float32)/config.time_window)
    if config.time_denoiser == "None":
        time_kernel=np.ones(1,dtype=np.float32)
    plan = ExecutionPlan.choose(info, config)
    target.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".dspstudio-", dir=target.parent))
    decimator = TemporalDecimator(kernel, temporal, config.memory_mib * 2**20, work / "ring.bin")
    time_filter = TemporalDecimator(time_kernel,1,config.memory_mib*2**19,work/"time-ring.bin",
                     config.time_denoiser, config.strength**2)
    total = max(info.frames, round(info.duration * float(info.rate)))
    original_trace, result_trace = [], []
    pending = {}
    sums, counts = {}, {}
    n_input = n_output = 0
    quant_edges=np.linspace(-.5/((1<<config.bit_depth)-1),.5/((1<<config.bit_depth)-1),65)
    quant_counts=np.zeros(64,dtype=np.int64)
    quant_error=quant_power=0.0
    quant_n=0
    neural = None
    unchanged = config.noise == "None" or config.strength == 0
    identity = unchanged and config.denoiser == "None"
    spatial_direct = spatial_design.kind == "direct"
    last_progress = 0.0

    def check_cancel():
        if cancel is not None and cancel.is_set():
            raise Cancelled("实验已取消。")

    def report_progress(done, force=False):
        nonlocal last_progress
        now = time.monotonic()
        if force or now - last_progress >= 0.1:
            last_progress = now
            progress(done, total)

    def frames():
        nonlocal n_input
        iterator = uniform_frames(source, info.rate, threads=plan.codec_threads)
        try:
            for index, raw in iterator:
                check_cancel()
                n_input = index + 1
                pixel = raw[(height // 2) * spatial, (width // 2) * spatial]
                original_trace.append(float(luminance(normalize(pixel))))
                # Direct temporal decimation never processes discarded samples.
                if temporal_active or index % temporal == 0:
                    yield index, raw
        finally:
            iterator.close()

    def measure_output(reference_metrics, samples):
        restored = reconstruct(samples, (info.height, info.width), spatial, config.reconstruction)
        if spatial == 1:
            restored = np.clip(restored, 0, 1)
        else:
            np.clip(restored, 0, 1, out=restored)
        return reference_metrics.compare(restored)

    def prepare(item):
        check_cancel()
        index, raw = item
        retained = index % temporal == 0
        row = None
        reference_metrics = None
        if identity and spatial_direct:
            # Read only the retained spatial lattice rather than expanding all RGB.
            samples = normalize(raw[::spatial, ::spatial])
            noisy_metrics = filtered_metrics = identical_metrics(config.compute_ssim)
        else:
            clean,noisy,filtered,samples=spatial_stages(raw,index,config,neural)
            if retained:
                reference_metrics = ReferenceMetrics(clean, config.compute_ssim)
                noisy_metrics = reference_metrics.compare(noisy)
                filtered_metrics = noisy_metrics if filtered is noisy else reference_metrics.compare(filtered)
        if retained:
            row = {"frame": index, "time_s": index / float(info.rate)}
            for stage, values in (("noisy", noisy_metrics), ("denoised", filtered_metrics)):
                row.update({f"{stage}_{k}": value for k, value in values.items()})
            if not temporal_active:
                if spatial == 1 and config.bit_depth == 8:
                    values = filtered_metrics
                else:
                    if reference_metrics is None:
                        reference_metrics = ReferenceMetrics(normalize(raw), config.compute_ssim)
                    values = measure_output(reference_metrics, quantize(samples, config.bit_depth))
                row.update({f"output_{k}": value for k, value in values.items()})
        noisy_frame = noisy if retained and not unchanged else None
        return PreparedFrame(index, samples, raw if retained and temporal_active else None, row, noisy_frame)

    try:
        if config.denoiser == "Neural":
            from .neural import load_model
            neural = load_model(config.model,config.memory_mib)
        with ExitStack() as stack:
            csvfile=stack.enter_context((work/"metrics.csv").open("w",newline="",encoding="utf8"))
            writer=stack.enter_context(VideoWriter(work/"processed.mp4",width,height,info.rate/temporal,threads=plan.codec_threads))
            noisy_writer=(stack.enter_context(VideoWriter(work/"noisy.mp4",info.width,info.height,info.rate/temporal,
                                threads=plan.codec_threads)) if not unchanged else None)
            keys = ["mse", "psnr", "snr"] + (["ssim"] if config.compute_ssim else [])
            fields = ["frame", "time_s"] + [f"{stage}_{k}" for stage in ("noisy", "denoised", "output")
                                            for k in keys]
            table = csv.DictWriter(csvfile, fieldnames=fields)
            table.writeheader()

            def emit(index, frame, row=None):
                nonlocal n_output,quant_error,quant_power,quant_n
                check_cancel()
                if config.bit_depth<8:
                    unquantized=np.clip(frame,0,1)
                    frame=quantize(unquantized,config.bit_depth)
                    error=frame-unquantized
                    quant_counts[:]+=np.histogram(np.clip(error,quant_edges[0],quant_edges[-1]),bins=quant_edges)[0]
                    quant_error+=float(np.sum(error*error,dtype=np.float64))
                    quant_power+=float(np.sum(unquantized*unquantized,dtype=np.float64))
                    quant_n+=error.size
                if row is None:
                    reference, row = pending.pop(index)
                    output = measure_output(ReferenceMetrics(normalize(reference), config.compute_ssim), frame)
                    row.update({f"output_{k}": value for k, value in output.items()})
                table.writerow(row)
                for key in fields[2:]:
                    value = row[key]
                    if value is not None and np.isfinite(value):
                        sums[key] = sums.get(key, 0.0) + value
                        counts[key] = counts.get(key, 0) + 1
                result_trace.append(float(luminance(frame[height // 2, width // 2])))
                quantized = np.clip(frame, 0, 1)
                quantized *= 255
                np.rint(quantized, out=quantized)
                writer.write(quantized.astype(np.uint8))
                n_output += 1

            jobs = ordered_map(prepare, frames(), plan.workers)
            try:
                for item in jobs:
                    check_cancel()
                    if noisy_writer is not None and item.noisy is not None:
                        noisy_writer.write(to_uint8(item.noisy))
                    if temporal_active:
                        if item.row is not None:
                            pending[item.index] = (item.reference, item.row)
                        for _, sample in time_filter.push(item.samples):
                            for center, frame in decimator.push(sample):
                                emit(center, frame)
                    else:
                        emit(item.index, item.samples, item.row)
                    report_progress(item.index + 1)
                if temporal_active:
                    for _, sample in time_filter.finish():
                        for center, frame in decimator.push(sample):
                            emit(center,frame)
                    for center, frame in decimator.finish():
                        emit(center, frame)
                report_progress(n_input, True)
            finally:
                jobs.close()
        decimator.close()
        time_filter.close()
        if not n_input:
            raise ValueError("视频中没有可解码帧。")
        if quant_n:
            np.savez_compressed(work/"quantization.npz",bits=config.bit_depth,edges=quant_edges,
                                counts=quant_counts,mse=quant_error/quant_n,
                                sqnr=10*np.log10(quant_power/quant_error) if quant_error and quant_power else np.nan)
        np.savez_compressed(work/"temporal_trace.npz",original=np.asarray(original_trace,dtype=np.float32),
                           processed=np.asarray(result_trace,dtype=np.float32),
                           original_rate=float(info.rate),processed_rate=float(info.rate/temporal))
        # Frequency is expressed in the original pixel coordinate system and in Hz.
        with (work / "temporal_spectrum.csv").open("w", newline="", encoding="utf-8") as f:
            csvwriter = csv.writer(f)
            csvwriter.writerow(["signal", "frequency_hz", "amplitude"])
            for label, values, rate in (("original", original_trace, float(info.rate)),
                                       ("processed", result_trace, float(info.rate / temporal))):
                frequencies, amplitudes = temporal_spectrum(values, rate)
                csvwriter.writerows(zip([label] * len(frequencies), frequencies, amplitudes))
        frequencies = np.linspace(0, 0.5, 2049)
        denoiser_gain = np.full_like(frequencies, np.nan)
        if config.denoiser in ("None", "Gaussian", "FIR", "IIR"):
            if config.denoiser == "None":
                filt = Filter("Direct", "direct", None, 0)
            elif config.denoiser == "Gaussian":
                coeff = gaussian_kernel(config.sigma)
                filt = Filter("Gaussian", "fir", coeff, len(coeff) - 1)
            else:
                filt = lowpass(config.denoiser, config.cutoff)
            denoiser_gain = filt.response(frequencies)
        np.savetxt(work / "filter_response.csv",
                   np.column_stack((frequencies, spatial_design.response(frequencies),
                                    temporal_design.response(frequencies), denoiser_gain)),
                   delimiter=",", header="cycles_per_input_sample,spatial_gain,temporal_gain,denoiser_gain", comments="")
        if config.denoiser == "Notch":
            response = notch_response((info.height, info.width), config.periodic_fx, config.periodic_fy,
                                      config.notch_width)
            np.save(work / "notch_response.npy", response, allow_pickle=False)
        summary = {
            "stages": ["original", "noisy", "output"] if not unchanged else ["original", "output"],
            "source": info.as_dict(), "config": config.as_dict(), "input_frames": n_input,
            "output_frames": n_output, "output_width": width, "output_height": height,
            "output_rate": str(info.rate / temporal), "output_fps": float(info.rate / temporal),
            "elapsed_seconds": time.perf_counter() - started,
            "execution": {"frame_workers": plan.workers, "codec_threads": plan.codec_threads,
                          "estimated_frame_working_bytes": plan.frame_bytes,
                          "temporal_filter_taps": len(kernel)},
            "metrics": {key: sums[key] / counts[key] if counts.get(key) else None for key in fields[2:]},
            "metric_domain": "pre-encoding RGB [0,1]; output aligned to source grid using "+config.reconstruction,
            "time_grid": "nearest source timestamps at nominal uniform frame rate; output time n*M/fps",
            "psnr_null": "zero error (infinite PSNR), or undefined SNR; finite-only means",
        }
        (work / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        work.rename(target)
        return summary
    except BaseException:
        decimator.close()
        time_filter.close()
        shutil.rmtree(work, ignore_errors=True)
        raise
