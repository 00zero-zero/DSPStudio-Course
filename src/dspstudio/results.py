"""Experiment observations, ordered output and persistent result representation."""
import csv
import json
import time

import numpy as np

from .operators.amplitude import normalize, quantize, to_uint8
from .operators.analysis import ReferenceMetrics, luminance, temporal_spectrum
from .operators.denoise import lowpass, notch_response
from .operators.sampling import Filter, gaussian_kernel
from .video import VideoWriter


class ResultWriter:
    """Accumulate observations and encode retained frames without retaining a video cube."""

    def __init__(self, stack, work, info, config, processor, plan, width, height, check_cancel):
        self.work, self.info, self.config, self.processor = work, info, config, processor
        self.width, self.height, self.check_cancel = width, height, check_cancel
        self.original_trace, self.result_trace = [], []
        self.pending, self.sums, self.counts = {}, {}, {}
        self.n_output = self.quant_n = 0
        self.quant_error = self.quant_power = 0.0
        self.quant_edges = np.linspace(-.5/((1<<config.bit_depth)-1), .5/((1<<config.bit_depth)-1), 65)
        self.quant_counts = np.zeros(64, dtype=np.int64)
        rate = info.rate / config.temporal_factor
        self.writer = stack.enter_context(VideoWriter(work/"processed.mp4", width, height, rate, threads=plan.codec_threads))
        self.noisy_writer = (None if processor.unchanged else stack.enter_context(
            VideoWriter(work/"noisy.mp4", info.width, info.height, rate, threads=plan.codec_threads)))
        keys = ["mse", "psnr", "snr"] + (["ssim"] if config.compute_ssim else [])
        self.fields = ["frame", "time_s"] + [f"{stage}_{key}" for stage in ("noisy", "denoised", "output") for key in keys]
        csvfile = stack.enter_context((work/"metrics.csv").open("w", newline="", encoding="utf8"))
        self.table = csv.DictWriter(csvfile, fieldnames=self.fields)
        self.table.writeheader()

    def observe_input(self, raw):
        spatial = self.config.spatial_factor
        pixel = raw[(self.height // 2) * spatial, (self.width // 2) * spatial]
        self.original_trace.append(float(luminance(normalize(pixel))))

    def observe_prepared(self, item):
        if self.noisy_writer is not None and item.noisy is not None:
            self.noisy_writer.write(to_uint8(item.noisy))
        if self.processor.temporal_active and item.row is not None:
            self.pending[item.index] = (item.reference, item.row)

    def emit(self, index, frame, row=None):
        config, width, height = self.config, self.width, self.height
        self.check_cancel()
        if config.bit_depth<8:
            unquantized=np.clip(frame,0,1)
            frame=quantize(unquantized,config.bit_depth)
            error=frame-unquantized
            self.quant_counts[:]+=np.histogram(np.clip(error,self.quant_edges[0],self.quant_edges[-1]),bins=self.quant_edges)[0]
            self.quant_error+=float(np.sum(error*error,dtype=np.float64))
            self.quant_power+=float(np.sum(unquantized*unquantized,dtype=np.float64))
            self.quant_n+=error.size
        if row is None:
            reference, row = self.pending.pop(index)
            output = self.processor.measure_output(ReferenceMetrics(normalize(reference), config.compute_ssim), frame)
            row.update({f"output_{k}": value for k, value in output.items()})
        self.table.writerow(row)
        for key in self.fields[2:]:
            value = row[key]
            if value is not None and np.isfinite(value):
                self.sums[key] = self.sums.get(key, 0.0) + value
                self.counts[key] = self.counts.get(key, 0) + 1
        self.result_trace.append(float(luminance(frame[height // 2, width // 2])))
        quantized = np.clip(frame, 0, 1)
        quantized *= 255
        np.rint(quantized, out=quantized)
        self.writer.write(quantized.astype(np.uint8))
        self.n_output += 1

    def finalize(self, n_input, started, plan, spatial_design, temporal_design, kernel):
        work, info, config = self.work, self.info, self.config
        spatial, temporal = config.spatial_factor, config.temporal_factor
        width, height = self.width, self.height
        original_trace, result_trace = self.original_trace, self.result_trace
        quant_n, quant_error, quant_power = self.quant_n, self.quant_error, self.quant_power
        quant_edges, quant_counts = self.quant_edges, self.quant_counts
        sums, counts, fields = self.sums, self.counts, self.fields
        n_output, unchanged = self.n_output, self.processor.unchanged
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
        return summary
