"""Experiment semantics: per-frame mapping and full-reference observations."""
from dataclasses import dataclass

import numpy as np

from .model import Experiment, VideoInfo
from .operators.amplitude import normalize, quantize
from .operators.analysis import ReferenceMetrics, identical_metrics
from .operators.frame import spatial_stages
from .operators.reconstruction import reconstruct


@dataclass(slots=True)
class PreparedFrame:
    index: int
    samples: np.ndarray
    reference: np.ndarray | None
    row: dict | None
    noisy: np.ndarray | None = None


class FrameMapping:
    """Fixed experiment parameters, shared by the ordered frame evaluator."""

    def __init__(self, info: VideoInfo, config: Experiment, spatial_direct,
                 temporal_active, neural, check_cancel):
        self.info, self.config = info, config
        self.spatial_direct, self.temporal_active = spatial_direct, temporal_active
        self.neural, self.check_cancel = neural, check_cancel
        self.unchanged = config.noise == "None" or config.strength == 0
        self.identity = self.unchanged and config.denoiser == "None"

    def measure_output(self, reference_metrics, samples):
        info, config = self.info, self.config
        spatial = config.spatial_factor
        restored = reconstruct(samples, (info.height, info.width), spatial, config.reconstruction)
        if spatial == 1:
            restored = np.clip(restored, 0, 1)
        else:
            np.clip(restored, 0, 1, out=restored)
        return reference_metrics.compare(restored)

    def prepare(self, item):
        self.check_cancel()
        config = self.config
        spatial, temporal = config.spatial_factor, config.temporal_factor
        index, raw = item
        retained = index % temporal == 0
        row = None
        reference_metrics = None
        if self.identity and self.spatial_direct:
            # Read only the retained spatial lattice rather than expanding all RGB.
            samples = normalize(raw[::spatial, ::spatial])
            noisy_metrics = filtered_metrics = identical_metrics(config.compute_ssim)
        else:
            clean, noisy, filtered, samples = spatial_stages(raw, index, config, self.neural)
            if retained:
                reference_metrics = ReferenceMetrics(clean, config.compute_ssim)
                noisy_metrics = reference_metrics.compare(noisy)
                filtered_metrics = noisy_metrics if filtered is noisy else reference_metrics.compare(filtered)
        if retained:
            row = {"frame": index, "time_s": index / float(self.info.rate)}
            for stage, values in (("noisy", noisy_metrics), ("denoised", filtered_metrics)):
                row.update({f"{stage}_{k}": value for k, value in values.items()})
            if not self.temporal_active:
                if spatial == 1 and config.bit_depth == 8:
                    values = filtered_metrics
                else:
                    if reference_metrics is None:
                        reference_metrics = ReferenceMetrics(normalize(raw), config.compute_ssim)
                    values = self.measure_output(reference_metrics, quantize(samples, config.bit_depth))
                row.update({f"output_{k}": value for k, value in values.items()})
        noisy_frame = noisy if retained and not self.unchanged else None
        return PreparedFrame(index, samples, raw if retained and self.temporal_active else None, row, noisy_frame)
