"""The experiment mapping graph: source -> space -> time -> observations."""
import shutil
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from threading import Event

import numpy as np

from .model import Experiment
from .execution import Cancelled, ExecutionPlan, ordered_map
from .experiment import FrameMapping
from .operators.sampling import design, gaussian_kernel
from .operators.temporal import TemporalDecimator
from .results import ResultWriter
from .video import inspect, uniform_frames


def temporal_mapping(config, kernel, work):
    """Construct the time-restoration and anti-alias/decimation operators."""
    if config.time_denoiser == "None":
        time_kernel = np.ones(1, dtype=np.float32)
    elif config.time_denoiser == "Gaussian":
        time_kernel = gaussian_kernel(max(config.time_window / 6, 0.5))
    else:
        time_kernel = np.ones(config.time_window, dtype=np.float32) / config.time_window
    restore = TemporalDecimator(time_kernel, 1, config.memory_mib * 2**19,
                                work / "time-ring.bin", config.time_denoiser, config.strength**2)
    sample = TemporalDecimator(kernel, config.temporal_factor, config.memory_mib * 2**20,
                               work / "ring.bin")
    return restore, sample


def process(source: Path | str, destination: Path | str, config: Experiment,
            progress=lambda done, total: None, cancel: Event | None = None) -> dict:
    """Evaluate one experiment, keeping the same frame order and numerical operators."""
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
    plan = ExecutionPlan.choose(info, config)
    total = max(info.frames, round(info.duration * float(info.rate)))
    n_input, last_progress = 0, 0.0

    def check_cancel():
        if cancel is not None and cancel.is_set():
            raise Cancelled("实验已取消。")

    def report_progress(done, force=False):
        nonlocal last_progress
        now = time.monotonic()
        if force or now - last_progress >= 0.1:
            last_progress = now
            progress(done, total)

    target.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".dspstudio-", dir=target.parent))
    time_filter, decimator = temporal_mapping(config, kernel, work)

    try:
        neural = None
        if config.denoiser == "Neural":
            from .neural import load_model
            neural = load_model(config.model, config.memory_mib)
        mapping = FrameMapping(info, config, spatial_design.kind == "direct",
                               temporal_active, neural, check_cancel)
        with ExitStack() as stack:
            output = ResultWriter(stack, work, info, config, mapping, plan, width, height, check_cancel)

            def frames():
                nonlocal n_input
                iterator = uniform_frames(source, info.rate, threads=plan.codec_threads)
                try:
                    for index, raw in iterator:
                        check_cancel()
                        n_input = index + 1
                        output.observe_input(raw)
                        if temporal_active or index % temporal == 0:
                            yield index, raw
                finally:
                    iterator.close()

            # Each stage consumes a stream; only the temporal operators retain a window.
            jobs = ordered_map(mapping.prepare, frames(), plan.workers)

            def prepared():
                for item in jobs:
                    check_cancel()
                    output.observe_prepared(item)
                    yield item
                    report_progress(item.index + 1)

            try:
                if temporal_active:
                    spatial_frames = (item.samples for item in prepared())
                    restored = time_filter.transform(spatial_frames)
                    sampled = decimator.transform(frame for _, frame in restored)
                    for index, frame in sampled:
                        output.emit(index, frame)
                else:
                    for item in prepared():
                        output.emit(item.index, item.samples, item.row)
                report_progress(n_input, True)
            finally:
                jobs.close()
        decimator.close()
        time_filter.close()
        summary = output.finalize(n_input, started, plan, spatial_design, temporal_design, kernel)
        work.rename(target)
        return summary
    except BaseException:
        decimator.close()
        time_filter.close()
        shutil.rmtree(work, ignore_errors=True)
        raise
