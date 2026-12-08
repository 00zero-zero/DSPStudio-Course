"""Resource-aware, ordered evaluation of independent frame mappings."""
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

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
