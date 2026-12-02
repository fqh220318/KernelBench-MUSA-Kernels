"""Explicit Torch-MUSA runtime; no global CUDA compatibility patches."""

from __future__ import annotations

import importlib
import platform
import time


class RuntimeUnavailableError(RuntimeError):
    pass


class MusaRuntime:
    timing_method = "musa_event"
    evidence_level = "musa_hardware"

    def __init__(self):
        import torch
        self.torch = torch
        self.extension = importlib.import_module("torch_musa")
        if not torch.musa.is_available():
            raise RuntimeUnavailableError("Torch-MUSA reports no available MUSA device")
        torch.musa.set_device(0)
        self.device = torch.device("musa:0")

    def seed(self, value):
        self.torch.manual_seed(value)
        self.torch.musa.manual_seed(value)

    def synchronize(self):
        self.torch.musa.synchronize()

    def timed_call(self, model, inputs):
        self.synchronize()
        start = self.torch.musa.Event(enable_timing=True)
        end = self.torch.musa.Event(enable_timing=True)
        host_started = time.perf_counter()
        start.record()
        output = model(*inputs)
        end.record()
        self.synchronize()
        return output, float(start.elapsed_time(end)), (time.perf_counter() - host_started) * 1000

    def metadata(self):
        return {
            "python": platform.python_version(),
            "torch": self.torch.__version__,
            "torch_musa": self.extension.__version__,
            "device": str(self.device),
            "device_name": self.torch.musa.get_device_name(0),
            "torchada_imported": "torchada" in __import__("sys").modules,
        }
