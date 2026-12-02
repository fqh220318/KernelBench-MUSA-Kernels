"""Execute one official reference in a fresh Torch-MUSA process."""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import math
import sys
import time
import traceback
from pathlib import Path

from .fallback import observe_forward
from .trees import OutputContractError, map_tensors, repeated_values_equal, require_finite, same_metadata, summarize, tensors


class ReferenceInstabilityError(RuntimeError):
    pass


def classify_failure(exc):
    text = str(exc).lower()
    if isinstance(exc, ReferenceInstabilityError):
        return "diagnostic", "reference_instability"
    if isinstance(exc, OutputContractError):
        return "diagnostic", "output_contract_error"
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        return "environment_error", "missing_dependency"
    if "out of memory" in text or "memory allocation" in text:
        return "resource_error", "out_of_memory"
    if any(x in text for x in ("could not run", "not implemented for", "not implemented on", "not support", "unsupported", "no kernel image")):
        return "unsupported", "unsupported_operator_or_dtype"
    return "runtime_error", type(exc).__name__


def execute_reference(job, runtime):
    torch = runtime.torch
    path = Path(job["source_path"])
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != job["source_sha256"]:
        raise ValueError("Reference source hash changed before worker execution")
    spec = importlib.util.spec_from_file_location("kernelbench_reference", path)
    module = importlib.util.module_from_spec(spec)
    runtime.seed(job["seed"])
    spec.loader.exec_module(module)
    runtime.seed(job["seed"])
    move = lambda value: map_tensors(value, lambda t: t.to(runtime.device), torch)
    init = move(module.get_init_inputs())
    if not isinstance(init, (tuple, list)):
        raise OutputContractError("get_init_inputs() must return a list or tuple")
    model = module.Model(*init).eval().to(runtime.device)
    if any(t.device != runtime.device for t in list(model.parameters()) + list(model.buffers())):
        raise OutputContractError("Model parameters/buffers are not all on the selected device")
    trials = []
    fallback_trials = []
    with torch.no_grad():
        for trial in range(job["input_trials"]):
            seed = job["seed"] + trial * 1009
            runtime.seed(seed)
            inputs = move(module.get_inputs())
            if not isinstance(inputs, (tuple, list)):
                raise OutputContractError("get_inputs() must return a list or tuple")
            input_facts = summarize(inputs, torch, runtime.device)
            cold, cold_ms, host_ms = runtime.timed_call(model, inputs)
            cold_facts = summarize(cold, torch, runtime.device)
            if not tensors(cold, torch):
                raise OutputContractError("Reference returned no Tensor output")
            require_finite(cold_facts)
            total_bytes = sum(t.numel() * t.element_size() for t in tensors(cold, torch))
            can_snapshot = total_bytes <= job["snapshot_limit_bytes"]
            snapshot = map_tensors(cold, lambda t: t.detach().cpu().clone(), torch) if can_snapshot else None
            del cold
            fallback_trials.append(observe_forward(model, inputs, runtime))
            for _ in range(job["warmup"]):
                output = model(*inputs)
                runtime.synchronize()
                del output
            post = model(*inputs)
            runtime.synchronize()
            post_facts = summarize(post, torch, runtime.device)
            require_finite(post_facts)
            if not same_metadata(cold_facts, post_facts):
                raise ReferenceInstabilityError("Output metadata changed after warmup")
            stability = {"checked": can_snapshot, "atol": job["stability_atol"], "rtol": job["stability_rtol"]}
            if can_snapshot:
                post_cpu = map_tensors(post, lambda t: t.detach().cpu(), torch)
                stability["matches"] = repeated_values_equal(snapshot, post_cpu, torch, job["stability_atol"], job["stability_rtol"])
                del snapshot, post_cpu
                if not stability["matches"]:
                    raise ReferenceInstabilityError("Cold and post-warmup reference values differ")
            else:
                stability["reason"] = "output_snapshot_exceeds_byte_limit"
                stability["output_bytes"] = total_bytes
            del post
            samples = []
            for _ in range(job["repeats"]):
                output, elapsed, _ = runtime.timed_call(model, inputs)
                samples.append(elapsed)
                del output
            if not all(math.isfinite(t) and t > 0 for t in samples):
                raise ReferenceInstabilityError("Event timing samples must be finite and positive")
            trials.append({"seed": seed, "inputs": input_facts, "cold_output": cold_facts,
                           "post_warmup_output": post_facts, "value_stability": stability,
                           "cold_event_ms": cold_ms, "cold_host_ms": host_ms,
                           "event_samples_ms": samples, "mean_event_ms": sum(samples) / len(samples)})
            del inputs
            gc.collect()
    return {
        "status": "diagnostic" if any(t["reasons"] for t in fallback_trials) else "supported",
        "failure_type": "cpu_work_observed" if any(t["reasons"] for t in fallback_trials) else None,
        "failure_message": "CPU work was observed during reference forward" if any(t["reasons"] for t in fallback_trials) else None,
        "reference_backend": "torch_musa_eager", "mode": "eval", "precision": "official_dtypes",
        "timing_method": runtime.timing_method, "evidence_level": runtime.evidence_level,
        "runtime": runtime.metadata(), "trials": trials,
        "fallback_check": {"output_device_checked": True,
                           "status": "cpu_work_observed" if any(t["reasons"] for t in fallback_trials) else "no_observed_cpu_fallback",
                           "trials": fallback_trials,
                           "internal_cpu_fallback": "native_backend_internals_not_proven",
                           "note": "A diagnostic forward traces dispatcher-visible CPU work; native backend internals remain outside this guarantee."},
        "scope": "Reference compatibility pilot; not a candidate correctness or speedup result.",
    }


def main():
    job = json.loads(Path(sys.argv[1]).read_text())
    result_path = Path(sys.argv[2])
    started = time.monotonic()
    stage = "runtime_initialization"
    result = {"level": job["level"], "problem_id": job["problem_id"], "source_sha256": job["source_sha256"]}
    try:
        from .runtime import MusaRuntime
        runtime = MusaRuntime()
        stage = "reference_execution"
        result.update(execute_reference(job, runtime))
    except Exception as exc:
        status, failure_type = classify_failure(exc)
        if stage == "runtime_initialization":
            status = "environment_error"
        result.update(status=status, failure_type=failure_type, failure_stage=stage,
                      failure_exception=type(exc).__name__, failure_message=str(exc)[:6000])
        traceback.print_exc()
    result["wall_seconds"] = time.monotonic() - started
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return 0 if result["status"] == "supported" else 1


if __name__ == "__main__":
    raise SystemExit(main())
