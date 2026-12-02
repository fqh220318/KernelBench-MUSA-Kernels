"""Isolated correctness and MUSA Event worker for one candidate/task pair."""
from __future__ import annotations

import importlib.util
import json
import math
import statistics
import sys
import time
import traceback
from pathlib import Path

from .candidate import load_candidate
from .edge_cases import build_boundary_cases
from .runtime import MusaRuntime
from .trees import OutputContractError, map_tensors, require_finite, same_metadata, summarize, tensor_chunks, tensors


class CandidateEvaluationError(RuntimeError):
    def __init__(self, message: str, *, failure_type: str, failure_stage: str = "correctness"):
        super().__init__(message)
        self.failure_type = failure_type
        self.failure_stage = failure_stage


class ExtensionProxy:
    """Count calls crossing from ModelNew into the compiled extension."""
    def __init__(self, module, functions):
        self._module = module
        self._functions = frozenset(functions)
        self._counts = {name: 0 for name in functions}

    def __getattr__(self, name):
        if name not in self._functions:
            raise AttributeError(f"Unregistered MUSA extension function: {name}")
        function = getattr(self._module, name)

        def counted(*args, **kwargs):
            self._counts[name] += 1
            return function(*args, **kwargs)
        return counted

    def counts(self):
        return dict(self._counts)

    def total_calls(self):
        return sum(self._counts.values())


def tree_equal(left, right, torch, allow_nonfinite: bool = False) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        if left.shape != right.shape or left.dtype != right.dtype or left.device != right.device:
            return False
        if allow_nonfinite and (left.is_floating_point() or left.is_complex()):
            left_cpu, right_cpu = left.detach().cpu(), right.detach().cpu()
            left_nan, right_nan = torch.isnan(left_cpu), torch.isnan(right_cpu)
            left_inf, right_inf = torch.isinf(left_cpu), torch.isinf(right_cpu)
            if not (torch.equal(left_nan, right_nan) and torch.equal(left_inf, right_inf)):
                return False
            if bool(left_inf.any().item()) and not torch.equal(
                    torch.signbit(left_cpu[left_inf]), torch.signbit(right_cpu[right_inf])):
                return False
            finite = torch.isfinite(left_cpu) & torch.isfinite(right_cpu)
            return not bool(finite.any().item()) or bool(torch.equal(left_cpu[finite], right_cpu[finite]))
        return all(bool(torch.equal(a, b)) for a, b in zip(tensor_chunks(left), tensor_chunks(right)))
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(
            tree_equal(a, b, torch, allow_nonfinite) for a, b in zip(left, right))
    if isinstance(left, dict):
        return list(left) == list(right) and all(
            tree_equal(left[k], right[k], torch, allow_nonfinite) for k in left)
    return left == right


def compare_trees(reference, candidate, torch, atol: float, rtol: float,
                  allow_nonfinite: bool = False) -> tuple[bool, dict]:
    stats = {"tensor_elements": 0, "max_abs_error": 0.0, "mean_abs_error": 0.0}
    error_sum = 0.0

    def compare(a, b):
        nonlocal error_sum
        if type(a) is not type(b):
            return False
        if isinstance(a, torch.Tensor):
            if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
                return False
            if a.is_floating_point() or a.is_complex():
                if a.numel() == 0:
                    return True
                ok = True
                for a_chunk, b_chunk in zip(tensor_chunks(a), tensor_chunks(b)):
                    if allow_nonfinite:
                        # MUSA 1.3.0 does not provide signbit for MUSA tensors.
                        # Boundary tensors are intentionally tiny, so classify
                        # NaN/Inf on CPU and compare finite values there too.
                        a_cpu, b_cpu = a_chunk.detach().cpu(), b_chunk.detach().cpu()
                        a_nan, b_nan = torch.isnan(a_cpu), torch.isnan(b_cpu)
                        a_inf, b_inf = torch.isinf(a_cpu), torch.isinf(b_cpu)
                        same_nonfinite = bool(torch.equal(a_nan, b_nan) and torch.equal(a_inf, b_inf))
                        if same_nonfinite and bool(a_inf.any().item()):
                            same_nonfinite = bool(torch.equal(
                                torch.signbit(a_cpu[a_inf]), torch.signbit(b_cpu[b_inf])))
                        finite = torch.isfinite(a_cpu) & torch.isfinite(b_cpu)
                        finite_ok = True
                        if bool(finite.any().item()):
                            finite_a, finite_b = a_cpu[finite], b_cpu[finite]
                            finite_ok = bool(torch.allclose(
                                finite_a, finite_b, atol=atol, rtol=rtol, equal_nan=False))
                            delta = (finite_a - finite_b).abs()
                            stats["max_abs_error"] = max(stats["max_abs_error"],
                                                           float(delta.max().item()))
                            error_sum += float(delta.float().sum().item())
                        ok = ok and same_nonfinite and finite_ok
                    else:
                        ok = ok and bool(torch.allclose(
                            a_chunk, b_chunk, atol=atol, rtol=rtol, equal_nan=False))
                        delta = (a_chunk - b_chunk).abs()
                        stats["max_abs_error"] = max(stats["max_abs_error"], float(delta.max().item()))
                        error_sum += float(delta.float().sum().item())
                    stats["tensor_elements"] += a_chunk.numel()
                return ok
            stats["tensor_elements"] += a.numel()
            return bool(torch.equal(a, b))
        if isinstance(a, (tuple, list)):
            return len(a) == len(b) and all(compare(x, y) for x, y in zip(a, b))
        if isinstance(a, dict):
            return list(a) == list(b) and all(compare(a[k], b[k]) for k in a)
        if isinstance(a, float) or isinstance(b, float):
            try:
                return math.isclose(float(a), float(b), rel_tol=rtol, abs_tol=atol)
            except (TypeError, ValueError):
                return False
        return a == b

    correct = compare(reference, candidate)
    if stats["tensor_elements"]:
        stats["mean_abs_error"] = error_sum / stats["tensor_elements"]
    return correct, stats


def _load_module(name: str, path: Path, namespace=None):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise CandidateEvaluationError(f"Cannot load Python module {path}",
                                       failure_type="python_module_load_error", failure_stage="runtime")
    module = importlib.util.module_from_spec(spec)
    for key, value in (namespace or {}).items():
        setattr(module, key, value)
    spec.loader.exec_module(module)
    return module


def _move_to_device(value, torch, device):
    return map_tensors(value, lambda tensor: tensor.to(device), torch)


def _clone_tree(value, torch):
    return map_tensors(value, lambda tensor: tensor.detach().clone(), torch)


def _assert_outputs(reference, candidate, torch, device, atol, rtol,
                    allow_nonfinite: bool = False):
    try:
        reference_facts = summarize(reference, torch, device)
        candidate_facts = summarize(candidate, torch, device)
        if not allow_nonfinite:
            require_finite(reference_facts)
            require_finite(candidate_facts)
    except OutputContractError as exc:
        raise CandidateEvaluationError(str(exc), failure_type="nonfinite_or_invalid_output") from exc
    if not same_metadata(reference_facts, candidate_facts):
        raise CandidateEvaluationError("Candidate output tree, shape, dtype, or device differs from reference",
                                       failure_type="correctness_mismatch")
    correct, errors = compare_trees(reference, candidate, torch, atol, rtol,
                                    allow_nonfinite=allow_nonfinite)
    if not correct:
        raise CandidateEvaluationError("Candidate output values differ from reference",
                                       failure_type="correctness_mismatch")
    return errors


def evaluate(job: dict) -> dict:
    started = time.monotonic()
    stage = "runtime_initialization"
    trials = []
    result = {
        "schema_version": 1,
        "level": job["level"],
        "problem_id": job["problem_id"],
        "source_sha256": job["source_sha256"],
        "candidate_sha256": job["candidate_sha256"],
        "extension_cache_key": job["extension_cache_key"],
        "timing_method": "musa_event",
        "compiled": True,
        "loaded": False,
        "correct": False,
        "trials": trials,
        "boundary_trials": [],
        "boundary_cases_requested": bool(job.get("boundary_cases")),
    }
    try:
        candidate = load_candidate(job["candidate_path"])
        if candidate.source_sha256 != job["candidate_sha256"]:
            raise CandidateEvaluationError("Candidate source changed after static validation",
                                           failure_type="candidate_hash_mismatch", failure_stage="static")
        task_path = Path(job["task_source"])
        import hashlib
        if hashlib.sha256(task_path.read_bytes()).hexdigest() != job["source_sha256"]:
            raise CandidateEvaluationError("Official reference source hash changed",
                                           failure_type="reference_hash_mismatch", failure_stage="static")

        runtime = MusaRuntime()
        torch = runtime.torch
        stage = "module_loading"
        extension_spec = importlib.util.spec_from_file_location(job["extension_module_name"], job["extension_path"])
        if extension_spec is None or extension_spec.loader is None:
            raise CandidateEvaluationError("Cannot load compiled MUSA extension",
                                           failure_type="musa_extension_load_error", failure_stage="runtime")
        extension_module = importlib.util.module_from_spec(extension_spec)
        extension_spec.loader.exec_module(extension_module)
        proxy = ExtensionProxy(extension_module, candidate.functions)
        candidate_module = _load_module("kernelbench_candidate", Path(job["candidate_path"]),
                                        {"MUSA_EXTENSION": proxy})

        reference_module = _load_module("kernelbench_reference", task_path)
        if not hasattr(reference_module, "Model") or not hasattr(reference_module, "get_inputs") or not hasattr(reference_module, "get_init_inputs"):
            raise CandidateEvaluationError("Reference must define Model, get_inputs, and get_init_inputs",
                                           failure_type="reference_contract_error", failure_stage="runtime")

        stage = "model_initialization"
        runtime.seed(job["seed"])
        reference_init = _move_to_device(reference_module.get_init_inputs(), torch, runtime.device)
        reference_model = reference_module.Model(*reference_init).eval().to(runtime.device)
        runtime.seed(job["seed"])
        candidate_init = _move_to_device(reference_module.get_init_inputs(), torch, runtime.device)
        candidate_model = candidate_module.ModelNew(*candidate_init).eval().to(runtime.device)

        ref_samples = []
        candidate_samples = []
        cold_ref_ms = []
        cold_candidate_ms = []
        with torch.no_grad():
            if job.get("boundary_cases"):
                stage = "boundary_correctness"
                boundary_cases = build_boundary_cases(
                    job["level"], job["problem_id"], torch, runtime.device, reference_model)
                if not boundary_cases:
                    raise CandidateEvaluationError(
                        f"No boundary input profile is registered for L{job['level']}/P{job['problem_id']}",
                        failure_type="boundary_cases_unavailable")
                for boundary in boundary_cases:
                    inputs = boundary["inputs"]
                    input_snapshot = _clone_tree(inputs, torch)
                    reference_output, reference_ms, _ = runtime.timed_call(reference_model, inputs)
                    before_candidate = proxy.total_calls()
                    candidate_output, candidate_ms, _ = runtime.timed_call(candidate_model, inputs)
                    calls = proxy.total_calls() - before_candidate
                    if calls <= 0:
                        raise CandidateEvaluationError(
                            f"Boundary case {boundary['name']} did not invoke a compiled MUSA function",
                            failure_type="custom_op_not_called")
                    errors = _assert_outputs(reference_output, candidate_output, torch, runtime.device,
                                             job["atol"], job["rtol"], allow_nonfinite=True)
                    if not tree_equal(inputs, input_snapshot, torch, allow_nonfinite=True):
                        raise CandidateEvaluationError(
                            f"Boundary case {boundary['name']} modified its input tensors",
                            failure_type="candidate_input_mutation")
                    runtime.synchronize()
                    result["boundary_trials"].append({
                        "name": boundary["name"],
                        "cold_reference_event_ms": reference_ms,
                        "cold_candidate_event_ms": candidate_ms,
                        "correctness": errors,
                        "custom_op_calls": calls,
                    })
                    del reference_output, candidate_output, inputs, input_snapshot
            for trial_index in range(job["input_trials"]):
                stage = "input_creation"
                seed = job["seed"] + trial_index * 1009
                runtime.seed(seed)
                raw_inputs = reference_module.get_inputs()
                if not isinstance(raw_inputs, (tuple, list)):
                    raise CandidateEvaluationError("get_inputs() must return a list or tuple",
                                                   failure_type="reference_contract_error", failure_stage=stage)
                inputs = _move_to_device(raw_inputs, torch, runtime.device)
                del raw_inputs
                if not tensors(inputs, torch):
                    raise CandidateEvaluationError("Reference input tree contains no tensors",
                                                   failure_type="reference_contract_error", failure_stage=stage)
                input_snapshot = _clone_tree(inputs, torch)

                stage = "cold_correctness"
                reference_output, reference_ms, _ = runtime.timed_call(reference_model, inputs)
                if not tree_equal(inputs, input_snapshot, torch):
                    raise CandidateEvaluationError("Reference modified its input tensors",
                                                   failure_type="reference_input_mutation")
                before_candidate = proxy.total_calls()
                candidate_output, candidate_ms, _ = runtime.timed_call(candidate_model, inputs)
                cold_calls = proxy.total_calls() - before_candidate
                if cold_calls <= 0:
                    raise CandidateEvaluationError("ModelNew.forward did not invoke a compiled MUSA function",
                                                   failure_type="custom_op_not_called")
                cold_errors = _assert_outputs(reference_output, candidate_output, torch, runtime.device,
                                              job["atol"], job["rtol"])
                if not tree_equal(inputs, input_snapshot, torch):
                    raise CandidateEvaluationError("Candidate modified its input tensors",
                                                   failure_type="candidate_input_mutation")

                stage = "warmup_correctness"
                reference_warm_output = None
                for _ in range(job["warmup"]):
                    reference_warm_output = reference_model(*inputs)
                    runtime.synchronize()
                reference_warm_errors = _assert_outputs(reference_output, reference_warm_output, torch,
                                                        runtime.device, job["atol"], job["rtol"])
                if not tree_equal(inputs, input_snapshot, torch):
                    raise CandidateEvaluationError("Reference modified input tensors during warmup",
                                                   failure_type="reference_input_mutation")
                warm_output = None
                for _ in range(job["warmup"]):
                    warm_output = candidate_model(*inputs)
                    runtime.synchronize()
                warm_calls = proxy.total_calls() - before_candidate - cold_calls
                if warm_calls <= 0:
                    raise CandidateEvaluationError("Warmup forward did not invoke a compiled MUSA function",
                                                   failure_type="custom_op_not_called")
                warm_errors = _assert_outputs(reference_output, warm_output, torch, runtime.device,
                                              job["atol"], job["rtol"])
                if not tree_equal(inputs, input_snapshot, torch):
                    raise CandidateEvaluationError("Candidate modified input tensors during warmup",
                                                   failure_type="candidate_input_mutation")
                del reference_warm_output, warm_output, candidate_output

                stage = "performance"
                for repeat_index in range(job["repeats"]):
                    order = (("reference", reference_model), ("candidate", candidate_model))
                    if repeat_index % 2:
                        order = tuple(reversed(order))
                    for model_kind, model in order:
                        before_timed_candidate = proxy.total_calls()
                        output, elapsed, _ = runtime.timed_call(model, inputs)
                        if model_kind == "reference":
                            ref_samples.append(elapsed)
                        else:
                            candidate_samples.append(elapsed)
                            if proxy.total_calls() == before_timed_candidate:
                                raise CandidateEvaluationError("A timed candidate forward did not invoke the extension",
                                                               failure_type="custom_op_not_called", failure_stage=stage)
                        del output
                before_final = proxy.total_calls()
                final_output = candidate_model(*inputs)
                runtime.synchronize()
                if proxy.total_calls() == before_final:
                    raise CandidateEvaluationError("Post-timing candidate forward skipped the extension",
                                                   failure_type="custom_op_not_called", failure_stage=stage)
                final_errors = _assert_outputs(reference_output, final_output, torch, runtime.device,
                                               job["atol"], job["rtol"])
                if not tree_equal(inputs, input_snapshot, torch):
                    raise CandidateEvaluationError("Candidate modified input tensors during timing",
                                                   failure_type="candidate_input_mutation", failure_stage=stage)
                del final_output, reference_output, inputs, input_snapshot
                trials.append({
                    "seed": seed,
                    "cold_reference_event_ms": reference_ms,
                    "cold_candidate_event_ms": candidate_ms,
                    "cold_correctness": cold_errors,
                    "reference_post_warmup_correctness": reference_warm_errors,
                    "candidate_post_warmup_correctness": warm_errors,
                    "post_timing_correctness": final_errors,
                    "custom_op_calls": {"cold": cold_calls, "warmup": warm_calls},
                })
        result["boundary_cases_passed"] = len(result["boundary_trials"])
        for name, values in (("reference", ref_samples), ("candidate", candidate_samples)):
            if len(values) != job["repeats"] * job["input_trials"] or not all(math.isfinite(v) and v > 0 for v in values):
                raise CandidateEvaluationError(f"{name} Event timing samples are invalid",
                                               failure_type="invalid_event_timing", failure_stage="performance")
        ref_median = statistics.median(ref_samples)
        candidate_median = statistics.median(candidate_samples)
        result.update(
            status="correct",
            correct=True,
            loaded=True,
            runtime=runtime.metadata(),
            cold_reference_event_ms=cold_ref_ms or [t["cold_reference_event_ms"] for t in trials],
            cold_candidate_event_ms=cold_candidate_ms or [t["cold_candidate_event_ms"] for t in trials],
            reference_event_samples_ms=ref_samples,
            candidate_event_samples_ms=candidate_samples,
            reference_median_event_ms=ref_median,
            candidate_median_event_ms=candidate_median,
            speedup=ref_median / candidate_median,
            timing_order="alternating_reference_first",
            custom_op_call_count=proxy.counts(),
            trials=trials,
        )
    except CandidateEvaluationError as exc:
        result.update(status="failed", failure_type=exc.failure_type, failure_stage=exc.failure_stage,
                      failure_exception=type(exc).__name__, failure_message=str(exc)[:6000],
                      custom_op_call_count=locals().get("proxy").counts() if "proxy" in locals() else {})
    except Exception as exc:
        traceback.print_exc()
        result.update(status="failed", failure_type="candidate_runtime_error", failure_stage=stage,
                      failure_exception=type(exc).__name__, failure_message=str(exc)[:6000],
                      custom_op_call_count=locals().get("proxy").counts() if "proxy" in locals() else {})
    result["wall_seconds"] = time.monotonic() - started
    return result


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if len(argv) != 2:
        raise SystemExit("usage: python -m kernelbench.candidate_worker JOB.json RESULT.json")
    job_path, result_path = map(Path, argv)
    job = json.loads(job_path.read_text(encoding="utf-8"))
    result = evaluate(job)
    temporary = result_path.with_suffix(result_path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(result_path)
    return 0 if result.get("correct") else 1


if __name__ == "__main__":
    raise SystemExit(main())
