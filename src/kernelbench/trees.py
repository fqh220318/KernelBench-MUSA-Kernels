"""Bounded-memory tensor-tree inspection for reference auditing."""

from __future__ import annotations

import math


class OutputContractError(ValueError):
    pass


def map_tensors(value, function, torch):
    if isinstance(value, torch.Tensor):
        return function(value)
    if isinstance(value, tuple):
        return tuple(map_tensors(x, function, torch) for x in value)
    if isinstance(value, list):
        return [map_tensors(x, function, torch) for x in value]
    if isinstance(value, dict):
        return {k: map_tensors(v, function, torch) for k, v in value.items()}
    return value


def tensors(value, torch):
    found = []
    map_tensors(value, lambda t: found.append(t) or t, torch)
    return found


def tensor_chunks(tensor, max_elements=4 * 1024 * 1024):
    """Split along real dimensions, avoiding reshape copies of strided outputs."""
    pending = [tensor.detach()]
    while pending:
        chunk = pending.pop()
        if chunk.numel() <= max_elements:
            yield chunk
        else:
            dimension = max(range(chunk.dim()), key=lambda i: chunk.shape[i])
            half = chunk.shape[dimension] // 2
            pending.append(chunk.narrow(dimension, half, chunk.shape[dimension] - half))
            pending.append(chunk.narrow(dimension, 0, half))


def summarize(value, torch, expected_device=None):
    if isinstance(value, torch.Tensor):
        if expected_device is not None and value.device != expected_device:
            raise OutputContractError(f"Expected tensor on {expected_device}, got {value.device}")
        if value.layout != torch.strided:
            raise OutputContractError(f"Unsupported tensor layout: {value.layout}")
        nan_count = inf_count = 0
        if value.is_floating_point() or value.is_complex():
            for chunk in tensor_chunks(value):
                if not bool(torch.isfinite(chunk).all().item()):
                    nan_count += int(torch.isnan(chunk).sum().item())
                    inf_count += int(torch.isinf(chunk).sum().item())
        return {
            "type": "tensor", "shape": list(value.shape), "dtype": str(value.dtype),
            "device": str(value.device), "stride": list(value.stride()),
            "numel": value.numel(), "bytes": value.numel() * value.element_size(),
            "nan_count": nan_count, "inf_count": inf_count,
        }
    if isinstance(value, (list, tuple)):
        return {"type": type(value).__name__, "items": [summarize(x, torch, expected_device) for x in value]}
    if isinstance(value, dict):
        if any(type(k) not in (str, int, bool) for k in value):
            raise OutputContractError("Only string/integer/boolean dict output keys are supported")
        return {"type": "dict", "items": [
            {"key": k, "key_type": type(k).__name__, "value": summarize(v, torch, expected_device)}
            for k, v in value.items()
        ]}
    if value is None or type(value) in (str, int, float, bool):
        if isinstance(value, float) and not math.isfinite(value):
            raise OutputContractError("Non-finite scalar output")
        return {"type": type(value).__name__, "value": value}
    raise OutputContractError(f"Unsupported output leaf: {type(value).__name__}")


def require_finite(facts):
    if facts["type"] == "tensor":
        if facts["nan_count"] or facts["inf_count"]:
            raise OutputContractError(f"Non-finite output: nan={facts['nan_count']}, inf={facts['inf_count']}")
    elif facts["type"] in ("list", "tuple"):
        for item in facts["items"]:
            require_finite(item)
    elif facts["type"] == "dict":
        for item in facts["items"]:
            require_finite(item["value"])


def same_metadata(left, right):
    if left["type"] != right["type"]:
        return False
    if left["type"] == "tensor":
        return all(left[k] == right[k] for k in ("shape", "dtype", "device"))
    if left["type"] in ("list", "tuple"):
        return len(left["items"]) == len(right["items"]) and all(
            same_metadata(a, b) for a, b in zip(left["items"], right["items"]))
    if left["type"] == "dict":
        return len(left["items"]) == len(right["items"]) and all(
            a["key"] == b["key"] and a["key_type"] == b["key_type"] and same_metadata(a["value"], b["value"])
            for a, b in zip(left["items"], right["items"]))
    return left == right


def repeated_values_equal(left, right, torch, atol=1e-3, rtol=1e-3):
    """Compare each output by its own dtype, including mixed integer/float trees."""
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        if left.shape != right.shape or left.dtype != right.dtype or left.device != right.device:
            return False
        if not (left.is_floating_point() or left.is_complex()):
            return bool(torch.equal(left, right))
        return bool(torch.allclose(left, right, atol=atol, rtol=rtol))
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(repeated_values_equal(a, b, torch, atol, rtol) for a, b in zip(left, right))
    if isinstance(left, dict):
        return list(left) == list(right) and all(repeated_values_equal(left[k], right[k], torch, atol, rtol) for k in left)
    return left == right
