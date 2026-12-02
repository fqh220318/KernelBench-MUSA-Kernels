"""Observe dispatcher-visible CPU work without profiling measured forwards.

Native backend implementation internals can evade TorchDispatchMode. Absence of
observations is reported as no_observed_cpu_fallback, never proof of absence.
"""
from __future__ import annotations

import collections
import re

# View/metadata operations do not perform tensor arithmetic on the CPU.
_METADATA_OPS = {
    "aten::alias", "aten::as_strided", "aten::detach", "aten::view", "aten::_unsafe_view",
    "aten::reshape", "aten::permute", "aten::transpose", "aten::t", "aten::squeeze",
    "aten::unsqueeze", "aten::slice", "aten::select", "aten::expand", "aten::unbind",
    "aten::split", "aten::split_with_sizes", "aten::narrow", "aten::_shape_as_tensor",
}
_TRANSFER_OPS = {"aten::_to_copy", "aten::copy_", "aten::to"}
_WARNING = re.compile(r"(?:fall(?:ing)?\s*back|fallback).{0,180}cpu|cpu.{0,180}(?:fall(?:ing)?\s*back|fallback)", re.I)


def fallback_warnings(text):
    return list(dict.fromkeys(line.strip()[:1000] for line in text.splitlines() if _WARNING.search(line)))[:30]


def classify_dispatch(name, inputs, outputs):
    """Classify metadata captured without reading tensor values.

    Scalar host work is tracked separately and is not called a CPU fallback.
    A device-to-host tensor transfer is evidence even for one element.
    """
    in_devices = {x["device"] for x in inputs}
    out_devices = {x["device"] for x in outputs}
    cpu_inputs = [x for x in inputs if x["device"] == "cpu"]
    accelerator_input = any(x.split(":")[0] == "musa" for x in in_devices)
    device_to_host = bool(accelerator_input and "cpu" in out_devices)
    if name == "aten::copy_" and inputs:
        device_to_host = inputs[0]["device"] == "cpu" and accelerator_input
    cpu_compute = bool(cpu_inputs and not accelerator_input and name not in _METADATA_OPS | _TRANSFER_OPS)
    non_scalar = any(x["numel"] > 1 for x in cpu_inputs)
    return {
        "device_to_host_tensor_copy": device_to_host,
        "cpu_tensor_compute": cpu_compute and non_scalar,
        "host_scalar_compute": cpu_compute and not non_scalar,
        "host_scalar_sync": name == "aten::_local_scalar_dense" and accelerator_input,
        "cpu_tensor_creation": not inputs and "cpu" in out_devices,
    }


def backend_registration(torch, name):
    try:
        rows = torch._C._dispatch_dump_table(name).splitlines()
        row = next((s for s in rows if s.startswith("PrivateUse1:")), None)
        return {"privateuse1": row, "cpu_fallback_registration": bool(
            row and "cpu" in row.lower() and "fallback" in row.lower())}
    except Exception as exc:
        return {"privateuse1": None, "cpu_fallback_registration": False, "inspection_error": str(exc)[:500]}


def observe_forward(model, inputs, runtime):
    torch = runtime.torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from .trees import tensors

    events = collections.Counter()
    registrations = {}

    def metadata(value):
        return [{"device":str(t.device), "numel":t.numel()} for t in tensors(value, torch)]

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, function, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            before = metadata((args, kwargs))
            output = function(*args, **kwargs)
            name = function._schema.name
            after = metadata(output)
            classification = classify_dispatch(name, before, after)
            signature = (str(function), tuple(sorted({x['device'] for x in before})),
                         tuple(sorted({x['device'] for x in after})), tuple(k for k,v in classification.items() if v))
            events[signature] += 1
            if any(x['device'].split(':')[0] == 'musa' for x in before+after) and name not in registrations:
                registrations[name] = backend_registration(torch, name)
            return output

    with Observe():
        output = model(*inputs)
    runtime.synchronize()
    del output
    details = [{"operator":op,"input_devices":list(ins),"output_devices":list(outs),
                "observations":list(kinds),"count":count} for (op,ins,outs,kinds),count in events.items()]
    reasons = []
    if any('cpu_tensor_compute' in row['observations'] for row in details): reasons.append('dispatcher_visible_cpu_tensor_compute')
    if any('device_to_host_tensor_copy' in row['observations'] for row in details): reasons.append('forward_device_to_host_tensor_copy')
    if any(row.get('cpu_fallback_registration') for row in registrations.values()): reasons.append('backend_registered_cpu_fallback')
    return {
        "status":"cpu_work_observed" if reasons else "no_observed_cpu_fallback",
        "reasons":reasons,"operator_calls":sum(events.values()),"operators":details,
        "registrations":registrations,"measurement_forward_instrumented":False,
        "diagnostic_forward_calls":1,"coverage":"dispatcher_visible_ops_and_backend_registration",
        "native_backend_internals_verified":False,
    }
