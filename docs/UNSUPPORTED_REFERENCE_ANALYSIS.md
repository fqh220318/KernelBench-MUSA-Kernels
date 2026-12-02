# Analysis of the nine unsupported official references

Source run: `/root/autodl-tmp/dyj-musa/results/reference_full_20261129_210642/`.
This note assesses remediation options; it does **not** change the immutable audit
manifest or promote any task from unsupported.

## What failed

| Tasks | Missing operation | Official source path | Finding |
| --- | --- | --- | --- |
| L2/P4, P16, P22, P29, P35, P47, P87, P94 | `aten::mish.out` | `torch.nn.functional.mish` or `nn.Mish` | MUSA has no dispatcher kernel for the direct Mish op. Each task reaches it after earlier layers. |
| L3/P32 | `aten::_transformer_encoder_layer_fwd` | `nn.TransformerEncoderLayer` fast inference path | The module chooses a fused Transformer encoder op absent from the current MUSA backend. |

These are runtime operator-registration/fast-path gaps in the installed
`torch 2.2.0 / torch_musa 1.3.0+81caf0a` stack, not evidence that the task's
mathematics is intrinsically impossible on MUSA.

## Mish: likely solvable with an explicit reference adapter

The mathematical identity is `mish(x) = x * tanh(softplus(x))`. A tiny MUSA
probe at values from -100 through 100 confirmed that the direct `F.mish` call
fails on `aten::mish.out`, while MUSA `softplus + tanh + multiply` runs and
matches CPU `F.mish` to max absolute error `5.684341886080802e-14` (atol/rtol
1e-6). A dispatcher observer saw no CPU work in the composition.

The next validation should invoke all eight original L2 references with a
worker-local compatibility shim for Mish, keep every other official op/input
unchanged, and compare outputs against the original CPU reference wherever the
cost is reasonable. Large L2 CPU references may be prohibitively expensive, so
for those cases combine formula-level edge tests, direct reference output
metadata/finite checks, and an explicitly declared tolerance. Never edit the
problem files or silently patch global `torch.nn.functional` outside the
isolated adapter worker.

If admitted, these tasks should be labelled `supported_with_reference_adapter`
and record adapter source/hash, primitive ops, precision, and tolerance. They
must remain distinguishable from an unmodified `torch_musa_eager` reference.

## L3/P32: fused fast-path workaround confirmed on official input

The failure comes from the inference-optimized `aten::_transformer_encoder_layer_fwd`.
Torch 2.2 on this host has no public `torch.backends.mha` fast-path switch. On
the official P32 input, setting each layer's `activation_relu_or_gelu` predicate
to false (the actual activation remains ReLU) and marking only its nested
MultiheadAttention module as training disables the two fused inference paths.
The MHA dropout is exactly zero; the enclosing Transformer layer and model
remain in eval mode. The unmodified official model then ran on MUSA, returned
finite `musa:0` output of shape `[10, 1000]`, and agreed with CPU official output
at max absolute error `1.959502696990967e-06` (allclose at 1e-2). The dispatcher
observer detected no CPU work in that slow-path call.

This is strong evidence that the missing fused operator is not itself required
to implement P32 semantics. It is still an internal PyTorch 2.2 fast-path
predicate, so an adapter must version-pin the behavior, verify dropout is zero,
assert the model stays eval, and test against the CPU official reference. It must
not mutate the checked-in source. If a future Torch-MUSA version adds a public
fast-path control or fused MUSA kernel, prefer that route.

## Disposition recommendation

Do **not** immediately remove these nine tasks. Keep the original audit state as
`unsupported_native_reference`. Add a separate adapter feasibility track:

1. Verify the Mish decomposition on edge values and all eight full official MUSA
   inputs; capture dtype/device/fallback/operator traces.
2. Re-run L3/P32 with the versioned slow-path adapter and save the full report.
3. Review adapter ownership, source hash, tolerance, and reproducibility.
4. Only then decide whether reference-adapted tasks enter the benchmark's active
   denominator. Never merge native support and adapter support into one count.

The probe output is preserved at `../results/musa_unsupported_operator_probes.log`.
It is diagnostic evidence only, not an audit pass and not a candidate result.
