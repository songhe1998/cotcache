from __future__ import annotations

import gc
import json
import math
import os
import sys
import time

import torch
import transformers
from torch.profiler import ProfilerActivity, profile

sys.path.insert(
    0,
    os.environ.get(
        "JLENS_REPO", "/path/to/workspace/jacobian-lens-workspace/source/anthropic-jacobian-lens"
    ),
)
import jlens  # noqa: E402
from fla.modules.l2norm import l2norm  # noqa: E402


def emit(kind: str, **values: object) -> None:
    print(json.dumps({"kind": kind, **values}, sort_keys=True), flush=True)


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


class ZeroCore(torch.autograd.Function):
    """Shape-faithful core whose VJP materializes all five zero cotangents."""

    @staticmethod
    def forward(ctx, q, k, v, g, beta):
        ctx.input_meta = tuple(
            (tuple(value.shape), value.device, value.dtype)
            for value in (q, k, v, g, beta)
        )
        return q.new_zeros(q.shape[0], q.shape[1], v.shape[2], v.shape[3])

    @staticmethod
    def backward(ctx, do):
        return tuple(
            torch.zeros(shape, device=device, dtype=dtype)
            for shape, device, dtype in ctx.input_meta
        )


model_name = os.environ.get("MODEL_NAME", "Qwen/Qwen3.6-27B")
prompt = (
    "A careful engineering experiment separates arithmetic, synchronization, "
    "memory traffic, compilation, and persistent storage costs. "
) * 100
hf = transformers.AutoModelForCausalLM.from_pretrained(
    model_name, dtype=torch.bfloat16
).cuda()
tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
model = jlens.from_hf(hf, tokenizer, compile=False)
ids = model.encode(prompt, max_length=128)

# Calibrate the branch input with the official B=8 dense-GEMM shape.  A B=1
# replay is measurably different, whereas grad/no-grad B=8 was proven bitwise
# identical in the canonical calibration job.
captured: dict[str, torch.Tensor] = {}


def capture_layer0(module, inputs, output):
    tensor = output if torch.is_tensor(output) else output[0]
    if not captured:
        captured["all"] = tensor.detach().clone()


handle = model.layers[0].register_forward_hook(capture_layer0)
with torch.no_grad():
    model_output = model.forward(ids.expand(8, -1))
torch.cuda.synchronize()
handle.remove()
hidden_all = captured["all"]
replica_equal = all(torch.equal(hidden_all[0], hidden_all[index]) for index in range(8))
hidden = hidden_all[0].detach().clone()
emit(
    "calibration",
    shape=list(hidden_all.shape),
    replicas_bitwise_identical=replica_equal,
    dtype=str(hidden.dtype),
)
del model_output, hidden_all, captured
gc.collect()
torch.cuda.empty_cache()

gdn = model.layers[1].linear_attn
original_core = gdn.chunk_gated_delta_rule


def dummy_core(q, k, v, g, beta, *args, **kwargs):
    # Green operates on normalized q/k; retain the production fused L2Norm
    # forward/backward in the measured non-recurrence envelope.
    q_norm = l2norm(q)
    k_norm = l2norm(k)
    return ZeroCore.apply(q_norm, k_norm, v, g, beta), None


def one_run(c: int, mode: str, *, return_graph: bool = False):
    gdn.chunk_gated_delta_rule = dummy_core if mode == "noncore" else original_core
    x = hidden.expand(c, -1, -1).contiguous().requires_grad_(True)
    generator = torch.Generator(device="cuda").manual_seed(20260714 + c)
    seed = torch.randn(
        c,
        hidden.shape[0],
        hidden.shape[1],
        generator=generator,
        device="cuda",
        dtype=hidden.dtype,
    ) / math.sqrt(hidden.shape[0] * hidden.shape[1])
    base_allocated = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    output, forward_s = timed(lambda: gdn(x))
    grad, backward_s = timed(
        lambda: torch.autograd.grad(output, x, grad_outputs=seed)[0]
    )
    result = {
        "C": c,
        "mode": mode,
        "forward_seconds": forward_s,
        "backward_seconds": backward_s,
        "peak_delta_gib": (
            torch.cuda.max_memory_allocated() - base_allocated
        )
        / 2**30,
        "grad_norm": grad.float().norm().item(),
    }
    if return_graph:
        result["x"] = x
        result["seed"] = seed
    del output, grad
    return result


for c in (int(value) for value in os.environ.get("C_VALUES", "8,64").split(",")):
    for mode in os.environ.get("MODES", "noncore,full_fla").split(","):
        warm = one_run(c, mode)
        del warm
        samples = [one_run(c, mode) for _ in range(3)]
        emit(
            "branch",
            C=c,
            mode=mode,
            forward_seconds=sorted(item["forward_seconds"] for item in samples)[1],
            backward_seconds=sorted(item["backward_seconds"] for item in samples)[1],
            backward_samples=[item["backward_seconds"] for item in samples],
            peak_delta_gib=max(item["peak_delta_gib"] for item in samples),
            grad_norm=samples[-1]["grad_norm"],
        )
        del samples
        gc.collect()
        torch.cuda.empty_cache()

if os.environ.get("PROFILE", "1") == "1":
    # One profiler trace at the deployment-relevant C=64.  The recurrent core
    # is replaced, so mm/conv/norm/gate/pointwise costs below are exactly the
    # envelope Green must still pay.  ZeroCoreBackward is visible/subtractable.
    c = 64
    gdn.chunk_gated_delta_rule = dummy_core
    x = hidden.expand(c, -1, -1).contiguous().requires_grad_(True)
    generator = torch.Generator(device="cuda").manual_seed(20260778)
    seed = torch.randn(
        x.shape, generator=generator, device=x.device, dtype=x.dtype
    ) / math.sqrt(x.shape[1] * x.shape[2])
    output = gdn(x)
    torch.cuda.synchronize()
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
    ) as profiler:
        torch.autograd.grad(output, x, grad_outputs=seed)
    torch.cuda.synchronize()
    print("PROFILE_TABLE_BEGIN", flush=True)
    print(
        profiler.key_averages().table(
            sort_by="self_cuda_time_total", row_limit=40
        ),
        flush=True,
    )
    print("PROFILE_TABLE_END", flush=True)
    gdn.chunk_gated_delta_rule = original_core
