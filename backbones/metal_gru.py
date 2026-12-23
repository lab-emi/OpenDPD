"""Fused Metal kernels for the GRU recurrence on Apple GPUs.

PyTorch has a native Metal LSTM but no GRU: on MPS an ``nn.GRU`` runs as several operations per time step, which is
slower than the CPU for the small networks used here. These kernels run the recurrence, and its reverse pass, with one
threadgroup per sequence and one thread per hidden unit. Up to ``REGISTER_HIDDEN`` units the reverse kernel accumulates
the weight gradients itself, so no long matrix product follows (Apple's product of a 3200-sample batch with a layer of
width 3 or 4 never returns, see ``opendpd/runtime/device_adapters.py``). A wider layer would spill those sums from the
registers and spend 85 % of its time on them, so its kernel stores what one matrix product needs.

A dispatch holds the GPU until it ends, so :func:`span_steps` limits its work: a frame of a usual size takes one, a long
or wide sequence several, which read and write the same buffers and hand the state on.

:func:`metal_gru_forward` stands in for ``nn.GRU.forward`` on one module and hands every configuration that
:func:`can_use_metal_rnn` refuses back to PyTorch. ``OPENDPD_DISABLE_METAL_RNN=1`` turns the kernels off.
"""

from __future__ import annotations

import functools
import os
from typing import Optional

import torch
from torch.autograd.function import once_differentiable

MAX_INPUT, MAX_HIDDEN = 64, 256       # one thread per unit; Apple GPUs allow 1024 threads and 32 KB per threadgroup
REGISTER_HIDDEN = 32
MAX_GRADIENT_FLOATS = 1 << 26         # working memory for the weight gradients: 256 MB
MAX_DISPATCH_US = 50_000              # by the estimate of step_us for an M6; an M1 is taken to be four times slower

PRELUDE = """
#include <metal_stdlib>
using namespace metal;
#define SYNC threadgroup_barrier(mem_flags::mem_threadgroup)
#define UNIT (H >= I || k < H)
#define FEATURE (k < I)
inline float sigmoid(float v) { return 1.0f / (1.0f + exp(-v)); }
// Reset gate, update gate and candidate of unit k; the candidate is tanh(c + r * d) and d is returned in `hn`.
template <typename X, typename S>
inline float3 gates(uint k, X x, S h, device const float* wx, device const float* wh, float4 base, thread float& hn) {
  float4 s = base;
  for (uint j = 0; j < I; j++) s.xyz += float3(wx[k*I + j], wx[(H + k)*I + j], wx[(2*H + k)*I + j]) * x[j];
  for (uint j = 0; j < H; j++) s.xyw += float3(wh[k*H + j], wh[(H + k)*H + j], wh[(2*H + k)*H + j]) * h[j];
  hn = s.w;
  const float r = sigmoid(s.x);
  return float3(r, sigmoid(s.y), tanh(s.z + r*s.w));
}
// Cotangents of the four sums above (r, z, input part of n, hidden part of n) from the cotangent g of the new state.
inline float4 pull(float g, float h, float3 q, float hn) {
  const float n = g*(1.0f - q.y)*(1.0f - q.z*q.z);
  return float4(n*hn*q.x*(1.0f - q.x), g*(h - q.z)*q.y*(1.0f - q.y), n, n*q.x);
}
inline float4 offsets(uint k, device const float* b) { return float4(b[k], b[H + k], b[2*H + k], b[3*H + k]); }
inline float back_h(uint k, device const float* wh, threadgroup const float4* e) {
  float a = 0;
  for (uint j = 0; j < H; j++) a += dot(float3(wh[j*H + k], wh[(H + j)*H + k], wh[(2*H + j)*H + k]), e[j].xyw);
  return a;
}
inline float back_x(uint k, device const float* wx, threadgroup const float4* e) {
  float a = 0;
  for (uint j = 0; j < H; j++) a += dot(float3(wx[j*I + k], wx[(H + j)*I + k], wx[(2*H + j)*I + k]), e[j].xyz);
  return a;
}
// Per-sequence gradients of the three gate rows of unit k, laid out as weight_ih, weight_hh, offsets.
struct Rows {
  float3 x[I]; float3 h[H]; float4 base;
  Rows() { for (uint j = 0; j < I; j++) x[j] = 0; for (uint j = 0; j < H; j++) h[j] = 0; base = 0; }
  template <typename X> void add(float4 e, X xt, threadgroup const float* ht) {
    for (uint j = 0; j < I; j++) x[j] += e.xyz*xt[j];
    for (uint j = 0; j < H; j++) h[j] += e.xyw*ht[j];
    base += e;
  }
  void store(uint k, device float* g) {
    for (uint r = 0; r < 3; r++) for (uint j = 0; j < I; j++) g[(r*H + k)*I + j] += x[j][r];
    g += 3*H*I;
    for (uint r = 0; r < 3; r++) for (uint j = 0; j < H; j++) g[(r*H + k)*H + j] += h[j][r];
    g += 3*H*H;
    for (uint r = 0; r < 4; r++) g[r*H + k] += base[r];
  }
};
"""

# ``span`` is (first step, end, steps of the whole sequence); every buffer but a stored ``gw`` covers the whole sequence.
SOURCE = """
kernel void gru_forward(device float* out, device const float* x, device const float* h0, device const float* wx,
    device const float* wh, device const float* base, constant long* span,
    uint b [[threadgroup_position_in_grid]], uint k [[thread_position_in_threadgroup]]) {
  threadgroup float h[H];
  const uint start = uint(span[0]), stop = uint(span[1]), T = uint(span[2]);
  x += (ulong(b)*T + start)*I; out += (ulong(b)*T + start)*H;
  float4 c = 0; float hk = 0;
  if (UNIT) { c = offsets(k, base); hk = start > 0 ? *(out - H + k) : h0[b*H + k]; }
  for (uint t = start; t < stop; t++, x += I, out += H) {
    SYNC; if (UNIT) h[k] = hk; SYNC;
    if (UNIT) {
      float hn;
      const float3 q = gates(k, x, h, wx, wh, c, hn);
      hk = (1.0f - q.y)*q.z + q.y*hk;
      out[k] = hk;
    }
  }
}
kernel void gru_backward(device float* gx, device float* gh, device float* gw, device const float* g,
    device const float* out, device const float* x, device const float* h0, device const float* wx,
    device const float* wh, device const float* base, constant long* span,
    uint b [[threadgroup_position_in_grid]], uint k [[thread_position_in_threadgroup]]) {
  threadgroup float h[H]; threadgroup float4 e[H];
  const uint start = uint(span[0]), stop = uint(span[1]), T = uint(span[2]);
  x += ulong(b)*T*I; out += ulong(b)*T*H; g += ulong(b)*T*H; h0 += b*H;
  if (NEED_X) gx += ulong(b)*T*I;
  gw += ulong(b)*GW_STRIDE;
  float4 c = 0; float a = 0;                                             // a: cotangent of the state
  if (UNIT) { c = offsets(k, base); a = gh[b*H + k]; }
  ROWS
  for (uint t = stop; t-- > start;) {
    device const float* xt = x + t*I;
    float hk = 0;
    if (UNIT) { hk = t > 0 ? out[(t - 1)*H + k] : h0[k]; a += g[t*H + k]; }
    SYNC; if (UNIT) h[k] = hk; SYNC;
    if (UNIT) {
      float hn;
      const float3 q = gates(k, xt, h, wx, wh, c, hn);
      const float4 ek = pull(a, hk, q, hn);
      e[k] = ek; a *= q.y;
      ADD_ROWS(ek, xt, h)
    }
    SYNC;
    if (UNIT) a += back_h(k, wh, e);
    if (NEED_X && FEATURE) gx[t*I + k] = back_x(k, wx, e);
  }
  if (UNIT) { gh[b*H + k] = a; STORE_ROWS }
}
"""
# The weight gradients of a reverse kernel: none, summed in registers, or stored as (batch, time, 4 * hidden) cotangents.
WEIGHTS = {
    "none": """
#define GW_STRIDE 0
#define ROWS
#define ADD_ROWS(e, x, h)
#define STORE_ROWS
""",
    "summed": """
#define GW_STRIDE (3*H*(I + H) + 4*H)
#define ROWS Rows rows;
#define ADD_ROWS(e, x, h) rows.add(e, x, h);
#define STORE_ROWS rows.store(k, gw);
""",
    "stored": """
#define GW_STRIDE ((stop - start)*4*H)
#define ROWS
#define ADD_ROWS(e, x, h) for (uint r = 0; r < 4; r++) gw[((t - start)*4 + r)*H + k] = e[r];
#define STORE_ROWS
"""}


@functools.lru_cache(maxsize=None)
def compiled(source: str, input_size: int, hidden_size: int, need_x: bool = False, weights: str = "none", keep: bool = False):
    """The kernels of ``source`` for one layer size; ``need_x`` and ``weights`` leave out gradients nobody asked for,
    ``keep`` is whether the forward kernel stores what only the reverse one reads."""
    head = (f"#define I {input_size}u\n#define H {hidden_size}u\n"
            f"#define NEED_X {str(need_x).lower()}\n#define KEEP {str(keep).lower()}\n")
    return torch.mps.compile_shader(head + PRELUDE + WEIGHTS[weights] + source)


def dispatch(kernel, batch_size: int, input_size: int, hidden_size: int, *args) -> None:
    width = max(input_size, hidden_size)
    kernel(*args, threads=(batch_size * width,), group_size=(width,))


def gradient_floats(input_size: int, hidden_size: int) -> int:
    return 3 * hidden_size * (input_size + hidden_size) + 4 * hidden_size


def step_us(batch_size: int, input_size: int, hidden_size: int, backward: bool) -> float:
    """Upper estimate of the microseconds an M6 needs for one time step of all sequences, fitted to measurements. It
    runs about ten sequences side by side, so a single one costs nearly as much as ten."""
    forward = (0.5 + 0.012 * (input_size + hidden_size)
               + (batch_size + 10) * (0.0015 + 1.6e-5 * hidden_size * (hidden_size + 2 * input_size)))
    return 4 * forward if backward else 1.5 * forward


def span_steps(batch_size: int, input_size: int, hidden_size: int, backward: bool, cost: float = 1) -> int:
    """How many time steps one dispatch may take; 0 if a single one is too much work or needs too much memory. ``cost`` is
    that of a step relative to a GRU."""
    steps = int(MAX_DISPATCH_US / (cost * step_us(batch_size, input_size, hidden_size, backward)))
    if not backward:
        return steps
    if hidden_size > REGISTER_HIDDEN:                                    # cotangents, and the factors they multiply
        return min(steps, MAX_GRADIENT_FLOATS // (batch_size * (5 * hidden_size + input_size)))
    return steps if batch_size * gradient_floats(input_size, hidden_size) <= MAX_GRADIENT_FLOATS else 0


def spans(batch_size: int, steps: int, input_size: int, hidden_size: int, backward: bool = False, cost: float = 1):
    """The ``span`` of every dispatch, last one first when ``backward``. Each of several is committed on its own: macOS
    aborts a command buffer that runs too long, and PyTorch would collect many dispatches in one."""
    size = span_steps(batch_size, input_size, hidden_size, backward, cost)
    starts = range(0, steps, size)
    for start in reversed(starts) if backward else starts:
        yield start, min(start + size, steps), steps
        if len(starts) > 1:
            torch.mps.event.Event().record()


def reverse(run, history, x: torch.Tensor, hidden_size: int, need_w: bool):
    """Call ``run(weights, gw, span)`` for every span from the last to the first. Returns the gradients of weight_ih and
    weight_hh and, per sequence, of the offsets. ``history(start, stop)`` are the (batch, time, .) state and input that
    the weights multiplied, which stored cotangents need."""
    batch, steps, inputs = x.shape
    weights = "none" if not need_w else "stored" if hidden_size > REGISTER_HIDDEN else "summed"
    gw = x.new_zeros((batch, gradient_floats(inputs, hidden_size)) if weights == "summed" else 1)
    products = offsets = 0
    for span in spans(batch, steps, inputs, hidden_size, backward=True):
        if weights != "stored":
            run(weights, gw, span)
            continue
        stored = x.new_empty((batch, span[1] - span[0], 4 * hidden_size))
        run(weights, stored, span)
        products = products + stored.flatten(0, 1).t() @ torch.cat(history(*span[:2]), dim=2).flatten(0, 1)
        offsets = offsets + stored.sum(1)
    if weights == "stored":
        gwh, gwx = products.split((hidden_size, inputs), dim=1)
        return gwx[:3 * hidden_size], torch.cat((gwh[:2 * hidden_size], gwh[3 * hidden_size:])), offsets
    if weights == "summed":
        gwx, gwh = gw[:, :-4 * hidden_size].sum(0).split((3 * hidden_size * inputs, 3 * hidden_size ** 2))
        return gwx.view(-1, inputs), gwh.view(-1, hidden_size), gw[:, -4 * hidden_size:]
    return None, None, None


def can_use_metal_rnn(input: torch.Tensor, hidden_size: int, *weights: Optional[torch.Tensor]) -> bool:
    """Whether the fused kernels support this ``(batch, time, input)`` tensor and these weights."""
    return (
        isinstance(input, torch.Tensor)
        and input.device.type == "mps"
        and os.environ.get("OPENDPD_DISABLE_METAL_RNN", "0") != "1"
        and input.ndim == 3
        and input.shape[0] > 0
        and input.shape[1] > 0
        and input.dtype == torch.float32
        and 0 < input.shape[2] <= MAX_INPUT
        and 0 < hidden_size <= MAX_HIDDEN
        and span_steps(input.shape[0], input.shape[2], hidden_size, backward=True) > 0
        and not torch.is_autocast_enabled("mps")
        and all(w is None or (w.device == input.device and w.dtype == input.dtype and w.is_contiguous())
                for w in weights)
    )


class _MetalGRU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, h0, wx, wh, bx, bh):
        batch, steps, inputs = x.shape
        hidden = h0.shape[-1]
        base = x.new_zeros(4 * hidden) if bx is None else torch.cat((bx[:2 * hidden] + bh[:2 * hidden],
                                                                    bx[2 * hidden:], bh[2 * hidden:]))
        out = x.new_empty((batch, steps, hidden))
        kernel = compiled(SOURCE, inputs, hidden).gru_forward
        for span in spans(batch, steps, inputs, hidden):
            dispatch(kernel, batch, inputs, hidden, out, x, h0, wx, wh, base, span)
        ctx.save_for_backward(x, h0, wx, wh, base, out)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        x, h0, wx, wh, base, out = ctx.saved_tensors
        batch, _, inputs = x.shape
        hidden = h0.shape[-1]
        need_x, g = ctx.needs_input_grad[0], g.contiguous()
        gx = torch.empty_like(x) if need_x else x.new_empty(1)
        gh = torch.zeros_like(h0)                                        # handed from each dispatch to the one before it

        def run(weights, gw, span):
            dispatch(compiled(SOURCE, inputs, hidden, need_x, weights).gru_backward, batch, inputs, hidden,
                     gx, gh, gw, g, out, x, h0, wx, wh, base, span)

        def history(start, stop):
            before = out[:, start - 1:start] if start else h0[:, None]
            return torch.cat((before, out[:, start:stop - 1]), dim=1), x[:, start:stop]
        gwx, gwh, gb = reverse(run, history, x, hidden, any(ctx.needs_input_grad[2:]))
        gbx = gbh = None
        if ctx.needs_input_grad[4] or ctx.needs_input_grad[5]:
            gb = gb.sum(0)
            gbx, gbh = gb[:3 * hidden], torch.cat((gb[:2 * hidden], gb[3 * hidden:]))
        return gx if need_x else None, gh, gwx, gwh, gbx, gbh


def metal_gru_forward(module: torch.nn.GRU, input, hx=None, *, fallback):
    """``nn.GRU.forward`` with the fused kernels; ``fallback`` is the original bound method."""
    layers, hidden = module.num_layers, module.hidden_size
    module._update_flat_weights()                                        # as nn.GRU.forward does: a parameter may be swapped
    weights = module._flat_weights
    if (not module.batch_first or module.bidirectional or (module.dropout and module.training and layers > 1)
            or not can_use_metal_rnn(input, hidden, *weights)
            or (layers > 1 and not span_steps(input.shape[0], hidden, hidden, backward=True))
            or input.shape[2] != module.input_size
            or not (hx is None or (hx.shape == (layers, input.shape[0], hidden) and hx.dtype == input.dtype
                                   and hx.device == input.device))):
        return fallback(input, hx)
    out, last = input, []
    per_layer = 4 if module.bias else 2
    for layer in range(layers):
        wx, wh, bx, bh = (*weights[layer * per_layer:(layer + 1) * per_layer], None, None)[:4]
        state = input.new_zeros((input.shape[0], hidden)) if hx is None else hx[layer].contiguous()
        out = _MetalGRU.apply(out.contiguous(), state, wx, wh, bx, bh)
        last.append(out[:, -1])
    return out, torch.stack(last)
