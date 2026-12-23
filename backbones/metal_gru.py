"""Fused Metal kernels for the GRU recurrence on Apple GPUs.

PyTorch has a native Metal LSTM but no GRU: on MPS an ``nn.GRU`` runs as several operations per time step, which is
slower than the CPU for the small networks used here. These kernels run the whole recurrence, and its reverse pass, in
one dispatch each: one threadgroup per sequence, one thread per hidden unit. Weight gradients are accumulated inside
the reverse kernel, so no long matrix product follows (Apple's product of a 3200-sample batch with a layer of width 3
or 4 never returns, see ``opendpd/runtime/device_adapters.py``).

:func:`metal_gru_forward` stands in for ``nn.GRU.forward`` on one module and hands every configuration that
:func:`can_use_metal_rnn` refuses back to PyTorch. ``OPENDPD_DISABLE_METAL_RNN=1`` turns the kernels off.
"""

from __future__ import annotations

import functools
import os
from typing import Optional, Tuple

import torch
from torch.autograd.function import once_differentiable

MAX_INPUT, MAX_HIDDEN = 64, 256       # one thread per unit; Apple GPUs allow 1024 threads and 32 KB per threadgroup
MAX_GRADIENT_FLOATS = 1 << 26         # weight gradients are kept per sequence until they are summed: 256 MB
MAX_STEPS = 1 << 18                   # one dispatch holds the GPU until it ends; longer sequences carry their state over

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
    for (uint r = 0; r < 3; r++) for (uint j = 0; j < I; j++) g[(r*H + k)*I + j] = x[j][r];
    g += 3*H*I;
    for (uint r = 0; r < 3; r++) for (uint j = 0; j < H; j++) g[(r*H + k)*H + j] = h[j][r];
    g += 3*H*H;
    for (uint r = 0; r < 4; r++) g[r*H + k] = base[r];
  }
};
"""

SOURCE = """
kernel void gru_forward(device float* out, device const float* x, device const float* h0, device const float* wx,
    device const float* wh, device const float* base, constant long& steps,
    uint b [[threadgroup_position_in_grid]], uint k [[thread_position_in_threadgroup]]) {
  threadgroup float h[H];
  const uint T = uint(steps);
  x += ulong(b)*T*I; out += ulong(b)*T*H;
  float4 c = 0; float hk = 0;
  if (UNIT) { c = offsets(k, base); hk = h0[b*H + k]; }
  for (uint t = 0; t < T; t++, x += I, out += H) {
    SYNC; if (UNIT) h[k] = hk; SYNC;
    if (UNIT) {
      float hn;
      const float3 q = gates(k, x, h, wx, wh, c, hn);
      hk = (1.0f - q.y)*q.z + q.y*hk;
      out[k] = hk;
    }
  }
}
kernel void gru_backward(device float* gx, device float* gh0, device float* gw, device const float* g,
    device const float* out, device const float* x, device const float* h0, device const float* wx,
    device const float* wh, device const float* base, constant long& steps,
    uint b [[threadgroup_position_in_grid]], uint k [[thread_position_in_threadgroup]]) {
  threadgroup float h[H]; threadgroup float4 e[H];
  const uint T = uint(steps);
  x += ulong(b)*T*I; out += ulong(b)*T*H; g += ulong(b)*T*H; h0 += b*H;
  if (NEED_X) gx += ulong(b)*T*I;
  float4 c = 0; float a = 0;                                             // a: cotangent of the state
  if (UNIT) c = offsets(k, base);
  Rows rows;
  for (uint t = T; t-- > 0;) {
    device const float* xt = x + t*I;
    float hk = 0;
    if (UNIT) { hk = t > 0 ? out[(t - 1)*H + k] : h0[k]; a += g[t*H + k]; }
    SYNC; if (UNIT) h[k] = hk; SYNC;
    if (UNIT) {
      float hn;
      const float3 q = gates(k, xt, h, wx, wh, c, hn);
      const float4 ek = pull(a, hk, q, hn);
      e[k] = ek; a *= q.y;
      if (NEED_W) rows.add(ek, xt, h);
    }
    SYNC;
    if (UNIT) a += back_h(k, wh, e);
    if (NEED_X && FEATURE) gx[t*I + k] = back_x(k, wx, e);
  }
  if (UNIT) { gh0[b*H + k] = a; if (NEED_W) rows.store(k, gw + ulong(b)*(3*H*(I + H) + 4*H)); }
}
"""


@functools.lru_cache(maxsize=None)
def compiled(source: str, input_size: int, hidden_size: int, need_x: bool = False, need_w: bool = False):
    """The kernels of ``source`` for one layer size; ``need_*`` leave out the gradients nobody asked for."""
    head = (f"#define I {input_size}u\n#define H {hidden_size}u\n"
            f"#define NEED_X {str(need_x).lower()}\n#define NEED_W {str(need_w).lower()}\n")
    return torch.mps.compile_shader(head + PRELUDE + source)


def dispatch(kernel, batch_size: int, input_size: int, hidden_size: int, *args) -> None:
    width = max(input_size, hidden_size)
    kernel(*args, threads=(batch_size * width,), group_size=(width,))


def split_gradient(per_sequence: torch.Tensor, input_size: int, hidden_size: int) -> Tuple[torch.Tensor, ...]:
    """Sum the per-sequence gradients of a reverse kernel: (weight_ih, weight_hh, offsets)."""
    wx, wh, base = per_sequence.sum(0).split((3 * hidden_size * input_size, 3 * hidden_size ** 2, 4 * hidden_size))
    return wx.view(-1, input_size), wh.view(-1, hidden_size), base


def gradient_floats(input_size: int, hidden_size: int) -> int:
    return 3 * hidden_size * (input_size + hidden_size) + 4 * hidden_size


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
        and input.shape[0] * gradient_floats(input.shape[2], hidden_size) <= MAX_GRADIENT_FLOATS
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
        dispatch(compiled(SOURCE, inputs, hidden).gru_forward, batch, inputs, hidden, out, x, h0, wx, wh, base, steps)
        ctx.save_for_backward(x, h0, wx, wh, base, out)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        x, h0, wx, wh, base, out = ctx.saved_tensors
        batch, steps, inputs = x.shape
        hidden = h0.shape[-1]
        need_x, need_w = ctx.needs_input_grad[0], any(ctx.needs_input_grad[2:])
        gx = torch.empty_like(x) if need_x else x.new_empty(1)
        gh0 = torch.empty_like(h0)
        gw = x.new_empty((batch, gradient_floats(inputs, hidden)) if need_w else 1)
        dispatch(compiled(SOURCE, inputs, hidden, need_x, need_w).gru_backward, batch, inputs, hidden,
                 gx, gh0, gw, g.contiguous(), out, x, h0, wx, wh, base, steps)
        gwx = gwh = gbx = gbh = None
        if need_w:
            gwx, gwh, gb = split_gradient(gw, inputs, hidden)
            if ctx.needs_input_grad[4] or ctx.needs_input_grad[5]:
                gbx, gbh = gb[:3 * hidden], torch.cat((gb[:2 * hidden], gb[3 * hidden:]))
        return gx if need_x else None, gh0, gwx, gwh, gbx, gbh


def metal_gru_forward(module: torch.nn.GRU, input, hx=None, *, fallback):
    """``nn.GRU.forward`` with the fused kernels; ``fallback`` is the original bound method."""
    layers, hidden = module.num_layers, module.hidden_size
    weights = module._flat_weights
    if (not module.batch_first or module.bidirectional or (module.dropout and module.training and layers > 1)
            or not can_use_metal_rnn(input, hidden, *weights)
            or input.shape[2] != module.input_size
            or not (hx is None or (hx.shape == (layers, input.shape[0], hidden) and hx.dtype == input.dtype
                                   and hx.device == input.device))):
        return fallback(input, hx)
    out, last = input, []
    per_layer = 4 if module.bias else 2
    for layer in range(layers):
        wx, wh, bx, bh = (*weights[layer * per_layer:(layer + 1) * per_layer], None, None)[:4]
        state = input.new_zeros((input.shape[0], hidden)) if hx is None else hx[layer].contiguous()
        parts = []
        for x in out.split(MAX_STEPS, dim=1):
            parts.append(_MetalGRU.apply(x.contiguous(), state, wx, wh, bx, bh))
            state = parts[-1][:, -1].contiguous()
        out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        last.append(state)
    return out, torch.stack(last)
