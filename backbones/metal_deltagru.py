"""Fused Metal kernels for the DeltaGRU recurrence on Apple GPUs; the counterpart of ``backbones/triton_deltagru.py``.

The eager cell adds ``W * delta`` to its accumulators at every step. Those increments telescope: the accumulators
always equal the initial offset plus ``W`` times the input, and the state, that were last let through by the
threshold. The kernels therefore run a GRU on the *held* input and the *held* state, which are replaced only where
the change reaches the threshold, and the reverse pass sends a held value's gradient to the step that wrote it. This
is the same function without the rounding error the eager accumulators collect over a long sequence.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch.autograd.function import once_differentiable

from backbones.metal_gru import can_use_metal_rnn, compiled, dispatch, reverse, spans
from quant.modules.ops import Add, Mul

# Without KEEP only `out` covers the sequence; the held values `xs`, `hs` of every step serve the reverse kernel alone.
SOURCE = """
// A change passes unless it is below the threshold, so NaN passes, as in the eager comparison.
inline bool passes(float v, float held, float threshold) { return !(abs(v - held) < threshold); }
kernel void deltagru_forward(device float* out, device float* xs, device float* hs, device int* zeros,
    device float* xp, device float* h0, device float* hp, device const float* x, device const float* wx,
    device const float* wh, device const float* base, constant long& base_stride, constant long* span,
    constant float2& threshold, uint b [[threadgroup_position_in_grid]], uint k [[thread_position_in_threadgroup]]) {
  threadgroup float xh[I]; threadgroup float hh[H];
  const uint start = uint(span[0]), stop = uint(span[1]), T = uint(span[2]);
  x += (ulong(b)*T + start)*I; out += (ulong(b)*T + start)*H; xp += b*I; h0 += b*H; hp += b*H;
  if (KEEP) { xs += (ulong(b)*T + start)*I; hs += (ulong(b)*T + start)*H; }
  float xk = 0, hk = 0, h = 0; float4 c = 0; int2 zero = 0;
  if (FEATURE) xk = xp[k];
  if (UNIT) { hk = hp[k]; h = h0[k]; c = offsets(k, base + b*uint(base_stride)); }
  for (uint t = start; t < stop; t++, x += I, out += H) {
    SYNC;
    if (FEATURE) {
      const float v = x[k];
      const bool pass = passes(v, xk, threshold.x);
      zero.x += !pass || v == xk;
      if (pass) xk = isinf(xk) ? NAN : v;       // the eager accumulators hold an infinity that no change can remove
      xh[k] = xk;
      if (KEEP) { xs[k] = xk; xs += I; }
    }
    if (UNIT) {
      const bool pass = passes(h, hk, threshold.y);
      zero.y += !pass || h == hk;
      if (pass) hk = h;
      hh[k] = hk;
      if (KEEP) { hs[k] = hk; hs += H; }
    }
    SYNC;
    if (UNIT) {
      float hn;
      const float3 q = gates(k, xh, hh, wx, wh, c, hn);
      h = (1.0f - q.y)*q.z + q.y*h;
      out[k] = h;
    }
  }
  if (FEATURE) xp[k] = xk;
  if (UNIT) { hp[k] = hk; h0[k] = h; }
  const uint w = 2*(b*max(H, I) + k);
  zeros[w] += zero.x; zeros[w + 1] += zero.y;
}
kernel void deltagru_backward(device float* gx, device float* gxp, device float* gh, device float* ghp,
    device float* gw, device const float* g, device const float* out, device const float* xs, device const float* hs,
    device const float* x, device const float* xp0, device const float* h0, device const float* hp0,
    device const float* wx, device const float* wh, device const float* base, constant long& base_stride,
    constant long* span, constant float2& threshold,
    uint b [[threadgroup_position_in_grid]], uint k [[thread_position_in_threadgroup]]) {
  threadgroup float xh[I]; threadgroup float hh[H]; threadgroup float4 e[H];
  const uint start = uint(span[0]), stop = uint(span[1]), T = uint(span[2]);
  x += ulong(b)*T*I; xs += ulong(b)*T*I; out += ulong(b)*T*H; hs += ulong(b)*T*H; g += ulong(b)*T*H;
  xp0 += b*I; h0 += b*H; hp0 += b*H; gh += b*H; ghp += b*H;
  if (NEED_X) { gx += ulong(b)*T*I; gxp += b*I; }
  gw += ulong(b)*GW_STRIDE;
  float a = 0, ax = 0, ah = 0; float4 c = 0;                             // cotangents of state, held input, held state
  if (NEED_X && FEATURE) ax = gxp[k];
  if (UNIT) { c = offsets(k, base + b*uint(base_stride)); a = gh[k]; ah = ghp[k]; }
  ROWS
  for (uint t = stop; t-- > start;) {
    SYNC; if (FEATURE) xh[k] = xs[t*I + k]; if (UNIT) hh[k] = hs[t*H + k]; SYNC;
    float hk = 0;
    if (UNIT) {
      hk = t > 0 ? out[(t - 1)*H + k] : h0[k];
      a += g[t*H + k];
      float hn;
      const float3 q = gates(k, xh, hh, wx, wh, c, hn);
      const float4 ek = pull(a, hk, q, hn);
      e[k] = ek; a *= q.y;
      ADD_ROWS(ek, xh, hh)
    }
    SYNC;
    if (UNIT) {
      ah += back_h(k, wh, e);
      if (passes(hk, t > 0 ? hs[(t - 1)*H + k] : hp0[k], threshold.y)) { a += ah; ah = 0; }
    }
    if (NEED_X && FEATURE) {
      ax += back_x(k, wx, e);
      const bool pass = passes(x[t*I + k], t > 0 ? xs[(t - 1)*I + k] : xp0[k], threshold.x);
      gx[t*I + k] = pass ? ax : 0.0f;
      if (pass) ax = 0;
    }
  }
  if (NEED_X && FEATURE) gxp[k] = ax;
  if (UNIT) { gh[k] = a; ghp[k] = ah; STORE_ROWS }
}
"""


class _MetalDeltaGRU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, xp0, h0, hp0, base, wx, wh, th_x, th_h, keep):
        batch, steps, inputs = x.shape
        hidden = h0.shape[-1]
        out = x.new_empty((batch, steps, hidden))
        xs, hs = (torch.empty_like(x), torch.empty_like(out)) if keep else (x.new_empty(1), x.new_empty(1))
        zeros = x.new_zeros((batch, max(inputs, hidden), 2), dtype=torch.int32)
        states = xp0.clone(), h0.clone(), hp0.clone()                    # handed from each dispatch to the next
        ctx.constants = base.shape[-1] if base.ndim == 2 else 0, (th_x, th_h)
        kernel = compiled(SOURCE, inputs, hidden, keep=keep).deltagru_forward
        for span in spans(batch, steps, inputs, hidden):
            dispatch(kernel, batch, inputs, hidden, out, xs, hs, zeros, *states, x, wx, wh, base,
                     ctx.constants[0], span, ctx.constants[1])
        if keep:
            ctx.save_for_backward(out, xs, hs, x, xp0, h0, hp0, wx, wh, base)
        ctx.mark_non_differentiable(zeros)
        return out, zeros

    @staticmethod
    @once_differentiable
    def backward(ctx, g, _):
        saved = ctx.saved_tensors
        xs, hs, x, xp0, h0, base = *saved[1:6], saved[9]
        batch, inputs, hidden = x.shape[0], x.shape[2], h0.shape[-1]
        need_x, g = ctx.needs_input_grad[0] or ctx.needs_input_grad[1], g.contiguous()
        gx, gxp = (torch.empty_like(x), torch.zeros_like(xp0)) if need_x else (x.new_empty(1), x.new_empty(1))
        gh, ghp = torch.zeros_like(h0), torch.zeros_like(h0)             # like gxp, handed on between the dispatches

        def run(weights, gw, span):
            dispatch(compiled(SOURCE, inputs, hidden, need_x, weights).deltagru_backward, batch, inputs, hidden,
                     gx, gxp, gh, ghp, gw, g, *saved, ctx.constants[0], span, ctx.constants[1])
        gwx, gwh, gb = reverse(run, lambda start, stop: (hs[:, start:stop], xs[:, start:stop]), x, hidden,
                               any(ctx.needs_input_grad[4:7]))
        if gb is not None and base.ndim == 1:
            gb = gb.sum(0)
        return (*((gx, gxp) if need_x else (None, None)), gh, ghp, gb, gwx, gwh, None, None, None)


def can_use_metal_deltagru(input: torch.Tensor, hidden_size: int, th_x: float, th_h: float,
                           *weights: Optional[torch.Tensor]) -> bool:
    return can_use_metal_rnn(input, hidden_size, *weights) and not (math.isnan(th_x) or math.isnan(th_h))


def metal_deltagru(input: torch.Tensor, x_p0: Optional[torch.Tensor], h0: Optional[torch.Tensor],
                   h_p0: Optional[torch.Tensor], dm_nh0: Optional[torch.Tensor], dm0: Optional[torch.Tensor],
                   weight_x: torch.Tensor, weight_h: torch.Tensor, stats: Optional[torch.Tensor],
                   th_x: float, th_h: float, collect_stats: bool = False,
                   offset: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Run the recurrence on a ``(batch, time, input)`` tensor; the arguments follow ``triton_deltagru``.

    ``x_p0`` = ``None`` starts from zero states, in which case ``offset`` (reset, update, input and hidden part of the
    candidate, ``4 * hidden``) stands for the accumulators' initial value, i.e. the biases of a cell that has them.
    With ``collect_stats`` the two entries of ``stats`` receive the number of zero input and state deltas.
    """
    batch, hidden = input.shape[0], weight_h.shape[1]
    if x_p0 is None:
        x_p0 = input.new_zeros((batch, input.shape[2]))
        h0 = h_p0 = input.new_zeros((batch, hidden))
        base = input.new_zeros(4 * hidden) if offset is None else offset.contiguous()
    else:
        # What the accumulators hold beyond the weights times the held values they start from.
        held_x, held_h = x_p0 @ weight_x.t(), h_p0 @ weight_h.t()
        base = torch.cat((dm0[:, :2 * hidden] - held_x[:, :2 * hidden] - held_h[:, :2 * hidden],
                          dm0[:, 2 * hidden:] - held_x[:, 2 * hidden:], dm_nh0 - held_h[:, 2 * hidden:]), dim=1)
        x_p0, h0, h_p0 = x_p0.contiguous(), h0.contiguous(), h_p0.contiguous()
    tensors = input.contiguous(), x_p0, h0, h_p0, base, weight_x, weight_h
    keep = torch.is_grad_enabled() and any(t.requires_grad for t in tensors)
    out, zeros = _MetalDeltaGRU.apply(*tensors, float(th_x), float(th_h), keep)
    if collect_stats:
        stats[:2] = zeros.sum((0, 1))
    return out


def _states(layer, input: torch.Tensor, states):
    """The states of a one-layer cell in kernel order, Nones when any is missing (the eager cells then start from
    zero, whatever else was passed), or ``False`` when they do not fit the input."""
    if any(state is None for state in states):
        return (None,) * 5
    batch, hidden = input.shape[0], layer.hidden_size
    widths = (layer.x_p_length, hidden, hidden, hidden, 3 * hidden)
    if not all(isinstance(s, torch.Tensor) and s.shape == (1, batch, w) and s.device == input.device
               and s.dtype == input.dtype for s, w in zip(states, widths)):
        return False
    x_p0, h0, h_p0, dm_nh0, dm0 = (s[0] for s in states)
    return x_p0[:, :input.shape[2]], h0, h_p0, dm_nh0, dm0


def metal_layer_forward(layer, input, *states, fallback):
    """``DeltaGRULayer.forward`` of ``tres_deltagru`` (separate linear layers) and of ``deltagru`` (an ``nn.GRU``
    subclass with biases); ``fallback`` is the original bound method. Quantisation-aware training replaces the linear
    layers or the arithmetic modules, and such a cell stays eager because fusing it would move its rounding points."""
    states = states + (None,) * (5 - len(states))
    offset, hidden = None, layer.hidden_size
    if isinstance(layer, torch.nn.GRU):
        weight_x, weight_h = layer.weight_ih_l0, layer.weight_hh_l0
        plain = layer.batch_first and layer.bias
    else:
        weight_x, weight_h = getattr(layer.x2h, "weight", None), getattr(layer.h2h, "weight", None)
        plain = (type(layer.x2h) is torch.nn.Linear and type(layer.h2h) is torch.nn.Linear
                 and layer.x2h.bias is None and layer.h2h.bias is None and type(layer.add) is Add
                 and type(layer.mul) is Mul and type(layer.sigmoid) is torch.nn.Sigmoid
                 and type(layer.tanh) is torch.nn.Tanh)
    if (not plain or layer.num_layers != 1
            or not can_use_metal_deltagru(input, hidden, layer.th_x, layer.th_h, weight_x, weight_h)
            or input.shape[2] != layer.input_size):
        return fallback(input, *states)
    given = _states(layer, input, states)
    if given is False:
        return fallback(input, *states)
    if isinstance(layer, torch.nn.GRU):
        ih, hh = layer.bias_ih_l0, layer.bias_hh_l0
        offset = torch.cat((ih[:2 * hidden] + hh[:2 * hidden], ih[2 * hidden:], hh[2 * hidden:]))
    collect = bool(layer.debug)
    stats = torch.zeros(2, dtype=torch.int64, device=input.device) if collect else None
    out = metal_deltagru(input, *given, weight_x, weight_h, stats, layer.th_x, layer.th_h, collect, offset)
    if collect:                                      # the eager counters use the input's dtype
        layer.statistics["num_dx_zeros"] += stats[0].to(input.dtype)
        layer.statistics["num_dh_zeros"] += stats[1].to(input.dtype)
        layer.statistics["num_dx_numel"] += input.numel()
        layer.statistics["num_dh_numel"] += out.numel()
    return out
