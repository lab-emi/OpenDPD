"""Fused Metal kernel for applying an LSTM on Apple GPUs.

PyTorch has a native Metal LSTM, which is fast enough to train with. Without gradients this kernel is several times
faster, because it runs all time steps in one dispatch, as ``backbones/metal_gru.py`` does for a GRU.

:func:`metal_lstm_forward` stands in for ``nn.LSTM.forward`` on one module. It hands every call that needs a gradient,
and every configuration that ``can_use_metal_rnn`` refuses, back to PyTorch. ``OPENDPD_DISABLE_METAL_RNN=1`` turns the
kernel off.
"""

from __future__ import annotations

import torch
from torch.autograd import forward_ad

from backbones.metal_gru import can_use_metal_rnn, compiled, dispatch, span_steps, spans

COST = 2                              # of a time step, relative to a GRU: 1.2 to 2.2 on an M6
# The rows of the weights are the input, forget, cell and output gates. ``cell`` holds the cell state between dispatches.
SOURCE = """
kernel void lstm_forward(device float* out, device float* cell, device const float* x, device const float* h0,
    device const float* wx, device const float* wh, device const float* base, constant long* span,
    uint b [[threadgroup_position_in_grid]], uint k [[thread_position_in_threadgroup]]) {
  threadgroup float h[H];
  const uint start = uint(span[0]), stop = uint(span[1]), T = uint(span[2]);
  x += (ulong(b)*T + start)*I; out += (ulong(b)*T + start)*H; cell += b*H;
  float4 c = 0; float hk = 0, ck = 0;
  if (UNIT) { c = offsets(k, base); hk = start > 0 ? *(out - H + k) : h0[b*H + k]; ck = cell[k]; }
  for (uint t = start; t < stop; t++, x += I, out += H) {
    SYNC; if (UNIT) h[k] = hk; SYNC;
    if (UNIT) {
      float4 s = c;
      for (uint j = 0; j < I; j++) s += float4(wx[k*I + j], wx[(H + k)*I + j], wx[(2*H + k)*I + j], wx[(3*H + k)*I + j])*x[j];
      for (uint j = 0; j < H; j++) s += float4(wh[k*H + j], wh[(H + k)*H + j], wh[(2*H + k)*H + j], wh[(3*H + k)*H + j])*h[j];
      ck = sigmoid(s.y)*ck + sigmoid(s.x)*tanh(s.z);
      hk = sigmoid(s.w)*tanh(ck);
      out[k] = hk;
    }
  }
  if (UNIT) cell[k] = ck;
}
"""


def metal_lstm_forward(module: torch.nn.LSTM, input, hx=None, *, fallback):
    """``nn.LSTM.forward`` with the fused kernel; ``fallback`` is the original bound method."""
    layers, hidden = module.num_layers, module.hidden_size
    module._update_flat_weights()                                        # as nn.LSTM.forward does: a parameter may be swapped
    weights = module._flat_weights
    if (not can_use_metal_rnn(input, hidden, *weights)
            or not module.batch_first or module.bidirectional or module.proj_size
            or (module.dropout and module.training and layers > 1)
            or (layers > 1 and not span_steps(input.shape[0], hidden, hidden, backward=True))
            or input.shape[2] != module.input_size
            or not (hx is None or (isinstance(hx, (tuple, list)) and len(hx) == 2 and all(
                isinstance(s, torch.Tensor) and s.shape == (layers, input.shape[0], hidden) and s.dtype == input.dtype
                and s.device == input.device for s in hx)))
            or any((t.requires_grad and torch.is_grad_enabled()) or forward_ad.unpack_dual(t).tangent is not None
                   for t in (input, *weights, *(hx or ())))):
        return fallback(input, hx)
    batch, steps, _ = input.shape
    out, last = input, []
    cells = input.new_zeros((layers, batch, hidden)) if hx is None else hx[1].clone(memory_format=torch.contiguous_format)
    per_layer = 4 if module.bias else 2
    for layer in range(layers):
        wx, wh, *bias = weights[layer * per_layer:(layer + 1) * per_layer]
        base = bias[0] + bias[1] if bias else input.new_zeros(4 * hidden)
        state = input.new_zeros((batch, hidden)) if hx is None else hx[0][layer].contiguous()
        x, out = out.contiguous(), input.new_empty((batch, steps, hidden))
        kernel = compiled(SOURCE, x.shape[2], hidden).lstm_forward
        for span in spans(batch, steps, x.shape[2], hidden, cost=COST):
            dispatch(kernel, batch, x.shape[2], hidden, out, cells[layer], x, state, wx, wh, base, span)
        last.append(out[:, -1])
    return out, (torch.stack(last), cells)
