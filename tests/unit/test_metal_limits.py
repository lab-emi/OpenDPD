"""The work and memory of one dispatch of the fused Metal kernels; these limits are arithmetic and need no GPU."""

import itertools

import pytest
import torch

from backbones import metal_gru, metal_lstm
from backbones.metal_gru import (MAX_DISPATCH_US, MAX_GRADIENT_FLOATS, MAX_HIDDEN, MAX_INPUT, REGISTER_HIDDEN, span_steps,
                                 step_us)

SIZES = list(itertools.product((1, 16, 64, 300, 2048, 20_000), (1, 6, MAX_INPUT, MAX_HIDDEN), (1, 8, 32, 33, 64, MAX_HIDDEN)))


@pytest.mark.parametrize("backward", [False, True])
def test_a_dispatch_is_bounded_for_every_size(backward):
    """An M6 does the 0.8 billion multiply-adds of a matrix in a reverse pass in about 30 ms. The limit used to be 2^18
    steps whatever their size: 1.1 trillion for 64 sequences of the widest layer, minutes in which the screen froze."""
    for batch, inputs, hidden in SIZES:
        steps = span_steps(batch, inputs, hidden, backward)
        assert steps * step_us(batch, inputs, hidden, backward) <= MAX_DISPATCH_US
        assert steps * batch * hidden * (hidden + inputs) <= (0.8e9 if backward else 2.1e9)
        assert steps <= 100_000                                          # each has barriers that no parallel work hides
        if backward and hidden > REGISTER_HIDDEN:
            assert steps * batch * (5 * hidden + inputs) <= MAX_GRADIENT_FLOATS


def test_an_lstm_gets_fewer_steps_than_a_gru():
    """It has a fourth gate and a second state. Measured, a step takes up to twice as long."""
    for batch, inputs, hidden in SIZES:
        gru = span_steps(batch, inputs, hidden, False)
        lstm = span_steps(batch, inputs, hidden, False, metal_lstm.COST)
        assert lstm <= gru / 2 and (lstm > 0 or span_steps(batch, inputs, hidden, True) == 0)


def test_usual_sizes_take_one_dispatch():
    for backward, inputs, hidden in itertools.product((False, True), (2, 4, 6), (4, 8, 15, 16, 32, 64)):
        assert span_steps(256, inputs, hidden, backward) >= 500


def test_the_limit_follows_the_batch():
    for backward in (False, True):
        steps = [span_steps(batch, 6, 64, backward) for batch in (1, 16, 64, 256, 1024)]
        assert steps == sorted(steps, reverse=True) and len(set(steps)) == len(steps)


@pytest.mark.parametrize("backward", [False, True])
def test_spans_cover_every_step_once_and_are_committed_when_there_are_several(monkeypatch, backward):
    commits = []
    monkeypatch.setattr(torch.mps.event, "Event", lambda: type("Event", (), {"record": lambda self: commits.append(1)})())
    size = span_steps(64, 6, 256, backward)
    for steps in (1, size, size + 1, 3 * size + 7, 1 << 18):
        commits.clear()
        found = list(metal_gru.spans(64, steps, 6, 256, backward))
        assert len(commits) == (len(found) if len(found) > 1 else 0) and len(found) == -(-steps // size)
        ordered = found[::-1] if backward else found
        assert [s[0] for s in ordered] == [0] + [s[1] for s in ordered[:-1]] and ordered[-1][1] == steps
        assert all(0 < stop - start <= size and total == steps for start, stop, total in found)
