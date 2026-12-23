"""Quantization-aware training must fine-tune the float DPD checkpoint it is given.

``train_dpd --quant --pretrained_model <float DPD>`` replaces the ``torch.nn.GRU`` of the float model by the
cell-based GRU of ``quant.modules.gru`` before loading the checkpoint, so the parameter names have to be
translated. A model that cannot be quantized is an error, never a float result under the quantized label.
"""
import contextlib
import io
import warnings
from types import SimpleNamespace

import torch
import torch.nn as nn
import pytest

import opendpd
import quant
from conftest import SMOKE_DATASET
from models import CoreModel
from quant.modules.gru import GRU as CellGRU
from quant.quant_envs import AttrDict, Base_GRUQuantEnv, convert_gru_state_dict


def test_failed_quantization_setup_is_an_error(monkeypatch):
    """The CLI used to train the float model instead; Studio already refused."""
    def failed(*args, **kwargs):
        raise ValueError("unsupported quantizer")

    monkeypatch.setattr(quant, "Base_GRUQuantEnv", failed)
    model = nn.Linear(2, 2)
    with pytest.raises(RuntimeError, match="unsupported quantizer; OpenDPD will not substitute a float model"):
        quant.get_quant_model(SimpleNamespace(quant=True), model)
    assert quant.get_quant_model(SimpleNamespace(quant=False), model) is model


@pytest.mark.parametrize("backbone", ["gmp", "tcn"])
def test_backbone_without_quantizable_layers_is_refused(backbone):
    model = CoreModel(input_size=2, hidden_size=4, num_layers=1, backbone_type=backbone)
    with pytest.raises(RuntimeError, match=f"'{backbone}' has no layer that can be quantized"):
        quant.get_quant_model(SimpleNamespace(quant=True), model)


@pytest.mark.parametrize("backbone, floating", [("lstm", "LSTM"), ("tres_deltagru", "Conv1d"), ("qgru", None)])
def test_layers_that_stay_in_floating_point_are_named(backbone, floating):
    """--quant converts linear and GRU layers only: 95 % of a "w16a16" lstm is float."""
    model = CoreModel(input_size=2, hidden_size=8, num_layers=1, backbone_type=backbone)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        network = quant.get_quant_model(SimpleNamespace(quant=True), model)
    messages = [str(w.message) for w in caught if "floating point" in str(w.message)]
    if floating is None:
        assert not messages
        return
    left = sum(p.numel() for m in network.modules() if type(m).__name__ == floating
               for p in m.parameters(recurse=False))
    assert len(messages) == 1 and f"{left} of {sum(p.numel() for p in network.parameters())}" in messages[0]
    assert floating in messages[0]


def test_quantized_training_without_its_float_checkpoint_stores_nothing(tmp_path, monkeypatch):
    options = dict(dataset_name=SMOKE_DATASET, PA_backbone="gru", PA_hidden_size=4, frame_length=50,
                   n_epochs=1, frame_stride=128)
    quantized = dict(quant=True, quant_dir_label="w16a16")
    monkeypatch.chdir(tmp_path)
    opendpd.train_pa(**options)
    with pytest.raises(RuntimeError, match="nowhere.pt"):
        opendpd.train_dpd(**options, **quantized, DPD_backbone="qgru", pretrained_model="nowhere.pt")
    assert not list((tmp_path / "save").rglob("DPD_*.pt"))
    with pytest.raises(ValueError, match="--quant applies to the DPD only"):
        opendpd.train_pa(**options, **quantized)


def test_convert_gru_state_dict_reproduces_torch_gru():
    torch.manual_seed(0)
    reference = nn.GRU(4, 15, num_layers=2, batch_first=True)
    converted = CellGRU(4, 15, num_layers=2, batch_first=True)
    converted.load_state_dict(convert_gru_state_dict(reference.state_dict()))

    x = torch.randn(3, 20, 4)
    h0 = torch.zeros(2, 3, 15)
    expected, _ = reference(x, h0)
    actual, _ = converted(x, h0)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_convert_gru_state_dict_keeps_other_keys():
    state = {
        "backbone.fc_out.weight": torch.zeros(2, 15),
        "backbone.rnn.rnn_cell_list.0.x2h.weight": torch.zeros(45, 4),
    }
    assert convert_gru_state_dict(state).keys() == state.keys()


def test_quant_env_loads_float_gru_checkpoint(tmp_path):
    with contextlib.redirect_stdout(io.StringIO()):
        float_model = CoreModel(input_size=2, hidden_size=15, num_layers=1, backbone_type="qgru")
    checkpoint = tmp_path / "DPD_float.pt"
    torch.save(float_model.state_dict(), checkpoint)

    with contextlib.redirect_stdout(io.StringIO()):
        env = Base_GRUQuantEnv(
            CoreModel(input_size=2, hidden_size=15, num_layers=1, backbone_type="qgru"),
            AttrDict(n_bits_w=16, n_bits_a=16, pretrained_model=str(checkpoint), quant_dir_label=""),
        )

    loaded = env.pygru_model.state_dict()
    rnn = float_model.backbone.rnn
    torch.testing.assert_close(loaded["backbone.rnn.rnn_cell_list.0.x2h.weight"], rnn.weight_ih_l0)
    torch.testing.assert_close(loaded["backbone.rnn.rnn_cell_list.0.h2h.weight"], rnn.weight_hh_l0)
    torch.testing.assert_close(loaded["backbone.rnn.rnn_cell_list.0.x2h.bias"], rnn.bias_ih_l0)
    torch.testing.assert_close(loaded["backbone.rnn.rnn_cell_list.0.h2h.bias"], rnn.bias_hh_l0)
    torch.testing.assert_close(loaded["backbone.fc_out.weight"], float_model.backbone.fc_out.weight)
    assert any("rnn_cell_list" in key for key in env.q_model.state_dict())
