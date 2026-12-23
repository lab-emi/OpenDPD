"""PA and DPD networks for all four steps.

One construction site: a model parameter that only some steps pass (the delta
thresholds, for example) silently scores a different model than was trained.
"""

import os
import torch
import models as model
from arguments import MissingFileError
from opendpd.runtime.device_adapters import adapt


def build_network(proj, role, input_size=2):
    """Untrained ``role`` ('PA' or 'DPD') network described by the project's arguments."""
    return model.CoreModel(input_size=input_size,
                           hidden_size=getattr(proj, f'{role}_hidden_size'),
                           num_layers=getattr(proj, f'{role}_num_layers'),
                           backbone_type=getattr(proj, f'{role}_backbone'),
                           user_definition=getattr(proj, f'{role}_user_definition', None),
                           window_size=proj.window_size,
                           num_dvr_units=proj.num_dvr_units,
                           thx=proj.thx,
                           thh=proj.thh)


def load_weights(net, path):
    """Load a checkpoint through the CPU, so it may come from a device this machine lacks."""
    if not os.path.exists(path):
        raise MissingFileError(f"no checkpoint at {path}; train that model first, with the same dataset, "
                               "backbone, hidden size, frame length and seed (delta models: thresholds)")
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))


def to_device(proj, net):
    """Move a finished network to the project's device, with the replacements it needs there."""
    return adapt(net.to(proj.device), proj.device)
