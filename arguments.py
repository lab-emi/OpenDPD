__author__ = "Yizhuo Wu, Chang Gao"
__license__ = "Apache-2.0 License"
__email__ = "yizhuo.wu@tudelft.nl, chang.gao@tudelft.nl"

import argparse
import math
import warnings
from importlib.util import find_spec
from opendpd import __version__
from opendpd.core.registry import legacy_choices

# What backbones/gmp.py builds; models.py does not pass these two arguments on.
GMP_FIXED = {'K': 5, 'gmp_memory_length': 11}
# The smallest value the trainer can work with.
LEAST = {'frame_length': 1, 'frame_stride': 1, 'batch_size': 1, 'batch_size_eval': 1, 'PA_hidden_size': 1, 'PA_num_layers': 1,
         'DPD_hidden_size': 1, 'DPD_num_layers': 1, 'num_dvr_units': 1, 'n_bits_w': 2, 'n_bits_a': 2, 'plot_every': 1,
         'log_precision': 0}
UNUSED_ARGUMENTS = {'filename': '', 'use_segments': False, 'q_pretrain': False, 'window_size': 4}     # and their defaults
_UNUSED_HELP = 'Deprecated: has no effect and will be removed in the next release.'


class UsageError(ValueError):
    """A request the user has to correct; main.py prints it without a traceback."""


class MissingFileError(UsageError, FileNotFoundError):
    """A dataset or checkpoint the request refers to does not exist."""


def build_parser():
    """Build the legacy argument parser without parsing anything.

    Studio's explicit-config path (opendpd.services.legacy_adapter) uses this to
    obtain the recipe defaults from their single source instead of sys.argv.
    """
    parser = argparse.ArgumentParser(description='Train a GRU network.')
    parser.add_argument('--version', action='version', version=f'OpenDPD {__version__}')
    # Dataset & Log
    parser.add_argument('--dataset_name', default=None, help='Dataset names')
    parser.add_argument('--dataset_path', default=None,
                        help='Folder of a custom dataset with its spec.json (see opendpd.create_dataset); '
                             'results are stored under the folder name unless --dataset_name is given.')
    parser.add_argument('--filename', default='', help=_UNUSED_HELP)
    parser.add_argument('--log_precision', default=8, type=int, help='Number of decimals in the log files.')
    # Training Process
    parser.add_argument('--step', default='run_dpd',
                        choices=['train_pa', 'train_dpd', 'run_dpd', 'plot'],
                        help='Step to run.')
    parser.add_argument('--eval_val', default=1, type=int,
                        help='Must stay 1 for training: validation selects the checkpoint.')
    parser.add_argument('--eval_test', default=1, type=int, help='Whether evaluate test set during training.')
    parser.add_argument('--accelerator', default='auto', choices=["auto", "cpu", "cuda", "mps"],
                        help='Device to compute on. auto takes CUDA if present, else the Apple GPU for the models it '
                             'does not slow down, else the CPU.')
    parser.add_argument('--devices', default=0, type=int, help='Which accelerator to train on.')
    parser.add_argument('--re_level', default='soft', choices=['soft', 'hard'], help='Level of reproducibility.')
    parser.add_argument('--use_segments', action='store_true', default=False,
                        help=_UNUSED_HELP)
    # Feature Extraction
    parser.add_argument('--frame_length', default=200, type=int, help='Frame length of signals')
    parser.add_argument('--frame_stride', default=1, type=int, help='stride_length length of signals')
    # General Hyperparameters
    parser.add_argument('--seed', default=0, type=int, help='Global random number seed.')
    parser.add_argument('--loss_type', default='l2', choices=['l1', 'l2'], help='Type of loss function.')
    parser.add_argument(
        '--opt_type',
        default='adamw',
        choices=[
            'sgd', 'adam', 'adamw', 'adabound', 'rmsprop',
            'adadelta', 'adafactor', 'adagrad', 'adamax',
            'asgd', 'lbfgs', 'nadam', 'radam', 'rprop',
        ],
        help='Type of optimizer (adabound needs: pip install "opendpd[adabound]").',
    )
    parser.add_argument('--batch_size', default=16, type=int, help='Batch size for training.')
    parser.add_argument('--batch_size_eval', default=16, type=int, help='Batch size for evaluation.')
    parser.add_argument('--metric_profile', default='legacy-opendpd-v1',
                        choices=['opendpd-spectral-v2', 'legacy-opendpd-v1'],
                        help='Historical CLI defaults to legacy scores; Studio uses opendpd-spectral-v2 on valid samples.')
    parser.add_argument('--n_epochs', default=150, type=int, help='Number of epochs to train for.')
    parser.add_argument('--lr_schedule', default=1, type=int,
                        help='Whether to enable ReduceLROnPlateau learning-rate scheduling.')
    parser.add_argument('--lr', default=5e-3, type=float, help='Initial learning rate.')
    parser.add_argument('--lr_end', default=5e-5, type=float, help='Minimum learning rate.')
    parser.add_argument('--decay_factor', default=0.5, type=float,
                        help='Learning-rate reduction factor.')
    parser.add_argument('--patience', default=5, type=int,
                        help='Scheduler patience in epochs.')
    parser.add_argument('--grad_clip_val', default=200, type=float, help='Gradient clipping.')
    parser.add_argument(
        '--cuda_graph_training', action='store_true', default=False,
        help=(
            'Opt in to guarded whole-step CUDA-graph replay for supported '
            'TRes-DeltaGRU DPD training.'
        ),
    )
    # GMP Hyperparameters
    parser.add_argument('--K', default=GMP_FIXED['K'], type=int,
                        help='Degree of the gmp backbone; fixed at 5, other values are refused.')
    parser.add_argument('--gmp_memory_length', default=GMP_FIXED['gmp_memory_length'], type=int,
                        help='Memory length of the gmp backbone; fixed at 11, other values are refused.')
    # Power Amplifier Model Settings
    parser.add_argument('--PA_user_definition', default=None, help='Template v1 network JSON; never Python source')
    parser.add_argument('--DPD_user_definition', default=None, help='Template v1 network JSON; never Python source')
    parser.add_argument('--PA_backbone', default='tres_gru',
                        choices=legacy_choices('pa'),
                        help='Modeling PA Recurrent layer type')
    parser.add_argument('--PA_hidden_size', default=27, type=int,
                        help='Hidden size of PA backbone')
    parser.add_argument('--PA_num_layers', default=1, type=int,
                        help="Number of layers of the PA backbone.")
    # Digital Predistortion Model Settings
    parser.add_argument('--DPD_backbone', default='tres_gru',
                        choices=legacy_choices('dpd'),
                        help='DPD model Recurrent layer type')
    parser.add_argument('--DPD_hidden_size', default=15, type=int, help='Hidden size of DPD backbone.')
    parser.add_argument('--DPD_num_layers', default=1, type=int, help='Number of layers of the DPD backbone.')


    # quantization
    parser.add_argument('--quant', action='store_true', default=False, help='Whether to quantize the model')
    parser.add_argument('--n_bits_w', default=8, type=int, help='Number of bits for weights')
    parser.add_argument('--n_bits_a', default=8, type=int, help='Number of bits for activations')
    parser.add_argument('--pretrained_model', default='', help='Path to pretrained model')
    parser.add_argument('--quant_dir_label', default='', help='Directory label for quantization')
    parser.add_argument('--q_pretrain', default=False, action='store_true', help=_UNUSED_HELP)


    # Add to model arguments
    parser.add_argument('--thx', type=float, default=0.0,
                        help='Threshold for input deltas')
    parser.add_argument('--thh', type=float, default=0.0,
                        help='Threshold for hidden state deltas')
    parser.add_argument('--collect_delta_stats', action='store_true', default=False,
                        help='Collect temporal delta sparsity diagnostics during training (adds overhead).')

    # Optionally, you might want to add DVR-specific arguments
    parser.add_argument('--num_dvr_units', default=3, type=int,
                        help='Number of DVR units in DVRJANET')


    parser.add_argument('--window_size', default=4, type=int, help=_UNUSED_HELP)

    # Plotting
    parser.add_argument('--plot', action='store_true', default=False,
                        help='Enable plot generation during training and inference.')
    parser.add_argument('--plot_every', default=10, type=int,
                        help='Generate per-epoch plots every N epochs (default: 10).')
    parser.add_argument('--gif_duration', default=10.0, type=float,
                        help='Duration of GIF animations in seconds (default: 10.0).')

    return parser


def check_arguments(args):
    """Refuse values that argparse accepts but the requested step cannot honour."""
    training = args.step in ('train_pa', 'train_dpd')
    backbones = [args.PA_backbone] if args.step == 'train_pa' else [args.PA_backbone, args.DPD_backbone]
    for name, least in {**LEAST, **({'n_epochs': 1} if training else {})}.items():
        if getattr(args, name) < least:
            raise UsageError(f"--{name} must be at least {least}; got {getattr(args, name)}")
    if not 0 <= args.seed < 2 ** 32:
        raise UsageError(f"--seed takes a whole number from 0 to {2 ** 32 - 1}; got {args.seed}")
    if training and not 0 <= args.lr < math.inf:
        raise UsageError(f"--lr must be a finite number from 0; got {args.lr}")
    if 'gmp' in backbones and any(getattr(args, name) != value for name, value in GMP_FIXED.items()):
        raise UsageError("the gmp backbone is fixed at degree 5 and memory length 11; "
                         "remove --K and --gmp_memory_length")
    if args.step == 'train_pa' and args.quant:
        raise UsageError("--quant applies to the DPD only; train the PA without it")
    if training and not args.eval_val:
        raise UsageError("--eval_val 0 cannot be used for training: the best checkpoint and the "
                         "learning-rate schedule come from the validation metric")
    if training and args.opt_type == 'adabound' and find_spec('adabound') is None:
        raise UsageError('--opt_type adabound needs an extra package: pip install "opendpd[adabound]"')


def parse_arguments(parser, tokens=None):
    """Parse and check ``tokens`` (``sys.argv`` when omitted)."""
    args = parser.parse_args(tokens)
    check_arguments(args)
    for name, default in UNUSED_ARGUMENTS.items():
        if getattr(args, name) != default:
            warnings.warn(f"--{name} has no effect and will be removed in the next release",
                          FutureWarning, stacklevel=3)
    return args


def get_arguments():
    # Process Arguments
    return parse_arguments(build_parser())
