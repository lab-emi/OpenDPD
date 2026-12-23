__author__ = "Yizhuo Wu, Chang Gao"
__license__ = "Apache-2.0 License"
__email__ = "yizhuo.wu@tudelft.nl, chang.gao@tudelft.nl"

import os
import models as model
from project import Project
from steps.networks import build_network, load_weights, to_device
from utils.util import count_net_params
import sys
from quant import get_quant_model

def main(proj: Project):
    ###########################################################################################################
    # Initialization
    ###########################################################################################################
    # Set Accelerator Device
    proj.set_device()

    # Build Dataloaders
    (train_loader, val_loader, test_loader), input_size = proj.build_dataloaders()

    ###########################################################################################################
    # Network Settings
    ###########################################################################################################
    # Instantiate PA Model
    net_pa = build_network(proj, 'PA', input_size)
    n_net_pa_params = count_net_params(net_pa)
    print("::: Number of PA Model Parameters: ", n_net_pa_params)
    pa_model_id = proj.gen_pa_model_id(n_net_pa_params)

    # Load Pretrained PA Model
    path_pa_model = os.path.join('save', proj.dataset_name, 'train_pa', pa_model_id + '.pt')
    load_weights(net_pa, path_pa_model)

    # Instantiate DPD Model
    net_dpd = build_network(proj, 'DPD', input_size)
    
    net_dpd = get_quant_model(proj, net_dpd)
    # OpenDPD Studio warm start (plan S17): start from stored DPD weights of the same model
    init_weights = getattr(proj, 'init_weights', None)
    if init_weights:
        load_weights(net_dpd, init_weights)
        print('::: DPD model initialised from: ', init_weights)
    if proj.collect_delta_stats and hasattr(net_dpd.backbone, 'set_debug'):
        net_dpd.backbone.set_debug(1)
    
    print("::: DPD Model: ", net_dpd)    
    n_net_dpd_params = count_net_params(net_dpd)
    print("::: Number of DPD Model Parameters: ", n_net_dpd_params)
    dpd_model_id = proj.gen_dpd_model_id(n_net_dpd_params)

    # Instantiate Cascaded Model
    net_cas = model.CascadedModel(dpd_model=net_dpd, pa_model=net_pa)

    # Freeze PA Model
    net_cas.freeze_pa_model()

    # Move the network to the proper device
    net_cas = to_device(proj, net_cas)

    ###########################################################################################################
    # Logger, Loss and Optimizer Settings
    ###########################################################################################################
    # Build Logger
    proj.build_logger(model_id=dpd_model_id)

    # Select Loss function
    criterion = proj.build_criterion()

    # Create Optimizer and Learning Rate Scheduler
    optimizer, lr_scheduler = proj.build_optimizer(net=net_cas)

    ###########################################################################################################
    # Plotting Setup
    ###########################################################################################################
    plot_dir = None
    pa_only_data = None
    full_input_iq = None
    full_pa_only_c = None
    if proj.plot:
        from utils.plotting import get_plot_dir_train_dpd, needs_full_seq_constellation, load_full_dataset_iq
        import numpy as np
        plot_dir = get_plot_dir_train_dpd(proj.dataset_name, pa_model_id, dpd_model_id,
                                          proj.args.quant_dir_label if proj.args.quant else '')

        # Load actual measured PA output from CSV for plotting
        # (not the PA model prediction, which smooths out spectral regrowth)
        from modules.data_collector import IQSegmentDataset, load_dataset as _load_raw
        if getattr(proj, 'dataset_path', None):
            _, _, _, y_val_raw, _, y_test_raw = _load_raw(dataset_path=proj.dataset_path)
        else:
            _, _, _, y_val_raw, _, y_test_raw = _load_raw(dataset_name=proj.dataset_name)
        nperseg = proj.args.nperseg

        # Zero-padded like the evaluation loaders, so it lines up with the predictions
        pa_only_data = {}
        if proj.eval_val:
            pa_only_data['val'] = IQSegmentDataset(y_val_raw, y_val_raw, nperseg).targets.numpy()
        if proj.eval_test:
            pa_only_data['test'] = IQSegmentDataset(y_test_raw, y_test_raw, nperseg).targets.numpy()

        # Load full dataset for full-sequence plotting (constellation, PSD, AM/AM, AM/PM)
        full_input_iq, full_output_iq = load_full_dataset_iq(proj.dataset_name, getattr(proj, 'dataset_path', None))
        full_pa_only_c = full_output_iq[:, 0] + 1j * full_output_iq[:, 1]

    # Build metadata for dashboard
    metadata = {
        'dataset': proj.dataset_name,
        'step': 'train_dpd',
        'backbone': proj.DPD_backbone.upper(),
        'hidden_size': proj.DPD_hidden_size,
        'n_params': n_net_dpd_params,
        'model_id': dpd_model_id,
    }

    ###########################################################################################################
    # Training
    ###########################################################################################################
    proj.train(net=net_cas,
               criterion=criterion,
               optimizer=optimizer,
               lr_scheduler=lr_scheduler,
               train_loader=train_loader,
               val_loader=val_loader,
               test_loader=test_loader,
               best_model_metric='ACLR_AVG',
               plot_dir=plot_dir,
               pa_only_data=pa_only_data,
               metadata=metadata,
               full_input_iq=full_input_iq,
               full_pa_only_c=full_pa_only_c)
