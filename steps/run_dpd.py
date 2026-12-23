__author__ = "Yizhuo Wu, Chang Gao"
__license__ = "Apache-2.0 License"
__email__ = "yizhuo.wu@tudelft.nl, chang.gao@tudelft.nl"

import os
import pandas as pd
import torch
from project import Project
from steps.networks import build_network, load_weights, to_device
from utils.util import count_net_params
from modules.data_collector import load_dataset

import sys
from quant import get_quant_model
from quant.utlis import register_activation_hooks

def main(proj: Project):
    ###########################################################################################################
    # Initialization
    ###########################################################################################################
    # Set Accelerator Device
    proj.set_device()

    # Load Dataset (a custom --dataset_path takes precedence over the built-in name)
    if getattr(proj, 'dataset_path', None):
        _, _, _, _, X_test, _ = load_dataset(dataset_path=proj.dataset_path)
    else:
        _, _, _, _, X_test, _ = load_dataset(dataset_name=proj.dataset_name)

    ###########################################################################################################
    # Network Settings
    ###########################################################################################################
    # Instantiate DPD Model
    net_pa = build_network(proj, 'PA')
    n_net_pa_params = count_net_params(net_pa)
    print("::: Number of PA Model Parameters: ", n_net_pa_params)
    pa_model_id = proj.gen_pa_model_id(n_net_pa_params)
    net_dpd = build_network(proj, 'DPD')

    net_dpd = get_quant_model(proj, net_dpd)
    
    n_net_dpd_params = count_net_params(net_dpd)
    print("::: Number of DPD Model Parameters: ", n_net_dpd_params)
    dpd_model_id = proj.gen_dpd_model_id(n_net_dpd_params)

    # Load Pretrained DPD Model
    path_dpd_model = os.path.join('save', proj.dataset_name, 'train_dpd', pa_model_id.split('_P_')[0], dpd_model_id + '.pt')

    if proj.args.quant:
        path_dpd_model = os.path.join('save', proj.dataset_name, 'train_dpd', pa_model_id.split('_P_')[0], proj.args.quant_dir_label, dpd_model_id + '.pt')
        print("::: Loading Quantized DPD Model: ", path_dpd_model)
    load_weights(net_dpd, path_dpd_model)

    # Get parameter count
    n_net_params = count_net_params(net_dpd)
    print("::: Number of Network Parameters: ", n_net_params)

    # Move the network to the proper device
    net_dpd = to_device(proj, net_dpd)

    ###########################################################################################################
    # Run DPD
    ###########################################################################################################
    net_dpd = net_dpd.eval()
    with torch.no_grad():
        # Move test set data to the proper device
        dpd_in = torch.Tensor(X_test).unsqueeze(dim=0).to(proj.device)
        # DPD Model Forward Propagation
        dpd_out = net_dpd(dpd_in)
        # Remove the Batch Dimension
        dpd_out = torch.squeeze(dpd_out)
        # Move dpd_out to CPU
        dpd_out = dpd_out.cpu()

    ###########################################################################################################
    # Export Pre-distorted PA Inputs using the Test Set Data
    ###########################################################################################################
    pa_in = pd.DataFrame({'I': X_test[:, 0], 'Q': X_test[:, 1], 'I_dpd': dpd_out[:, 0], 'Q_dpd': dpd_out[:, 1]})
    # The signal belongs to one dataset, PA and quantization label; a DPD id alone does not name them
    quant_label = proj.args.quant_dir_label if proj.args.quant else ''
    dir_pa_in = os.path.join('dpd_out', proj.dataset_name, pa_model_id.split('_P_')[0], quant_label)
    os.makedirs(dir_pa_in, exist_ok=True)
    proj.path_dpd_out = os.path.join(dir_pa_in, dpd_model_id + '.csv')
    pa_in.to_csv(proj.path_dpd_out, index=False)
    print("DPD outputs saved to: ", proj.path_dpd_out)
    path_old_layout = os.path.join('dpd_out', quant_label, dpd_model_id + '.csv')
    if os.path.exists(path_old_layout):
        print(f"Warning: {path_old_layout} comes from an earlier version and was not updated.")

    ###########################################################################################################
    # Plotting
    ###########################################################################################################
    if proj.plot:
        from utils.plotting import get_plot_dir_run_dpd, generate_plots_run_dpd
        from datasets.demodulator import Demodulator
        import numpy as np
        spec = {k: getattr(proj.args, k, None) for k in
                ['input_signal_fs', 'nperseg', 'n_sub_ch', 'bw_main_ch', 'bw_sub_ch', 'scs']}
        try:
            demod = Demodulator.from_dataset(proj.dataset_name)
        except Exception:
            demod = None
        plot_dir = get_plot_dir_run_dpd(proj.dataset_name, pa_model_id, dpd_model_id, quant_label)
        dpd_out_np = dpd_out.numpy() if hasattr(dpd_out, 'numpy') else np.array(dpd_out)
        try:
            generate_plots_run_dpd(plot_dir, X_test, dpd_out_np, spec, demod=demod)
            print(f"Plots saved to {plot_dir}")
        except Exception as e:
            print(f"Warning: Plot generation failed: {e}")
