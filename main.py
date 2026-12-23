__author__ = "Yizhuo Wu, Chang Gao, Ang Li"
__license__ = "Apache-2.0 License"
__email__ = "yizhuo.wu@tudelft.nl, chang.gao@tudelft.nl, a.li-2@tudelft.nl"

import os
import sys

# Prevent duplicate OpenMP runtime initialization on macOS (libomp vs. Apple's libomp)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from steps import train_pa, train_dpd, run_dpd
from steps import plot as plot_step
from project import Project

def run_step(proj):
    # PA Modeling
    if proj.step == 'train_pa':
        print("####################################################################################################")
        print("# Step: Train PA                                                                                   #")
        print("####################################################################################################")
        train_pa.main(proj)

    # DPD Learning
    elif proj.step == 'train_dpd':
        print("####################################################################################################")
        print("# Step: Train DPD                                                                                  #")
        print("####################################################################################################")
        train_dpd.main(proj)

    # Run DPD to Generate Predistorted PA Outputs
    elif proj.step == 'run_dpd':
        print("####################################################################################################")
        print("# Step: Run DPD                                                                                    #")
        print("####################################################################################################")
        run_dpd.main(proj)

    # Generate Comparison Plots (Without DPD vs With DPD)
    elif proj.step == 'plot':
        print("####################################################################################################")
        print("# Step: Plot (Compare Without DPD vs With DPD)                                                     #")
        print("####################################################################################################")
        plot_step.main(proj)
    else:
        raise ValueError(f"The step '{proj.step}' is not supported.")


def main():
    try:
        run_step(Project())
    except Exception as err:
        from opendpd.cli_errors import explain
        lines = explain(err, None)
        if lines is None:                      # a defect keeps its traceback
            raise
        for line in lines:
            print(f"error: {line}", file=sys.stderr)
        sys.exit(2)


if __name__ == '__main__':
    main()
