# don't forget to set environment variable NECTARCAMDATA

import argparse
import logging
import os
import pickle
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from ctapipe.core import run_tool
from lmfit.models import Model

from nectarchain.makers.calibration import PedestalNectarCAMCalibrationTool
from nectarchain.trr_verification_package.tools_components import LinearityTestTool
from nectarchain.trr_verification_package.utils import (
    err_ratio,
    err_sum,
    linear_fit_function,
    plot_parameters,
    transmission_390ns,
)
from nectarchain.utils.constants import ALLOWED_CAMERAS, GAIN_LINEAR_RANGE

logging.basicConfig(
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
    level=logging.INFO,
    handlers=[logging.getLogger("__main__").handlers],
)
log = logging.getLogger(__name__)

try:
    plt.style.use(
        os.path.join(
            os.path.abspath(os.path.dirname(__file__)), "../utils/plot_style.mpltstyle"
        )
    )
except FileNotFoundError as e:
    raise e


def get_args():
    """Parses command-line arguments for the linearity test script.

    Returns:
        argparse.ArgumentParser: The parsed command-line arguments.
    """

    parser = argparse.ArgumentParser(
        description="Linearity test B-TEL-1390 & Intensity resolution B-TEL-1010. \n"
        + "According to the nectarchain component interface, \
            you have to set a NECTARCAMDATA environment variable\
                in the folder where you have the data from your runs\
                    or where you want them to be downloaded.\n"
        + "You have to give a list of runs (run numbers with spaces inbetween), a\
            corresponding transmission list and an output directory to save the \
                final plot.\n"
        + "If the data is not in NECTARCAMDATA, the files will be downloaded through\
            DIRAC.\n For the purposes of testing this script, default data is from the\
                runs used for this test in the TRR document.\n"
        + "You can optionally specify the number of events to be processed\
            (default 500) and the number of pixels used (default 70).\n"
    )
    parser.add_argument(
        "-r",
        "--runlist",
        type=int,
        nargs="+",
        help="List of runs (numbers separated by space)",
        required=False,
        default=[i for i in range(3404, 3424)] + [i for i in range(3435, 3444)],
    )
    parser.add_argument(
        "-c",
        "--camera",
        choices=ALLOWED_CAMERAS,
        default=[camera for camera in ALLOWED_CAMERAS if "QM" in camera][0],
        help="Process data for a specific NectarCAM camera.",
        type=str,
    )
    parser.add_argument(
        "-t",
        "--transmission",
        type=float,
        nargs="+",
        help="List of corresponding transmission for each run",
        required=False,
        default=transmission_390ns,
    )
    parser.add_argument(
        "-tt",
        "--temperature",
        type=int,
        help="Temperature, default 14",
        required=False,
        default=14,
    )

    parser.add_argument(
        "-e",
        "--evts",
        type=int,
        help="Number of events to process from each run. Default is 500",
        required=False,
        default=500,
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        help="Output directory.",
        required=False,
        default=f"{os.environ.get('NECTARCHAIN_FIGURES', f'/tmp/{os.getpid()}')}",
    )
    parser.add_argument(
        "--temp_output", help="Temporary output directory for GUI", default=None
    )

    return parser


def main():
    """
    The `main()` function is the entry point of the linearity test script. It parses \
        the command-line arguments, processes the specified runs, and generates plots\
            to visualize the linearity and charge resolution of the detector. The\
                function performs the following key steps:
    1. Parses the command-line arguments using the `get_args()` function, which sets up\
        the argument parser and handles the input parameters.
    2. Iterates through the specified run list, processing each run using the\
        `LinearityTestTool` class. This tool initializes, sets up, starts, and finishes\
            the processing for each run, returning the relevant output data.
    3. Normalizes the high-gain and low-gain charge values using the charge value at\
        0.01 transmission.
    4. Generates three subplots:
    - The first subplot shows the estimated charge vs. the true charge, with the fitted\
        linear function for both high-gain and low-gain channels.
    - The second subplot shows the residuals between the estimated and true charge, as\
        a percentage.
    - The third subplot shows the ratio of high-gain to low-gain charge, with a fitted\
        linear function.
    5. Saves the generated plots to the specified output directory, and optionally\
        saves temporary plot files for a GUI.
    6. Generates an additional plot to visualize the charge resolution, including the\
        statistical limit.
    7. Saves the charge resolution plot to the specified output directory, and\
        optionally saves a temporary plot file for a GUI.
    """
    matplotlib.use("Agg")
    parser = get_args()
    args = parser.parse_args()

    runlist = args.runlist
    transmission = args.transmission  # corresponding transmission for above data

    nevents = args.evts
    camera = args.camera
    temperature = args.temperature
    output_dir = os.path.join(
        os.path.abspath(args.output),
        f"trr_camera_{camera}/{Path(__file__).stem}",
    )

    log.info(f"Output directory: {output_dir}")  # Debug print
    # log.info(f"Temporary output file: {args.temp_output}")  # Debug print

    sys.argv = sys.argv[:1]

    # runlist = [3441]
    run_linearity(
        runlist=runlist,
        transmission=transmission,
        temperature=temperature,
        camera=camera,
        nevents=nevents,
        output_dir=output_dir,
        temp_output_args=args.temp_output,
    )


def run_linearity(
    runlist,
    transmission,
    temperature=14,
    camera="NectarCAMQM",
    nevents=500,
    output_dir="./",
    temp_output_args=None,
):
    matplotlib.use("Agg")
    temp_output = os.path.abspath(temp_output_args) if temp_output_args else None

    charge = np.zeros((len(runlist), 2))
    std = np.zeros((len(runlist), 2))
    std_err = np.zeros((len(runlist), 2))

    index = 0
    for run in runlist:
        log.info("PROCESSING RUN {}".format(run))
        pedestal_tool = PedestalNectarCAMCalibrationTool(
            progress_bar=True,
            run_number=run,
            max_events=nevents,
            camera=camera,
            events_per_slice=5000,
            log_level=20,
            output_path=output_dir + f"/pedestal_{run}.h5",
            overwrite=True,
            filter_method=None,
            method="FullWaveformSum",  # charges over entire window
        )
        run_tool(pedestal_tool)
        tool = LinearityTestTool(
            progress_bar=True,
            run_number=run,
            events_per_slice=5000,
            max_events=nevents,
            camera=camera,
            log_level=20,
            method="LocalPeakWindowSum",
            extractor_kwargs={"window_width": 16, "window_shift": 4},
            pedestal_file=output_dir + f"/pedestal_{run}.h5",
            overwrite=True,
        )
        tool.initialize()
        tool.setup()
        tool.start()
        output = tool.finish()

        charge[index], std[index], std_err[index], npixels = output
        index += 1

    # we assume that they overlap at 0.01 so they should have the same value
    # normalise high gain and low gain using charge value at 0.01
    transmission = np.array(transmission)
    norm_factor_hg = charge[
        np.argwhere((transmission < 1.1e-2) & (transmission > 9e-3)), 0
    ][0]

    norm_factor_lg = charge[
        np.argwhere((transmission < 1.1e-2) & (transmission > 9e-3)), 1
    ][0]

    charge_norm_hg = charge[:, 0] / norm_factor_hg
    charge_norm_lg = charge[:, 1] / norm_factor_lg
    std_norm_hg = std[:, 0] / norm_factor_hg
    std_norm_lg = std[:, 1] / norm_factor_lg

    # true charge is transmission as percentage of hg charge at 0.01
    true_charge = transmission / 0.01 * norm_factor_hg

    fig, axs = plt.subplots(
        3,
        1,
        sharex="col",
        sharey="row",
        figsize=(10, 11),
        gridspec_kw={"height_ratios": [4, 2, 2]},
    )
    axs[0].grid(True, which="both")
    axs[0].set_ylabel("Estimated charge [p.e.]")
    axs[0].set_yscale("log")
    axs[0].set_xscale("log")
    axs[0].axvspan(10, 1000, alpha=0.2, color="orange")
    axs[1].grid(True, which="both")
    axs[1].set_ylabel("Residuals [%]")
    axs[1].set_xscale("log")
    axs[1].set_ylim((-100, 100))
    axs[1].axvspan(10, 1000, alpha=0.2, color="orange")
    axs[2].grid(True, which="both")
    axs[2].set_ylabel("HG/LG ratio")
    axs[2].set_yscale("log")
    axs[2].set_xscale("log")
    axs[2].set_ylim((0.5, 20))
    axs[2].axvspan(10, 1000, alpha=0.2, color="orange")
    axs[2].set_xlabel("Illumination charge [p.e.]")

    fit_parameters = []
    for _, (channel_charge, channel_std, name) in enumerate(
        zip(
            [charge_norm_hg, charge_norm_lg],
            [std_norm_hg, std_norm_lg],
            ["High Gain", "Low Gain"],
        )
    ):
        yx = zip(
            true_charge, channel_charge, channel_std, runlist
        )  # sort by true charge

        ch_sorted = np.array(sorted(yx))

        # linearity
        model = Model(linear_fit_function)
        params = model.make_params(a=1, b=0)
        true = ch_sorted[:, 0]

        ch_charge = ch_sorted[:, 1] * norm_factor_hg[0]
        ch_std = ch_sorted[:, 2] * norm_factor_hg[0]
        ch_err = ch_std / np.sqrt(npixels)

        mask_LG = (ch_charge > 10) & (ch_charge < 3000)  # LG
        mask_HG = (ch_charge > 1) & (ch_charge < 200)  # HG

        if str(plot_parameters[name]["initials"]) == "HG":
            ch_charge_inp = ch_charge[mask_HG]
            true_inp = true[mask_HG]
            ch_err_inp = ch_err[mask_HG]

        else:
            ch_charge_inp = ch_charge[mask_LG]
            true_inp = true[mask_LG]
            ch_err_inp = ch_err[mask_LG]

        ch_fit = model.fit(ch_charge_inp, params, x=true_inp, weights=1.0 / ch_err_inp)

        log.debug(ch_fit.fit_report())

        a = ch_fit.params["a"].value
        b = ch_fit.params["b"].value
        a_err = ch_fit.params["a"].stderr
        b_err = ch_fit.params["b"].stderr

        fit_parameters.append((a, b, a_err, b_err))
        axs[0].errorbar(
            true,
            ch_charge,
            yerr=ch_err,
            label=name,
            ls="",
            marker="o",
            color=plot_parameters[name]["color"],
        )

        axs[0].plot(
            true_inp,
            linear_fit_function(true_inp, a, b),
            color=plot_parameters[name]["color"],
        )

        axs[0].text(
            plot_parameters[name]["label_coords"][0],
            plot_parameters[name]["label_coords"][0],
            name,
            va="top",
            fontsize=20,
            color=plot_parameters[name]["color"],
            alpha=0.9,
        )
        axs[0].text(
            plot_parameters[name]["text_coords"][0],
            plot_parameters[name]["text_coords"][1],
            "y = ax + b\n"
            + r"a$_{\rm %s}=%2.2f \pm %2.2f$ "
            % (plot_parameters[name]["initials"], round(a, 2), round(a_err, 2))
            + "\n"
            + r"b$_{\rm %s}=(%2.2f \pm %2.2f) $ p.e."
            % (plot_parameters[name]["initials"], round(b, 2), round(b_err, 2))
            + "\n"
            r"$\chi_{\mathrm{%s}}^2/{\mathrm{dof}} =%2.1f/%d$"
            % (
                plot_parameters[name]["initials"],
                round(ch_fit.chisqr, 1),
                int(ch_fit.chisqr / ch_fit.redchi),
            ),
            backgroundcolor="white",
            bbox=dict(
                facecolor="white",
                edgecolor=plot_parameters[name]["color"],
                lw=3,
                boxstyle="round,pad=0.5",
            ),
            ha="left",
            va="top",
            fontsize=15,
            color="k",
            alpha=0.9,
        )

        # residuals

        pred = linear_fit_function(true, a, b)  # prediction
        pred_err = a_err * true + b_err  # a,b uncorrelated

        resid = (ch_charge - pred) / ch_charge

        numerator_err = err_sum(ch_err, pred_err)

        resid_err = err_ratio((ch_charge - pred), ch_charge, numerator_err, ch_std)

        axs[1].errorbar(
            true,
            resid * 100,
            yerr=abs(resid_err) * 100,
            ls="",
            marker="o",
            color=plot_parameters[name]["color"],
        )  # percentage
        axs[1].axhline(8, color="k", alpha=0.4, ls="--", lw=2)
        axs[1].axhline(-8, color="k", alpha=0.4, ls="--", lw=2)

    # hg/lg ratio
    ratio = charge[:, 0] / charge[:, 1]
    ratio_std = err_ratio(charge[:, 0], charge[:, 1], std[:, 0], std[:, 1])

    yx = zip(true_charge, ratio, ratio_std)  # sort by true charge
    ratio_sorted = np.array(sorted(yx))
    true = ratio_sorted[:, 0]
    ratio = ratio_sorted[:, 1]
    ratio_std = ratio_sorted[:, 2]

    model = Model(linear_fit_function)
    params = model.make_params(a=10, b=0)

    axs[2].set_ylabel("hg/lg")
    axs[2].set_xlabel("charge(p.e.)")
    axs[2].errorbar(true, ratio, yerr=ratio_std, ls="", color="C1", marker="o")

    mask_linear = (true > GAIN_LINEAR_RANGE[0]) & (true < 300)
    ratio_fit = model.fit(
        ratio[mask_linear],
        params,
        weights=1 / ratio_std[mask_linear],
        x=true[mask_linear],
    )

    log.debug(
        "true === ",
        true[mask_linear],
        linear_fit_function(
            true[mask_linear], ratio_fit.params["a"].value, ratio_fit.params["b"].value
        ),
    )

    axs[2].plot(
        true[mask_linear],
        linear_fit_function(
            true[mask_linear], ratio_fit.params["a"].value, ratio_fit.params["b"].value
        ),
        ls="-",
        color="C1",
        alpha=0.9,
    )
    axs[2].text(
        8,
        1,
        "y = ax + b\n"
        + r"$a_{\mathrm{HG/LG}}= (%2.1f\pm%2.1f)$ p.e.$^{-1}$ "
        % (
            round(ratio_fit.params["a"].value, 1),
            round(ratio_fit.params["a"].stderr, 1),
        )
        + "\n"
        r"$b_{\mathrm{HG/LG}}=%2.1f\pm%2.1f$"
        % (
            round(ratio_fit.params["b"].value, 1),
            round(ratio_fit.params["b"].stderr, 1),
        )
        + "\n"
        r"$\chi_{\mathrm{HG/LG}}^2/{\mathrm{dof}} =%2.1f/%d$"
        % (round(ratio_fit.chisqr, 1), int(ratio_fit.chisqr / ratio_fit.redchi)),
        backgroundcolor="white",
        bbox=dict(facecolor="white", edgecolor="C1", lw=3, boxstyle="round,pad=0.5"),
        ha="left",
        va="bottom",
        fontsize=11,
        color="k",
        alpha=0.9,
    )
    fig_name = f"linearity_test_T{temperature}"
    plot_path = os.path.join(output_dir, f"{fig_name}.png")
    plt.savefig(plot_path)

    if temp_output:
        with open(os.path.join(temp_output_args, f"plot_{fig_name}.pkl"), "wb") as f:
            pickle.dump(fig, f)

    # charge resolution
    charge_hg = charge[:, 0]
    std_hg = std[:, 0]
    std_hg_err = std_err[:, 0]
    charge_lg = charge[:, 1]
    std_lg = std[:, 1]
    std_lg_err = std_err[:, 1]

    fig = plt.figure()
    charge_plot = np.linspace(3e-2, 1e4)
    stat_limit = 1 / np.sqrt(charge_plot)  # statistical limit

    hg_res = std_hg / charge_hg
    hg_res_err = err_ratio(std_hg, charge_hg, std_hg_err, std_hg)

    lg_res = std_lg / charge_lg
    lg_res_err = err_ratio(std_lg, charge_lg, std_lg_err, std_lg)
    plt.xscale("log")
    plt.yscale("log")
    plt.plot(
        charge_plot,
        stat_limit,
        color="gray",
        ls="-",
        lw=3,
        alpha=0.8,
        label="Statistical limit ",
    )
    mask = charge_hg < 3e2

    plt.errorbar(
        charge_hg[mask],
        hg_res[mask],
        xerr=std_hg[mask] / np.sqrt(npixels),
        yerr=hg_res_err[mask] / np.sqrt(npixels),
        ls="",
        marker="o",
        label=None,
        color="C0",
    )

    mask = np.invert(mask)
    plt.errorbar(
        charge_lg[mask] * ratio_fit.params["b"].value,
        lg_res[mask],
        xerr=std_lg[mask] / np.sqrt(npixels),
        yerr=lg_res_err[mask] / np.sqrt(npixels),
        ls="",
        marker="o",
        label=None,
        color="C0",
    )

    plt.xlabel(r"Charge $\overline{Q}$ [p.e.]")
    plt.ylabel(r"Charge resolution $\frac{\sigma_{Q}}{\overline{Q}}$")

    plt.xlim(3e-2, 4e3)
    plt.legend(frameon=False)
    fig_name = "charge_resolution"
    plot_path = os.path.join(output_dir, f"{fig_name}.png")
    plt.savefig(plot_path)

    if temp_output:
        with open(os.path.join(temp_output_args, f"plot_{fig_name}.pkl"), "wb") as f:
            pickle.dump(fig, f)
    plt.close("all")

    return fit_parameters, ratio, ratio_std


if __name__ == "__main__":
    main()
