import os

import ctapipe.instrument.camera.readout
import numpy as np
from ctapipe.containers import EventType
from ctapipe.coordinates import EngineeringCameraFrame
from ctapipe.image.extractor import FixedWindowSum  # noqa: F401
from ctapipe.image.extractor import FullWaveformSum  # noqa: F401
from ctapipe.image.extractor import GlobalPeakWindowSum  # noqa: F401
from ctapipe.image.extractor import LocalPeakWindowSum  # noqa: F401
from ctapipe.image.extractor import NeighborPeakWindowSum  # noqa: F401
from ctapipe.image.extractor import SlidingWindowMaxSum  # noqa: F401
from ctapipe.image.extractor import TwoPassWindowSum  # noqa: F401
from ctapipe.visualization import CameraDisplay
from ctapipe_io_nectarcam import constants
from matplotlib import pyplot as plt
from traitlets.config.loader import Config

from ..makers.component import ChargesComponent
from ..makers.component.core import ArrayDataComponent
from ..makers.extractor.utils import CtapipeExtractor
from .dqm_summary_processor import DQMSummary

__all__ = ["ChargeIntegrationHighLowGain"]


class ChargeIntegrationHighLowGain(DQMSummary):
    """Integrate charge from event waveforms using a configurable extractor.

    Accumulates charge and peak-position statistics for both physics
    and sky-pedestal events, separated by gain channel.
    """

    def __init__(self, gaink, r0=False):
        """Initialize charge integration processor.

        Parameters
        ----------
        gaink : int
            Gain index (0 for high gain, 1 for low gain).
        r0 : bool, optional
            Whether to use r0 waveforms (default False).
        """
        self.k = gaink
        self.gain_c = "High" if gaink == 0 else "Low"

        self.Pix = None
        self.Samp = None
        self.counter_evt = None
        self.counter_ped = None
        self.counter_ff = None
        self.tel_id = None

        self.image_all = []
        self.peakpos_all = []
        self.image_ped = []
        self.peakpos_ped = []
        self.ped_all = []
        self.ped_ped = []
        self.image_ff = []
        self.peakpos_ff = []
        self.ped_ff = []
        self.image_ff_drawers = []
        self.peakpos_ff_drawers = []
        self.camera = None
        self.integrator = None
        self.pixelBAD = None
        self.image_all_stats = None
        self.image_ped_stats = None
        self.ped_all_stats = None
        self.ped_ped_stats = None
        self.peakpos_all_stats = None
        self.peakpos_ped_stats = None
        self.image_ff_stats = []
        self.peakpos_ff_stats = []
        self.ped_ff_stats = []
        self.ChargeInt_Results_Dict = {}
        self.ChargeInt_Figures_Dict = {}
        self.ChargeInt_Figures_Names_Dict = {}
        super().__init__(r0)

    def configure_for_run(self, path, Pix, Samp, Reader1, **charges_kwargs):
        """Configure the charge extractor for a new run.

        Parameters
        ----------
        path : str
            Path to the input data file.
        Pix : int
            Number of pixels.
        Samp : int
            Number of waveform samples.
        Reader1 : ctapipe_io_nectarcam.NectarCAMEventSource
            Event reader providing subarray and camera geometry.
        **charges_kwargs
            Keyword arguments for charge extraction method and
            extractor configuration (e.g. method, extractor_kwargs).
        """
        # define number of pixels and samples
        self.Pix = Pix
        self.Samp = Samp

        self.counter_evt = 0
        self.counter_ped = 0
        self.counter_ff = 0
        self.tel_id = Reader1.subarray.tel_ids[0]

        self.camera = Reader1.subarray.tel[self.tel_id].camera.geometry.transform_to(
            EngineeringCameraFrame()
        )

        self.cmap = "gnuplot2"

        self.subarray = Reader1.subarray
        subarray = Reader1.subarray
        subarray.tel[
            self.tel_id
        ].camera.readout = ctapipe.instrument.camera.readout.CameraReadout.from_name(
            "NectarCam"
        )

        geom_info = self.camera.to_table()
        self.pix_id = geom_info["pix_id"].data
        pixel_number = len(self.pix_id)
        self.pix_id = np.reshape(self.pix_id, (int(pixel_number / 7), 7))

        self.cluster_n = []
        self.pix_id_in_cluster = []

        for ii in range(self.pix_id.shape[0]):
            for jj in range(self.pix_id.shape[1]):
                self.cluster_n.append(ii)
                self.pix_id_in_cluster.append(jj)

        self.pix_id = np.reshape(self.pix_id, (pixel_number,))

        if charges_kwargs:
            extractor_kwargs = (
                ChargesComponent._get_extractor_kwargs_from_method_and_kwargs(
                    method=charges_kwargs["method"],
                    kwargs=charges_kwargs["extractor_kwargs"],
                )
            )
            self.integrator = eval(charges_kwargs["method"])(
                subarray, **extractor_kwargs
            )
        else:
            config = Config(
                {"GlobalPeakWindowSum": {"window_shift": 4, "window_width": 12}}
            )
            self.integrator = GlobalPeakWindowSum(subarray, config=config)

    def process_event(self, evt, noped):
        """Extract charge and peak position for a single event.

        Separates physics and sky-pedestal events into distinct
        accumulators.

        Parameters
        ----------
        evt : ctapipe.io.DataEventContainer
            The event container.
        noped : bool
            If True, subtract the pedestal level computed from the
            first 20 samples of the waveform.
        """
        self.pixels = evt.nectarcam.tel[self.tel_id].svc.pixel_ids
        self.pixelBADplot = evt.mon.tel[
            self.tel_id
        ].pixel_status.hardware_failing_pixels

        (
            broken_pixels_hg,
            broken_pixels_lg,
        ) = ArrayDataComponent._compute_broken_pixels_event(evt, self.pixels)
        self.all_pixel_ids = np.arange(0, constants.N_PIXELS, step=1)

        if self.k == 0:
            self.pixelBAD = broken_pixels_hg
            channel = constants.HIGH_GAIN
        if self.k == 1:
            self.pixelBAD = broken_pixels_lg
            channel = constants.LOW_GAIN

        if self.r0:
            waveform = evt.r0.tel[self.tel_id].waveform[self.k]
        else:
            # This should accommodate cases where the shape of waveforms is 2D
            # (1855,60), or 3D (2, 1855, 60) for 2-gain channels or
            # (1, 1855, 60) for single-gain channel
            waveform = evt.r1.tel[self.tel_id].waveform

        missing_or_bad_pixels = np.setdiff1d(self.all_pixel_ids, self.pixels)

        waveform = waveform[self.pixels]

        ped = np.mean(waveform[:, 20])
        if noped:
            waveform = waveform - ped

        try:
            output = CtapipeExtractor.get_image_peak_time(
                self.integrator(
                    waveforms=waveform,
                    tel_id=self.tel_id,
                    selected_gain_channel=channel,
                    broken_pixels=self.pixelBAD,
                )
            )
        except IndexError:
            waveform = waveform[np.newaxis, :]
            output = CtapipeExtractor.get_image_peak_time(
                self.integrator(
                    waveforms=waveform,
                    tel_id=self.tel_id,
                    selected_gain_channel=channel,
                    broken_pixels=self.pixelBAD,
                )
            )

        image = output[0]
        peakpos = output[1]

        if len(missing_or_bad_pixels) > 0:
            # Sort the indices in ascending order
            sorted_indices = np.sort(missing_or_bad_pixels)
            # Insert zeros at all specified indices in one call
            image = np.insert(image, sorted_indices, 0)
            peakpos = np.insert(peakpos, sorted_indices, 0)

        if np.any(np.isnan(image) | np.isinf(image)):
            image[np.isnan(image) | np.isinf(image)] = np.zeros_like(
                image[np.isnan(image) | np.isinf(image)]
            )

        if evt.trigger.event_type == EventType.SKY_PEDESTAL:
            # count sky peds, event id 2
            self.counter_ped += 1
            self.image_ped.append(image)
            self.peakpos_ped.append(peakpos)
            self.ped_ped.append(ped)
        elif evt.trigger.event_type == EventType.SUBARRAY:
            # count standard physics stereo events, event id 32
            self.counter_evt += 1
            self.image_all.append(image)
            self.peakpos_all.append(peakpos)
            self.ped_all.append(ped)
        elif evt.trigger.event_type == EventType.FLATFIELD:
            self.counter_ff += 1
            self.image_ff.append(image)
            self.peakpos_ff.append(peakpos)
            self.ped_ff.append(ped)
            self.image_ff_drawers.append(
                image.reshape(constants.N_MODULES, constants.N_PIXELS_MODULE)
                .mean(axis=1)
                .transpose()
            )
            self.peakpos_ff_drawers.append(
                peakpos.reshape(constants.N_MODULES, constants.N_PIXELS_MODULE)
                .mean(axis=1)
                .transpose()
            )
        # TODO: add ids for other event types, e.g., dark pedestals
        # TODO: this else is wrong, we should have a separate counter
        # for other event types, e.g., dark pedestals. It has to be implemented.
        else:
            self.counter_evt += 1
            self.image_all.append(image)
            self.peakpos_all.append(peakpos)
            self.ped_all.append(ped)

    def finish_run(self):
        """Compute final charge and peak-position statistics.

        Calculates average, median, std, and RMS over all accumulated
        events for both physics and pedestal data.
        """
        self.peakpos_all = np.array(self.peakpos_all, dtype=float)
        if self.peakpos_all.size:
            self.peakpos_all_stats = {
                "average": np.mean(self.peakpos_all, axis=0),
                "std": np.std(self.peakpos_all, axis=0),
            }

        if self.counter_ped > 0:
            self.peakpos_ped = np.array(self.peakpos_ped, dtype=float)
            if self.peakpos_ped.size:
                self.peakpos_ped_stats = {
                    "average": np.mean(self.peakpos_ped, axis=0),
                    "std": np.std(self.peakpos_ped, axis=0),
                }

        # rms, percentile, mean deviation, median, mean,
        self.image_all = np.array(self.image_all, dtype=float)
        if self.image_all.size:
            self.image_all_stats = {
                "average": np.mean(self.image_all, axis=0),
                "median": np.median(self.image_all, axis=0),
                "std": np.std(self.image_all, axis=0),
                "rms": np.sqrt(np.sum(self.image_all**2, axis=0)),
            }

        self.ped_all = np.array(self.ped_all, dtype=float)
        if self.ped_all.size:
            self.ped_all_stats = {
                "average": np.mean(self.ped_all, axis=0),
                "median": np.median(self.ped_all, axis=0),
                "std": np.std(self.ped_all, axis=0),
                "rms": np.sqrt(np.sum(self.ped_all**2, axis=0)),
            }

        if self.counter_ped > 0:
            self.image_ped = np.array(self.image_ped, dtype=float)
            if self.image_ped.size:
                self.image_ped_stats = {
                    "average": np.mean(self.image_ped, axis=0),
                    "median": np.median(self.image_ped, axis=0),
                    "std": np.std(self.image_ped, axis=0),
                    "rms": np.sqrt(np.sum(self.image_ped**2, axis=0)),
                }

            self.ped_ped = np.array(self.ped_ped, dtype=float)
            if self.ped_ped.size:
                self.ped_ped_stats = {
                    "average": np.mean(self.ped_ped, axis=0),
                    "median": np.median(self.ped_ped, axis=0),
                    "std": np.std(self.ped_ped, axis=0),
                    "rms": np.sqrt(np.sum(self.ped_ped**2, axis=0)),
                }

        if self.counter_ff > 0:
            self.image_ff = np.array(self.image_ff, dtype=float)
            if self.image_ff.size:
                self.image_ff_stats = {
                    "average": np.mean(self.image_ff, axis=0),
                    "median": np.median(self.image_ff, axis=0),
                    "std": np.std(self.image_ff, axis=0),
                    "rms": np.sqrt(np.sum(self.image_ff**2, axis=0)),
                }

            self.peakpos_ff = np.array(self.peakpos_ff, dtype=float)
            if self.peakpos_ff.size:
                self.peakpos_ff_stats = {
                    "average": np.mean(self.peakpos_ff, axis=0),
                    "std": np.std(self.peakpos_ff, axis=0),
                }

            self.ped_ff = np.array(self.ped_ff, dtype=float)
            if self.ped_ff.size:
                self.ped_ff_stats = {
                    "average": np.mean(self.ped_ff, axis=0),
                    "median": np.median(self.ped_ff, axis=0),
                    "std": np.std(self.ped_ff, axis=0),
                    "rms": np.sqrt(np.sum(self.ped_ff**2, axis=0)),
                }

            self.image_ff_drawers = np.array(self.image_ff_drawers, dtype=float).T
            self.peakpos_ff_drawers = np.array(self.peakpos_ff_drawers, dtype=float).T

    def get_results(self):
        """Return the charge integration results dictionary.

        Returns
        -------
        dict
            Dictionary mapping stat keys (e.g.
            CHARGE-INTEGRATION-IMAGE-ALL-AVERAGE-HIGH-GAIN) to the corresponding
            pixel-wise arrays.
        """
        if self.counter_evt > 0:
            for k, v in self.image_all_stats.items():
                self.ChargeInt_Results_Dict[
                    (
                        f"CHARGE-INTEGRATION-IMAGE-ALL-{k.upper()}-"
                        f"{self.gain_c.upper()}-GAIN"
                    )
                ] = v

            for k, v in self.ped_all_stats.items():
                self.ChargeInt_Results_Dict[
                    f"PED-INTEGRATION-IMAGE-ALL-{k.upper()}-{self.gain_c.upper()}-GAIN"
                ] = v

            for k, v in self.peakpos_all_stats.items():
                self.ChargeInt_Results_Dict[
                    f"PEAKPOS-ALL-{k.upper()}-{self.gain_c.upper()}-GAIN"
                ] = v

        if self.counter_ped > 0:
            for k, v in self.image_ped_stats.items():
                self.ChargeInt_Results_Dict[
                    (
                        f"CHARGE-INTEGRATION-PED-ALL-{k.upper()}-"
                        f"{self.gain_c.upper()}-GAIN"
                    )
                ] = v

            for k, v in self.ped_ped_stats.items():
                self.ChargeInt_Results_Dict[
                    f"PED-INTEGRATION-PED-ALL-{k.upper()}-{self.gain_c.upper()}-GAIN"
                ] = v

            for k, v in self.peakpos_ped_stats.items():
                self.ChargeInt_Results_Dict[
                    f"PEAKPOS-PED-ALL-{k.upper()}-{self.gain_c.upper()}-GAIN"
                ] = v

        if self.counter_ff > 0:
            for k, v in self.image_ff_stats.items():
                self.ChargeInt_Results_Dict[
                    (
                        f"CHARGE-INTEGRATION-FF-ALL-{k.upper()}-"
                        f"{self.gain_c.upper()}-GAIN"
                    )
                ] = v

            for k, v in self.ped_ff_stats.items():
                self.ChargeInt_Results_Dict[
                    f"PED-INTEGRATION-FF-ALL-{k.upper()}-{self.gain_c.upper()}-GAIN"
                ] = v

            for k, v in self.peakpos_ff_stats.items():
                self.ChargeInt_Results_Dict[
                    f"PEAKPOS-FF-ALL-{k.upper()}-{self.gain_c.upper()}-GAIN"
                ] = v

            self.ChargeInt_Results_Dict[
                f"CHARGE-INTEGRATION-FF-DRAWERS-ALL-{self.gain_c.upper()}-GAIN"
            ] = self.image_ff_drawers

            self.ChargeInt_Results_Dict[
                f"PEAKPOS-FF-DRAWERS-ALL-{self.gain_c.upper()}-GAIN"
            ] = self.peakpos_ff_drawers

        return self.ChargeInt_Results_Dict

    def _plot_camera_image(self, image, title, text, filename, key, fig_path):
        """Create and save a camera image plot for charge or peak data.

        Parameters
        ----------
        image : ndarray
            Pixel-wise data to display.
        title : str
            Plot title.
        text : str
            Label text for the colorbar axis.
        filename : str
            Output filename.
        key : str
            Dictionary key for storing the figure and path.
        fig_path : str
            Directory to save the figure file.
        """
        fig, disp = plt.subplots()
        image[self.pixelBADplot[0]] = 0
        disp = CameraDisplay(geometry=self.camera)
        disp.image = image
        disp.cmap = plt.cm.coolwarm
        disp.axes.text(2, -0.8, text, fontsize=12, rotation=90)
        disp.add_colorbar()
        plt.title(title)
        full_path = os.path.join(fig_path, filename)
        self.ChargeInt_Figures_Dict[key] = fig
        self.ChargeInt_Figures_Names_Dict[key] = full_path
        plt.close()

    def _plot_trends_charge_peakpos(self, trend, title, filename, key, fig_path):
        """Generate trend plots of charge and peak position per-drawer mean values.

        Parameters
        ----------
        trend : ndarray
            Drawer-wise data to display. Shape: (n_drawers, n_events).
        title : str
            Plot title.
        filename : str
            Output filename.
        key : str
            Dictionary key for storing the figure and path.
        fig_path : str
            Directory to save the figure file.
        """

        fig, ax = plt.subplots()
        for i in range(trend.shape[0]):
            ax.plot(np.arange(trend.shape[1]), trend[i, :], color="blue", alpha=0.5)

        ax.set_xlabel("Event number")
        ax.set_ylabel("Value")
        ax.set_title(title)

        full_path = os.path.join(fig_path, filename)
        self.ChargeInt_Figures_Dict[key] = fig
        self.ChargeInt_Figures_Names_Dict[key] = full_path
        plt.close()

    def _plot_charge_spectrum(
        self,
        image,
        pixels,
        all_pixel_ids,
        indexes_bad_pixels,
        title,
        filename,
        key,
        fig_path,
    ):
        """Generate charge spectrum plots.

        Parameters
        ----------

        image : ndarray
            Pixel-wise data to display in the histogram. Shape: (n_events, n_pixels).
        pixels : ndarray
            Array with pixels in the camera.
        all_pixel_ids : ndarray
            Array with all pixels indexes.
        indexes_bad_pixels : ndarray
            Array with bad pixels indexes.
        title : str
            Plot title.
        filename : str
            Output filename.
        key : str
            Dictionary key for storing the figure and path.
        fig_path : str
            Directory to save the figure file.
        """
        fig, _ = plt.subplots()
        for i in range(image.shape[1]):
            if i not in indexes_bad_pixels:
                plt.hist(
                    image[:, i],
                    100,
                    fill=False,
                    density=True,
                    stacked=True,
                    linewidth=1,
                    log=True,
                    alpha=0.01,
                )
        plt.hist(
            np.mean(
                image[:, ~np.isin(all_pixel_ids, indexes_bad_pixels)],
                axis=1,
            ),
            100,
            color="r",
            linewidth=1,
            log=True,
            alpha=1,
            label="Camera average",
        )
        plt.legend(loc="upper right")
        plt.xlabel("Charge (DC)")
        plt.title(title)

        full_path = os.path.join(fig_path, filename)
        self.ChargeInt_Figures_Dict[key] = fig
        self.ChargeInt_Figures_Names_Dict[key] = full_path

        plt.close(fig)

    def plot_results(self, name, fig_path):
        """Generate all charge integration camera images and spectra.

        Parameters
        ----------
        name : str
            Run name prefix for output filenames.
        fig_path : str
            Directory path for saving figure files.

        Returns
        -------
        tuple of dict
            (figures_dict, filenames_dict) mapping plot keys to
            matplotlib figures and their save paths.
        """
        if self.counter_evt > 0:
            # Charge integration MEAN plot
            image = self.image_all_stats["average"]
            text = f"{self.gain_c} gain integrated charge (DC)"
            title = f"Charge Integration Mean {self.gain_c} Gain (ALL)"
            filename = name + f"_ChargeInt_Mean_{self.gain_c}Gain_All.png"
            key = f"CHARGE-INTEGRATION-IMAGE-ALL-AVERAGE-{self.gain_c.upper()}-GAIN"
            self._plot_camera_image(image, title, text, filename, key, fig_path)

            # Charge integration MEDIAN plot
            image = self.image_all_stats["median"]
            text = f"{self.gain_c} gain integrated charge (DC)"
            title = f"Charge Integration Median {self.gain_c} Gain (ALL)"
            filename = name + f"_ChargeInt_Median_{self.gain_c}Gain_All.png"
            key = f"CHARGE-INTEGRATION-IMAGE-ALL-MEDIAN-{self.gain_c.upper()}-GAIN"
            self._plot_camera_image(image, title, text, filename, key, fig_path)

            # Charge integration STD plot
            image = self.image_all_stats["std"]
            text = f"{self.gain_c} gain integrated charge (DC)"
            title = f"Charge Integration STD {self.gain_c} Gain (ALL)"
            filename = name + f"_ChargeInt_Std_{self.gain_c}Gain_All.png"
            key = f"CHARGE-INTEGRATION-IMAGE-ALL-STD-{self.gain_c.upper()}-GAIN"
            self._plot_camera_image(image, title, text, filename, key, fig_path)

            # Charge integration RMS plot
            image = self.image_all_stats["rms"]
            text = f"{self.gain_c} gain integrated charge (DC)"
            title = f"Charge Integration RMS {self.gain_c} Gain (ALL)"
            filename = name + f"_ChargeInt_Rms_{self.gain_c}Gain_All.png"
            key = f"CHARGE-INTEGRATION-IMAGE-ALL-RMS-{self.gain_c.upper()}-GAIN"
            self._plot_camera_image(image, title, text, filename, key, fig_path)

            # Peak position MEAN plot
            image = self.peakpos_all_stats["average"]
            text = f"{self.gain_c} gain peak time (s)"
            title = f"Peak time position Mean {self.gain_c} Gain (ALL)"
            filename = name + f"_PeakPos_Mean_{self.gain_c}Gain_All.png"
            key = f"PEAKPOS-ALL-AVERAGE-{self.gain_c.upper()}-GAIN"
            self._plot_camera_image(image, title, text, filename, key, fig_path)

            # Peak position STD plot
            image = self.peakpos_all_stats["std"]
            text = f"{self.gain_c} gain peak time (s)"
            title = f"Peak time position Std {self.gain_c} Gain (ALL)"
            filename = name + f"_PeakPos_Std_{self.gain_c}Gain_All.png"
            key = f"PEAKPOS-ALL-STD-{self.gain_c.upper()}-GAIN"
            self._plot_camera_image(image, title, text, filename, key, fig_path)

        if self.counter_ped > 0:
            image = self.image_ped_stats["average"]
            text = f"{self.gain_c} gain integrated charge (DC)"
            title = f"Charge Integration Mean {self.gain_c} Gain (PED)"
            filename = name + f"_ChargeInt_Mean_{self.gain_c}Gain_Ped.png"
            key = f"CHARGE-INTEGRATION-IMAGE-PED-AVERAGE-{self.gain_c.upper()}-GAIN"
            self._plot_camera_image(image, title, text, filename, key, fig_path)

            image = self.image_ped_stats["median"]
            text = f"{self.gain_c} gain integrated charge (DC)"
            title = f"Charge Integration Median {self.gain_c} Gain (PED)"
            filename = name + f"_ChargeInt_Median_{self.gain_c}Gain_Ped.png"
            key = f"CHARGE-INTEGRATION-IMAGE-PED-MEDIAN-{self.gain_c.upper()}-GAIN"
            self._plot_camera_image(image, title, text, filename, key, fig_path)

            image = self.image_ped_stats["std"]
            text = f"{self.gain_c} gain integrated charge (DC)"
            title = f"Charge Integration STD {self.gain_c} Gain (PED)"
            filename = name + f"_ChargeInt_Std_{self.gain_c}Gain_Ped.png"
            key = f"CHARGE-INTEGRATION-IMAGE-PED-STD-{self.gain_c.upper()}-GAIN"
            self._plot_camera_image(image, title, text, filename, key, fig_path)

            image = self.image_ped_stats["rms"]
            text = f"{self.gain_c} gain integrated charge (DC)"
            title = f"Charge Integration RMS {self.gain_c} Gain (PED)"
            filename = name + f"_ChargeInt_Rms_{self.gain_c}Gain_Ped.png"
            key = f"CHARGE-INTEGRATION-IMAGE-PED-RMS-{self.gain_c.upper()}-GAIN"
            self._plot_camera_image(image, title, text, filename, key, fig_path)

            image = self.peakpos_ped_stats["average"]
            text = f"{self.gain_c} gain peak time (s)"
            title = f"Peak time position Mean {self.gain_c} Gain (PED)"
            filename = name + f"_PeakPos_Mean_{self.gain_c}Gain_Ped.png"
            key = f"PEAKPOS-PED-ALL-AVERAGE-{self.gain_c.upper()}-GAIN"
            self._plot_camera_image(image, title, text, filename, key, fig_path)

            image = self.peakpos_ped_stats["std"]
            text = f"{self.gain_c} gain peak time (s)"
            title = f"Peak time position Std {self.gain_c} Gain (PED)"
            filename = name + f"_PeakPos_Std_{self.gain_c}Gain_Ped.png"
            key = f"PEAKPOS-PED-ALL-STD-{self.gain_c.upper()}-GAIN"
            self._plot_camera_image(image, title, text, filename, key, fig_path)

        if self.counter_ff > 0:
            # Charge integration MEAN plot
            image = self.image_ff_stats["average"]
            text = f"{self.gain_c} gain integrated charge (DC)"
            title = f"Charge Integration Mean {self.gain_c} Gain (FF)"
            filename = name + f"_ChargeInt_Mean_{self.gain_c}Gain_FF.png"
            key = f"CHARGE-INTEGRATION-IMAGE-FF-AVERAGE-{self.gain_c.upper()}-GAIN"
            self._plot_camera_image(image, title, text, filename, key, fig_path)

            # Charge integration MEDIAN plot
            image = self.image_ff_stats["median"]
            text = f"{self.gain_c} gain integrated charge (DC)"
            title = f"Charge Integration Median {self.gain_c} Gain (FF)"
            filename = name + f"_ChargeInt_Median_{self.gain_c}Gain_FF.png"
            key = f"CHARGE-INTEGRATION-IMAGE-FF-MEDIAN-{self.gain_c.upper()}-GAIN"
            self._plot_camera_image(image, title, text, filename, key, fig_path)

            # Charge integration STD plot
            image = self.image_ff_stats["std"]
            text = f"{self.gain_c} gain integrated charge (DC)"
            title = f"Charge Integration STD {self.gain_c} Gain (FF)"
            filename = name + f"_ChargeInt_Std_{self.gain_c}Gain_FF.png"
            key = f"CHARGE-INTEGRATION-IMAGE-FF-STD-{self.gain_c.upper()}-GAIN"
            self._plot_camera_image(image, title, text, filename, key, fig_path)

            # Charge integration RMS plot
            image = self.image_ff_stats["rms"]
            text = f"{self.gain_c} gain integrated charge (DC)"
            title = f"Charge Integration RMS {self.gain_c} Gain (FF)"
            filename = name + f"_ChargeInt_Rms_{self.gain_c}Gain_FF.png"
            key = f"CHARGE-INTEGRATION-IMAGE-FF-RMS-{self.gain_c.upper()}-GAIN"
            self._plot_camera_image(image, title, text, filename, key, fig_path)

            # Peak position MEAN plot
            image = self.peakpos_ff_stats["average"]
            text = f"{self.gain_c} gain peak time (s)"
            title = f"Peak time position Mean {self.gain_c} Gain (FF)"
            filename = name + f"_PeakPos_Mean_{self.gain_c}Gain_FF.png"
            key = f"PEAKPOS-FF-AVERAGE-{self.gain_c.upper()}-GAIN"
            self._plot_camera_image(image, title, text, filename, key, fig_path)

            # Peak position STD plot
            image = self.peakpos_ff_stats["std"]
            text = f"{self.gain_c} gain peak time (s)"
            title = f"Peak time position Std {self.gain_c} Gain (FF)"
            filename = name + f"_PeakPos_Std_{self.gain_c}Gain_FF.png"
            key = f"PEAKPOS-FF-STD-{self.gain_c.upper()}-GAIN"
            self._plot_camera_image(image, title, text, filename, key, fig_path)

        indexes_bad_pixels = np.where(self.pixelBADplot[0] == True)[0]

        # Charge integration SPECTRUM
        if self.counter_evt > 0:
            title = "Charge spectrum %s gain (ALL)" % self.gain_c
            filename = name + "_Charge_Spectrum_%sGain_All.png" % self.gain_c
            key = "CHARGE-INTEGRATION-SPECTRUM-ALL-%s-GAIN" % self.gain_c
            self._plot_charge_spectrum(
                self.image_all,
                self.pixels,
                self.all_pixel_ids,
                indexes_bad_pixels,
                title,
                filename,
                key,
                fig_path,
            )

        if self.counter_ped > 0:
            title = "Charge spectrum %s gain (PED)" % self.gain_c
            filename = name + "_Charge_Spectrum_%sGain_Ped.png" % self.gain_c
            key = "CHARGE-INTEGRATION-SPECTRUM-PED-%s-GAIN" % self.gain_c
            self._plot_charge_spectrum(
                self.image_ped,
                self.pixels,
                self.all_pixel_ids,
                indexes_bad_pixels,
                title,
                filename,
                key,
                fig_path,
            )

        if self.counter_ff > 0:
            title = "Charge spectrum %s gain (FF)" % self.gain_c
            filename = name + "_Charge_Spectrum_%sGain_FF.png" % self.gain_c
            key = "CHARGE-INTEGRATION-SPECTRUM-FF-%s-GAIN" % self.gain_c
            self._plot_charge_spectrum(
                self.image_ff,
                self.pixels,
                self.all_pixel_ids,
                indexes_bad_pixels,
                title,
                filename,
                key,
                fig_path,
            )

            # Per-drawer trend plots for charge
            title = f"Charge per-drawer trend {self.gain_c} Gain (FF)"
            filename = name + f"_ChargePerDrawerTrend_{self.gain_c}Gain_FF.png"
            key = f"CHARGE-PER-DRAWER-TREND-{self.gain_c.upper()}-GAIN-FF"
            self._plot_trends_charge_peakpos(
                self.image_ff_drawers, title, filename, key, fig_path
            )

            # Per-drawer trend plots for peak position
            title = f"Peak position per-drawer trend {self.gain_c} Gain (FF)"
            filename = name + f"_PeakPosPerDrawerTrend_{self.gain_c}Gain_FF.png"
            key = f"PEAKPOS-PER-DRAWER-TREND-{self.gain_c.upper()}-GAIN-FF"
            self._plot_trends_charge_peakpos(
                self.peakpos_ff_drawers, title, filename, key, fig_path
            )

        return self.ChargeInt_Figures_Dict, self.ChargeInt_Figures_Names_Dict
