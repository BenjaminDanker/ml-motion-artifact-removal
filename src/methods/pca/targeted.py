"""Run Cedalion's targeted PCA on both wavelengths of optical density."""

import numpy as np
from cedalion import units
from cedalion.dataclasses import build_timeseries
from cedalion.sigproc.motion_correct import motion_correct_PCA_recurse
from cedalion.sigproc.quality import id_motion, id_motion_refine

from methods.base import ChromophoreDenoiser
from preprocessing.hemoglobin import od_to_hemoglobin_matrix

MOTION_SECONDS = 0.5
MASK_SECONDS = 1
STDEV_THRESHOLD = 20
AMPLITUDE_THRESHOLD = 5
VARIANCE_FRACTION = 0.97
MAX_ITERATIONS = 5


class TargetedPCADenoiser(ChromophoreDenoiser):
    """Correct Yücel et al. (2014) motion segments jointly across channels."""

    requires_wavelengths = True

    def supports_sampling_rate(self, sampling_rate_hz: float) -> bool:
        return bool(np.isfinite(sampling_rate_hz) and sampling_rate_hz > 1)

    def minimum_samples(self, sampling_rate_hz: float) -> int:
        # Cedalion's convolution needs at least the length of its mask kernel.
        return 2 * round(MASK_SECONDS * sampling_rate_hz) + 1

    def denoise_run(
        self, hbo: np.ndarray, hbr: np.ndarray, channel_labels: np.ndarray,
        sampling_rate_hz: float, *, signal_seconds: list[float] | None = None,
        wavelengths: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if wavelengths is None or len(wavelengths) != 2:
            raise ValueError("Targeted PCA requires the run's two wavelengths in nm.")
        wavelengths = np.asarray(wavelengths, dtype=float)
        if (
            hbo.ndim != 2 or hbo.shape != hbr.shape or not hbo.shape[0]
            or len(channel_labels) != hbo.shape[0]
        ):
            raise ValueError("Expected matching HbO and HbR rows with channel labels.")
        if (
            not self.supports_sampling_rate(sampling_rate_hz)
            or hbo.shape[1] < self.minimum_samples(sampling_rate_hz)
        ):
            raise ValueError(
                "The sampling rate or run length is too low for targeted PCA."
            )

        first, second = map(float, wavelengths)
        conversion = od_to_hemoglobin_matrix((first, second))
        concentrations = np.stack((hbo.T, hbr.T), axis=-1)
        # Flat channels would stop the PCA for the whole run; pass them through.
        varying = (concentrations.std(axis=0) > 0).all(axis=-1)
        if varying.sum() < 2:
            return hbo.copy(), hbr.copy()
        corrected_hbo, corrected_hbr = self._correct(
            concentrations[:, varying], conversion, np.asarray(channel_labels)[varying],
            wavelengths, sampling_rate_hz,
        )
        output_hbo, output_hbr = hbo.astype(float), hbr.astype(float)
        output_hbo[varying], output_hbr[varying] = corrected_hbo, corrected_hbr
        return output_hbo, output_hbr

    @staticmethod
    def _correct(
        concentrations: np.ndarray, conversion: np.ndarray, channel_labels: np.ndarray,
        wavelengths: np.ndarray, sampling_rate_hz: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run the recursion on (time, channel, chromophore) concentrations."""
        optical_density = concentrations @ np.linalg.inv(conversion).T
        series = build_timeseries(
            optical_density, ["time", "channel", "wavelength"],
            np.arange(len(concentrations)) / sampling_rate_hz, channel_labels,
            value_units=None, time_units="s",
            other_coords={
                "wavelength": wavelengths,
                "source": ("channel", channel_labels),
            },
        )

        detection = (
            MOTION_SECONDS * units.s, MASK_SECONDS * units.s,
            STDEV_THRESHOLD, AMPLITUDE_THRESHOLD,
        )
        clean, _ = id_motion_refine(id_motion(series, *detection), "all")
        included = np.r_[clean.values[0], clean.values[:-1]]
        for _ in range(MAX_ITERATIONS):
            # Cedalion 25.1 tests for clean samples in its recursion guard.
            # Check that there are motion samples with usable variance too.
            motion = series.values[~included]
            if (
                not included.any() or len(motion) < 2
                or np.any(motion.std(axis=0) == 0)
            ):
                break
            series, _, _, clean = motion_correct_PCA_recurse(
                series, *detection, nSV=VARIANCE_FRACTION, maxIter=1,
            )
            included = clean.values
            # Cedalion returns channel-first but its PCA expects time-first.
            series = series.sel(
                channel=channel_labels, wavelength=wavelengths
            ).transpose("time", "channel", "wavelength")

        corrected = series.values @ conversion.T
        return corrected[..., 0].T, corrected[..., 1].T
