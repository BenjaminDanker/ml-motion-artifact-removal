"""Beer–Lambert conversion for synthetic optical density changes."""

from functools import lru_cache

import numpy as np
from cedalion import nirs, xrutils


@lru_cache
def od_to_hemoglobin_matrix(wavelengths: tuple[float, float]) -> np.ndarray:
    """Return the HbO/HbR by wavelength matrix in M·mm with unit DPF."""
    if len(wavelengths) != 2 or wavelengths[0] == wavelengths[1]:
        raise ValueError("Expected two distinct wavelengths for artifact conversion.")
    extinction = nirs.get_extinction_coefficients("prahl", np.asarray(wavelengths))
    inverse = xrutils.pinv(extinction).sel(chromo=["HbO", "HbR"])
    # With unit DPF, od2conc divides by 1 mm. Preprocessing restores that mm.
    matrix = inverse.transpose("chromo", "wavelength").pint.to("M * mm")
    values = matrix.pint.dequantify().to_numpy()
    values.setflags(write=False)
    return values
