"""Register versions and resolve names without importing stage dependencies."""

import re
from collections.abc import Iterable

from methods.base import Version
from methods.cbsi.versions import VERSIONS as CBSI_VERSIONS
from methods.lstm.versions import VERSIONS as LSTM_VERSIONS
from methods.mcunet.versions import (
    CHANNEL_ATTENTION_DENSE,
    CHANNEL_ATTENTION_IMU_CLEAN,
    CHANNEL_ATTENTION_SENSOR_CHECKED,
)
from methods.mcunet.versions import VERSIONS as MCUNET_VERSIONS
from methods.none.versions import VERSIONS as NONE_VERSIONS
from methods.pca.versions import VERSIONS as PCA_VERSIONS
from methods.sensor_checked import TWIN_SUFFIX, sensor_checked_twins
from methods.splinesg.versions import VERSIONS as SPLINESG_VERSIONS
from methods.tddr.versions import VERSIONS as TDDR_VERSIONS
from methods.transformer.versions import VERSIONS as TRANSFORMER_VERSIONS
from methods.unet.versions import VERSIONS as UNET_VERSIONS
from methods.wavelet.versions import VERSIONS as WAVELET_VERSIONS

VERSION_NAME = re.compile(r"^[a-z0-9]+_v[0-9]+_[a-z0-9]+(-[a-z0-9]+)*$")


class VersionRegistry:
    """Collect versions and resolve exact names or unique prefixes."""

    def __init__(self, versions: Iterable[Version] = ()) -> None:
        self._versions: dict[str, Version] = {}
        for version in versions:
            self.register(version)

    def register(self, version: Version) -> None:
        if not VERSION_NAME.fullmatch(version.name):
            raise ValueError(
                f"Invalid version name {version.name!r}. "
                "Use <family>_v<N>_<kebab-case-descriptor>."
            )
        if version.family != version.name.split("_", 1)[0]:
            raise ValueError(
                f"Version {version.name!r} does not match family {version.family!r}."
            )
        if version.name in self._versions:
            raise ValueError(f"Duplicate version name {version.name!r}.")
        self._versions[version.name] = version

    def versions(self) -> tuple[Version, ...]:
        return tuple(self._versions.values())

    def lookup(self, name: str) -> Version:
        if name in self._versions:
            return self._versions[name]
        # A prefix may not stop inside a version number: unet_v1 is not unet_v10.
        matches = [
            key for key in self._versions
            if name and key.startswith(name)
            and not (name[-1].isdigit() and key[len(name):][:1].isdigit())
        ]
        # Keep original prefixes usable when they also match the derived twin.
        matched_names = set(matches)
        matches = [
            key for key in matches
            if not (
                key.endswith(TWIN_SUFFIX)
                and key.removesuffix(TWIN_SUFFIX) in matched_names
            )
        ]
        if len(matches) == 1:
            return self._versions[matches[0]]
        if matches:
            error = f"Ambiguous version prefix {name!r} (matches {', '.join(matches)})."
        else:
            error = f"Unknown version {name!r}."
        known = ", ".join(self._versions) or "(none)"
        raise ValueError(f"{error} Known versions: {known}.")


ORIGINAL_VERSIONS = (
    *LSTM_VERSIONS,
    *UNET_VERSIONS,
    *MCUNET_VERSIONS,
    *TRANSFORMER_VERSIONS,
    *TDDR_VERSIONS,
    *SPLINESG_VERSIONS,
    *WAVELET_VERSIONS,
    *CBSI_VERSIONS,
    *PCA_VERSIONS,
    *NONE_VERSIONS,
)
REGISTRY = VersionRegistry((
    *ORIGINAL_VERSIONS,
    *sensor_checked_twins(
        ORIGINAL_VERSIONS,
        CHANNEL_ATTENTION_SENSOR_CHECKED.background_datasets,
        exclude={
            CHANNEL_ATTENTION_DENSE.name,
            CHANNEL_ATTENTION_IMU_CLEAN.name,
            CHANNEL_ATTENTION_SENSOR_CHECKED.name,
        },
    ),
))
