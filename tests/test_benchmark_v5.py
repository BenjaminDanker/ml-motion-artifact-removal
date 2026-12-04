from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from benchmark.detection import _response_t_statistics, detection_scores
from benchmark.inputs import input_id
from benchmark.motion import MotionRun
from benchmark.semi_simulated import detection_designs, response_designs, response_glm
from benchmark.settings import BENCHMARK_V4, BENCHMARK_V5, BENCHMARKS
from config import PathsConfig


@pytest.mark.parametrize(("version", "expected"), [
    ("benchmark_v1", "e12fda912d41"),
    ("benchmark_v2", "b5c17265ef5e"),
    ("benchmark_v3", "b1dd3e1e9d79"),
    ("benchmark_v4", "5dc53014e02d"),
    ("benchmark_v5", "39a706ac28df"),
    ("benchmark_v6", "aa501846eed7"),
])
def test_legacy_benchmark_fingerprints(version: str, expected: str) -> None:
    paths = PathsConfig(raw_data_dir=Path("/benchmark-fixture/ds007420"))
    assert input_id(replace(BENCHMARKS[version], paths=paths), ()) == expected


def test_v4_custom_density_fingerprint() -> None:
    config = replace(
        BENCHMARK_V4,
        paths=PathsConfig(raw_data_dir=Path("/benchmark-fixture/ds007420")),
        simulation=replace(
            BENCHMARK_V4.simulation, artifact_rate_scale_range=(0.5, 2.0)
        ),
    )
    assert input_id(config, ()) == "eb46eb581134"


def test_detection_designs_use_a_separate_seed_stream() -> None:
    # Snapshot the v4 random draws independently of the HRF implementation.
    v4 = replace(BENCHMARK_V4, sampling_rate_hz=8)
    v5 = replace(BENCHMARK_V5, sampling_rate_hz=8)
    run = MotionRun(171, 1, Path("motion.snirf"), Path("motion_events.tsv"))
    shape = (4, 1600)
    inherited = list(response_designs(run, shape, v5))
    detected = list(detection_designs(run, shape, v5))
    repeated = list(detection_designs(run, shape, v5))
    changed = list(detection_designs(run, shape, replace(v5, random_seed=456)))
    assert len(detected) == 3
    assert len({tuple(design.onsets_sec) for design in (*inherited, *detected)}) == 6
    digest = sha256()
    for original, shared, design, again, other in zip(
        response_designs(run, shape, v4), inherited, detected, repeated, changed,
        strict=True,
    ):
        for field, values in vars(original).items():
            np.testing.assert_array_equal(values, getattr(shared, field))
        for field, values in vars(design).items():
            np.testing.assert_array_equal(values, getattr(again, field))
        for values in (original.onsets_sec, original.amplitudes):
            digest.update(values.astype("<f8").tobytes())
        assert not np.array_equal(design.onsets_sec, other.onsets_sec)
        assert 0 <= design.onsets_sec[0] <= 15
        assert design.onsets_sec[-1] + 20 <= 200
        spacing = np.diff(design.onsets_sec)
        assert ((30 <= spacing) & (spacing <= 50)).all()
        high = v5.simulation.hrf_amplitude_range_m_mm[1]
        hbo = design.amplitudes[0]
        assert ((high / 4 <= hbo) & (hbo <= high / 2)).all()
        np.testing.assert_array_equal(design.amplitudes[1], -0.3 * design.amplitudes[0])
        np.testing.assert_array_equal(
            design.regressors[1, 4:], design.regressors[0, :-4]
        )
    assert digest.hexdigest() == (
        "dee170ccf428676572c484bbc89f5ce529b062f4beab9a2847f7c6ab01536b67"
    )


def test_response_t_statistic_uses_ols_standard_error() -> None:
    regressor = np.tile([1, -1, -1, 1], 2)
    residuals = np.array([1, 1, -1, -1, -1, -1, 1, 1])
    drift = np.linspace(-1, 1, 8)
    signal = 2 * regressor + 3 + 4 * drift + residuals
    design = response_glm(regressor)

    statistics = _response_t_statistics(design, np.stack((signal, -signal)))

    # RSS is 8, residual degrees of freedom is 5, and the regressor norm is √8.
    np.testing.assert_allclose(statistics, np.array([2, -2]) * np.sqrt(5))


@pytest.mark.parametrize(("positive", "negative", "auc", "tpr"), [
    ([3, 4], [1, 2], 1, 1),
    ([1, 2], [1, 2], 0.5, 0.5),
    ([1, 1], [1, 1], 0.5, 0),
    ([1, 2], [0, 2], 0.625, 0.5),
    ([1.9, 2], [0, 2], 0.625, 0.5),
    ([np.inf], [0, 1], 1, 1),
    ([np.inf], [np.inf], 0.5, 0),
])
def test_detection_scores(
    positive: list[float], negative: list[float], auc: float, tpr: float,
) -> None:
    assert detection_scores(np.array(positive), np.array(negative)) == {
        "auc": auc, "tpr_at_5pct_fpr": tpr,
    }
