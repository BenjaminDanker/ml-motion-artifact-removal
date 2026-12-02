"""Extract and sample motion artifacts from preprocessed HbO recordings."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from datasets.ds007420 import MOTION_WINDOW_SEC

BASELINE_SEC = 2
QUIET_MARGIN_SEC = 3
TAIL_SEC = 3


@dataclass(frozen=True)
class ArtifactSegment:
    """Baseline-subtracted samples, including a tail after the event window."""

    samples: np.ndarray
    window_samples: int
    subject: int
    run: int
    event_index: int
    channel: str


@dataclass(frozen=True)
class ArtifactBank:
    """Ragged segments and the number of source events per subject."""

    segments: tuple[ArtifactSegment, ...]
    event_counts: dict[int, int]
    sampling_rate_hz: float

    @cached_property
    def by_subject(self) -> dict[int, list[ArtifactSegment]]:
        """Group segments for balanced sampling and counts."""
        groups: dict[int, list[ArtifactSegment]] = {}
        for segment in self.segments:
            groups.setdefault(segment.subject, []).append(segment)
        return groups

    @cached_property
    def subjects(self) -> tuple[int, ...]:
        """Subjects with at least one sampleable segment."""
        return tuple(sorted(self.by_subject))

    def sample(self, rng: np.random.Generator) -> ArtifactSegment:
        """Choose a subject, then one of that subject's segments uniformly."""
        segments = self.by_subject[self.subjects[rng.integers(len(self.subjects))]]
        return segments[rng.integers(len(segments))]

    def summary(self) -> dict[str, object]:
        """Count source events, retained events and segments."""
        by_subject = {}
        for subject, events in self.event_counts.items():
            segments = self.by_subject.get(subject, [])
            by_subject[subject] = {
                "events": events,
                "events_kept": len({(s.run, s.event_index) for s in segments}),
                "segments_kept": len(segments),
            }
        return {
            "events": sum(self.event_counts.values()),
            "events_kept": sum(row["events_kept"] for row in by_subject.values()),
            "segments_kept": len(self.segments),
            "per_subject": by_subject,
        }


def extract_segments(
    time: np.ndarray,
    hbo: np.ndarray,
    onsets: np.ndarray,
    channel_labels: np.ndarray,
    subject: int,
    run: int,
    *,
    power_factor: float,
) -> list[ArtifactSegment]:
    """Keep distinct movement windows with high first-difference power."""
    if not np.isfinite(power_factor) or power_factor < 0:
        raise ValueError("Artifact bank power factor must be finite and nonnegative.")
    starts, stops = onsets + MOTION_WINDOW_SEC[0], onsets + MOTION_WINDOW_SEC[1]
    quiet = np.ones(time.size, dtype=bool)
    for start, stop in zip(starts, stops, strict=True):
        quiet &= (time < start - QUIET_MARGIN_SEC) | (time > stop + QUIET_MARGIN_SEC)
    quiet_pairs = quiet[:-1] & quiet[1:]
    if not quiet_pairs.any():
        return []
    power = np.diff(hbo, axis=0) ** 2
    minimum_power = power_factor * power[quiet_pairs].mean(axis=0)

    segments = []
    order = np.argsort(starts, kind="stable")
    for position, index in enumerate(order):
        start, stop = starts[index], stops[index]
        baseline_start = start - BASELINE_SEC
        if baseline_start < time[0] or stop > time[-1]:
            continue
        # The tail must not reach the next movement, nor the baseline the last one.
        if position + 1 < order.size and stop + TAIL_SEC >= starts[order[position + 1]]:
            continue
        if position > 0 and stops[order[position - 1]] >= baseline_start:
            continue
        pre, first = time.searchsorted([baseline_start, start])
        end, tail_end = time.searchsorted([stop, stop + TAIL_SEC], side="right")
        if pre == first or end - first < 2:
            continue
        window_power = power[first:end - 1].mean(axis=0)
        active = np.flatnonzero((window_power > 0) & (window_power >= minimum_power))
        for channel in active:
            samples = hbo[first:tail_end, channel] - np.median(hbo[pre:first, channel])
            segments.append(ArtifactSegment(
                samples, end - first, subject, run, int(index),
                str(channel_labels[channel]),
            ))
    return segments
