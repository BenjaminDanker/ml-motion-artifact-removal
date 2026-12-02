"""Learning-rate schedules for sequence training."""

from math import cos, pi


def warmup_cosine_rate(
    step: int, num_steps: int, warmup_steps: int, peak: float, minimum: float,
) -> float:
    """Return the learning rate for a one-based optimizer step."""
    if step <= warmup_steps:
        return peak * step / warmup_steps
    progress = (step - max(1, warmup_steps)) / (num_steps - max(1, warmup_steps))
    return minimum + 0.5 * (peak - minimum) * (1 + cos(pi * progress))
