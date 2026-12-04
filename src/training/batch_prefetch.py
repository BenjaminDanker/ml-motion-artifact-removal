"""Generate training batches in order, optionally in spawned workers."""

from collections import deque
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from itertools import islice
from multiprocessing import get_context
from signal import SIG_IGN, SIGINT, signal

import numpy as np

from training.sequence_batches import Batch, BatchSimulator

_simulator: BatchSimulator


def _init_worker(simulator: BatchSimulator) -> None:
    # The parent handles Ctrl-C and shuts down the pool.
    signal(SIGINT, SIG_IGN)
    global _simulator
    _simulator = simulator


def _worker_batch(step: int) -> Batch:
    return _simulator.for_step(step)


def _prefetch(
    pool: ProcessPoolExecutor, steps: Iterator[int], capacity: int,
) -> Iterator[Batch]:
    pending = deque(
        pool.submit(_worker_batch, step) for step in islice(steps, capacity)
    )
    while pending:
        batch = pending.popleft().result()
        if (step := next(steps, None)) is not None:
            pending.append(pool.submit(_worker_batch, step))
        yield batch


@contextmanager
def training_batches(
    simulator: BatchSimulator, workers: int,
) -> Iterator[Iterator[Batch]]:
    """Yield the training stream and clean up pending work when the loop exits."""
    config = simulator.config
    steps = iter(range(1, config.num_steps + 1))
    if not config.step_seeded_batches:
        rng = np.random.default_rng(config.random_seed)
        yield (simulator(rng) for _ in steps)
    elif workers == 0:
        yield map(simulator.for_step, steps)
    else:
        pool = ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn"),
            initializer=_init_worker, initargs=(simulator,),
        )
        try:
            yield _prefetch(pool, steps, 2 * workers)
        finally:
            pool.shutdown(cancel_futures=True)
