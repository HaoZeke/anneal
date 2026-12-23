# Copyright (c) anneal developers
"""Native potential kernels release the GIL for the pair walk."""

from __future__ import annotations

import sys
import threading

import numpy as np

import anneal


def _other_thread_runs_during(call) -> bool:
    """Whether a second Python thread runs between the start and the end of ``call``.

    The second thread waits for the GIL when ``call`` starts, and the switch
    interval is far longer than the test, so the interpreter never takes the
    GIL away from this thread. The second thread therefore runs only if
    ``call`` gives the GIL up. How fast the host is and what else it computes
    does not enter.
    """
    gate = threading.Lock()
    ran = threading.Event()

    def other() -> None:
        with gate:
            ran.set()

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1000.0)
    try:
        gate.acquire()
        thread = threading.Thread(target=other)
        thread.start()
        gate.release()
        call()
        during = ran.is_set()
        thread.join()
    finally:
        sys.setswitchinterval(interval)
    return during


def _releases_the_gil(call, attempts: int = 20) -> bool:
    """Whether one of ``attempts`` calls lets the second thread run.

    A call that keeps the GIL never does. A call that releases it can end
    before a busy host has woken the second thread, hence the repetition.
    """
    return any(_other_thread_runs_during(call) for _ in range(attempts))


def test_a_call_that_keeps_the_gil_is_seen():
    """A loop of bytecode holds the GIL for as long as the interval allows."""

    def loop() -> None:
        total = 0
        for i in range(200_000):
            total += i * i

    assert not _releases_the_gil(loop)


def test_pair_eval_and_grad_release_the_gil():
    """Another Python thread runs while a pair kernel computes.

    n=1200 keeps each call busy for tens of milliseconds, which is long
    enough to wake a thread on an idle host.
    """
    n = 1200
    x = np.random.default_rng(0).standard_normal(3 * n)
    pot = anneal.PairPotential.lennard_jones(n)

    assert _releases_the_gil(lambda: pot.eval(x)), "eval keeps the GIL"
    assert _releases_the_gil(lambda: pot.grad(x)), "grad keeps the GIL"
