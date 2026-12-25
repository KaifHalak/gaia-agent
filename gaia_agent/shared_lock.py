"""
One lock for everything that several processes write: the log files and the spending record.

A single process needs no set-up, because it starts with an ordinary thread lock. The runner
makes a lock that works between processes, and hands it to every worker with use_lock.
"""

import threading
from contextlib import contextmanager

from gaia_agent import config


# The lock in use. An RLock may be taken again by whoever already holds it.
current_lock = threading.RLock()


def use_lock(lock):
    """Replace the lock of this process.

    Returns:
        The lock that was used before, so that it can be put back.
    """
    global current_lock

    previous_lock = current_lock
    current_lock = lock

    return previous_lock


@contextmanager
def hold():
    """Hold the lock for the length of a "with" block."""
    lock = current_lock

    # A process that dies while holding the lock never gives it back. So we do not wait for ever:
    # after a long wait we carry on without it.
    is_acquired = lock.acquire(True, config.LOCK_WAIT_SECONDS)
    try:
        yield
    finally:
        if is_acquired:
            lock.release()
