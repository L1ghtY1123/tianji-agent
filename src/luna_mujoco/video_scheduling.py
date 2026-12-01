"""Give robot execution priority over offline video frames in Luna's CPU quota."""
import logging
import sys
from contextlib import contextmanager
from pathlib import Path

LOGGER = logging.getLogger(__name__)


@contextmanager
def foreground_task(root):
    if root is None or sys.platform != 'linux':
        yield
        return
    import fcntl

    # Recording may be disabled or unavailable. Neither condition prevents a task.
    try:
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        token = (root / '.foreground.lock').open('ab')
    except OSError:
        LOGGER.warning('Cannot signal foreground task to video workers', exc_info=True)
        yield
        return
    with token:
        fcntl.flock(token, fcntl.LOCK_SH)
        yield


@contextmanager
def offline_encoder(root):
    if sys.platform != 'linux':
        yield lambda: None
        return
    import fcntl

    with (root / '.encoder.lock').open('ab') as serial, (root / '.foreground.lock').open('ab') as token:
        fcntl.flock(serial, fcntl.LOCK_EX)

        def wait_for_idle():
            # Never hold the lock while rendering. A new run may start during one frame.
            fcntl.flock(token, fcntl.LOCK_EX)
            fcntl.flock(token, fcntl.LOCK_UN)

        wait_for_idle()
        yield wait_for_idle
