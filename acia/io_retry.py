"""Telling a frame that could not be *read* apart from one that could not be *fit*.

Registration records a failure per frame. Two very different things end up there:

- ``"registration"`` -- the frame was read, but the method could not fit it (a
  blank frame, a fit that does not converge). Re-running gives the same answer,
  so the failure is kept and not retried.
- ``"io"`` -- the frame could not be read at all: an ``OSError`` (``EIO`` from a
  network share that dropped, a timeout, a reset connection) or an error raised
  from inside the file-format reader. The file is usually fine; reading it again
  later works. Such a failure is retried within the run (:func:`read_frame`),
  and a failure that survives the retries is retried again on the next run.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Sequence

import numpy as np

IO = "io"
REGISTRATION = "registration"
FAILURE_KINDS = (IO, REGISTRATION)

#: Seconds to wait before each retry of a read that failed with an I/O error.
#: A module attribute rather than an argument so tests can set it to zeros.
IO_RETRY_DELAYS: tuple[float, ...] = (1.0, 2.0, 4.0)

# Third-party readers whose own exceptions count as read errors.
_READER_PACKAGES = frozenset(
    {"nd2", "tifffile", "czifile", "aicspylibczi", "pylibCZIrw", "pylibczirw"}
)

# How a reason string saved before failure kinds were recorded starts, when the
# failure was an I/O error (``f"{type(exc).__name__}: {exc}"``).
_IO_REASON_PREFIXES = ("OSError", "IOError", "TimeoutError", "ConnectionError")


def is_io_error(exc: BaseException) -> bool:
    """Whether ``exc``, raised while *reading* a frame, is an I/O failure.

    True for ``OSError`` and its subclasses (which include ``TimeoutError`` and
    ``ConnectionError``), and for any exception raised from inside one of the
    file-format readers (``nd2``, ``tifffile``, the CZI readers). Only meaningful
    for an exception from the read; a failure of the fit is never an I/O error.
    """
    if isinstance(exc, OSError):
        return True
    tb = exc.__traceback__
    while tb is not None:
        module = tb.tb_frame.f_globals.get("__name__", "") or ""
        if module.split(".", 1)[0] in _READER_PACKAGES:
            return True
        tb = tb.tb_next
    return False


def kind_from_reason(reason: str) -> str:
    """The failure kind of a saved reason string, for records without a kind."""
    return IO if str(reason).startswith(_IO_REASON_PREFIXES) else REGISTRATION


def reopen_reader(source, frame: int) -> bool:
    """Close the reader behind ``frame`` of ``source``, so the next read reopens it.

    Follows the views (sliced, registered, slip-corrected) down to the reader of
    the raw slot the frame actually comes from -- with acquisition fixes that can
    be a neighbouring position's reader. Returns whether a reader was closed.
    """
    leaf, _ = reader_for_frame(source, frame)
    close = getattr(leaf, "close", None)
    if not callable(close):
        return False
    # a broken handle may fail to close, too
    with contextlib.suppress(Exception):
        close()
    return True


def reader_for_frame(source, frame: int):
    """``(source, frame)`` of the innermost reader that holds ``frame``."""
    step = getattr(source, "reader_for_frame", None)
    if callable(step):
        return step(frame)
    return source, frame


def read_frame(
    source,
    frame: int,
    *,
    delays: Sequence[float] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> np.ndarray:
    """Read ``frame`` of ``source``, retrying an I/O error with a fresh reader.

    On an I/O error (:func:`is_io_error`) the reader behind the frame is closed
    (:func:`reopen_reader`), and the read is tried again after each of
    ``delays`` (default :data:`IO_RETRY_DELAYS`). Any other error, and the last
    I/O error once the retries are used up, is raised unchanged.
    """
    delays = IO_RETRY_DELAYS if delays is None else tuple(delays)
    for attempt in range(len(delays) + 1):
        try:
            return np.asarray(source.get_frame(frame).raw)
        except Exception as exc:
            if attempt == len(delays) or not is_io_error(exc):
                raise
            reopen_reader(source, frame)
            sleep(delays[attempt])
    raise AssertionError("unreachable")  # pragma: no cover
