"""A frame that could not be *read* is not a frame that could not be *fit*.

An ``OSError`` while reading a frame (a network share that dropped) used to be
recorded as an ordinary registration failure, and resume counted it as done --
so the position was skipped forever, and an ROI anchored on such a frame could
never be exported. These tests pin the behaviour that replaced it:

- an I/O error is retried within the run with a fresh reader;
- one that survives the retries is saved as ``"io"`` and retried on the next run;
- a ``"registration"`` failure (a blank frame) is still kept and not retried;
- a record written before failure kinds existed is classified from its reason.

The acquisition is a fake ND2 (``sys.modules["nd2"]`` replaced, as in
``tests/segm/test_acquisition_fixes.py``) whose reads fail with
``OSError(EIO)`` for chosen raw slots, a chosen number of times.
"""

from __future__ import annotations

import errno
import json
import os
import sys
import tempfile
import types
import unittest
import unittest.mock

import numpy as np
import pytest

from acia.io_retry import IO, REGISTRATION, is_io_error, kind_from_reason, read_frame

SIZE = 64


def _textured(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1, (SIZE // 4, SIZE // 4))
    frame = np.kron(base, np.ones((4, 4)))
    frame = frame + rng.normal(0, 0.05, frame.shape)
    frame -= frame.min()
    return (frame / frame.max() * 60000).astype(np.uint16)


def _make_fake_nd2(num_p, num_t, *, fail, blank=(), log=None):
    """A fake ``nd2`` module.

    Args:
        fail: ``{(p_raw, t_raw): n}`` -- the next ``n`` reads of that raw slot
            raise ``OSError(EIO)``. Mutated as reads happen, so a test can also
            change it between runs.
        blank: raw ``(p, t)`` slots holding an all-zero (unregistrable) frame.
        log: optional list collecting ``("open"|"close", id)`` events.
    """
    import cv2

    base = np.zeros((num_p, num_t, SIZE, SIZE), dtype=np.uint16)
    for p in range(num_p):
        ref = _textured(p)
        for t in range(num_t):
            if (p, t) in blank:
                continue
            matrix = np.float32([[1, 0, 1.0 * t], [0, 1, -1.0 * t]])
            base[p, t] = cv2.warpAffine(ref, matrix, (SIZE, SIZE))
    sizes = {"P": num_p, "T": num_t, "Y": SIZE, "X": SIZE}
    loops = tuple({"T": t, "P": p} for t in range(num_t) for p in range(num_p))

    class _Dask:
        shape = base.shape

        def __getitem__(self, index):
            p, t = int(index[0]), int(index[1])
            if fail.get((p, t), 0) > 0:
                fail[(p, t)] -= 1
                raise OSError(errno.EIO, "Input/output error", "exp.nd2")
            return base[index]

    class _FakeND2File:
        def __init__(self, path):
            self.path = path
            self.dtype = np.uint16
            self.metadata = types.SimpleNamespace(channels=[])
            self.loop_indices = loops
            if log is not None:
                log.append(("open", id(self)))

        @property
        def sizes(self):
            return dict(sizes)

        def voxel_size(self):
            return types.SimpleNamespace(x=0.1, y=0.1, z=1.0)

        def to_dask(self):
            return _Dask()

        def frame_metadata(self, seq):
            raise RuntimeError("no per-frame metadata")

        def close(self):
            if log is not None:
                log.append(("close", id(self)))

    module = types.ModuleType("nd2")
    module.ND2File = _FakeND2File  # type: ignore[attr-defined]
    return module


class _FakeND2Case(unittest.TestCase):
    num_p = 1
    num_t = 5
    blank: tuple = ()

    def setUp(self):
        self.fail: dict = {}
        self.log: list = []
        self._saved = sys.modules.get("nd2")
        sys.modules["nd2"] = _make_fake_nd2(
            self.num_p, self.num_t, fail=self.fail, blank=self.blank, log=self.log
        )
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "exp.nd2")
        open(self.path, "wb").close()
        self.out = os.path.join(self._tmp.name, "out")
        # no real waiting between retries
        patcher = unittest.mock.patch("acia.io_retry.IO_RETRY_DELAYS", (0.0, 0.0, 0.0))
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        if self._saved is None:
            sys.modules.pop("nd2", None)
        else:
            sys.modules["nd2"] = self._saved
        self._tmp.cleanup()

    def open(self, **kwargs):
        from acia.segm.open import open_sequence

        return open_sequence(self.path, **kwargs)


# --------------------------------------------------------------------------- #
# classification and the in-run retry
# --------------------------------------------------------------------------- #
class TestClassification(unittest.TestCase):
    def test_os_errors_are_io(self):
        for exc in (
            OSError(errno.EIO, "Input/output error"),
            TimeoutError("timed out"),
            ConnectionResetError("reset"),
            FileNotFoundError("gone"),
        ):
            self.assertTrue(is_io_error(exc), exc)

    def test_other_errors_are_not(self):
        for exc in (ValueError("bad"), IndexError("frame 9"), RuntimeError("x")):
            self.assertFalse(is_io_error(exc), exc)

    def test_an_error_raised_inside_a_reader_package_is_io(self):
        # code whose module is "nd2._util" raising a non-OSError
        namespace = {"__name__": "nd2._util"}
        exec("def read():\n    raise ValueError('corrupt chunk')", namespace)
        try:
            namespace["read"]()
        except ValueError as exc:
            self.assertTrue(is_io_error(exc))

    def test_saved_reason_text(self):
        self.assertEqual(kind_from_reason("OSError: [Errno 5] Input/output error"), IO)
        self.assertEqual(kind_from_reason("TimeoutError: timed out"), IO)
        self.assertEqual(kind_from_reason("ConnectionError: reset"), IO)
        self.assertEqual(kind_from_reason("IOError: x"), IO)
        self.assertEqual(kind_from_reason("RegistrationError: blank"), REGISTRATION)
        self.assertEqual(kind_from_reason(""), REGISTRATION)


class TestReadFrame(unittest.TestCase):
    class _Flaky:
        def __init__(self, failures, exc):
            self.failures, self.exc = failures, exc
            self.reads = self.closes = 0

        def get_frame(self, frame):
            self.reads += 1
            if self.failures:
                self.failures -= 1
                raise self.exc
            return types.SimpleNamespace(raw=np.full((2, 2), frame))

        def close(self):
            self.closes += 1

    def test_io_error_is_retried_with_a_reopened_reader(self):
        src = self._Flaky(2, OSError(errno.EIO, "Input/output error"))
        waits = []
        out = read_frame(src, 3, delays=(1, 2, 4), sleep=waits.append)
        self.assertEqual(int(out[0, 0]), 3)
        self.assertEqual((src.reads, src.closes), (3, 2))
        self.assertEqual(waits, [1, 2])

    def test_gives_up_after_the_last_retry(self):
        src = self._Flaky(10, OSError(errno.EIO, "Input/output error"))
        with self.assertRaises(OSError):
            read_frame(src, 0, delays=(1, 2, 4), sleep=lambda s: None)
        self.assertEqual(src.reads, 4)

    def test_other_errors_are_not_retried(self):
        src = self._Flaky(1, ValueError("bad frame"))
        with self.assertRaises(ValueError):
            read_frame(src, 0, delays=(1, 2, 4), sleep=lambda s: None)
        self.assertEqual((src.reads, src.closes), (1, 0))


# --------------------------------------------------------------------------- #
# batch_apply: in-run retry, and retry on resume
# --------------------------------------------------------------------------- #
def _dashboard(seqfile):
    pytest.importorskip("anywidget")
    from acia.notebook import RegistrationDashboard

    return RegistrationDashboard(seqfile, method_name="GradientECC")


def _load(out):
    from acia.registration_persistence import RegistrationManifest

    return RegistrationManifest.load(os.path.join(out, "registration_transforms.json"))


class TestBatchApplyIOFailures(_FakeND2Case):
    def test_a_transient_error_is_recovered_within_the_run(self):
        self.fail.update({(0, 2): 2, (0, 3): 3})
        _dashboard(self.open()).batch_apply(directory=self.out)

        record = _load(self.out).records[0]
        self.assertEqual(sorted(record.transforms), list(range(self.num_t)))
        self.assertEqual(record.failed_frames, {})

    def test_a_persistent_error_is_saved_as_io_and_retried_on_the_next_run(self):
        self.fail.update({(0, 2): 100, (0, 3): 100})
        _dashboard(self.open()).batch_apply(directory=self.out)

        record = _load(self.out).records[0]
        self.assertEqual(sorted(record.failed_frames), [2, 3])
        self.assertEqual(record.failed_kinds, {2: IO, 3: IO})
        self.assertEqual(record.io_failed_frames, [2, 3])
        self.assertTrue(record.failed_frames[2].startswith("OSError"))
        with open(os.path.join(self.out, "registration_transforms.json")) as fh:
            raw = json.load(fh)
        self.assertEqual(raw["schema"], "acia.registration/v2")
        self.assertEqual(raw["records"][0]["failed_kinds"], {"2": "io", "3": "io"})

        # the share is back
        self.fail.clear()
        result = _dashboard(self.open()).batch_apply(directory=self.out)
        self.assertEqual(result["skipped"], [])
        record = _load(self.out).records[0]
        self.assertEqual(sorted(record.transforms), list(range(self.num_t)))
        self.assertEqual(record.failed_frames, {})

    def test_frames_after_the_first_io_failure_are_estimated_again(self):
        # frame 4 succeeded after the gap, but in reanchor/chained mode it may
        # depend on what came before, so resume starts at the gap
        self.fail[(0, 2)] = 100
        _dashboard(self.open()).batch_apply(directory=self.out)
        self.assertIn(4, _load(self.out).records[0].transforms)

        self.fail.clear()
        reads: list[int] = []
        from acia.segm.nd2_source import ND2SequenceSource

        original = ND2SequenceSource.get_frame

        def counting(src, frame):
            reads.append(int(frame))
            return original(src, frame)

        with unittest.mock.patch.object(ND2SequenceSource, "get_frame", counting):
            _dashboard(self.open()).batch_apply(directory=self.out)
        # reference frame 0, the seed (last good frame before the gap), 2..4
        self.assertEqual(reads, [0, 1, 2, 3, 4])


class TestResumeFromOldRecords(_FakeND2Case):
    """Records written by hand in the v1 format (no ``failed_kinds``)."""

    def _write(self, failed, transforms=(0, 1), reference_mode="reanchor"):
        from acia.selection import make_source_block

        record = {
            "position": 0,
            "method": "GradientECC",
            "transforms": {
                str(t): {"dx": 0.125, "dy": -0.125, "theta": 0.0} for t in transforms
            },
            "reference_frame": 0,
            "failed_frames": {str(t): why for t, why in failed.items()},
            "notes": "",
            "reference_mode": reference_mode,
        }
        os.makedirs(self.out, exist_ok=True)
        with open(os.path.join(self.out, "registration_transforms.json"), "w") as fh:
            json.dump(
                {
                    "schema": "acia.registration/v1",
                    "source": make_source_block(self.open()),
                    "method": "GradientECC",
                    "records": [record],
                },
                fh,
            )

    def test_an_old_os_error_failure_is_retried(self):
        reason = "OSError: [Errno 5] Input/output error: '/share/exp.nd2'"
        self._write({2: reason, 3: reason, 4: reason})
        result = _dashboard(self.open()).batch_apply(directory=self.out)

        self.assertEqual(result["skipped"], [])
        record = _load(self.out).records[0]
        self.assertEqual(sorted(record.transforms), list(range(self.num_t)))
        self.assertEqual(record.failed_frames, {})
        # the frames before the gap were kept, not re-estimated
        self.assertEqual(record.transforms[1].dx, 0.125)

    def test_a_registration_failure_is_not_retried(self):
        self._write({4: "RegistrationError: blank frame"}, transforms=(0, 1, 2, 3))
        result = _dashboard(self.open()).batch_apply(directory=self.out)

        self.assertEqual(result["skipped"], [0])
        record = _load(self.out).records[0]
        self.assertEqual(record.failed_frames, {4: "RegistrationError: blank frame"})

    def test_a_registration_failure_before_an_io_gap_is_kept(self):
        self._write(
            {
                1: "RegistrationError: blank frame",
                3: "OSError: [Errno 5] Input/output error",
                4: "OSError: [Errno 5] Input/output error",
            },
            transforms=(0, 2),
        )
        _dashboard(self.open()).batch_apply(directory=self.out)

        record = _load(self.out).records[0]
        self.assertEqual(record.failed_frames, {1: "RegistrationError: blank frame"})
        self.assertEqual(record.failure_kind(1), REGISTRATION)
        self.assertEqual(sorted(record.transforms), [0, 2, 3, 4])


class TestBlankFrameIsARegistrationFailure(_FakeND2Case):
    blank = ((0, 3),)

    def test_recorded_as_registration_and_skipped_on_resume(self):
        _dashboard(self.open()).batch_apply(directory=self.out)
        record = _load(self.out).records[0]
        self.assertEqual(sorted(record.failed_frames), [3])
        self.assertEqual(record.failed_kinds, {3: REGISTRATION})

        result = _dashboard(self.open()).batch_apply(directory=self.out)
        self.assertEqual(result["skipped"], [0])


# --------------------------------------------------------------------------- #
# export_rois: the anchor frame, the report line, borrowed readers
# --------------------------------------------------------------------------- #
def _manifest(seqfile, position=0, anchor=0):
    from acia.base import RotatedCropSpec
    from acia.selection import RoiSelection, SelectionManifest, make_source_block

    return SelectionManifest(
        source=make_source_block(seqfile),
        roi_mode="multi",
        selections=[
            RoiSelection(
                position=position,
                roi=RotatedCropSpec(center=(32.0, 32.0), size=(12, 12), angle=0.0),
                label="roi_01",
                id="sel0",
                anchor_frame=anchor,
            )
        ],
    )


class TestExportAnchoredOnAnIOFailedFrame(_FakeND2Case):
    def test_fails_with_a_retry_message_then_exports_on_the_next_run(self):
        pytest.importorskip("anywidget")
        from acia.roi_export import export_rois

        anchor = self.num_t - 1
        self.fail[(0, anchor)] = 100
        seqfile = self.open()
        lines: list[str] = []
        with (
            unittest.mock.patch("acia.roi_export.tqdm.write", lines.append),
            self.assertRaises(ValueError) as caught,
        ):
            export_rois(
                _manifest(seqfile, anchor=anchor),
                self.out,
                registration_method_name="GradientECC",
                source=seqfile,
            )
        message = str(caught.exception)
        self.assertIn("pos 1 'roi_01'", message)  # 1-based, like every other line
        self.assertIn("I/O error", message)
        self.assertIn("next run retries it", message)
        report = [line for line in lines if line.startswith("pos 1:")]
        self.assertEqual(len(report), 1)
        self.assertIn("1 FAILED (I/O, will retry on next run): 4", report[0])

        self.fail.clear()
        seqfile = self.open()
        written = export_rois(
            _manifest(seqfile, anchor=anchor),
            self.out,
            registration_method_name="GradientECC",
            source=seqfile,
            progress=False,
        )
        self.assertEqual(len(written), 1)
        import tifffile

        self.assertEqual(tifffile.imread(written[0]).shape[0], self.num_t)

    def test_a_registration_failure_on_the_anchor_says_it_is_not_retried(self):
        from acia.registration_persistence import RegistrationRecord
        from acia.roi_export import _spec_for_registered

        sel = _manifest(self.open(), anchor=3).selections[0]
        record = RegistrationRecord(
            position=0,
            method="GradientECC",
            transforms={},
            failed_frames={3: "RegistrationError: blank frame"},
            failed_kinds={3: REGISTRATION},
        )
        with self.assertRaises(ValueError) as caught:
            _spec_for_registered(sel, record, (SIZE, SIZE))
        self.assertIn("not retried", str(caught.exception))
        self.assertIn("registration_transforms.json", str(caught.exception))


class TestBorrowedReadersAreReleased(_FakeND2Case):
    """With a slip, a position reads its later frames from the next raw position."""

    num_p = 2
    num_t = 4

    def test_export_releases_the_neighbours_reader(self):
        from acia.roi_export import export_rois
        from acia.segm.nd2_source import ND2SequenceSource

        # double shot at raw (t=1, p=1): from true (2, 0) on, every image sits
        # one slot later, so position 0's frames 2 and 3 live in raw position 1
        seqfile = self.open(acquisition_fixes=[(1, 1)])
        self.assertEqual(seqfile.position(0).raw_slot(2), (2, 1))

        closed: list[int] = []
        original = ND2SequenceSource.close

        def spy(src):
            closed.append(src.position)
            return original(src)

        with unittest.mock.patch.object(ND2SequenceSource, "close", spy):
            export_rois(_manifest(seqfile), self.out, source=seqfile, progress=False)

        self.assertIn(1, closed)
        self.assertNotIn(0, seqfile._pos_cache)
        self.assertNotIn(1, seqfile._pos_cache)

    def test_release_closes_borrowed_readers(self):
        seqfile = self.open(acquisition_fixes=[(1, 1)])
        corrected = seqfile.position(0)
        corrected.get_frame(3)  # reads raw position 1
        self.assertEqual(corrected.borrowed_positions, {1})
        self.assertIn(1, seqfile._pos_cache)

        seqfile.release(0)
        self.assertNotIn(1, seqfile._pos_cache)
        self.assertNotIn(0, seqfile._corrected_cache)

    def test_retry_reopens_the_reader_of_the_raw_slot(self):
        seqfile = self.open(acquisition_fixes=[(1, 1)])
        corrected = seqfile.position(0)
        corrected.get_frame(0)  # opens raw position 0's reader
        neighbour = seqfile.raw_position(1)
        neighbour.get_frame(0)
        own_reader = seqfile.raw_position(0)._reader
        neighbour_reader = neighbour._reader

        self.fail[(1, 3)] = 1  # true frame 3 of position 0 lives in raw (3, 1)
        frame = read_frame(corrected[:4], 3)
        self.assertEqual(frame.shape[:2], (SIZE, SIZE))
        # only the neighbour's reader was reopened
        self.assertIsNot(neighbour._reader, neighbour_reader)
        self.assertIs(seqfile.raw_position(0)._reader, own_reader)


if __name__ == "__main__":
    unittest.main()
