"""Format-agnostic lazy opener for multi-position acquisitions.

:func:`open_sequence` dispatches by filename suffix to a per-format backend and
returns a :class:`SequenceFile` — a lazy handle that exposes unified metadata and
a per-position time series without loading pixels. A "position" is the ND2 ``P``
axis and the CZI ``S`` (scene) axis, unified here so the notebook and dashboard
never branch on format.

A path that is a *directory* is opened as a folder of per-timepoint TIFFs (one
file per frame); a folder whose immediate subfolders hold the TIFFs exposes one
position per subfolder, so folder trees, ND2 and CZI all reach the notebook
through the same :meth:`SequenceFile.position` surface.

Reading :attr:`SequenceFile.metadata` / :attr:`SequenceFile.positions` performs
no pixel reads for ND2/CZI; :meth:`SequenceFile.thumbnail` reads exactly one
(downscaled) frame. (The TIFF backends read frame 0 to determine its shape — a
TIFF stack or a single per-timepoint file is small, unlike the hundred-gigabyte
ND2/CZI files this module is built for.)
"""

from __future__ import annotations

import contextlib
import io
import os
from dataclasses import dataclass

import numpy as np

from acia.base import unique_channel_names
from acia.notebook import normalize_to_uint8

# filename suffix -> internal format key
_SUFFIX_FORMAT = {"nd2": "nd2", "czi": "czi", "tif": "tiff", "tiff": "tiff"}


def _scalar_frame_interval(source):
    """Derive the scalar time-between-frames from a source's timepoints, if any.

    There is no public per-scalar ``frame_interval`` on ``ImageSequenceSource``
    (only ``timepoints``, the canonical per-frame calibration), so this mirrors
    :func:`acia.segm.tiff_export._frame_interval_seconds`, returning a pint
    ``Quantity`` instead of a bare seconds float.
    """
    tps = source.timepoints
    if tps is None or len(tps) < 2:
        return None
    return tps[1] - tps[0]


@dataclass(frozen=True)
class SequenceMetadata:
    """File-level metadata, unified across formats. JSON-safe via :meth:`to_dict`."""

    sizes: dict[str, int]
    pixel_size: object | None  # pint Quantity or None
    frame_interval: object | None  # pint Quantity or None
    channels: list[str]
    dtype: str
    num_positions: int
    num_timepoints: int
    # raw slots holding a repeated image, corrected in memory (see
    # :mod:`acia.segm.acquisition_fixes`); frame indices downstream depend on them
    acquisition_fixes: tuple = ()

    def to_dict(self) -> dict:
        """Emit the manifest ``source`` metadata block (plain floats + strings)."""

        def _um(v):
            return None if v is None else float(v.to("micrometer").magnitude)

        def _s(v):
            return None if v is None else float(v.to("second").magnitude)

        return {
            "sizes": dict(self.sizes),
            "pixel_size_um": _um(self.pixel_size),
            "frame_interval_s": _s(self.frame_interval),
            "channels": list(self.channels),
            "dtype": self.dtype,
            "num_positions": self.num_positions,
            "num_timepoints": self.num_timepoints,
            "acquisition_fixes": [s.to_dict() for s in self.acquisition_fixes],
        }


@dataclass(frozen=True)
class PositionInfo:
    """Lightweight per-position descriptor for the gallery (no pixel reads)."""

    index: int
    name: str | None = None
    stage_xy: tuple[float, float] | None = None


class SequenceFile:
    """Lazy handle over a multi-position acquisition (format-agnostic).

    Construct via :func:`open_sequence`. Reading metadata/positions performs no
    pixel reads for ND2/CZI. Per-position sources are created on demand and cached
    (one source per position).
    """

    def __init__(
        self,
        path: str | os.PathLike,
        fmt: str,
        *,
        pixel_size=None,
        frame_interval=None,
        pattern=None,
        acquisition_fixes=None,
    ) -> None:
        self.path = str(path)
        self.format = fmt
        self._pixel_size = pixel_size
        self._frame_interval = frame_interval
        self._pattern = pattern
        # None -> the sidecar (resolved lazily: opening stays IO-free); a list ->
        # verbatim, [] meaning "raw order"
        self._fixes_arg = acquisition_fixes
        self._slot_map = None
        self._fixes_resolved = False
        self._pos_cache: dict[int, object] = {}
        self._corrected_cache: dict[int, object] = {}
        self._meta: SequenceMetadata | None = None
        self._positions: list[PositionInfo] | None = None
        self._layout: tuple[list[str], bool] | None = None

    # --- folder layout (tiff_folder only) --------------------------------------

    def _folders(self) -> tuple[list[str], bool]:
        """Resolve (once) the folder's position folders and whether it is nested."""
        if self._layout is None:
            from acia.segm.folder_source import resolve_layout

            self._layout = resolve_layout(self.path, pattern=self._pattern)
        return self._layout

    # --- per-position sources --------------------------------------------------

    def _make_source(self, index: int):
        """Construct the per-position ``ImageSequenceSource`` for ``index``."""
        if self.format == "nd2":
            from acia.segm.nd2_source import ND2SequenceSource

            return ND2SequenceSource(
                self.path,
                position=index,
                pixel_size=self._pixel_size,
                frame_interval=self._frame_interval,
            )
        if self.format == "czi":
            from acia.segm.czi_source import CZISequenceSource

            return CZISequenceSource(
                self.path,
                position=index,
                pixel_size=self._pixel_size,
                frame_interval=self._frame_interval,
            )
        if self.format == "tiff":
            if index != 0:
                raise ValueError(
                    f"TIFF is single-position; position {index} is invalid."
                )
            from acia.segm.local import LocalSequenceSource

            return LocalSequenceSource(
                self.path,
                normalize_image=False,
                pixel_size=self._pixel_size,
                frame_interval=self._frame_interval,
            )
        if self.format == "tiff_folder":
            from acia.segm.folder_source import FolderSequenceSource

            folders, _ = self._folders()
            return FolderSequenceSource(
                folders[index],
                pattern=self._pattern,
                normalize_image=False,
                pixel_size=self._pixel_size,
                frame_interval=self._frame_interval,
            )
        raise ValueError(f"unknown format {self.format!r}")  # pragma: no cover

    def _probe(self):
        """Return (and cache) the position-0 source used to read metadata."""
        if 0 not in self._pos_cache:
            self._pos_cache[0] = self._make_source(0)
        return self._pos_cache[0]

    def position(self, index: int):
        """Return the per-position lazy ``ImageSequenceSource`` for ``index``.

        With acquisition fixes in effect this is a
        :class:`~acia.segm.acquisition_fixes.CorrectedPositionSource`, which reads
        each frame from the raw slot where its image actually landed; use
        :meth:`raw_position` for the file's own order.
        """
        slot_map = self._resolve_fixes()
        if slot_map is None:
            return self.raw_position(index)
        self._check_index(index)
        if index not in self._corrected_cache:
            from acia.segm.acquisition_fixes import CorrectedPositionSource

            self._corrected_cache[index] = CorrectedPositionSource(
                self, index, slot_map
            )
        return self._corrected_cache[index]

    def raw_position(self, index: int):
        """The per-position source in the file's own (uncorrected) slot order."""
        self._check_index(index)
        if index not in self._pos_cache:
            self._pos_cache[index] = self._make_source(index)
        return self._pos_cache[index]

    def _check_index(self, index: int) -> None:
        n = self.num_positions
        if not 0 <= index < n:
            raise ValueError(
                f"position {index} out of range for {n} position(s) in {self.path!r}"
            )

    # --- acquisition fixes -----------------------------------------------------

    def _resolve_fixes(self):
        """Resolve (once) the :class:`SlotMap` in effect, or ``None`` for raw order."""
        if self._fixes_resolved:
            return self._slot_map
        from acia.segm.acquisition_fixes import SlotMap, coerce_fixes, load_fixes

        multi = self.format in ("nd2", "czi")
        if self._fixes_arg is None:
            slips = []
            if multi:
                probe = self._probe()
                slips = load_fixes(
                    self.path,
                    num_t=int(probe.size_t),
                    num_p=self._raw_num_positions(),
                )
        else:
            slips = coerce_fixes(self._fixes_arg)
            if slips and not multi:
                raise ValueError(
                    f"acquisition_fixes only apply to multi-position ND2/CZI files, "
                    f"not to {self.format!r} ({self.path!r})"
                )
        if slips:
            self._slot_map = SlotMap(
                int(self._probe().size_t), self._raw_num_positions(), slips
            )
        self._fixes_resolved = True
        return self._slot_map

    def _raw_num_positions(self) -> int:
        probe = self._probe()
        if self.format == "nd2":
            return int(probe.sizes.get("P", 1))
        return int(getattr(probe, "n_scenes", probe.sizes.get("S", 1)))

    @property
    def acquisition_fixes(self) -> list:
        """The fixes in effect: slips, then stale frames (see
        :mod:`acia.segm.acquisition_fixes`)."""
        slot_map = self._resolve_fixes()
        return [] if slot_map is None else [*slot_map.slips, *slot_map.stale]

    def stage_positions(self) -> np.ndarray:
        """Recorded stage XY (µm) of every **raw** slot, shape ``(T, P, 2)``.

        NaN where the file carries no stage metadata for a slot. Reads metadata
        only -- no pixels -- but touches every image's metadata, so it is not free
        on a large file.
        """
        num_p = self.num_positions
        num_t = int(self._probe().size_t)
        out = np.full((num_t, num_p, 2), np.nan)
        for p in range(num_p):
            src = self.raw_position(p)
            stage_xy = getattr(src, "stage_xy", None)
            if stage_xy is None:
                continue
            for t in range(num_t):
                xy = stage_xy(t)
                if xy is not None:
                    out[t, p] = xy
        return out

    # --- metadata --------------------------------------------------------------

    @property
    def metadata(self) -> SequenceMetadata:
        """Unified file-level metadata (no pixel reads for ND2/CZI)."""
        if self._meta is None:
            self._meta = self._read_metadata()
        return self._meta

    @property
    def num_positions(self) -> int:
        """Number of positions (ND2 ``P`` / CZI ``S`` / folder subfolders / 1)."""
        if self.format == "tiff_folder":
            # answerable from the directory listing alone -- don't force the
            # metadata read (which decodes frame 0) just to count positions
            return len(self._folders()[0])
        return self.metadata.num_positions

    @property
    def positions(self) -> list[PositionInfo]:
        """Per-position descriptors, lazily built (no pixel reads)."""
        if self._positions is None:
            names = self._position_names()
            self._positions = [
                PositionInfo(index=i, name=names.get(i))
                for i in range(self.num_positions)
            ]
        return self._positions

    def _read_metadata(self) -> SequenceMetadata:
        probe = self._probe()
        if self.format in ("tiff", "tiff_folder"):
            # one small read: a stack's frame 0, or one per-timepoint file. `size_t`
            # of a folder is a directory listing, so T stays decode-free.
            frame0 = probe.get_frame(0).raw
            h, w = int(frame0.shape[0]), int(frame0.shape[1])
            c = int(frame0.shape[2]) if frame0.ndim == 3 else 1
            sizes = {"T": int(probe.size_t), "Y": h, "X": w, "C": c}
            num_positions = 1 if self.format == "tiff" else len(self._folders()[0])
            # names the file records (OME Channel/@Name, acia's channel record)
            names = list(getattr(probe, "channel_names", None) or [])
            channels = (
                unique_channel_names(names)
                if len(names) == c
                else [f"ch{i}" for i in range(c)]
            )
            return SequenceMetadata(
                sizes=sizes,
                pixel_size=probe.pixel_size,
                frame_interval=_scalar_frame_interval(probe),
                channels=channels,
                dtype=str(frame0.dtype),
                num_positions=num_positions,
                num_timepoints=int(probe.size_t),
            )

        sizes = dict(probe.sizes)
        if self.format == "nd2":
            num_positions = int(sizes.get("P", 1))
        else:  # czi
            num_positions = int(getattr(probe, "n_scenes", sizes.get("S", 1)))
        channels = list(getattr(probe, "channel_names", []) or [])
        if not channels:
            channels = [f"ch{i}" for i in range(int(probe.size_c))]
        channels = unique_channel_names(channels)
        return SequenceMetadata(
            sizes=sizes,
            pixel_size=probe.pixel_size,
            frame_interval=self._frame_interval,
            channels=channels,
            dtype=str(getattr(probe, "dtype", "") or ""),
            num_positions=num_positions,
            num_timepoints=int(probe.size_t),
            acquisition_fixes=tuple(self.acquisition_fixes),
        )

    def _position_names(self) -> dict[int, str | None]:
        if self.format == "czi":
            return dict(getattr(self._probe(), "scene_names", {}) or {})
        if self.format == "tiff_folder":
            folders, nested = self._folders()
            if not nested:  # the folder is the movie, not a named position
                return {}
            return {i: os.path.basename(f.rstrip("/")) for i, f in enumerate(folders)}
        return {}

    # --- thumbnails ------------------------------------------------------------

    def thumbnail(
        self, index: int, *, downscale: int = 8, frame: int = 0, channel: int = 0
    ) -> np.ndarray:
        """A downscaled ``(h, w, 3)`` uint8 preview of one frame (lazy).

        Reads exactly one frame of ``index``, takes the display ``channel``,
        min-max normalizes, strides by ``downscale``, and returns an RGB preview.

        Raises:
            ValueError: if ``channel`` is out of range for the frame.
        """
        source = self.position(index)
        # a slip-corrected position may end a frame early: show its last frame
        if 0 <= frame < self.metadata.num_timepoints:
            frame = min(frame, source.size_t - 1)
        raw = source.get_frame(frame).raw  # (H, W, C) or (H, W)
        n_channels = raw.shape[-1] if raw.ndim == 3 else 1
        if not 0 <= channel < n_channels:
            raise ValueError(f"channel must be in [0, {n_channels}); got {channel}.")
        plane = raw[..., channel] if raw.ndim == 3 else raw
        small = plane[::downscale, ::downscale]
        u8 = normalize_to_uint8(small)
        return np.stack([u8, u8, u8], axis=-1)

    def thumbnail_png(
        self, index: int, *, downscale: int = 8, frame: int = 0, channel: int = 0
    ) -> bytes:
        """PNG-encoded bytes of :meth:`thumbnail` (for the widget's byte channel)."""
        from PIL import Image

        rgb = self.thumbnail(index, downscale=downscale, frame=frame, channel=channel)
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG")
        return buf.getvalue()

    # --- cleanup ---------------------------------------------------------------

    def release(self, index: int) -> None:
        """Drop one position's cached reader, closing its file handle.

        Per-position sources are cached for the lifetime of the handle, which is
        what makes browsing the gallery fast -- but a batch that walks every
        position once (``export_rois``) would otherwise end up holding one open
        reader per position. Releasing a position once it is done keeps that at
        one; the source is rebuilt lazily on the next access.

        With acquisition fixes a position's frames can come from a neighbouring
        raw position's reader (see
        :class:`~acia.segm.acquisition_fixes.CorrectedPositionSource`); those
        borrowed readers are released too, so none of them -- a broken one
        included -- outlives the position that used it.
        """
        corrected = self._corrected_cache.pop(index, None)
        raw_positions = {index} | set(getattr(corrected, "borrowed_positions", ()))
        for src in (corrected, *(self._pos_cache.pop(p, None) for p in raw_positions)):
            close = getattr(src, "close", None)
            if callable(close):
                with contextlib.suppress(Exception):
                    close()

    def close(self) -> None:
        """Release cached per-position readers."""
        for src in self._pos_cache.values():
            close = getattr(src, "close", None)
            if callable(close):
                with contextlib.suppress(Exception):
                    close()
        self._pos_cache.clear()
        self._corrected_cache.clear()
        self._positions = None

    def __enter__(self) -> SequenceFile:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _is_directory(text: str) -> bool:
    """Whether ``text`` points at a directory (locally or on an fsspec remote).

    Never raises: a probe that cannot answer (unreachable host, missing
    credentials, unknown protocol) means "not a directory", so the caller still
    reports the plain "no reader for this suffix" ``ValueError`` rather than a
    connection error from a filesystem the user never asked to open.
    """
    if "://" not in text:
        return os.path.isdir(text)

    import fsspec

    from acia.config import resolve_storage_options

    try:
        fs, root = fsspec.core.url_to_fs(text, **resolve_storage_options(text))
        return bool(fs.isdir(root))
    except Exception:  # noqa: BLE001 - any probe failure means "not a directory"
        return False


def open_sequence(
    path,
    *,
    pixel_size=None,
    frame_interval=None,
    pattern=None,
    acquisition_fixes=None,
) -> SequenceFile:
    """Open an acquisition by filename suffix (ND2/CZI/TIFF) or as a folder.

    A path that *is a directory* is opened as a folder of per-timepoint TIFFs --
    one file per frame, or one subfolder per position (see
    :func:`acia.segm.folder_source.resolve_layout`). ND2/CZI dispatch purely on
    suffix and stay strictly IO-free, so opening a hundred-gigabyte acquisition
    costs nothing until metadata or a position is touched; only an unknown or
    TIFF-like name is probed with a stat.

    Returns a lazy :class:`SequenceFile`. User ``pixel_size``/``frame_interval``
    override any file metadata and propagate to every per-position source.

    Args:
        path: file to open, or a directory of per-timepoint TIFFs.
        pixel_size: physical pixel size overriding the file's own metadata.
        frame_interval: scalar time between frames, likewise overriding.
        pattern: frame-filename glob, folders only (``None`` -> ``.tif``/``.tiff``).
        acquisition_fixes: raw slots ``(t, position)`` holding a repeated image
            (a double shot), corrected in memory -- see
            :mod:`acia.segm.acquisition_fixes`. ``None`` (default) uses the
            ``<file>.acia-fixes.json`` sidecar if one exists; a list overrides it;
            ``[]`` forces the file's raw order. ND2/CZI only.

    Raises:
        ValueError: If the suffix maps to no supported reader and the path is not
            a directory, or if ``pattern`` is given for a non-folder path.
    """
    text = str(path)
    suffix = text.rsplit(".", 1)[-1].lower() if "." in os.path.basename(text) else ""
    fmt = _SUFFIX_FORMAT.get(suffix)
    if fmt in (None, "tiff") and _is_directory(text):
        # No suffix match, or a *.tif/*.tiff name that is actually a directory --
        # per-timepoint folders are routinely named like the stack they replace
        # (pos001_roi002.tiff/). ND2/CZI never reach this probe, so opening a
        # hundred-gigabyte acquisition stays strictly IO-free.
        fmt = "tiff_folder"
    if fmt is None:
        supported = ", ".join(sorted(set(_SUFFIX_FORMAT)))
        raise ValueError(
            f"open_sequence: no reader for '.{suffix}' in {text!r} "
            f"(supported suffixes: {supported}; a directory is read as a folder "
            "of per-timepoint TIFFs)"
        )
    if pattern is not None and fmt != "tiff_folder":
        raise ValueError(
            f"open_sequence: pattern={pattern!r} only applies to a folder of "
            f"per-timepoint TIFFs, but {text!r} is a {fmt} file"
        )
    return SequenceFile(
        text,
        fmt,
        pixel_size=pixel_size,
        frame_interval=frame_interval,
        pattern=pattern,
        acquisition_fixes=acquisition_fixes,
    )
