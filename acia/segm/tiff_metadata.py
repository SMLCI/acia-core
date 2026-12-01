"""Best-effort calibration reader for OME-TIFF / ImageJ-hyperstack metadata.

This is the inverse of :mod:`acia.segm.tiff_export`'s calibration tags: it reads
back the ``PhysicalSizeX``/``TimeIncrement`` (OME) or ``unit``/``finterval``
(ImageJ) tags that module writes, so acia's own OME/ImageJ TIFF exports round
-trip through it, and any scope-native OME-TIFF or ImageJ hyperstack benefits
too. Reads headers only -- never the pixel array. Missing calibration is
simply omitted, never fabricated (same discipline as the writer side).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import fsspec
import numpy as np
import tifffile

from acia import Q_
from acia.config import resolve_storage_options


@dataclass(frozen=True)
class TiffCalibration:
    """Best-effort physical calibration read from a TIFF's own metadata."""

    pixel_size: object | None  # pint Quantity (length/px) or None
    frame_interval: object | None  # pint Quantity (time) or None
    timepoints: object | None  # pint Quantity array (time, per-frame) or None
    source: str | None  # "ome" | "imagej" | None (where the values came from)


_NO_CALIBRATION = TiffCalibration(
    pixel_size=None, frame_interval=None, timepoints=None, source=None
)


def read_tiff_calibration(
    path: str | os.PathLike, storage_options: dict | None = None
) -> TiffCalibration:
    """Read pixel size / frame timing from a TIFF's OME-XML or ImageJ metadata.

    Reads only the file's headers/metadata (no pixel array). OME-XML is tried
    first; if the file is not an OME-TIFF (or nothing usable is found there),
    ImageJ hyperstack tags are tried next. If neither is present, every field
    is ``None``.

    Args:
        path: Path to the ``.tif``/``.tiff`` file. May be a plain local path or
            any fsspec-supported URL (e.g. ``smb://``).
        storage_options: extra fsspec storage options (e.g. credentials),
            resolved the same way as :class:`~acia.segm.local.LocalSequenceSource`.

    Returns:
        TiffCalibration: best-effort calibration; missing values are ``None``.
    """
    path = os.fspath(path)
    opts = resolve_storage_options(path, storage_options)
    with fsspec.open(path, mode="rb", **opts) as f, tifffile.TiffFile(f) as tf:
        if tf.is_ome:
            cal = _read_ome_calibration(tf)
            if cal is not None:
                return cal
        if tf.is_imagej:
            cal = _read_imagej_calibration(tf)
            if cal is not None:
                return cal
    return _NO_CALIBRATION


#: Private TIFF tag (65000-65535 is the reusable private range) holding acia's
#: per-file channel record as JSON: channel names and, for a channel imaged at
#: only some frames, the frames it was imaged at. Written on the first page by
#: :func:`acia.segm.tiff_export.save_tiff_stack`; other readers ignore it.
ACIA_CHANNEL_TAG = 65421


@dataclass(frozen=True)
class TiffChannels:
    """Channel metadata read back from a TIFF."""

    names: list[str] | None = None
    #: channel index -> frames it was imaged at, for sparse channels only
    acquired: dict[int, frozenset[int]] = field(default_factory=dict)


def read_tiff_channels(
    path: str | os.PathLike, storage_options: dict | None = None
) -> TiffChannels:
    """Read channel names and sparse-channel frames from a TIFF's metadata.

    Names come from the OME ``Pixels/Channel/@Name`` entries when the file has
    them, else from acia's channel record (:data:`ACIA_CHANNEL_TAG`, the only
    place an ImageJ hyperstack can keep them). Which frames a channel was imaged
    at comes from that record alone. Headers only -- no pixel read; anything
    missing or unreadable is ``None``/empty, never guessed.
    """
    path = os.fspath(path)
    opts = resolve_storage_options(path, storage_options)
    with fsspec.open(path, mode="rb", **opts) as f, tifffile.TiffFile(f) as tf:
        record = _read_channel_record(tf)
        names = _read_ome_channel_names(tf) if tf.is_ome else None
    if names is None:
        names = record.get("channel_names")
    acquired = {
        int(c): frozenset(int(t) for t in frames)
        for c, frames in (record.get("channels_acquired") or {}).items()
    }
    return TiffChannels(names=list(names) if names else None, acquired=acquired)


def _read_channel_record(tf) -> dict:
    try:
        tag = tf.pages[0].tags.get(ACIA_CHANNEL_TAG)
        if tag is None:
            return {}
        value = tag.value
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        record = json.loads(value)
        return record if isinstance(record, dict) else {}
    except Exception:  # noqa: BLE001 - a broken record is no record
        return {}


def _read_ome_channel_names(tf) -> list[str] | None:
    try:
        pixels = _first(tifffile.xml2dict(tf.ome_metadata)["OME"]["Image"])["Pixels"]
    except Exception:  # noqa: BLE001 - unparsable/unexpected OME-XML shape
        return None
    channels = pixels.get("Channel")
    if channels is None:
        return None
    if isinstance(channels, dict):
        channels = [channels]
    names = [ch.get("Name") for ch in channels]
    if not names or any(name is None for name in names):
        return None  # a partial list would put names on the wrong channels
    return [str(name) for name in names]


def _to_quantity(value, unit: str | None):
    """Best-effort ``Q_(value, unit)``; ``None`` if the value/unit is unusable."""
    if value is None or unit is None:
        return None
    try:
        return Q_(float(value), unit)
    except Exception:  # noqa: BLE001 - calibration is best-effort, never fatal
        return None


def _first(value):
    """OME dicts collapse repeated elements to a bare dict; multiple ones to a
    list. Normalize both to "the first entry" for the single-image case."""
    if isinstance(value, list):
        return value[0] if value else None
    return value


def _read_ome_calibration(tf) -> TiffCalibration | None:
    """Parse OME-XML for ``PhysicalSizeX``/``TimeIncrement`` (+ per-plane ``DeltaT``)."""
    try:
        meta = tifffile.xml2dict(tf.ome_metadata)
        image = _first(meta["OME"]["Image"])
        pixels = image["Pixels"]
    except Exception:  # noqa: BLE001 - unparsable/unexpected OME-XML shape
        return None

    pixel_size = _to_quantity(
        pixels.get("PhysicalSizeX"), pixels.get("PhysicalSizeXUnit")
    )
    frame_interval = _to_quantity(
        pixels.get("TimeIncrement"), pixels.get("TimeIncrementUnit")
    )
    timepoints = _read_ome_plane_timepoints(pixels)

    if pixel_size is None and frame_interval is None and timepoints is None:
        return None

    return TiffCalibration(
        pixel_size=pixel_size,
        frame_interval=frame_interval,
        timepoints=timepoints,
        source="ome",
    )


def _read_ome_plane_timepoints(pixels):
    """Best-effort per-frame ``DeltaT`` array from ``<Plane>`` elements, else ``None``."""
    planes = pixels.get("Plane")
    if not planes:
        return None
    if isinstance(planes, dict):
        planes = [planes]

    size_t = pixels.get("SizeT")
    by_frame: dict[int, float] = {}
    unit = None
    for plane in planes:
        delta_t = plane.get("DeltaT")
        the_t = plane.get("TheT")
        if delta_t is None or the_t is None:
            continue
        # channel/z planes repeat the same T -- keep the first DeltaT seen per frame
        by_frame.setdefault(int(the_t), float(delta_t))
        unit = unit or plane.get("DeltaTUnit")

    if not by_frame or unit is None:
        return None
    n = int(size_t) if size_t is not None else max(by_frame) + 1
    if len(by_frame) != n or any(t not in by_frame for t in range(n)):
        return None  # incomplete -- don't fabricate the missing frames

    try:
        return Q_(np.array([by_frame[t] for t in range(n)]), unit)
    except Exception:  # noqa: BLE001 - calibration is best-effort, never fatal
        return None


def _read_imagej_calibration(tf) -> TiffCalibration | None:
    """Parse ImageJ hyperstack ``unit``/``finterval`` + resolution tags."""
    ij_meta = tf.imagej_metadata or {}
    unit = ij_meta.get("unit")

    pixel_size = None
    try:
        tags = tf.pages[0].tags
        num, den = tags["XResolution"].value
        if num > 0 and den > 0:
            pixels_per_unit = num / den
            if pixels_per_unit > 0:
                pixel_size = _to_quantity(1.0 / pixels_per_unit, unit)
    except Exception:  # noqa: BLE001 - resolution tag is optional/best-effort
        pass

    frame_interval = _to_quantity(ij_meta.get("finterval"), "second")

    if pixel_size is None and frame_interval is None:
        return None

    return TiffCalibration(
        pixel_size=pixel_size,
        frame_interval=frame_interval,
        timepoints=None,
        source="imagej",
    )
