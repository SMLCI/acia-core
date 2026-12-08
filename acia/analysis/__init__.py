"""Functionality for single-cell analysis"""

from __future__ import annotations

import contextlib
import json
import logging
import multiprocessing
import os
import shutil
import warnings
from collections.abc import Iterable
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import reduce
from itertools import starmap
from multiprocessing import Pool
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from matplotlib.figure import Figure

import numpy as np
import pandas as pd
import papermill as pm
import shapely
from pint._typing import UnitLike
from tqdm.auto import tqdm

from acia import Q_, U_
from acia.analysis._scale_progress import _WorkerBars
from acia.analysis._scale_progress import register_engine as register_progress_engine
from acia.analysis._stage_io import STAGE_NOTEBOOK_ENV, STAGE_PARAMS_ENV
from acia.analysis.growth_rate import AggMode as AggMode
from acia.analysis.growth_rate import GrowthRateResult as GrowthRateResult
from acia.analysis.growth_rate import estimate_growth_rate as estimate_growth_rate
from acia.analysis.stage import CALIBRATION_SCHEMA as CALIBRATION_SCHEMA
from acia.analysis.stage import DEFAULT_KEY_PATTERN as DEFAULT_KEY_PATTERN
from acia.analysis.stage import IO_SCHEMA as IO_SCHEMA
from acia.analysis.stage import MANIFEST_NAME as MANIFEST_NAME
from acia.analysis.stage import STAGE_SCHEMA as STAGE_SCHEMA
from acia.analysis.stage import StageContext as StageContext
from acia.analysis.stage import check_stale as check_stale
from acia.analysis.stage import collect_roi_exports as collect_roi_exports
from acia.analysis.stage import (
    execution_naming_for as execution_naming_for,
)
from acia.analysis.stage import (
    experiment_execution_naming as experiment_execution_naming,
)
from acia.analysis.stage import experiment_of as experiment_of
from acia.analysis.stage import population_id_of as population_id_of
from acia.analysis.stage import read_manifest as read_manifest
from acia.analysis.stage import stage_graph as stage_graph
from acia.analysis.stage import stage_table as stage_table
from acia.analysis.stage import stages_run as stages_run
from acia.analysis.units import UNIT_ATTR, units_in_header
from acia.analysis.units import attach_units as attach_units
from acia.analysis.units import from_header as from_header
from acia.analysis.units import read_units_csv as read_units_csv
from acia.analysis.units import strip_units as strip_units
from acia.analysis.units import write_units_csv as write_units_csv
from acia.base import BaseImage, ImageSequenceSource, Overlay
from acia.segm.rasterize import contour_pixels

logger = logging.getLogger(__name__)

DEFAULT_UNIT_LENGTH = "micrometer"
DEFAULT_UNIT_AREA = "micrometer ** 2"


class PropertyExtractor:
    """Base class for single-cell property extractor"""

    def __init__(
        self,
        name: str,
        input_unit: UnitLike | None,
        output_unit: UnitLike | None = None,
    ):
        self.name = name

        # try to parse input quantity
        self.input_unit = Q_(input_unit)  # type: ignore[arg-type]
        if self.input_unit.dimensionless and isinstance(self.input_unit.magnitude, U_):
            # if we have no dimension and magnitude is unit -> we better go with a unit
            self.input_unit = U_(input_unit)
        if output_unit:
            # parse output unit
            self.output_unit = U_(output_unit)
        else:
            # no conversion if no output unit is specified
            self.output_unit = self.input_unit

        # test the conversion here
        self.output_unit.is_compatible_with(self.input_unit)

        # remember the configured units so auto-calibration can fall back to them
        self._default_input_unit = self.input_unit
        self._default_output_unit = self.output_unit

    #: spatial dimensionality for pixel-size auto-calibration (1=length, 2=area)
    _dim: int | None = None

    def _calibrate(self, images: ImageSequenceSource):
        """When in auto mode, derive the spatial ``input_unit`` from the source's
        ``pixel_size``; otherwise keep the explicitly configured units."""
        if not getattr(self, "_auto_unit", False) or self._dim is None:
            return

        from acia.timing import pixel_input_unit

        iu = pixel_input_unit(getattr(images, "pixel_size", None), self._dim)
        if iu is not None:
            self.input_unit = iu
            self.output_unit = iu.units
        else:
            # No source calibration. The configured default is used, which
            # labels the column µm (or µm²) while the values are really pixels
            # -- a physical-unit filter or plot downstream would then compare
            # against a scale that does not exist. Filtering used to refuse
            # uncalibrated sources outright; now that it reads this table
            # instead of the source, the ambiguity has to be reported here.
            warnings.warn(
                f"{type(self).__name__}: the image source has no pixel_size, so "
                f"{self.name!r} is measured in pixels but labelled "
                f"{self._default_output_unit!r}. Load the source with "
                "pixel_size=... for physically meaningful values.",
                UserWarning,
                stacklevel=3,
            )
            self.input_unit = self._default_input_unit
            self.output_unit = self._default_output_unit

    def extract(self, overlay: Overlay, images: ImageSequenceSource, df: pd.DataFrame):
        """Extract the desired properties for a single contour

        Args:
            contour (Contour): contour for the qunatity
            overlay (Overlay): overlay containing all contours
            df (pd.DataFrame): DataFrame of properties so far

        Raises:
            NotImplementedError: Please implement this method
        """
        raise NotImplementedError()

    def convert(self, input: float | Q_) -> float:
        """Converts input to the specified output unit

        Args:
            input (float | Quantity): Input value

        Returns:
            float: the magnitude in the output unit
        """
        if isinstance(input, Q_):
            # 1. convert input to input unit
            # 2. scale with input unit
            # 3. convert to output unit
            return float(
                (input.to(self.input_unit).magnitude * self.input_unit)
                .to(self.output_unit)
                .magnitude
            )
        else:
            # 1. scale input with input unit/quantity
            # 2. convert to output unit
            return float((input * self.input_unit).to(self.output_unit).magnitude)

    def _affine(self) -> tuple[float, float] | None:
        """``(scale, offset)`` with ``convert(x) == scale * x + offset``.

        A unit conversion is affine, so the whole of :meth:`convert` -- a pint
        ``Quantity`` construction and two unit lookups, per value -- collapses to
        one multiply once the two coefficients are known.

        Returns ``None`` if the identity does not hold *exactly* on a spread of
        probe values, so an unusual unit falls back to the per-value path rather
        than silently returning near-enough numbers.
        """
        offset = self.convert(0.0)
        scale = self.convert(1.0) - offset

        for probe in (0.5, 3.0, 1234.5, 1e-6, 1e6, 188.0):
            if scale * probe + offset != self.convert(probe):
                return None
        return scale, offset

    def convert_array(self, values) -> np.ndarray:
        """Vectorised :meth:`convert` over an array of magnitudes.

        Produces bit-identical results to calling :meth:`convert` per value
        (verified in ``tests/test_property_equivalence.py``), because the
        conversion really is a single multiply and this performs the same one.
        """
        values = np.asarray(values, dtype=float)
        affine = self._affine()
        if affine is None:
            return np.array([self.convert(float(v)) for v in values], dtype=float)

        scale, offset = affine
        if offset == 0.0:
            return np.asarray(values * scale, dtype=float)
        return np.asarray(values * scale + offset, dtype=float)


class ExtractorExecutor:
    """Executor to extract a list of single-cell properties from segmentation and images"""

    def __init__(self) -> None:
        self.units: dict[str, Any] = {}

    def execute(
        self,
        overlay: Overlay,
        images: ImageSequenceSource,
        extractors: list[PropertyExtractor] | None = None,
        units: str = "none",
    ):
        """Extract single-cell properties into a DataFrame.

        Args:
            overlay: the contours to extract properties from.
            images: the image source (needed e.g. for fluorescence).
            extractors: the property extractors to run.
            units: representation of physical units in the returned table:

                * ``"none"`` (default) -- plain numeric columns; the unit map is
                  carried in ``df.attrs["units"]``. Not unit-safe.
                * ``"header"`` -- plain values with the unit as a column-index
                  level (export/readable form). Not unit-safe.
                * ``"pint"`` -- ``pint[...]`` columns; the only representation
                  with unit-safe arithmetic (propagation + dimensional checks).

                The forms are convertible afterwards via
                :func:`acia.analysis.attach_units` / ``strip_units`` /
                ``units_in_header``.
        """
        if extractors is None:
            extractors = []

        valid_units = {"none", "magnitude", "header", "pint"}
        if units not in valid_units:
            raise ValueError(
                f"Unknown units={units!r}. Expected one of {sorted(valid_units)}."
            )

        df = pd.DataFrame()

        # TODO: make the id the index
        df["id"] = [c.id for c in overlay]
        df = df.set_index("id")

        # extractor results are joined on `id`, and a join on a non-unique index
        # is a cartesian product: k detections sharing an id turn into k**2 rows
        # per extractor, silently inflating every downstream sum. Fail loudly
        # instead of returning a table that is wrong by orders of magnitude.
        if not df.index.is_unique:
            duplicated = df.index[df.index.duplicated()].unique()
            examples = ", ".join(repr(i) for i in duplicated[:5])
            raise ValueError(
                f"The overlay has {len(duplicated)} duplicate contour id(s) "
                f"(e.g. {examples}). Property extraction joins the extractor "
                "results on `id`, so duplicates multiply the rows. Give every "
                "contour in the overlay a unique id."
            )

        # the bar names the property currently being extracted; it used to also
        # print one line per extractor to stdout, which a notebook re-running
        # this over many sources drowns in
        progress = tqdm(extractors, unit="property", desc="extracting")
        for extractor in progress:
            progress.set_postfix_str(extractor.name)
            result_df, extractor_units = extractor.extract(overlay, images, df)

            # join on the shared `id` index -- order-independent and, unlike
            # merge(on="id"), dtype-tolerant for an empty overlay (0 contours)
            df = df.join(result_df)

            self.units.update(**extractor_units)

        # carry the unit map with the table (replaces relying on self.units)
        df.attrs[UNIT_ATTR] = {k: str(v) for k, v in self.units.items()}

        # convert once, after all merges, to avoid pint+merge edge cases
        if units == "pint":
            df = attach_units(df)
        elif units == "header":
            df = units_in_header(df)
        # "none"/"magnitude" -> leave as plain floats

        return df


def _polygons(overlay: Overlay) -> list:
    """Every contour's polygon, in overlay order."""
    return [cont.polygon for cont in overlay]


def _rect_edge_lengths(polygons: list) -> np.ndarray:
    """``(n, 4)`` edge lengths of each polygon's minimum rotated rectangle.

    Computes the rectangles for the whole overlay in one shapely call rather
    than one per contour per extractor, which had ``LengthEx`` and ``WidthEx``
    each deriving the same rectangle independently.

    A degenerate outline (collinear, zero-extent, or absent) has a rectangle
    that collapses to a ``LineString``/``Point`` with no ``exterior``, so it has
    no length or width to report and measures ``nan``. Reporting 0 instead would
    be a claim -- and a 0-length cell passes any open-below bound, letting junk
    through -- whereas ``nan`` states that the property is undefined, and the
    filters drop what they cannot measure.
    """
    if not polygons:
        return np.empty((0, 4), dtype=float)

    rectangles = shapely.oriented_envelope(np.array(polygons, dtype=object))

    # a rectangle ring is 5 coordinates (closed); anything else is degenerate
    edges = np.full((len(polygons), 4), np.nan, dtype=float)
    intact = shapely.get_num_coordinates(rectangles) == 5
    if intact.any():
        coords = shapely.get_coordinates(rectangles[intact]).reshape(-1, 5, 2)
        edges[intact] = np.linalg.norm(np.diff(coords, axis=1), axis=2)
    return edges


def _value_frame(overlay: Overlay, name: str, values: np.ndarray) -> pd.DataFrame:
    """``id``-indexed single-column frame, float-typed even when empty."""
    return pd.DataFrame(
        {"id": [cont.id for cont in overlay], name: np.asarray(values, dtype=float)}
    ).set_index("id")


def _id_indexed(records: list[dict], columns: list[str]) -> pd.DataFrame:
    """Build an ``id``-indexed DataFrame from per-contour records, empty-safe.

    ``pd.DataFrame([])`` has no columns, so ``.set_index("id")`` raises for an
    empty overlay; passing explicit ``columns`` keeps ``id`` and the value
    column(s) present (as an empty frame) instead.
    """
    return pd.DataFrame(records, columns=["id", *columns]).set_index("id")


class AreaEx(PropertyExtractor):
    """Extract area for every contour"""

    _dim = 2

    def __init__(
        self,
        input_unit: UnitLike | None = None,
        output_unit: UnitLike | None = None,
    ):
        self._auto_unit = input_unit is None
        PropertyExtractor.__init__(
            self,
            "area",
            input_unit=input_unit if input_unit is not None else DEFAULT_UNIT_AREA,
            output_unit=output_unit if output_unit is not None else DEFAULT_UNIT_AREA,
        )

    def extract(self, overlay: Overlay, images: ImageSequenceSource, df: pd.DataFrame):
        self._calibrate(images)
        # `cont.area` stays per-contour: Instance counts mask pixels while
        # Contour measures its polygon, and only the unit conversion is common
        areas = [cont.area for cont in overlay]
        df = _value_frame(overlay, self.name, self.convert_array(areas))

        return df, {self.name: self.output_unit}


class PerimeterEx(PropertyExtractor):
    """Extract area for every contour"""

    _dim = 1

    def __init__(
        self,
        input_unit: UnitLike | None = None,
        output_unit: UnitLike | None = None,
    ):
        self._auto_unit = input_unit is None
        PropertyExtractor.__init__(
            self,
            "perimeter",
            input_unit=input_unit if input_unit is not None else DEFAULT_UNIT_LENGTH,
            output_unit=output_unit if output_unit is not None else DEFAULT_UNIT_LENGTH,
        )

    def extract(self, overlay: Overlay, images: ImageSequenceSource, df: pd.DataFrame):
        self._calibrate(images)
        polygons = _polygons(overlay)
        if polygons:
            # shapely.length yields nan for an absent polygon, which is exactly
            # right: there is no outline, so there is no perimeter to report
            perimeters = shapely.length(np.array(polygons, dtype=object))
        else:
            perimeters = np.empty(0)
        df = _value_frame(overlay, self.name, self.convert_array(perimeters))

        return df, {self.name: self.output_unit}


class CircularityEx(PropertyExtractor):
    """Extract area for every contour"""

    def __init__(
        self,
        input_unit: UnitLike | None = "1",
        output_unit: UnitLike | None = "1",
    ):
        PropertyExtractor.__init__(
            self, "circularity", input_unit=input_unit, output_unit=output_unit
        )

    def extract(self, overlay: Overlay, images: ImageSequenceSource, df: pd.DataFrame):
        areas = np.asarray(df["area"], dtype=float)
        perimeters = np.asarray(df["perimeter"], dtype=float)

        # a degenerate contour has no perimeter to divide by, so its circularity
        # is undefined rather than 0 or inf (nan also propagates in from an
        # undefined perimeter on its own)
        circularities = np.full_like(areas, np.nan)
        measurable = perimeters != 0
        circularities[measurable] = (4 * np.pi * areas[measurable]) / perimeters[
            measurable
        ] ** 2

        df = pd.DataFrame({self.name: circularities, "id": df.index}).set_index("id")

        return df, {self.name: self.output_unit}


class BoundaryClosenessEx(PropertyExtractor):
    """Distance from each cell's bounding box to the nearest image border.

    The backing property for
    :class:`~acia.segm.filter.BoundaryClosenessFilter`, which filters on how
    close a cell sits to the edge of the field of view (a cell that is partly
    outside it has unreliable size and shape). Extracting it as a column means
    the filter reads it like every other filter reads its own property, and it
    becomes plottable next to them in
    :func:`~acia.analysis.properties.plot_property_histograms`.

    The frame extent comes from the source (``size_w`` / ``size_h``), so a cell
    whose bounding box touches a border measures 0.
    """

    _dim = 1

    def __init__(
        self,
        input_unit: UnitLike | None = None,
        output_unit: UnitLike | None = None,
    ):
        self._auto_unit = input_unit is None
        PropertyExtractor.__init__(
            self,
            "boundary_closeness",
            input_unit=input_unit if input_unit is not None else DEFAULT_UNIT_LENGTH,
            output_unit=output_unit if output_unit is not None else DEFAULT_UNIT_LENGTH,
        )

    def extract(self, overlay: Overlay, images: ImageSequenceSource, df: pd.DataFrame):
        self._calibrate(images)
        size_w, size_h = images.size_w, images.size_h

        raw = []
        for cont in overlay:
            polygon = cont.polygon
            if polygon is None or polygon.is_empty:
                # degenerate contour -> distance 0 (treated as at-border)
                raw.append(0.0)
            else:
                minx, miny, maxx, maxy = polygon.bounds
                # the bounding box is the closest part of the contour to a border
                raw.append(float(min(minx, miny, size_w - maxx, size_h - maxy)))

        df = _value_frame(overlay, self.name, self.convert_array(raw))

        return df, {self.name: self.output_unit}


class LengthEx(PropertyExtractor):
    """Extracts width of cells based on the shorter edge of a minimum rotated bbox approximation"""

    _dim = 1

    def __init__(
        self,
        input_unit: UnitLike | None = None,
        output_unit: UnitLike | None = None,
    ):
        self._auto_unit = input_unit is None
        PropertyExtractor.__init__(
            self,
            "length",
            input_unit=input_unit if input_unit is not None else DEFAULT_UNIT_LENGTH,
            output_unit=output_unit if output_unit is not None else DEFAULT_UNIT_LENGTH,
        )

    def extract(self, overlay: Overlay, images: ImageSequenceSource, df: pd.DataFrame):
        self._calibrate(images)
        edges = _rect_edge_lengths(_polygons(overlay))
        # longer edge of minimum rotated bbox
        lengths = edges.max(axis=1) if len(edges) else np.empty(0)
        df = _value_frame(overlay, self.name, self.convert_array(lengths))

        return df, {self.name: self.output_unit}


class WidthEx(PropertyExtractor):
    """Extracts width of cells based on the shorter edge of a minimum rotated bbox approximation"""

    _dim = 1

    def __init__(
        self,
        input_unit: UnitLike | None = None,
        output_unit: UnitLike | None = None,
    ):
        self._auto_unit = input_unit is None
        PropertyExtractor.__init__(
            self,
            "width",
            input_unit=input_unit if input_unit is not None else DEFAULT_UNIT_LENGTH,
            output_unit=output_unit if output_unit is not None else DEFAULT_UNIT_LENGTH,
        )

    def extract(self, overlay: Overlay, images: ImageSequenceSource, df: pd.DataFrame):
        """Extract width information for all contours"""
        self._calibrate(images)
        edges = _rect_edge_lengths(_polygons(overlay))
        # shorter edge of bbox approximation
        widths = edges.min(axis=1) if len(edges) else np.empty(0)
        df = _value_frame(overlay, self.name, self.convert_array(widths))

        return df, {self.name: self.output_unit}


class LengthWidthEx(PropertyExtractor):
    """Extracts length and width of cells based on the shorter edge of a minimum rotated bbox approximation"""

    _dim = 1

    def __init__(
        self,
        prefix="",
        input_unit: UnitLike | None = None,
        output_unit: UnitLike | None = None,
    ):
        self.prefix = prefix
        self._auto_unit = input_unit is None

        PropertyExtractor.__init__(
            self,
            f"{prefix}length-width",
            input_unit=input_unit if input_unit is not None else DEFAULT_UNIT_LENGTH,
            output_unit=output_unit if output_unit is not None else DEFAULT_UNIT_LENGTH,
        )

    def extract(self, overlay: Overlay, images: ImageSequenceSource, df: pd.DataFrame):
        """Extract length and width information for all contours"""
        self._calibrate(images)
        edges = _rect_edge_lengths(_polygons(overlay))
        if len(edges):
            widths = self.convert_array(edges.min(axis=1))
            lengths = self.convert_array(edges.max(axis=1))
        else:
            widths = lengths = np.empty(0)

        df = pd.DataFrame(
            {
                f"{self.prefix}width": widths,
                f"{self.prefix}length": lengths,
                "id": [c.id for c in overlay],
            }
        ).set_index("id")

        return df, {
            f"{self.prefix}width": self.output_unit,
            f"{self.prefix}length": self.output_unit,
        }


class FrameEx(PropertyExtractor):
    """Extract the frame information for every contour"""

    def __init__(self):
        super().__init__("frame", 1)

    def extract(self, overlay: Overlay, images: ImageSequenceSource, df: pd.DataFrame):
        frames = []
        for cont in overlay:
            frames.append(self.convert(cont.frame))

        df = pd.DataFrame({self.name: frames, "id": [c.id for c in overlay]}).set_index(
            "id"
        )

        return df, {self.name: self.output_unit}


class IdEx(PropertyExtractor):
    """Extract single-cell id for every contour"""

    def __init__(self):
        super().__init__("id", 1)

    def extract(self, overlay: Overlay, images: ImageSequenceSource, df: pd.DataFrame):
        ids = []
        for cont in overlay:
            ids.append(self.convert(cont.id))

        df = pd.DataFrame({self.name: ids}).set_index("id")
        df["id"] = df.index

        return df, {self.name: self.output_unit}


class LabelEx(PropertyExtractor):
    """Extract single-cell label (from tracking) for every contour"""

    def __init__(self):
        super().__init__("label", 1)

    def extract(self, overlay: Overlay, images: ImageSequenceSource, df: pd.DataFrame):
        labels = []
        for cont in overlay:
            labels.append(self.convert(cont.label))

        df = pd.DataFrame({self.name: labels, "id": [c.id for c in overlay]}).set_index(
            "id"
        )

        return df, {self.name: self.output_unit}


class TimeEx(PropertyExtractor):
    """Extract time information for every contour.

    If no ``input_unit`` is given, the per-frame timepoints are taken from the
    image source (or the overlay) calibration -- so a source loaded with a
    ``frame_interval`` (or sliced) yields correct, automatically-updated times.
    Passing ``input_unit`` keeps the legacy ``frame * interval`` behavior.
    """

    def __init__(
        self, input_unit: UnitLike | None = None, output_unit: UnitLike | None = "hour"
    ):
        self._auto_unit = input_unit is None
        super().__init__(
            "time", input_unit if input_unit is not None else "second", output_unit
        )

    def extract(self, overlay: Overlay, images: ImageSequenceSource, df: pd.DataFrame):
        local_df = df.copy()

        if not self._auto_unit:
            # explicit input_unit -> legacy frame * interval
            local_df[self.name] = local_df["frame"].apply(self.convert)
            return local_df[[self.name]], {self.name: self.output_unit}

        # auto: pull per-frame timepoints from the source, then the overlay
        timepoints = getattr(images, "timepoints", None)
        if timepoints is None:
            timepoints = getattr(overlay, "timepoints", None)
        if timepoints is None:
            raise ValueError(
                "TimeEx(): no time information available. Pass input_unit=..., or "
                "set a frame_interval/timepoints on the image source or overlay."
            )

        out_unit = str(self.output_unit)
        local_df[self.name] = local_df["frame"].apply(
            lambda f: float(timepoints[int(f)].to(out_unit).magnitude)
        )
        return local_df[[self.name]], {self.name: self.output_unit}


class DynamicTimeEx(PropertyExtractor):
    """Extract time information for every contour when timepoints are not equi-distant"""

    def __init__(
        self,
        timepoints: list,
        relative=True,
        input_unit: UnitLike = "second",
        output_unit: UnitLike | None = "hour",
    ):
        super().__init__("time", input_unit, output_unit)

        if len(timepoints) == 0:
            raise ValueError("Need non-empty timepoint list")

        self.timepoints = np.array(timepoints)

        if relative:
            self.timepoints -= self.timepoints[0]

    def extract(self, overlay: Overlay, images: ImageSequenceSource, df: pd.DataFrame):
        # get the number of frames
        df_num_frames = np.unique(df["frame"])
        num_frames = images.size_t

        if len(self.timepoints) != len(df_num_frames):
            logger.warning(
                "Number of specified timepoints does not match with number of frames in the Dataframe: %d vs. %d timepoints",
                len(df_num_frames),
                len(self.timepoints),
            )

        if len(self.timepoints) != num_frames:
            raise ValueError(
                f"Number of specified timepoints does not match with number of frames in the time-lapse: {num_frames=} vs. {len(self.timepoints)} timepoints"
            )

        data = []
        for id, row in df.iterrows():
            data.append(
                {
                    self.name:
                    # convert to timepoint units
                    self.convert(
                        # lookup frame timepoint
                        self.timepoints[int(row["frame"])]
                    ),
                    "id": id,
                }
            )

        df = _id_indexed(data, [self.name])

        return df, {self.name: self.output_unit}


class PositionEx(PropertyExtractor):
    """Extract cell center information from image RoI detections"""

    _dim = 1

    def __init__(
        self,
        input_unit: UnitLike | None = None,
        output_unit: UnitLike | None = DEFAULT_UNIT_LENGTH,
    ):
        self._auto_unit = input_unit is None
        super().__init__(
            "position",
            input_unit=input_unit if input_unit is not None else DEFAULT_UNIT_LENGTH,
            output_unit=output_unit,
        )

    def extract(self, overlay: Overlay, images: ImageSequenceSource, df: pd.DataFrame):
        self._calibrate(images)
        # `Contour.center` is float32 (derived from the float32 `coordinates`)
        # and pint used to carry that magnitude through, so these two columns
        # were computed in single precision. Converting the array in float64
        # shifts them by ~1e-7 relative -- sub-picometre on a micrometre
        # coordinate, so the added accuracy is free of consequence here.
        centers = [cont.center for cont in overlay]
        positions_x = self.convert_array([c[0] for c in centers])
        positions_y = self.convert_array([c[1] for c in centers])
        ids = [cont.id for cont in overlay]

        return pd.DataFrame(
            {"position_x": positions_x, "position_y": positions_y, "id": ids}
        ).set_index("id"), {
            "position_x": self.output_unit,
            "position_y": self.output_unit,
        }


class FluorescenceEx(PropertyExtractor):
    """Extracting fluorescence properties from image sequence and RoI detections.

    One column per channel. A channel the source reports as not imaged at a
    frame (:func:`acia.base.channels_present` -- e.g. fluorescence taken every
    Nth frame, zero-filled in between) gets ``NaN`` there instead of a fake
    measurement of the fill.

    Args:
        channels: channel indices or names to measure. ``None`` (default):
            every channel the source has data for
            (:func:`acia.base.acquired_channels`).
        channel_names: column name per channel. ``None`` (default): the
            source's own channel names (``ch0``, ``ch1``, ... if it has none).
    """

    def __init__(
        self,
        channels=None,
        channel_names=None,
        summarize_operator=np.median,
        input_unit: UnitLike = "1",
        output_unit: UnitLike | None = "",
        parallel=6,
    ):
        super().__init__("Fluorescence", input_unit=input_unit, output_unit=output_unit)

        self.channels = channels
        self.channel_names = channel_names
        self.summarize_operator = summarize_operator
        self.parallel = parallel

        if channels is not None and channel_names is not None:
            assert len(self.channels) == len(self.channel_names), (
                "Number of channels and number of channel names must comply"
            )

    def resolve(self, images: ImageSequenceSource) -> tuple[list[int], list[str]]:
        """The channel indices and column names this extractor measures on ``images``."""
        from acia.base import acquired_channels, resolve_channel, source_channel_names

        names = source_channel_names(images)
        if self.channels is None:
            channels = acquired_channels(images)
        else:
            channels = [resolve_channel(ch, names) for ch in self.channels]
        if self.channel_names is not None:
            columns = list(self.channel_names)
        else:
            columns = [names[c] for c in channels]
        return channels, columns

    @staticmethod
    def extract_fluorescence(
        overlay: Overlay,
        image: BaseImage,
        channels: list[int],
        channel_names: list[str],
        summarize_operator,
        present: list[bool] | None = None,
    ):
        """Extract fluorescence information based on an overlay(segmentation) and corresponding image.

        Args:
            overlay (Overlay): Ovleray providing the image segmentation information
            image (BaseImage): the image itself
            channels (List[int]): list of channels (image channels) we want to investigate
            channel_names (List[str]): list of names for the channel results
            summarize_operator (_type_): summarizing operator, e.g. np.media, to compress all fluorescence values to a single one
            present (List[bool], optional): per image channel, whether it was
                acquired in this frame; a channel that was not gets ``NaN``.

        Returns:
            pd.DataFrame: pandas data frame containing columns of channel_names and the rows represent the extracted fluorescence
        """

        # hoisted out of the contour loop: get_channel() was being re-run once
        # per cell per channel, decoding the same frame thousands of times
        raw_images = [
            None
            if present is not None and not present[channel]
            # not imaged at this frame: the plane is a fill, not a measurement
            else image.get_channel(channel)
            for channel in channels
        ]

        data = []

        for cont in overlay:
            local_data = {"id": cont.id}
            for ch_id, raw_image in enumerate(raw_images):
                # the cell's pixels, gathered inside its bounding box. The
                # previous ma.masked_array(raw_image, mask=~cont.toMask(...))
                # .compressed() built three frame-sized temporaries per cell per
                # channel; contour_pixels returns the same values in the same
                # order at O(cell) cost.
                if raw_image is None:
                    local_data[channel_names[ch_id]] = np.nan
                    continue
                values = contour_pixels(cont, raw_image)

                local_data[channel_names[ch_id]] = summarize_operator(values)
            data.append(local_data)

        return _id_indexed(data, list(channel_names))

    def extract(self, overlay: Overlay, images: ImageSequenceSource, df: pd.DataFrame):
        assert overlay.numFrames() == len(images), (
            "Please make sure that the frames in your overlay fit to the frames in your image source"
        )

        from acia.base import channels_present

        channels, columns = self.resolve(images)

        def iterator(timeIterator):
            for i, overlay in enumerate(timeIterator):
                yield (
                    overlay,
                    images.get_frame(i),
                    channels,
                    columns,
                    self.summarize_operator,
                    channels_present(images, i),
                )

        result: list[pd.DataFrame] = []

        if self.parallel > 1:
            try:
                with Pool(self.parallel) as p:
                    result = p.starmap(
                        FluorescenceEx.extract_fluorescence,
                        iterator(overlay.timeIterator()),
                        chunksize=5,
                    )

            except Exception as e:
                logging.error(
                    "Parallel fluorescence extraction failed! Please run with 'parallel=1' to investigate the error!"
                )
                raise e

        else:
            result = list(
                starmap(
                    FluorescenceEx.extract_fluorescence,
                    iterator(overlay.timeIterator()),
                )
            )

        # concatenate all results
        combined_result = reduce(lambda a, b: pd.concat([a, b]), result)

        return combined_result, {name: self.output_unit for name in columns}


def default_execution_naming(source) -> str:
    """Source-aware default folder name for one scaled execution.

    * ``int`` (e.g. an OMERO image id) -> ``"execution_<id>"``
    * ``str`` (a file path or fsspec URL) -> the file *stem*, i.e. the file name
      without directory and extension (``smb://host/share/pos1.tif`` -> ``pos1``)

    For other item types (e.g. a parameter ``dict``) the name cannot be inferred;
    pass an explicit ``execution_naming`` to :func:`scale` in that case.
    """
    if isinstance(source, bool):  # bool is an int subclass; treat as unsupported
        raise ValueError(f"Cannot derive an execution name from {source!r}.")
    if isinstance(source, int):
        return f"execution_{source}"
    if isinstance(source, str):
        # strip a possible query string, then take the file stem (works for URLs)
        return Path(source.split("?", 1)[0]).stem
    raise ValueError(
        f"Cannot derive a default execution name from {type(source).__name__}. "
        "Please pass an explicit `execution_naming` function to scale()."
    )


def _source_label(image_id, name: str) -> str:
    """Short, human-readable label for one scaled source, for progress output.

    Path/URL entries show the input **file name** (``/data/pos1_roi2.tiff`` ->
    ``pos1_roi2.tiff``); ids and parameter dicts fall back to the execution folder
    name, which is the only thing that identifies them.
    """
    if isinstance(image_id, str):
        return Path(image_id.split("?", 1)[0]).name or name
    return name


# jupyter_client raises a bare RuntimeError with one of these messages when a
# kernel never becomes ready (KernelClient.wait_for_ready). All three mean the
# handshake failed *before* any cell ran, so re-executing the notebook repeats no
# work and has no side effect to duplicate -- which is what makes retrying safe.
# A kernel that dies mid-notebook raises DeadKernelError instead and is NOT
# retried here, because cells have already run.
_KERNEL_START_FAILURES = (
    "Kernel died before replying to kernel_info",
    "Kernel didn't respond in",
    "Kernel didn't respond to heartbeats in",
)


def _is_kernel_start_failure(exc: BaseException) -> bool:
    """Did this exception come from a kernel that never started?

    Matched on the message because jupyter_client raises a plain ``RuntimeError``
    for all three cases rather than a dedicated exception class.
    """
    if not isinstance(exc, RuntimeError):
        return False
    return any(msg in str(exc) for msg in _KERNEL_START_FAILURES)


def _execute_notebook(*args, kernel_start_retries: int = 1, **kwargs) -> None:
    """``papermill.execute_notebook`` that retries a kernel which never started.

    Starting a kernel is occasionally flaky under load -- observed in CI as
    ``RuntimeError: Kernel died before replying to kernel_info`` on one image of a
    batch. Nothing has executed at that point, so one more attempt is cheap and
    turns a lost stage into a slow one.
    """
    for attempt in range(kernel_start_retries + 1):
        try:
            pm.execute_notebook(*args, **kwargs)
            return
        except Exception as exc:
            if attempt >= kernel_start_retries or not _is_kernel_start_failure(exc):
                raise
            logger.warning(
                "The kernel for %s failed to start (%s); retrying (attempt %d/%d).",
                args[0] if args else kwargs.get("input_path"),
                exc,
                attempt + 2,
                kernel_start_retries + 1,
            )


def _record_failure(failed_ids: list, job: dict) -> None:
    """Isolate one source's failure from the rest of the batch.

    Every exception is isolated, not only ``PapermillExecutionError``. That one
    means "a cell raised"; a kernel that fails to start raises a bare
    ``RuntimeError``, and letting it escape aborted the whole batch -- the
    remaining sources were never attempted, which is exactly what running each
    source independently is supposed to prevent.

    The exception is logged here because ``failed_ids`` only carries the id: the
    summary at the end of :func:`scale` can say how many sources failed, never why.
    """
    logger.warning(
        "Scaling failed for %s; continuing with the remaining sources.",
        job["label"],
        exc_info=True,
    )
    failed_ids.append(job["image_id"])


def _has_stale_stage(execution_folder: Path) -> bool:
    """Whether a stage recorded under ``execution_folder`` has changed inputs.

    Looks at every ``stage_manifest.json`` in the folder (the notebooks write
    theirs to an ``output/`` subfolder) and reports ``True`` as soon as one of
    them lists an input -- including the source movie -- whose size or mtime
    differs from what was recorded. A folder without a manifest is not stale.
    """
    from acia.analysis.stage import MANIFEST_NAME, check_stale

    for manifest in Path(execution_folder).glob(f"**/{MANIFEST_NAME}"):
        stale = check_stale(manifest.parent)
        if stale:
            logger.warning(
                "%s: re-running stages, %s's input %r changed since it ran.",
                execution_folder,
                stale[0]["stage"],
                stale[0]["path"],
            )
            return True
    return False


#: what :func:`scale` does with a stage that already ran in an execution folder
ON_EXISTING = ("skip", "overwrite", "error")


def _resolve_on_existing(on_existing, exist_ok, exist_skip) -> str:
    """Map ``on_existing`` and the deprecated ``exist_ok``/``exist_skip`` to one mode."""
    legacy = exist_ok is not None or exist_skip is not None
    if on_existing is not None:
        if legacy:
            raise TypeError(
                "pass either on_existing or the deprecated exist_ok/exist_skip, "
                "not both"
            )
        if on_existing not in ON_EXISTING:
            raise ValueError(
                f"on_existing must be one of {ON_EXISTING}; got {on_existing!r}"
            )
        return str(on_existing)
    if not legacy:
        return "error"
    warnings.warn(
        "scale(exist_ok=..., exist_skip=...) is deprecated; use "
        "on_existing='skip' | 'overwrite' | 'error'.",
        DeprecationWarning,
        stacklevel=3,
    )
    if exist_skip:
        return "skip"
    return "overwrite" if exist_ok else "error"


def _stages_run_by(
    execution_folder: Path, notebook_name: str
) -> list[tuple[Path, str]]:
    """``(output_dir, stage)`` of every stage that ``notebook_name`` recorded.

    A stage names itself (``stage='DoublingTime'``), not after its notebook; the
    link is the notebook :func:`scale` ran, which the entry records under
    ``code.notebook``.
    """
    from acia.analysis.stage import MANIFEST_NAME, read_manifest

    found = []
    for manifest in Path(execution_folder).glob(f"**/{MANIFEST_NAME}"):
        stages = read_manifest(manifest.parent).get("stages") or {}
        for stage, entry in stages.items():
            if (entry.get("code") or {}).get("notebook") == notebook_name:
                found.append((manifest.parent, stage))
    return found


def _overwrite_stage(execution_folder: Path, dst: Path) -> None:
    """Remove everything one stage notebook left in ``execution_folder``.

    The stage's recorded outputs and ``summary.json`` sections (via
    :func:`~acia.analysis.stage.clear_stage`), then the executed copy of the
    notebook and its HTML rendering. Nothing another stage recorded is touched.
    """
    from acia.analysis.stage import clear_stage

    for output_dir, stage in _stages_run_by(execution_folder, dst.name):
        removed = clear_stage(output_dir, stage)
        logger.info(
            "%s: cleared stage %r (%d paths)", execution_folder, stage, len(removed)
        )
    dst.unlink(missing_ok=True)
    dst.with_suffix(".html").unlink(missing_ok=True)


def _scale_execute_one(
    job,
    additional_parameters,
    on_existing,
    kernel_name,
    storage_parameter_name,
    on_stage=None,
    stage_progress="keep",
    progress_queue=None,
):
    """Run every analysis script for one image entry.

    Module-level (not a closure) so it is picklable for the ``spawn`` process pool.
    ``job`` is a dict with ``image_id``, ``output_parent`` (str), ``source_parameters``
    (dict) and ``scripts`` (list of ``(src, dst)`` path-string pairs). Returns the
    list of execution records; raises ``PapermillExecutionError`` if a notebook fails.

    ``on_stage`` (if given) is called with the name of each stage notebook just
    before it is executed, so the caller can report what is running. Only used on
    the sequential path -- the parallel one runs this in a child process, from
    which the parent's progress bar is not reachable.

    How the per-stage cell progress is displayed depends on where we run:

    * no ``progress_queue`` (sequential) -- papermill draws its own bar in this
      process, labelled with the stage notebook and the source it runs on.
    * with a ``progress_queue`` (parallel) -- nothing is drawn here at all; cell
      progress is reported to the parent, which renders one bar per pool worker.
      Children must not draw: they share one stderr with no shared cursor, so
      their bars would overwrite each other (see :mod:`acia.analysis._scale_progress`).

    ``stage_progress`` is :func:`scale`'s parameter of the same name.
    """
    output_parent = Path(job["output_parent"])
    os.makedirs(output_parent, exist_ok=True)

    engine_name = None
    progress_key = None
    if progress_queue is not None and stage_progress != "off":
        engine_name = register_progress_engine()
        progress_key = os.getpid()
    else:
        progress_queue = None

    if on_existing == "error":
        existing = [Path(dst).name for _, dst in job["scripts"] if Path(dst).exists()]
        if existing:
            raise FileExistsError(
                f"{output_parent}: {', '.join(existing)} already ran here; pass "
                "on_existing='skip' to keep it or 'overwrite' to redo it"
            )
    elif on_existing == "overwrite":
        # clear every listed stage up front, not one by one as it runs: a stage
        # that fails would otherwise leave a later stage's old results in place,
        # computed from inputs that no longer exist
        for _, dst in job["scripts"]:
            _overwrite_stage(output_parent, Path(dst))

    # 'skip' keys on the notebook file existing. That is not enough: a
    # re-exported source (same name, other ROI / registration / frames) would
    # leave the old results in place and the next stage would draw them over
    # the new images. So a recorded input that changed since it ran -- or a
    # stage before it in this chain that re-ran -- forces a re-run.
    skip = on_existing == "skip"
    stale = skip and _has_stale_stage(output_parent)
    rerun_rest = False

    executions = []
    for src, dst in job["scripts"]:
        dst = Path(dst)
        # the notebook already exists, its inputs are unchanged -> skip it
        if dst.exists() and skip and not (stale or rerun_rest):
            continue
        rerun_rest = True

        if on_stage is not None:
            on_stage(dst.name)

        if progress_queue is not None:
            # report before the copy + kernel start, so the worker's bar shows what
            # it is about to run instead of staying blank for the kernel boot
            progress_queue.put(
                ("stage_start", progress_key, job["label"], dst.name),
            )

        shutil.copy(src, dst)

        # parameters to integrate into notebook -- inject the execution folder
        # under `storage_parameter_name` unless it is None (some notebooks derive
        # their output location differently and don't declare `storage_folder`,
        # which papermill would otherwise warn about as an unknown parameter).
        parameters = {}
        if storage_parameter_name is not None:
            parameters[storage_parameter_name] = str(dst.parent.absolute())
        parameters.update(job["source_parameters"])
        parameters.update(additional_parameters)

        # execute the notebook (its own kernel subprocess; cwd is this process's,
        # which is safe because each worker is a separate process)
        extra: dict[str, Any] = {}
        if progress_queue is not None:
            extra = {
                "progress_bar": False,
                "engine_name": engine_name,
                "progress_queue": progress_queue,
                "progress_key": progress_key,
            }
        elif stage_progress == "off":
            extra = {"progress_bar": False}
        else:
            # papermill takes a dict of tqdm kwargs; indent the label so the bar
            # reads as "cells of this stage" under scale()'s own source bar
            extra = {
                "progress_bar": {
                    "desc": f"  ↳ {dst.name} | {job['label']}",
                    "leave": stage_progress == "keep",
                }
            }

        # Tell the kernel which notebook it is running, so StageContext can record
        # the code that produced a result (a kernel cannot know this otherwise).
        # An env var rather than a papermill parameter: it needs no `parameters`
        # cell in the notebook and raises no "unknown parameter" warning.
        #
        # The *source* notebook, not the copy being executed: papermill writes
        # outputs back into `dst` as it runs, so every execution folder's copy has
        # different bytes. Hashing those would make the digest differ per image and
        # destroy the one question it exists to answer -- did this batch all run the
        # same code?
        os.environ[STAGE_NOTEBOOK_ENV] = str(src)
        # ... and which parameters it was given, so StageContext records the run's
        # real settings without every notebook having to repeat them into
        # log_params(). Same reasoning as the line above: an env var needs no
        # `parameters` cell and raises no "unknown parameter" warning.
        with contextlib.suppress(TypeError, ValueError):
            os.environ[STAGE_PARAMS_ENV] = json.dumps(parameters, default=str)

        try:
            _execute_notebook(
                dst,
                dst,
                parameters=parameters,
                cwd=dst.parent,
                kernel_name=kernel_name,
                **extra,
            )
        finally:
            os.environ.pop(STAGE_PARAMS_ENV, None)
            # papermill writes the executed notebook back into `dst` only after it
            # returns, so this cannot be done from inside the notebook -- the last
            # cell never sees the finished document
            if job.get("export_html"):
                _export_notebook_html(dst)
            if progress_queue is not None:
                # papermill closes the reporter itself, but not when it fails
                # before the notebook manager exists -- make sure the parent's
                # worker bar is always released
                progress_queue.put(("stage_end", progress_key))

        executions.append(dict(parameters=parameters, storage_folder=dst.parent))
    return executions


def _export_notebook_html(notebook: Path) -> Path | None:
    """Write an HTML rendering of an executed notebook beside it.

    A run's own record of what it looked like, readable without Jupyter. Entirely
    best-effort: ``nbconvert`` is an optional dependency and a failed export must
    never be the reason a completed analysis reports failure.
    """
    try:
        from nbconvert import HTMLExporter  # noqa: PLC0415 -- optional dependency

        body, _ = HTMLExporter().from_filename(str(notebook))
        target = notebook.with_suffix(".html")
        target.write_text(body, encoding="utf-8")
        return target
    except Exception:
        logger.debug("could not export %s to HTML", notebook, exc_info=True)
        return None


def scale(
    output_path: Path,
    analysis_script: Path | list[Path],
    image_ids: list[int | str | dict],
    additional_parameters=None,
    exist_ok=None,
    execution_naming=None,
    exist_skip=None,
    kernel_name=None,
    parameter_name: str = "image_id",
    max_workers: int = 1,
    storage_parameter_name: str | None = "storage_folder",
    stage_progress: str = "keep",
    export_html: bool = False,
    on_existing: str | None = None,
):
    """Scale an analysis notebook to several image sources.

    Each entry in ``image_ids`` identifies one image source and triggers one
    notebook execution. An entry may be:

    * an ``int`` -- e.g. an OMERO image id (default folder ``execution_<id>``),
    * a ``str`` -- a local path or fsspec URL such as ``smb://host/share/x.tif``
      (default folder name is the file stem, e.g. ``x``),
    * a ``dict`` -- arbitrary parameters merged into the notebook; provide an
      explicit ``execution_naming`` for these.

    The identifier is injected into the notebook under ``parameter_name``
    (default ``"image_id"``), so existing notebooks keep working. The notebook is
    responsible for turning it into a concrete source (e.g.
    ``OmeroSequenceSource(image_id)`` or ``SambaSequenceSource.from_url(image_id)``).

    **Hint:** the analysis script should only use absolute paths as the file is copied and executed in another folder.

    Args:
        output_path (Path): the general output path to the storage
        analysis_script (Path): the template script
        image_ids (list[int | str | dict]): image sources to scale over (ids,
            paths/URLs, or parameter dicts).
        additional_parameters (dict): Parameters to be inserted into the jupyter script
        exist_ok (Bool): deprecated, use ``on_existing``. ``exist_ok=True`` without
            ``exist_skip`` maps to ``"overwrite"``, ``False`` to ``"error"``.
        execution_naming (Callable): maps an entry to its output folder name. By
            default :func:`default_execution_naming` is used, which dispatches on
            the entry type (id -> ``execution_<id>``, path -> file stem).
        exist_skip (Bool): deprecated, use ``on_existing``; ``True`` maps to
            ``"skip"``.
        kernel_name (str): specifies the notebook kernel to be used. None is the default kernel.
        parameter_name (str): name of the notebook parameter the identifier is
            injected as (ignored for ``dict`` entries, which are merged as-is).
        storage_parameter_name (str | None): the notebook parameter the per-run
            output/execution folder (absolute) is injected under. Defaults to
            ``"storage_folder"``. Set it to match the notebook's own output
            parameter, or to ``None`` to not inject it at all (avoids papermill's
            "Passed unknown parameter" warning for notebooks that derive their
            output location some other way).
        max_workers (int): how many notebooks to execute concurrently. ``1``
            (default) runs them sequentially, exactly as before. Values > 1 run
            that many notebooks in parallel using a **process** pool started with
            the ``"spawn"`` method (not threads: papermill sets the working
            directory with a process-global ``os.chdir`` that threads would race
            on; and not ``fork``: spawning fresh processes avoids duplicating a
            CUDA-initialised parent kernel -- the classic Jupyter crash). Each
            execution is still its own kernel subprocess, so a worker whose kernel
            dies only fails its own image. On a **single GPU** keep this small
            (2-3): every concurrent run loads its own model, so throughput is
            bounded by GPU memory, not CPU cores.
        export_html (bool): also write an HTML rendering of every executed
            notebook next to it (``<stage>.html``), readable without Jupyter.
            Off by default: it costs time and disk per ROI and stage, and the
            executed ``.ipynb`` holds the same content.
        on_existing (str): what to do with a stage notebook that already ran in
            an execution folder, decided per stage (the copied notebook is the
            marker) and per execution folder:

            * ``"skip"`` -- keep it, unless an input it recorded (the source
              movie included) changed since it ran; once one stage of a chain
              re-runs, every later stage in ``analysis_script`` re-runs too.
              Resumable and incremental: append a stage and only it runs.
            * ``"overwrite"`` -- clear and redo every stage in
              ``analysis_script``. Clearing removes, per execution folder, what
              that stage recorded in ``stage_manifest.json`` (its outputs, its
              manifest entry, its ``summary.json`` sections -- see
              :func:`acia.analysis.stage.clear_stage`) and the executed notebook
              (and ``.html``). Stages not in ``analysis_script``, the source
              data, and anything a different stage also recorded are kept.
            * ``"error"`` (default) -- refuse to run in a folder where one of the
              stages already ran (that source fails; the others still run).
        stage_progress (str): how the per-notebook cell progress is shown --
            ``"keep"`` (default) leaves the finished bars on screen as a per-stage
            timing log, ``"collapse"`` removes each bar once its stage is done, and
            ``"off"`` shows only the source bar. See below for what the two levels
            look like.

    **Progress output.** There are always two levels: one bar counting *sources*,
    and per-notebook bars counting *cells*. Running sequentially, the source bar is
    labelled with what is running right now and papermill's own bars sit underneath
    it::

        01_Segment.ipynb | pos001_roi001.tiff:  33%|███| 1/3 [04:41<09:23, 281.63s/source]
          ↳ 01_Segment.ipynb | pos001_roi001.tiff: 100%|███| 21/21 [01:21<00:00, 3.88s/cell]

    With ``max_workers > 1`` there is no single "current" source, so the source bar
    reports the one that just finished and each worker gets its own bar instead::

        Sources:  33%|███| 1/3 [04:41<09:23, 281.63s/source]
          [w1] pos001_roi001.tiff | 02_Track.ipynb:   57%|███| 12/21 [00:32<00:35, 3.91s/cell]
          [w2] pos002_roi001.tiff | 01_Segment.ipynb: 19%|█  |  4/21 [00:00<00:03, 4.88cell/s]

    Those worker bars are drawn by *this* process from progress the workers report
    over a queue -- children never write bars themselves, because they share one
    stderr with no shared cursor and would overwrite each other.
    """

    on_existing = _resolve_on_existing(on_existing, exist_ok, exist_skip)

    if execution_naming is None:
        execution_naming = default_execution_naming

    if isinstance(analysis_script, str):
        # if this is just a single string, then we make it a list of a single path
        analysis_script = [Path(analysis_script)]
    elif isinstance(analysis_script, Path):
        analysis_script = [analysis_script]
    elif isinstance(analysis_script, Iterable):
        analysis_script = list(map(Path, analysis_script))

    for script in analysis_script:
        if not script.exists():
            raise ValueError(f"Analysis script {script} does not exist!")

    if additional_parameters is None:
        additional_parameters = {}

    experiment_executions = []

    failed_ids: list[int | str | dict] = []

    # warn (don't fail) if two entries map to the same output folder, since later
    # executions would otherwise silently overwrite earlier ones
    seen_names: dict[str, object] = {}
    for entry in image_ids:
        if isinstance(entry, dict):
            continue  # naming for dicts is user-defined; skip the heuristic check
        name = execution_naming(entry)
        if name in seen_names:
            logger.warning(
                "Execution name %r maps to multiple sources (%r and %r); their "
                "outputs will collide. Pass a unique `execution_naming` to avoid this.",
                name,
                seen_names[name],
                entry,
            )
        seen_names[name] = entry

    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")

    if stage_progress not in ("keep", "collapse", "off"):
        raise ValueError(
            "stage_progress must be one of 'keep', 'collapse', 'off'; "
            f"got {stage_progress!r}"
        )

    # Resolve naming + per-entry parameters up front (in this process, so a lambda
    # `execution_naming` still works). Each job is fully picklable for the pool.
    jobs: list[dict[str, Any]] = []
    for image_id in image_ids:
        # per-entry notebook parameters: dict entries are merged as-is,
        # everything else is injected under `parameter_name`.
        if isinstance(image_id, dict):
            source_parameters = dict(image_id)
        else:
            source_parameters = {parameter_name: image_id}

        name = execution_naming(image_id)
        output_parent = output_path / name
        jobs.append(
            {
                "image_id": image_id,
                "label": _source_label(image_id, name),
                "output_parent": str(output_parent),
                "export_html": export_html,
                "source_parameters": source_parameters,
                "scripts": [
                    (str(s), str(output_parent / s.name)) for s in analysis_script
                ],
            }
        )

    if max_workers == 1:
        # sequential (default) -- the bar reports the notebook currently running
        # and the source it runs on, e.g. "02_Track.ipynb | pos001_roi002.tiff".
        with tqdm(jobs, unit="source") as pbar:
            for job in pbar:
                pbar.set_description(job["label"])
                try:
                    experiment_executions.extend(
                        _scale_execute_one(
                            job,
                            additional_parameters,
                            on_existing,
                            kernel_name,
                            storage_parameter_name,
                            on_stage=lambda stage, label=job["label"]: (
                                pbar.set_description(f"{stage} | {label}")
                            ),
                            stage_progress=stage_progress,
                        )
                    )
                except Exception:
                    _record_failure(failed_ids, job)
    else:
        # Run several notebooks in parallel. A *process* pool (spawn) is required,
        # not threads: papermill sets the working directory with a process-global
        # os.chdir, which threads would race on (mislocating each run's relative
        # outputs). spawn also avoids duplicating a CUDA-initialised parent kernel.
        # Failures are collected here in the parent as each future completes.
        ctx = multiprocessing.get_context("spawn")
        with contextlib.ExitStack() as stack:
            # The workers report their progress here instead of drawing bars of
            # their own (see the "Progress output" note above). A Manager queue is
            # used because a plain mp.Queue cannot be passed as a submit() argument.
            progress_queue = None
            if stage_progress != "off":
                try:
                    manager = stack.enter_context(ctx.Manager())
                    progress_queue = manager.Queue()
                except Exception:  # pragma: no cover - environment dependent
                    logger.warning(
                        "Could not start the progress manager; falling back to the "
                        "source bar only.",
                        exc_info=True,
                    )

            # several sources run at once, so "currently running" is not a single
            # thing on the source bar: it reports the one that just finished (and
            # whether it failed). What each worker does right now is on its own bar.
            bars = _WorkerBars(total_sources=len(jobs), mode=stage_progress)
            pool = stack.enter_context(
                ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx)
            )
            futures = {
                pool.submit(
                    _scale_execute_one,
                    job,
                    additional_parameters,
                    on_existing,
                    kernel_name,
                    storage_parameter_name,
                    None,
                    stage_progress,
                    progress_queue,
                ): job
                for job in jobs
            }
            try:
                pending = set(futures)
                while pending:
                    # a short timeout instead of as_completed() so the worker bars
                    # are drained and redrawn while nothing completes
                    done, pending = wait(
                        pending, timeout=0.2, return_when=FIRST_COMPLETED
                    )
                    if progress_queue is not None:
                        bars.drain(progress_queue)
                    for future in done:
                        job = futures[future]
                        status = "done"
                        try:
                            experiment_executions.extend(future.result())
                        except Exception:
                            _record_failure(failed_ids, job)
                            status = "FAILED"
                        bars.advance_total(f"{status} {job['label']}")
                    bars.tick()
            finally:
                bars.close()

    if len(failed_ids) > 0:
        error_ratio = len(failed_ids) / len(image_ids) * 100

        logging.warning(
            "The scaling failed in %d/%d (%.3f%%) executions. Please report failes with the link to the script and the image id to your administrator in order to further improve the software.",
            len(failed_ids),
            len(image_ids),
            error_ratio,
        )
        if error_ratio > 10:
            # error rates of more than 10% are definitively acceptable
            logging.error("Such a high error rate is not acceptable!")

    return experiment_executions


def extract_growth(
    overlay: Overlay,
    images: ImageSequenceSource,
    *,
    time_unit: str = "hour",
    agg: AggMode = "sum",
) -> tuple[pd.DataFrame, GrowthRateResult, Figure]:
    """Single-cell table + log-linear growth-rate fit in one call.

    Convenience wrapper combining single-cell extraction and the growth-rate fit
    (the last two steps of a typical time-lapse pipeline). Builds a per-cell table
    with ``frame`` + physical ``time`` (in ``time_unit``) + physical ``area``
    columns via :class:`ExtractorExecutor`, then fits
    ``area ~ exp(growth_rate * time)`` aggregated per timepoint by ``agg`` with
    :func:`~acia.analysis.growth_rate.estimate_growth_rate`.

    Args:
        overlay: the (already filtered) contours to measure.
        images: the calibrated image source (provides ``pixel_size`` for area and
            ``timepoints`` for time).
        time_unit: output unit for the time column and growth rate.
        agg: per-timepoint aggregation of the value column (e.g. ``"sum"`` for
            total area, ``"count"`` for cell number).

    Returns:
        ``(table, result, figure)`` -- the single-cell ``DataFrame``, the
        :class:`~acia.analysis.growth_rate.GrowthRateResult`, and the fit
        ``matplotlib`` figure.
    """
    table = ExtractorExecutor().execute(
        overlay,
        images,
        [FrameEx(), TimeEx(output_unit=time_unit), AreaEx()],
        units="none",
    )
    result, figure = estimate_growth_rate(
        table, time_col="time", value_col="area", agg=agg
    )
    return table, result, figure
