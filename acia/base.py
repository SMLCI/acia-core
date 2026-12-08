"""All basic functionality for acia"""

from __future__ import annotations

import copy
import logging
import multiprocessing
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence, Sized
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from acia.registration import FrameTransform
    from acia.segm.local import THWCSequenceSource

import cv2
import numpy as np
import shapely.affinity
import tqdm
from PIL import Image, ImageDraw
from shapely.geometry import MultiPolygon, Polygon
from tqdm.contrib.concurrent import process_map

from acia.colors import resolve_channel_color
from acia.notebook import JupyterVisualizationMixin, normalize_to_uint8

from .utils import largest_polygon, mask_to_polygons, polygon_to_mask


def unpack(data, function):
    return function(*data)


class Instance:
    """Cell instance based on an image mask and a label"""

    def __init__(
        self,
        mask: np.ndarray,
        frame: int,
        label: int,
        id=None,
        score: float | None = None,
        bbox: tuple[slice, slice] | None = None,
    ):
        """Create an object instance

        Args:
            mask (np.ndarray): mask of the object where the object pixels are marked with [label] value
            frame (int): frame in the time-lapse
            label (int): label of the object (as marked in the mask)
            id (_type_, optional): Unique identifier for the object. Defaults to None.
            score (float, optional): E.g. confidence of the detection method. Defaults to None.
            bbox (tuple[slice, slice], optional): this label's ``(rows, cols)``
                bounding box within ``mask``, as returned by
                ``scipy.ndimage.find_objects``. Every derived geometry is
                computed inside it, so supplying it saves locating the label --
                the only step that still has to look at the whole frame. One
                ``find_objects`` call yields the boxes for a whole frame at once
                (see :func:`~acia.segm.formats.overlay_from_masks`). Derived
                lazily when omitted.
        """
        # derived-value caches; invalidated by the mask/label setters below
        self._polygon: Polygon | MultiPolygon | None = None
        self._center: tuple[float, float] | None = None
        self._bbox: tuple[int, int, int, int] | None = None
        self._crop: np.ndarray | None = None

        self.mask = mask
        self.frame = frame
        self.label = label
        self.id = id  # id is unique in an overlay
        self.score = score
        self.time = None  # pint timestamp, set when the overlay carries a time model

        # set last: assigning mask/label above runs _invalidate(), which would
        # otherwise drop the box the caller just handed us
        if bbox is not None:
            rows, cols = bbox
            self._bbox = (rows.start, rows.stop, cols.start, cols.stop)

    @property
    def mask(self) -> np.ndarray:
        return self._mask

    @mask.setter
    def mask(self, value: np.ndarray):
        self._mask = value
        self._invalidate()

    @property
    def label(self):
        return self._label

    @label.setter
    def label(self, value):
        self._label = value
        self._invalidate()

    def _invalidate(self):
        """Drop cached values derived from ``mask``/``label``."""
        self._polygon = None
        self._center = None
        # a bounding box belongs to one (mask, label) pair, including one that
        # was passed in: after either changes it points at the wrong pixels
        self._bbox = None
        self._crop = None

    @property
    def _bounds(self) -> tuple[int, int, int, int] | None:
        """Half-open ``(y0, y1, x0, x1)`` box of this label, or ``None`` if absent.

        Derived with a single full-frame pass and then cached, so the frame is
        scanned once per instance rather than once per geometry access.
        """
        if self._bbox is None:
            matches = self.mask == self.label
            rows = np.flatnonzero(matches.any(axis=1))
            if len(rows) == 0:
                return None
            cols = np.flatnonzero(matches.any(axis=0))
            self._bbox = (
                int(rows[0]),
                int(rows[-1]) + 1,
                int(cols[0]),
                int(cols[-1]) + 1,
            )
        return self._bbox

    @property
    def _cropped_mask(self) -> np.ndarray | None:
        """Binary mask of this label, cropped to :attr:`_bounds` (cached).

        Everything derived from the object's shape reads this instead of the
        full-frame :attr:`binary_mask`, which is what made every geometry access
        cost O(frame) rather than O(cell).
        """
        if self._crop is None:
            bounds = self._bounds
            if bounds is None:
                return None
            y0, y1, x0, x1 = bounds
            self._crop = self.mask[y0:y1, x0:x1] == self.label
        return self._crop

    @property
    def binary_mask(self):
        """Full-frame boolean mask of this instance.

        Kept frame-sized because callers overlay it on the image (see
        :meth:`toMask` and the fluorescence extractor). Shape-derived properties
        use :attr:`_cropped_mask` instead.
        """
        return self.mask == self.label

    @property
    def center(self):
        # compute (x,y) center on pixel level

        # cached: callers (e.g. viz.render_tracking) ask for it once per edge
        # per frame
        if self._center is None:
            crop = self._cropped_mask
            if crop is None:
                # empty mask: keep the historical nan, via the same expression
                bin_mask = self.binary_mask
                x = np.median(np.nonzero(np.max(bin_mask, axis=0)))
                y = np.median(np.nonzero(np.max(bin_mask, axis=1)))
            else:
                y0, _, x0, _ = self._bounds  # type: ignore[misc]
                # median of (offset + indices) == offset + median(indices), so
                # cropping shifts the result without changing it
                x = x0 + np.median(np.nonzero(np.max(crop, axis=0)))
                y = y0 + np.median(np.nonzero(np.max(crop, axis=1)))

            self._center = (x, y)

        return self._center

    @property
    def area(self) -> float:
        """Compute the area inside the contour

        Returns:
            [float]: area
        """
        crop = self._cropped_mask
        if crop is None:
            return 0.0
        # every pixel of the label lies inside its bounding box, so the cropped
        # count equals the full-frame one (fragmented masks included)
        return float(np.sum(crop))

    def toMask(self, height, width):
        """
        Render contour mask onto new image

        height: height of the image
        width: width of the image
        """
        bin_mask = self.binary_mask
        m_height, m_width = bin_mask.shape
        if m_height != height:
            logging.warning("Mask height %d != requested height %d!", m_height, height)
        if m_width != width:
            logging.warning("Mask width %s != requested width %s!", m_width, width)

        return bin_mask

    @property
    def polygon(self) -> Polygon | MultiPolygon | None:
        """Outline of this instance, traced from its mask.

        Traced inside the label's bounding box and then shifted back into frame
        coordinates. Polygonising the full frame instead -- which is what this
        did -- costs O(frame) per cell, so the same cell got ~4x more expensive
        each time the image dimensions doubled.
        """
        if self._polygon is None:
            crop = self._cropped_mask
            if crop is None:
                return None
            polygon = mask_to_polygons(crop)
            if polygon is not None:
                y0, _, x0, _ = self._bounds  # type: ignore[misc]
                if (x0, y0) != (0, 0):
                    polygon = shapely.affinity.translate(polygon, xoff=x0, yoff=y0)
            self._polygon = polygon
        return self._polygon

    @property
    def is_fragmented(self) -> bool:
        """Whether this instance's mask has more than one connected component.

        Such a mask has no single outline, so :attr:`coordinates` (and
        :meth:`draw`) can only represent its largest part -- see
        :func:`~acia.utils.largest_polygon`. Lets a caller that is about to
        persist or render many instances report how many are affected instead
        of losing the smaller parts silently.
        """
        return isinstance(self.polygon, MultiPolygon)

    @property
    def coordinates(self) -> np.ndarray:
        """Extract contour coordinates

        A mask with disconnected components has no single outline; its largest
        part is used (see :func:`~acia.utils.largest_polygon`), matching what
        :meth:`draw` renders. :attr:`is_fragmented` reports when that applies.

        Raises:
            ValueError: if the polygon is not valid or None

        Returns:
            np.ndarray: Nx2 contour coordinates of the polygon
        """
        poly = self.polygon
        if poly is None:
            raise ValueError("Polygon is None (empty mask).")

        if not poly.is_valid:
            raise ValueError("Invalid Shapely polygon.")

        poly = largest_polygon(poly)
        if poly is None:
            raise ValueError("Polygon holds no parts (empty mask).")

        # polygon.exterior.coords returns a coordinate sequence with first==last (closed ring)
        coords = np.array(
            poly.exterior.coords[:-1]
        )  # remove duplicate last point if needed
        return coords

    def draw(self, image, draw=None, outlineColor=(255, 255, 0), fillColor=None):
        """Draws instance onto an image

        Args:
            image (np.array | PIL.Image): the image to draw onto
            draw (PIL.ImageDraw, optional): Drawing Tool. Defaults to None.
            outlineColor (tuple, optional): Color of the Instance contour. None means no contour is drawn. Defaults to (255, 255, 0).
            fillColor (tuple, optional): Color of the contour fill. Defaults to None (no filling).

        Returns:
            np.array | PIL.Image: The image containing the drawn contour.
        """
        # TODO: make this more efficient
        if draw is None:
            draw = ImageDraw.Draw(image)

        # get the contour coordinates (largest part only, for a mask with
        # disconnected components -- same choice `coordinates` makes)
        coords = np.stack(largest_polygon(self.polygon).exterior.coords, axis=0).astype(
            int
        )
        # draw the polygon
        draw.polygon(tuple(coords.flatten()), outline=outlineColor, fill=fillColor)


class Contour:
    """Class for object contour detection (e.g. Cell object)"""

    def __init__(
        self, coordinates: np.ndarray, score: float, frame: int, id, label=None
    ):
        """Create Contour

        Args:
            coordinates (np.ndarray): coordinates in (x,y) list
            score (float): segmentation score
            frame (int): frame index
            id (any): unique id
            label: class-defining label of the contour
        """
        # derived-value cache; dropped by the `coordinates` setter below
        self._polygon: Polygon | None = None

        self.coordinates = np.array(coordinates, dtype=np.float32)
        self.score = score
        self.frame = frame
        self.id = id
        self.label = label
        self.time = None  # pint timestamp, set when the overlay carries a time model

    @property
    def coordinates(self) -> np.ndarray:
        """The contour outline as an ``(N, 2)`` array of ``(x, y)`` points.

        Note that mutating the returned array **in place** (``cont.coordinates[0]
        = ...``) does not invalidate the cached :attr:`polygon`; assign to the
        attribute instead, as :meth:`scale` does.
        """
        return self._coordinates

    @coordinates.setter
    def coordinates(self, value: np.ndarray):
        self._coordinates = np.array(value, dtype=np.float32)
        self._polygon = None

    def _toMask(self, height: int, width: int) -> np.ndarray:
        """
        Render contour mask onto existing image

        img: pillow image
        fillValue: mask values inside the contour
        outlineValues: mask values on the outline (border)
        """
        # perform rasterization into mask
        result: np.ndarray = polygon_to_mask(self.polygon, height, width)
        return result

    def toMask(self, height, width):
        """
        Render contour mask onto new image

        height: height of the image
        width: width of the image
        """
        return self._toMask(height=height, width=width)

    def draw(self, image, draw=None, outlineColor=(255, 255, 0), fillColor=None):
        is_numpy = isinstance(image, np.ndarray)

        # Deal with numpy or PIL.Image
        if is_numpy:
            # convert into rgb PIL image
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            image = Image.fromarray(image)

        if draw is None:
            draw = ImageDraw.Draw(image)

        draw.polygon(
            list(map(tuple, self.coordinates)), outline=outlineColor, fill=fillColor
        )

        if is_numpy:
            # return the numpy version
            return np.asarray(image)
        else:
            # return the PIL image
            return image

    def scale(self, scale: float):
        """Apply scale factor to contour coordinates

        Args:
            scale (float): the multplication factor
        """
        # assign rather than mutate in place, so the cached polygon is dropped
        self.coordinates = self.coordinates * scale

    @property
    def center(self):
        return np.array(self.polygon.centroid.coords[0], dtype=np.float32)

    @property
    def area(self) -> float:
        """Compute the area inside the contour

        Returns:
            [float]: area
        """
        return float(self.polygon.area)

    @property
    def polygon(self) -> Polygon:
        """Shapely outline built from :attr:`coordinates` (cached).

        Cached because a single extraction run reads it several times per
        contour -- once per geometry property, plus once per filter -- and
        rebuilding the polygon each time was a measurable share of that.
        """
        if self._polygon is None:
            self._polygon = Polygon(self.coordinates)
        return self._polygon

    def __repr__(self) -> str:
        return str(self.id)


class Overlay:
    """Overlay contains Contours at different frames and provides functionalities iterate and modify them"""

    def __init__(
        self,
        contours: Sequence[Contour | Instance],
        frames=None,
        timepoints=None,
        frame_interval=None,
    ):
        self.contours: list[Contour | Instance] = list(contours)
        if frames is not None:
            frames = sorted(list(frames))
        self.__frames = frames

        self.cont_lookup: dict[Any, Contour | Instance] = {
            cont.id: cont for cont in self.contours
        }

        self._timepoints = None
        self._frame_interval = None
        if timepoints is not None or frame_interval is not None:
            self._set_time(timepoints=timepoints, frame_interval=frame_interval)

    def add_contour(self, contour: Contour | Instance):
        self.contours.append(contour)
        self.cont_lookup[contour.id] = contour

    def add_contours(self, contours: Sequence[Contour | Instance]):
        for cont in contours:
            self.add_contour(cont)

    def __getitem__(self, key):
        """``overlay[id]`` -> contour by id; ``overlay[slice|list]`` -> temporal
        sub-overlay (frames remapped to ``0..n-1``, time model carried)."""
        if isinstance(key, slice | list | range | np.ndarray):
            return self._slice_frames(key)
        return self.cont_lookup[key]

    def _slice_frames(self, key) -> Overlay:
        all_frames = sorted(self.frames())
        if isinstance(key, slice):
            selected = list(np.array(all_frames)[key])
        else:
            selected = [all_frames[int(i)] for i in key]

        selected_set = set(selected)
        frame_map = {old: new for new, old in enumerate(selected)}

        new_contours = []
        for cont in self.contours:
            if cont.frame in selected_set:
                new_cont = copy.deepcopy(cont)
                new_cont.frame = frame_map[cont.frame]
                new_contours.append(new_cont)

        sub = Overlay(new_contours, frames=list(range(len(selected))))
        tp = self.timepoints
        if tp is not None and len(selected) > 0:
            sub = sub.with_timepoints(tp[selected])
        return sub

    def __iter__(self):
        return iter(self.contours)

    def __add__(self, other):
        jointContours = self.contours + other.contours
        return Overlay(jointContours)

    def select_ids(self, ids: Iterable) -> Overlay:
        """Sub-overlay holding only the contours whose ``id`` is in ``ids``.

        Typical use is syncing an overlay with a filtered property table, whose
        index is the contour id: ``overlay.select_ids(df.index)``.

        The frame axis is kept as it is -- frames whose detections were all
        filtered away stay in ``frames()`` -- so mask stacks and videos rendered
        from the result stay aligned with the image sequence. The time model is
        carried over as well.

        Contours are shared with this overlay, not copied: mutate a contour of
        either and the other sees it. A tracking graph over this overlay is not
        touched; restrict it separately (e.g. ``tracking_graph.subgraph(ids)``).

        Ids are matched as-is, without dtype coercion. When ``ids`` and the
        overlay are both non-empty but nothing matches, a warning is logged --
        usually the ids changed type, e.g. ``"12"`` vs ``12`` after a CSV
        round-trip.

        Args:
            ids: contour ids to keep (list, set, ``pd.Index``, ``pd.Series``, ...).

        Returns:
            Overlay: the filtered overlay.
        """
        keep = set(ids)
        selected = [cont for cont in self.contours if cont.id in keep]

        if keep and self.contours and not selected:
            logging.warning(
                "select_ids: none of the %d given ids matches a contour id -- "
                "check the id dtype (given e.g. %r, overlay has e.g. %r)",
                len(keep),
                next(iter(keep)),
                self.contours[0].id,
            )

        sub = Overlay(selected, frames=[int(f) for f in self.frames()])
        # contours already carry their `time`, so copy the model, don't re-stamp
        sub._timepoints = self._timepoints
        sub._frame_interval = self._frame_interval
        return sub

    def __len__(self):
        return len(self.contours)

    def numFrames(self):
        return len(self.frames())

    def frames(self):
        if self.__frames:
            return self.__frames
        else:
            return np.unique([c.frame for c in self.contours])

    # --- time model (pint), so detections carry timestamps ---

    def _frame_extent(self) -> int:
        fr = self.frames()
        return int(np.max(fr)) + 1 if len(fr) else 0

    @property
    def timepoints(self):
        """Per-frame pint ``Quantity`` of timepoints, or ``None`` if uncalibrated."""
        from acia.timing import resolve_timepoints

        if self._timepoints is not None:
            return self._timepoints
        if self._frame_interval is not None:
            return resolve_timepoints(
                self._frame_extent(), frame_interval=self._frame_interval
            )
        return None

    @property
    def timestamps(self):
        """Pint ``Quantity`` of per-contour timestamps (in ``contours`` order)."""
        tp = self.timepoints
        if tp is None:
            return None
        return tp[[c.frame for c in self.contours]]

    def _set_time(self, *, timepoints=None, frame_interval=None) -> Overlay:
        from acia.timing import to_quantity

        self._timepoints = timepoints
        self._frame_interval = to_quantity(frame_interval)
        tp = self.timepoints
        if tp is not None:
            for cont in self.contours:
                if 0 <= cont.frame < len(tp):
                    cont.time = tp[cont.frame]
        return self

    def with_timepoints(self, timepoints) -> Overlay:
        """Attach explicit per-frame timepoints (pint) and stamp each detection."""
        return self._set_time(timepoints=timepoints)

    def with_frame_interval(self, interval) -> Overlay:
        """Attach a scalar frame interval (pint) and stamp each detection."""
        return self._set_time(frame_interval=interval)

    def scale(self, scale: float):
        """Scale the contour with the specified scale factor

           Applies the scale factor to all coordinates individually

        Args:
            scale (float): [description]
        """
        for cont in self.contours:
            if isinstance(cont, Contour):
                cont.scale(scale)

    def croppedContours(self, cropping_parameters: tuple[slice, slice]):
        y, x = cropping_parameters
        miny, maxy, minx, maxx = y.start, y.stop, x.start, x.stop

        crop_rectangle = Polygon(
            [(minx, miny), (maxx, miny), (maxx, maxy), (minx, maxy)]
        )

        def __crop_function_filter(contour: Contour | Instance) -> bool:
            if not isinstance(contour, Contour):
                return False  # Instance doesn't have coordinates attribute
            try:
                return bool(crop_rectangle.contains(Polygon(contour.coordinates)))
            # TODO: more precise exception catching here!
            # pylint: disable=W0703
            except Exception:
                # if we have problems to convert to shapely polygon, we cannot include it
                logging.warning(
                    "Have to drop Polygon: It cannot be converted into a shapely Polygon."
                )
                return False

        for cont in filter(__crop_function_filter, self.contours):
            if isinstance(cont, Contour):
                new_cont = copy.deepcopy(cont)
                new_cont.coordinates -= np.array([minx, miny])
                yield new_cont

    def time_iterator(
        self, start_frame=None, end_frame=None, frame_range=None
    ) -> Iterable[Overlay]:
        return self.timeIterator(
            startFrame=start_frame, endFrame=end_frame, frame_range=frame_range
        )

    def timeIterator(
        self, startFrame=None, endFrame=None, frame_range=None
    ) -> Iterable[Overlay]:
        """
        Creates an iterator that returns an Overlay for every frame between starFrame and endFrame

        startFrame: first frame number
        endFrame: last frame number
        """
        if len(self.frames()) == 0:
            yield Overlay([])

        if startFrame is None:
            startFrame = np.min(self.frames())

        if endFrame is None:
            endFrame = np.max(self.frames())

        assert startFrame >= 0
        assert endFrame >= 0
        assert endFrame <= np.max(self.frames())

        it_frames: Iterable[int] = range(startFrame, endFrame + 1)

        if self.__frames:
            it_frames = sorted(self.__frames)

        # frame for every contour
        frame_information = np.array(
            list(map(lambda cont: cont.frame, self.contours)), dtype=np.int64
        )
        # numpy array of contours (dtype=np.object)
        contour_array = np.array(self.contours)

        # iterate frames
        for frame in it_frames:
            if frame_range and frame not in frame_range:
                continue

            # mask for contour array for this frame
            cont_mask = frame_information == frame
            # filter sub overlay with all contours in the current frame
            yield Overlay(list(contour_array[cont_mask]))

    def toMasks(self, height, width, binary_mask=True) -> list[np.ndarray]:
        """
        Turn the individual overlays into masks. For every time point we create a mask of all contours.

        returns: List of masks (np.ndarray[bool])

        height: height of the image
        width: width of the image
        """
        # deferred: acia.segm.rasterize imports acia.base
        from acia.segm.rasterize import contour_labels, frame_label_mask

        masks = []
        for timeOverlay in self.timeIterator():
            conts = list(timeOverlay)

            if binary_mask:
                # every contour counts towards the union regardless of its
                # label, so number them positionally rather than by label -- a
                # contour labelled 0 would otherwise vanish from the union
                local_mask = (
                    frame_label_mask(
                        conts,
                        height=height,
                        width=width,
                        labels=range(1, len(conts) + 1),
                        exact_polygons=True,
                    )
                    > 0
                )
            else:
                labels = contour_labels(conts, enumerate_fallback=True)
                max_label = max(labels, default=0)
                dtype = np.uint16 if max_label < np.iinfo(np.uint16).max else np.uint32
                # exact_polygons: this is the documented rasterisation of an
                # overlay, so polygons keep the pixel-centre rule they had when
                # every cell was rasterized over the whole frame
                local_mask = frame_label_mask(
                    conts,
                    height=height,
                    width=width,
                    labels=labels,
                    exact_polygons=True,
                ).astype(dtype)

            # append frame mask to list of masks
            masks.append(local_mask)

        return masks

    def draw(
        self,
        image: np.ndarray | Image.Image,
        outlineColor: str
        | tuple[int, ...]
        | Callable[[Contour | Instance], tuple[int, ...]]
        | None = None,
        fillColor: str
        | tuple[int, ...]
        | Callable[[Contour | Instance], tuple[int, ...]]
        | None = None,
    ) -> np.ndarray | Image.Image:
        """Draw an overly onto an image frame. Hint: overlay should only contain contours for a single frame

        Args:
            image (np.ndarray | Image): Image to draw onto
            outlineColor (str | Callable[[Contour], tuple[int]], optional): Color of the object outlines. If this is a function, the function computes the color for every contour/instance individually. Defaults to None (no contour is drawn).
            fillColor (str | Callable[[Contour], tuple[int]], optional): Fill color of the object. If this is a function, the function computes the color for every contour/instance individually. Defaults to None (no fill). Defaults to None.

        Returns:
            np.ndarray | Image: the updated image object
        """

        if self.numFrames() > 1:
            logging.warning(
                "Drawing overlay onto a frame while the overlay contains instances from multiple frames!"
            )

        is_numpy = isinstance(image, np.ndarray)
        pil_image: Image.Image

        # Deal with numpy or PIL.Image
        if is_numpy:
            assert isinstance(image, np.ndarray)
            # convert into rgb PIL image
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            pil_image = Image.fromarray(image)
        else:
            assert isinstance(image, Image.Image)
            pil_image = image

        imdraw = ImageDraw.Draw(pil_image)
        for timeOverlay in self.timeIterator():
            for cont in timeOverlay:
                oc_local: str | tuple[int, ...] | None = None
                fc_local: str | tuple[int, ...] | None = None

                # compute the contour color for the object
                if outlineColor is not None:
                    if callable(outlineColor):
                        oc_local = outlineColor(cont)
                    else:
                        oc_local = outlineColor
                # compute the fill color for the object
                if fillColor is not None:
                    if callable(fillColor):
                        fc_local = fillColor(cont)
                    else:
                        fc_local = fillColor

                cont.draw(
                    pil_image, outlineColor=oc_local, fillColor=fc_local, draw=imdraw
                )

        if is_numpy:
            # return the numpy version
            return np.asarray(pil_image)
        else:
            # return the PIL image
            return pil_image


class BaseImage:
    """Base class for an image from an image source"""

    @property
    def raw(self):
        raise NotImplementedError("Please implement this function!")

    @property
    def num_channels(self):
        raise NotImplementedError()

    def get_channel(self, channel: int):
        raise NotImplementedError()


class ArrayImage(BaseImage):
    """A `BaseImage` backed directly by a numpy array (e.g. a cropped frame)."""

    def __init__(self, content: np.ndarray, frame: int | None = None):
        self.content = content
        self.frame = frame

    @property
    def raw(self):
        return self.content

    @property
    def num_channels(self):
        if len(self.raw.shape) == 2:
            return 1
        return self.raw.shape[-1]

    def get_channel(self, channel: int):
        assert channel < self.num_channels
        if self.num_channels == 1 and len(self.raw.shape) == 2:
            return self.raw
        return self.raw[..., channel]

    def __getitem__(self, item):
        return self.raw[item]


class Processor:
    """Base class for a processor"""


class ImageSequenceSource(Iterable[BaseImage], Sized):
    """Base class for an image sequence source (e.g. Tiff, OMERO, png, ...).

    Supports numpy-style indexing over the (T, H, W, C) axes:

    * ``src[5]`` -> the frame at index 5 (a :class:`BaseImage`)
    * ``src[::2]`` -> a view sequence of every second frame
    * ``src[3:23, 10:90, 10:90, 0]`` -> a cropped, single-channel subsequence
    """

    @property
    def num_channels(self) -> int:
        raise NotImplementedError()

    @property
    def size_t(self) -> int:
        raise NotImplementedError()

    @property
    def size_h(self) -> int:
        raise NotImplementedError()

    @property
    def size_w(self) -> int:
        raise NotImplementedError()

    @property
    def size_c(self) -> int:
        raise NotImplementedError()

    def get_frame(self, frame: int) -> BaseImage:
        raise NotImplementedError()

    def reader_for_frame(self, frame: int) -> tuple[ImageSequenceSource, int]:
        """``(source, frame)`` of the innermost source that actually reads ``frame``.

        A view (crop, registration, RGB) reads frame ``i`` from its ``parent``'s
        frame ``i``, so it hands the question down; a reader answers with itself.
        Used to close and reopen exactly the reader behind a frame that failed to
        read (:func:`acia.io_retry.reopen_reader`).
        """
        parent = getattr(self, "parent", None)
        step = getattr(parent, "reader_for_frame", None)
        if callable(step):
            found: tuple[ImageSequenceSource, int] = step(frame)
            return found
        if parent is not None and callable(getattr(parent, "get_frame", None)):
            return parent, frame
        return self, frame

    def __iter__(self) -> Iterator[BaseImage]:
        for i in range(self.size_t):
            yield self.get_frame(i)

    def __len__(self) -> int:
        return self.size_t

    def __getitem__(self, key):
        """numpy-style indexing over (T, H, W, C). See class docstring."""
        t_key, spatial = self._split_index(key)

        if isinstance(t_key, int | np.integer):
            idx = self._resolve_t_index(int(t_key))
            frame = self.get_frame(idx)
            if spatial:
                return ArrayImage(frame.raw[spatial], frame=idx)
            return frame

        if isinstance(t_key, slice):
            t_indices = list(range(*t_key.indices(self.size_t)))
        else:
            # fancy indexing: a list/array of frame indices
            t_indices = [self._resolve_t_index(int(i)) for i in t_key]

        return SlicedSequenceSource(self, t_indices, spatial)

    def _resolve_t_index(self, idx: int) -> int:
        n = self.size_t
        if idx < 0:
            idx += n
        if not 0 <= idx < n:
            raise IndexError(f"frame index {idx} out of range for size_t={n}")
        return idx

    # --- physical calibration (time + space), all optional and in pint units ---

    @property
    def timepoints(self):
        """Per-frame pint ``Quantity`` of timepoints, or ``None`` if uncalibrated."""
        from acia.timing import resolve_timepoints

        return resolve_timepoints(
            self.size_t,
            timepoints=getattr(self, "_timepoints_raw", None),
            frame_interval=getattr(self, "_frame_interval", None),
        )

    @property
    def pixel_size(self):
        """Pint length per pixel (scalar or ``[y, x]``), or ``None``."""
        return getattr(self, "_pixel_size", None)

    def with_frame_interval(self, interval):
        """Tag this source with a scalar frame interval (pint); returns self."""
        from acia.timing import to_quantity

        self._frame_interval = to_quantity(interval)
        self._timepoints_raw = None
        return self

    def with_timepoints(self, timepoints):
        """Tag this source with explicit per-frame timepoints (pint); returns self."""
        self._timepoints_raw = timepoints
        self._frame_interval = None
        return self

    def with_pixel_size(self, pixel_size):
        """Tag this source with a pixel size (pint length per pixel); returns self."""
        from acia.timing import to_quantity

        self._pixel_size = to_quantity(pixel_size)
        return self

    def _init_calibration(self, frame_interval=None, timepoints=None, pixel_size=None):
        """Store load-time calibration (called from concrete source constructors)."""
        from acia.timing import to_quantity

        self._frame_interval = to_quantity(frame_interval)
        self._timepoints_raw = timepoints
        self._pixel_size = to_quantity(pixel_size)

    def _split_index(self, key) -> tuple[Any, tuple]:
        """Split an index into the temporal key and the trailing spatial key.

        Expands a single ``Ellipsis`` against the frame dimensionality so that
        e.g. ``src[..., 0]`` selects channel 0 across all frames.
        """
        if not isinstance(key, tuple):
            return key, ()

        key_list = list(key)
        if Ellipsis in key_list:
            frame_ndim = self.get_frame(0).raw.ndim
            total = 1 + frame_ndim  # T + frame axes
            n_explicit = len(key_list) - 1  # all entries except the Ellipsis
            fill = max(total - n_explicit, 0)
            i = key_list.index(Ellipsis)
            key_list = key_list[:i] + [slice(None)] * fill + key_list[i + 1 :]

        return key_list[0], tuple(key_list[1:])

    def to_channel(self, c: int) -> ImageSequenceSource:
        """Return a lazy single-channel view of this source.

        Args:
            c: the channel index to select.

        Returns:
            ImageSequenceSource: a view of this source with only channel ``c``
            (equivalent to ``self[..., c]``).
        """
        return cast(ImageSequenceSource, self[..., c])

    def crop_rotated(self, spec: RotatedCropSpec) -> RotatedCropSequenceSource:
        """Return a lazy rotated-rectangle crop view of this source.

        The crop is defined by a :class:`RotatedCropSpec` (center, size, angle).
        Each frame is warped on demand so the resulting source stays lazy and the
        parent's calibration (``pixel_size``/``timepoints``) is preserved.

        Args:
            spec: The rotated-rectangle crop specification.

        Returns:
            RotatedCropSequenceSource: A lazy straightened crop of this source.
        """
        return RotatedCropSequenceSource(self, spec)

    def register(
        self, transforms: dict[int, FrameTransform], *, on_missing: str = "warn"
    ) -> RegisteredSequenceSource:
        """Return a lazy drift-corrected view of this source.

        Each frame is corrected on demand via
        :func:`acia.registration.apply_correction` using the transform stored
        for that frame index.

        Args:
            transforms: Frame index -> :class:`~acia.registration.FrameTransform`
                (within this source), as estimated by a
                :class:`~acia.registration.RegistrationMethod` and persisted via
                :mod:`acia.registration_persistence`.
            on_missing: How to handle a frame with no stored transform — see
                :class:`RegisteredSequenceSource`. Defaults to ``"warn"``.

        Returns:
            RegisteredSequenceSource: A lazy corrected view of this source.
        """
        return RegisteredSequenceSource(self, transforms, on_missing=on_missing)

    def to_rgb(
        self, *, channel: int = 0, colors: dict[int, str] | None = None
    ) -> RGBSequenceSource:
        """Return a lazy ``(H, W, 3)`` uint8 RGB view of this source.

        With ``colors=None`` (the default), renders ``channel`` in grayscale:
        that channel's plane is normalized to uint8 via
        :func:`acia.notebook.normalize_to_uint8`, then triplicated across the
        color axis. With ``colors``, renders a per-channel color composite:
        each channel present in ``colors`` is normalized independently,
        scaled by its assigned color, and additively blended (clipped to
        ``[0, 255]``); channels not present in ``colors`` are not rendered.

        Args:
            channel: Channel index to render in grayscale mode. Ignored when
                ``colors`` is given. Defaults to ``0``.
            colors: Optional mapping of channel index -> color, where each
                color is a hex string (e.g. ``"#00FF00"``) or a name from
                :data:`acia.colors.CHANNEL_COLORS` (case-insensitive). See
                :func:`acia.colors.resolve_channel_color`. Defaults to
                ``None`` (grayscale mode).

        Returns:
            RGBSequenceSource: A lazy view of this source whose
            ``get_frame(t)`` yields ``(H, W, 3)`` uint8 frames. No frame is
            read or converted until it is accessed.

        Raises:
            ValueError: if any color in ``colors`` is not a known channel
                name and not a color :func:`matplotlib.colors.to_rgb` can
                parse.
        """
        return RGBSequenceSource(self, channel=channel, colors=colors)

    def materialize(self) -> THWCSequenceSource:
        """Eagerly freeze this (possibly lazy) source into an in-memory source.

        Stacks every frame into a single ``(T, H, W, C)`` array, normalizing
        grayscale ``(H, W)`` frames to ``(H, W, 1)``, and returns a
        :class:`~acia.segm.local.THWCSequenceSource` carrying the same
        ``pixel_size``/``timepoints``. This trades RAM for repeated warp/IO CPU
        and lets a large parent be released once a small ROI has been extracted.

        Frames are copied into a pre-allocated output array one at a time
        instead of being collected in a list first: a frame's ``raw`` is often
        only a *view* into a much larger parent buffer (a slice of a stack, a
        channel selection, a freshly decoded file), and holding all ``T`` views
        alive at once would pin ``T`` parent buffers in memory. Peak usage here
        is the output array plus a single frame.

        Returns:
            THWCSequenceSource: An in-memory source independent of any parent.
        """
        from acia.segm.local import THWCSequenceSource

        if self.size_t == 0:
            raise ValueError("Cannot materialize an empty source (size_t == 0).")

        def _frame(i):
            raw = np.asarray(self.get_frame(i).raw)
            return raw[..., None] if raw.ndim == 2 else raw  # (H, W) -> (H, W, 1)

        first = _frame(0)
        arr = np.empty((self.size_t, *first.shape), dtype=first.dtype)
        arr[0] = first
        del first
        for i in range(1, self.size_t):
            frame = _frame(i)
            if frame.shape != arr.shape[1:]:
                # np.stack used to catch this; assignment alone would broadcast
                raise ValueError(
                    f"Frame {i} has shape {frame.shape}, expected {arr.shape[1:]}; "
                    "cannot materialize a source with inhomogeneous frames."
                )
            arr[i] = frame

        return THWCSequenceSource(
            arr,
            timepoints=self.timepoints,
            pixel_size=self.pixel_size,
            channel_names=getattr(self, "channel_names", None),
            channels_acquired=presence_mask(self),
        )


@dataclass(frozen=True)
class RotatedCropSpec:
    """Specification of a rotated-rectangle crop.

    The crop is described in the parent image's pixel coordinate system. The
    region is straightened (de-rotated) into an axis-aligned output of shape
    ``(size[1], size[0])`` == ``(h, w)``.

    Attributes:
        center: Rectangle center as ``(x, y)`` in pixel coordinates.
        size: Output size as ``(w, h)`` in pixels; both must be positive ints.
        angle: Rotation angle in degrees, counter-clockwise, following the
            OpenCV ``getRotationMatrix2D`` convention.
    """

    center: tuple[float, float]
    size: tuple[int, int]
    angle: float

    def __post_init__(self) -> None:
        w, h = self.size
        for name, value in (("width", w), ("height", h)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(
                    f"RotatedCropSpec size {name} must be a positive integer, "
                    f"got {value!r}"
                )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-friendly dict representation.

        Returns:
            dict: ``{"center": [x, y], "size": [w, h], "angle": angle}``.
        """
        return {
            "center": [float(self.center[0]), float(self.center[1])],
            "size": [int(self.size[0]), int(self.size[1])],
            "angle": float(self.angle),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RotatedCropSpec:
        """Build a :class:`RotatedCropSpec` from a plain dict.

        Args:
            data: A mapping as produced by :meth:`to_dict`.

        Returns:
            RotatedCropSpec: The reconstructed spec.
        """
        cx, cy = data["center"]
        w, h = data["size"]
        return cls(
            center=(float(cx), float(cy)),
            size=(int(w), int(h)),
            angle=float(data["angle"]),
        )


def _channel_count(source) -> int:
    """``source.size_c``, or frame 0's channel count for a source without it."""
    try:
        return int(source.size_c)
    except NotImplementedError:
        raw = np.asarray(source.get_frame(0).raw)
        return int(raw.shape[-1]) if raw.ndim == 3 else 1


def channels_present(source, frame: int) -> list[bool]:
    """Which of ``source``'s channels were actually acquired at ``frame``.

    A channel imaged only every Nth frame (e.g. fluorescence next to phase
    contrast) reads as zeros at the other frames; a source that can tell
    (:meth:`~acia.segm.czi_source.CZISequenceSource.channels_present`) says so
    here. Any other source -- or a view without the method -- is taken to have
    every channel at every frame.
    """
    getter = getattr(source, "channels_present", None)
    if callable(getter):
        return [bool(v) for v in getter(frame)]
    return [True] * _channel_count(source)


def presence_mask(source, size_t: int | None = None) -> np.ndarray | None:
    """``(T, C)`` bool: which channel was acquired at which frame.

    ``None`` for a source that cannot be sparse (no ``channels_present``), so the
    per-frame walk is skipped where it could only ever answer "all of them".
    ``size_t`` limits the walk to the first frames (default: all of them).
    """
    if not callable(getattr(source, "channels_present", None)):
        return None
    n_c = _channel_count(source)
    n_t = int(source.size_t) if size_t is None else int(size_t)
    mask = np.ones((n_t, n_c), dtype=bool)
    for t in range(mask.shape[0]):
        present = channels_present(source, t)
        mask[t, : len(present)] = present[:n_c]
    return mask


def source_channel_names(source) -> list[str]:
    """The channel names ``source`` carries, else ``ch0``, ``ch1``, ...

    Names that do not match the channel count are ignored: a wrong name is worse
    than a generic one.
    """
    n = _channel_count(source)
    names = getattr(source, "channel_names", None)
    if names and len(names) == n:
        return unique_channel_names(names)
    return [f"ch{i}" for i in range(n)]


def unique_channel_names(names) -> list[str]:
    """``names`` with repeats told apart: ``EGFP``, ``EGFP_2``, ``EGFP_3``.

    Two channels sharing a name should not happen -- it usually means a
    mislabelled channel setup -- and left alone it makes them indistinguishable
    (one table column would overwrite the other). So a repeat is renamed by its
    occurrence and a warning says so. Matching is case-insensitive, like
    :func:`resolve_channel`.
    """
    out: list[str] = []
    seen: dict[str, int] = {}
    taken = {str(name).casefold() for name in names}
    renamed = []
    for i, name in enumerate(str(n) for n in names):
        key = name.casefold()
        if key not in seen:
            seen[key] = 1
            out.append(name)
            continue
        seen[key] += 1
        new = f"{name}_{seen[key]}"
        while new.casefold() in taken:  # never collide with a real name
            seen[key] += 1
            new = f"{name}_{seen[key]}"
        taken.add(new.casefold())
        out.append(new)
        renamed.append(f"channel {i} {name!r} -> {new!r}")
    if renamed:
        warnings.warn(
            "several channels share a name, which should not happen -- check the "
            f"acquisition's channel setup. Renamed: {'; '.join(renamed)}.",
            stacklevel=2,
        )
    return out


def resolve_channel(channel: int | str, names: list[str]) -> int:
    """A channel given as 0-based index or as name -> its index.

    A name is matched case-insensitively against ``names`` (e.g.
    :func:`source_channel_names`). An index is checked against their count.

    Raises:
        ValueError: on an unknown name or an out-of-range index -- the message
            lists the channels there are.
    """
    n = max(1, len(names))
    listing = ", ".join(f"{i}: {name!r}" for i, name in enumerate(names)) or "0"
    if isinstance(channel, str):
        wanted = channel.strip().casefold()
        for i, name in enumerate(names):
            if str(name).casefold() == wanted:
                return i
        raise ValueError(f"no channel named {channel!r}; the channels are {listing}.")
    index = int(channel)
    if not 0 <= index < n:
        raise ValueError(f"channel {index} out of range; the channels are {listing}.")
    return index


def channel_index(source, channel: int | str) -> int:
    """:func:`resolve_channel` against ``source``'s own channel names."""
    return resolve_channel(channel, source_channel_names(source))


def acquired_channels(source, *, exclude=()) -> list[int]:
    """Indices of the channels acquired at least once, minus ``exclude``.

    ``exclude`` takes indices or names (e.g. the segmentation channel). A channel
    the source lists but never imaged -- e.g. a CZI channel that this position
    skipped -- is left out, so an analysis reports only channels with data.
    """
    names = source_channel_names(source)
    items = exclude if isinstance(exclude, list | tuple | set) else [exclude]
    skip = {resolve_channel(item, names) for item in items}
    mask = presence_mask(source)
    ever: list[bool] = (
        [True] * len(names) if mask is None else np.any(mask, axis=0).tolist()
    )
    return [c for c in range(len(names)) if ever[c] and c not in skip]


def warp_rotated_crop(raw: np.ndarray, spec: RotatedCropSpec) -> np.ndarray:
    """Straighten one frame's rotated rectangle into an axis-aligned crop.

    The frame-level half of :class:`RotatedCropSequenceSource`, factored out so a
    caller that already holds a decoded frame (e.g. a frames-outer export pass
    cropping one frame for several ROIs) can reuse the exact same warp instead of
    going back through the lazy view -- there is one implementation of this
    matrix, just as there is one :func:`acia.registration.apply_correction`.

    A rotated rectangle that extends past the image bounds is filled with a zero
    border (no crash). Frames are interpolated with ``INTER_LINEAR``; this crops
    intensity images, not label/mask images (linear interpolation would blend
    label ids).

    Args:
        raw: One frame, grayscale ``(H, W)`` or multi-channel ``(H, W, C)``.
        spec: The rotated rectangle to straighten.

    Returns:
        np.ndarray: The crop, ``(h, w)`` for a 2D input and ``(h, w, C)``
            otherwise, with ``(w, h) == spec.size``.
    """
    cx, cy = spec.center
    w, h = spec.size
    M = cv2.getRotationMatrix2D((cx, cy), spec.angle, 1.0)
    M[0, 2] += w / 2 - cx
    M[1, 2] += h / 2 - cy

    if raw.ndim == 2:
        # grayscale (H, W): warpAffine handles directly
        return cv2.warpAffine(raw, M, (w, h), flags=cv2.INTER_LINEAR)

    if raw.shape[2] <= 4:
        # up to 4 channels: warpAffine handles directly, but it collapses a
        # trailing singleton channel -- restore the (H, W, C) axis so a
        # (H, W, 1) parent does not silently become a 2D frame.
        out = cv2.warpAffine(raw, M, (w, h), flags=cv2.INTER_LINEAR)
        return out if out.ndim == 3 else out[..., None]

    # cv2.warpAffine only supports <= 4 channels: warp per-channel and re-stack
    channels = [
        cv2.warpAffine(raw[..., c], M, (w, h), flags=cv2.INTER_LINEAR)
        for c in range(raw.shape[2])
    ]
    return np.stack(channels, axis=-1)


class RotatedCropSequenceSource(ImageSequenceSource, JupyterVisualizationMixin):
    """A lazy rotated-rectangle crop view over a parent sequence.

    Each frame is warped on demand via OpenCV so the rotated region is
    straightened and centered into an axis-aligned ``(h, w)`` output. Pixel
    spacing is unchanged by rotation and no frames are dropped, so ``pixel_size``
    and ``timepoints`` pass through from the parent (own-wins-else-parent).

    A rotated rectangle that extends past the image bounds is filled with a zero
    border (no crash).

    Note:
        ``pixel_size`` pass-through is exact only for isotropic (square) pixels.
        For an anisotropic ``[y, x]`` pixel size, a rotation that is not a
        multiple of 90 degrees mixes the axes, so the reported pixel size is
        approximate. Frames are interpolated with ``INTER_LINEAR``; this crops
        intensity images, not label/mask images (linear interpolation would
        blend label ids).
    """

    def __init__(self, parent: ImageSequenceSource, spec: RotatedCropSpec):
        self.parent = parent
        self.spec = spec

    def _warp(self, raw: np.ndarray) -> np.ndarray:
        return warp_rotated_crop(raw, self.spec)

    def get_frame(self, frame: int) -> BaseImage:
        idx = self._resolve_t_index(frame)
        raw = np.asarray(self.parent.get_frame(idx).raw)
        return ArrayImage(self._warp(raw), frame=idx)

    @property
    def size_t(self) -> int:
        return self.parent.size_t

    @property
    def size_h(self) -> int:
        return int(self.spec.size[1])

    @property
    def size_w(self) -> int:
        return int(self.spec.size[0])

    @property
    def size_c(self) -> int:
        return int(self.parent.size_c)

    @property
    def num_channels(self) -> int:
        return int(self.parent.num_channels)

    def channels_present(self, frame: int) -> list[bool]:
        """The parent's :func:`channels_present` (a crop drops no channel)."""
        return channels_present(self.parent, self._resolve_t_index(frame))

    @property
    def channel_names(self) -> list[str]:
        return source_channel_names(self.parent)

    @property
    def timepoints(self):
        # an explicit calibration set on the view itself wins
        if (
            getattr(self, "_timepoints_raw", None) is not None
            or getattr(self, "_frame_interval", None) is not None
        ):
            return super().timepoints
        return self.parent.timepoints

    @property
    def pixel_size(self):
        own = getattr(self, "_pixel_size", None)
        if own is not None:
            return own
        return self.parent.pixel_size


class RegisteredSequenceSource(ImageSequenceSource):
    """A lazy drift-corrected view over a parent sequence.

    Each frame is corrected on demand via
    :func:`acia.registration.apply_correction`, using the
    :class:`~acia.registration.FrameTransform` stored for that frame index (a
    per-position transform dict, as produced by batch-apply and persisted via
    :mod:`acia.registration_persistence`). A registration correction does not
    change frame dimensions, unlike a crop, so ``size_h``/``size_w``/``size_c``/
    ``num_channels`` simply delegate straight to the parent -- no dimension
    recomputation.

    ``on_missing`` decides what happens to a frame that has no stored transform
    (one that failed during batch-apply):

    - ``"warn"`` (default) -- return it unchanged with a warning. Never a hard
      crash, so a segmentation/tracking notebook consuming this source can keep
      going even if a handful of frames never got a stored correction. Note
      that an uncorrected frame is off by the *full* accumulated drift, so in a
      sequence that has drifted it reads as a visible jump.
    - ``"nearest"`` -- correct it with the nearest available frame's transform
      instead. Drift between neighboring frames is usually far smaller than
      drift since the reference, so this is normally much closer to right than
      leaving the frame alone; it is still an approximation, and warns as such.
    - ``"error"`` -- raise ``KeyError``. For callers that would rather stop than
      consume a partially-corrected sequence.

    Warnings are emitted once per frame index rather than once per call, so a
    lazy multi-pass consumer (crop -> write) does not repeat them on every pass.
    :attr:`missing_frames` lets a caller report the whole set once instead.
    """

    MISSING_POLICIES = ("warn", "nearest", "error")

    def __init__(
        self,
        parent: ImageSequenceSource,
        transforms: dict[int, FrameTransform],
        *,
        on_missing: str = "warn",
    ):
        if on_missing not in self.MISSING_POLICIES:
            raise ValueError(
                f"Unknown on_missing policy {on_missing!r}; expected one of "
                f"{', '.join(self.MISSING_POLICIES)}."
            )
        self.parent = parent
        self.transforms = transforms
        self.on_missing = on_missing
        self._missing: set[int] = set()

    @property
    def missing_frames(self) -> set[int]:
        """Frame indices requested so far that had no stored transform."""
        return set(self._missing)

    def _nearest_transform(self, idx: int) -> FrameTransform | None:
        """The transform of the stored frame index closest to ``idx``."""
        if not self.transforms:
            return None
        nearest = min(self.transforms, key=lambda stored: (abs(stored - idx), stored))
        return self.transforms[nearest]

    def transform_for(self, frame: int) -> FrameTransform | None:
        """The correction this view applies to ``frame``, per ``on_missing``.

        The single place the missing-transform policy lives: it resolves the
        stored transform (or the nearest one), warns once per frame index and
        records the index in :attr:`missing_frames`. :meth:`get_frame` uses it
        to correct pixels; a caller that wants to *compose* the correction with
        something else -- :meth:`spec_for`, so a crop can be taken from the
        uncorrected frame in one warp -- asks for the transform instead, and
        the report of what was missing comes out the same either way.

        Returns:
            FrameTransform | None: ``None`` means "use the frame as it is",
            which is what ``on_missing='warn'`` does for a frame that has no
            transform of its own and no neighbour to borrow from.

        Raises:
            KeyError: if the frame has no transform and ``on_missing='error'``.
        """
        return self._transform_for(self._resolve_t_index(frame))

    def _transform_for(self, idx: int) -> FrameTransform | None:
        """:meth:`transform_for` for an already-resolved frame index."""
        transform = self.transforms.get(idx)
        if transform is not None:
            return transform

        first_time = idx not in self._missing
        self._missing.add(idx)

        if self.on_missing == "error":
            raise KeyError(
                f"RegisteredSequenceSource: no stored correction for frame "
                f"{idx} (on_missing='error')."
            )

        if self.on_missing == "nearest":
            transform = self._nearest_transform(idx)

        if transform is None:
            if first_time:
                warnings.warn(
                    f"RegisteredSequenceSource: no stored correction for "
                    f"frame {idx}; returning it uncorrected.",
                    stacklevel=3,
                )
            return None

        if first_time:
            warnings.warn(
                f"RegisteredSequenceSource: no stored correction for frame "
                f"{idx}; correcting it with the nearest available frame's "
                "transform instead (approximate).",
                stacklevel=3,
            )
        return transform

    def spec_for(self, frame: int, spec: RotatedCropSpec) -> RotatedCropSpec:
        """``spec``, given in this corrected view's coordinates, in ``frame``'s own.

        The corrected view lives in the reference frame's coordinate system, so
        a crop spec against it is a reference-frame rectangle. Running it back
        through this frame's own transform says where that same rectangle sits
        in the *uncorrected* frame -- which is what lets
        :class:`RegisteredRotatedCropSource` take the crop straight out of the
        raw frame, with one interpolation instead of correcting the whole frame
        and then cropping the result.

        Args:
            frame: Frame index, resolved as everywhere else.
            spec: The rectangle in reference-frame (corrected) coordinates.

        Returns:
            RotatedCropSpec: The same rectangle in ``frame``'s coordinates, or
                ``spec`` unchanged where there is no correction to undo.
        """
        from acia.registration import apply_correction_to_spec, invert

        transform = self._transform_for(self._resolve_t_index(frame))
        if transform is None:
            return spec
        # The rotation pivots about the FULL frame's center, so this has to be
        # the full frame's shape -- a crop's would silently misplace the box.
        return apply_correction_to_spec(
            spec, invert(transform), shape=(self.size_h, self.size_w)
        )

    def crop_rotated(self, spec: RotatedCropSpec) -> RegisteredRotatedCropSource:
        """A rotated crop of this corrected view, taken in a single warp.

        Overrides :meth:`ImageSequenceSource.crop_rotated` so that cropping a
        corrected view does not resample twice (correct the whole frame, then
        crop it). See :class:`RegisteredRotatedCropSource`.
        """
        return RegisteredRotatedCropSource(self, spec)

    def get_frame(self, frame: int) -> BaseImage:
        idx = self._resolve_t_index(frame)
        transform = self._transform_for(idx)
        image = self.parent.get_frame(idx)
        if transform is None:
            return image

        from acia.registration import apply_correction

        corrected = apply_correction(np.asarray(image.raw), transform)
        return ArrayImage(corrected, frame=idx)

    def channels_present(self, frame: int) -> list[bool]:
        """The parent's :func:`channels_present` (a correction drops no channel)."""
        return channels_present(self.parent, self._resolve_t_index(frame))

    @property
    def channel_names(self) -> list[str]:
        return source_channel_names(self.parent)

    @property
    def size_t(self) -> int:
        return self.parent.size_t

    @property
    def size_h(self) -> int:
        return self.parent.size_h

    @property
    def size_w(self) -> int:
        return self.parent.size_w

    @property
    def size_c(self) -> int:
        return self.parent.size_c

    @property
    def num_channels(self) -> int:
        return self.parent.num_channels

    @property
    def timepoints(self):
        return self.parent.timepoints

    @property
    def pixel_size(self):
        return self.parent.pixel_size


class RegisteredRotatedCropSource(RotatedCropSequenceSource):
    """A rotated crop of a drift-corrected view, taken in a **single** warp.

    What :meth:`RegisteredSequenceSource.crop_rotated` returns. Correcting a
    frame and then cropping the result are both affine maps, so they compose:
    instead of resampling the whole frame onto the reference grid and resampling
    that again into the rectangle, this maps the rectangle back into the
    uncorrected frame's own coordinates (:meth:`RegisteredSequenceSource.spec_for`)
    and takes it straight out of the raw frame.

    Same crop, geometrically -- the composition is exact -- but one
    interpolation instead of two, so it is both sharper and cheaper: the
    full-frame warp disappears, which on a 2048x2048 frame is the bulk of the
    per-frame cost. A rectangle that overhangs the frame also picks up the zero
    border once rather than twice.

    The parent read from is the corrected view's *parent* (the raw sequence); a
    correction changes no dimension, so every size and the calibration are the
    same either way, and the missing-transform bookkeeping still runs through
    :meth:`RegisteredSequenceSource.transform_for`.
    """

    def __init__(self, registered: RegisteredSequenceSource, spec: RotatedCropSpec):
        super().__init__(registered.parent, spec)
        self.registered = registered

    def get_frame(self, frame: int) -> BaseImage:
        idx = self._resolve_t_index(frame)
        spec = self.registered.spec_for(idx, self.spec)
        raw = np.asarray(self.parent.get_frame(idx).raw)
        return ArrayImage(warp_rotated_crop(raw, spec), frame=idx)


class RGBSequenceSource(ImageSequenceSource):
    """A lazy grayscale-to-RGB or per-channel color-composite view.

    With ``colors=None``, each frame is rendered by selecting ``channel``'s
    plane, normalizing it to uint8 via :func:`acia.notebook.normalize_to_uint8`,
    and triplicating it across the color axis. With ``colors`` given, each
    channel present in ``colors`` is normalized independently, scaled by its
    resolved RGB color, and additively blended, clipped to ``[0, 255]``.
    Colors are resolved once at construction time (via
    :func:`acia.colors.resolve_channel_color`), so an unknown color name or
    invalid hex string raises ``ValueError`` immediately rather than on first
    frame access. ``colors`` must not be empty -- pass ``colors=None`` for
    grayscale mode instead. Channel indices (``channel`` and every key of
    ``colors``) are validated against each frame's actual channel count as
    it is read, raising a clear ``ValueError`` rather than a bare numpy
    ``IndexError``; this does not special-case sources whose frames are
    already RGB-like (e.g. an already-3-channel source, or chaining
    ``to_rgb()`` on the output of another ``to_rgb()`` call) -- those are
    still rendered via ``channel``/``colors`` like any other source, with no
    pass-through or idempotency guarantee.

    Rendering to RGB does not change the frame's temporal/spatial extent, so
    ``size_t``/``size_h``/``size_w``/``pixel_size``/``timepoints`` delegate
    straight to the parent, mirroring :class:`RegisteredSequenceSource`.
    ``size_c``/``num_channels`` are always ``3`` (not delegated), since the
    output is always an RGB image regardless of how many channels the parent
    has.
    """

    def __init__(
        self,
        parent: ImageSequenceSource,
        channel: int = 0,
        colors: dict[int, str] | None = None,
    ):
        self.parent = parent
        self.channel = channel
        self.colors = colors
        self._resolved_colors: dict[int, np.ndarray] | None = None
        if colors is not None:
            if len(colors) == 0:
                raise ValueError(
                    "colors must not be empty; pass colors=None for grayscale mode"
                )
            self._resolved_colors = {
                c: np.array(resolve_channel_color(color), dtype=np.float32)
                for c, color in colors.items()
            }

    def _select_channel(self, raw: np.ndarray, c: int) -> np.ndarray:
        n_channels = 1 if raw.ndim == 2 else raw.shape[-1]
        if not 0 <= c < n_channels:
            raise ValueError(
                f"channel index {c} out of range for a frame with "
                f"{n_channels} channel(s)"
            )
        return raw if raw.ndim == 2 else raw[..., c]

    def get_frame(self, frame: int) -> BaseImage:
        idx = self._resolve_t_index(frame)
        raw = np.asarray(self.parent.get_frame(idx).raw)

        if self._resolved_colors is None:
            plane = self._select_channel(raw, self.channel)
            gray = normalize_to_uint8(plane)
            rgb = np.stack((gray,) * 3, axis=-1)
        else:
            h, w = raw.shape[0], raw.shape[1]
            acc = np.zeros((h, w, 3), dtype=np.float32)
            for c, rgb_0to1 in self._resolved_colors.items():
                plane = self._select_channel(raw, c)
                gray = normalize_to_uint8(plane).astype(np.float32)
                acc += gray[..., None] * rgb_0to1
            rgb = np.clip(acc, 0, 255).astype(np.uint8)

        return ArrayImage(rgb, frame=idx)

    @property
    def size_t(self) -> int:
        return self.parent.size_t

    @property
    def size_h(self) -> int:
        return self.parent.size_h

    @property
    def size_w(self) -> int:
        return self.parent.size_w

    @property
    def size_c(self) -> int:
        return 3

    @property
    def num_channels(self) -> int:
        return 3

    @property
    def timepoints(self):
        return self.parent.timepoints

    @property
    def pixel_size(self):
        return self.parent.pixel_size


class SlicedSequenceSource(ImageSequenceSource, JupyterVisualizationMixin):
    """A lazy view over a parent sequence selecting frames and cropping each.

    Holds the parent source, a list of original frame indices and a trailing
    spatial/channel key applied to every frame's array. Re-slicing nests another
    view, so composition is automatic.
    """

    def __init__(
        self,
        parent: ImageSequenceSource,
        t_indices: Sequence[int],
        spatial: tuple = (),
    ):
        self.parent = parent
        self.t_indices = list(t_indices)
        self.spatial = spatial
        self._shape: tuple | None = None

    def reader_for_frame(self, frame: int) -> tuple[ImageSequenceSource, int]:
        """The parent's reader for the original frame index behind ``frame``."""
        return super().reader_for_frame(self.t_indices[frame])

    def get_frame(self, frame: int) -> BaseImage:
        idx = self.t_indices[frame]
        frame_obj = self.parent.get_frame(idx)
        if self.spatial:
            return ArrayImage(frame_obj.raw[self.spatial], frame=frame)
        return frame_obj

    def channels_present(self, frame: int) -> list[bool]:
        """The parent's :func:`channels_present`, mapped through this view."""
        present = channels_present(self.parent, self.t_indices[frame])
        if len(self.spatial) > 2:
            # a channel key: pick the same channels out of the flags
            return [
                bool(v) for v in np.atleast_1d(np.asarray(present)[self.spatial[2]])
            ]
        return present

    @property
    def channel_names(self) -> list[str]:
        """The parent's names, picked through a channel key if there is one."""
        names = source_channel_names(self.parent)
        if len(self.spatial) > 2:
            return [str(v) for v in np.atleast_1d(np.asarray(names)[self.spatial[2]])]
        return names

    @property
    def size_t(self) -> int:
        return len(self.t_indices)

    def _frame_shape(self) -> tuple:
        if self._shape is None:
            self._shape = tuple(self.get_frame(0).raw.shape)
        return self._shape

    @property
    def size_h(self) -> int:
        return int(self._frame_shape()[0])

    @property
    def size_w(self) -> int:
        return int(self._frame_shape()[1])

    @property
    def size_c(self) -> int:
        shape = self._frame_shape()
        return int(shape[2]) if len(shape) > 2 else 1

    @property
    def num_channels(self) -> int:
        return int(self.get_frame(0).num_channels)

    def _axis_step(self, axis: int) -> int:
        """Step of the spatial indexer for a frame axis (0=H, 1=W); 1 if none."""
        if axis < len(self.spatial) and isinstance(self.spatial[axis], slice):
            return self.spatial[axis].step or 1
        return 1

    @property
    def timepoints(self):
        # an explicit calibration set on the view itself wins
        if (
            getattr(self, "_timepoints_raw", None) is not None
            or getattr(self, "_frame_interval", None) is not None
        ):
            return super().timepoints
        parent_tp = self.parent.timepoints
        if parent_tp is None:
            return None
        return parent_tp[self.t_indices]

    @property
    def pixel_size(self):
        own = getattr(self, "_pixel_size", None)
        if own is not None:
            return own
        base = self.parent.pixel_size
        if base is None:
            return None
        h_step, w_step = self._axis_step(0), self._axis_step(1)
        if h_step == 1 and w_step == 1:
            return base  # crop keeps the pixel size
        if h_step == w_step:
            return base * h_step
        # anisotropic after differing spatial steps -> [y, x]
        return base * np.array([h_step, w_step])


class RoISource(Iterable[Overlay], Sized):
    """Base class for a RoI source (e.g. tiff metadata, OMERO, json, ...)"""

    def __iter__(self) -> Iterator[Overlay]:
        raise NotImplementedError()

    def __len__(self) -> int:
        raise NotImplementedError()


class ImageRoISource:
    """
    Contains both, the image and the RoI Source. Provides a joint iterator
    """

    def __init__(self, imageSource: ImageSequenceSource, roiSource: RoISource):
        self.imageSource = imageSource
        self.roiSource = roiSource

    def __iter__(self) -> Iterator[tuple[BaseImage, Overlay]]:
        return zip(iter(self.imageSource), iter(self.roiSource), strict=False)  # type: ignore[return-value]

    def __len__(self):
        return min(len(self.imageSource), len(self.roiSource))

    def apply_parallel(self, function, num_workers=None):
        if num_workers is None:
            num_workers = int(np.floor(multiprocessing.cpu_count() * 2 / 3))

        return process_map(function, self, max_workers=num_workers, chunksize=4)

    def apply_parallel_star(self, function, num_workers=None):
        if num_workers is None:
            num_workers = int(np.floor(multiprocessing.cpu_count() * 2 / 3))

        return process_map(
            partial(unpack, function=function),
            self,
            max_workers=num_workers,
            chunksize=4,
        )

    def apply(self, function):
        def limit():
            for _, el in enumerate(self):
                yield el

        return list(tqdm.tqdm(map(function, limit())))

    def apply_star(self, function):
        return list(tqdm.tqdm(map(partial(unpack, function=function), self)))
