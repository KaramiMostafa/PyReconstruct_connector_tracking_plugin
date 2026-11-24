"""Read-only Cellpose predictions, explicit trace writes, and reviewed instance masks."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import find_objects
from shapely.geometry import Polygon

from . import segmentation_inapp as seg


LAYERS = {
    "dapi": ("multiplex_dapi", "dapi_"),
    "rna": ("multiplex_rna_anchor", "rna_"),
    "generic": ("seg_cellpose_sam", "cpsam_roi_"),
}
ROLE_TAGS = {"multiplex_dapi", "multiplex_tracked_dapi", "multiplex_rna_anchor"}


def layer_traces(section, layer):
    group, prefix = LAYERS[layer]
    found = []
    for trace in section.tracesAsList():
        # Per-trace role wins: tracked RNA and DAPI may share an object name.
        tags = set(trace.tags)
        if "multiplex_mapped_rna" in tags or trace.name.startswith("mapped_rna_"):
            continue
        if tags & ROLE_TAGS:
            if "multiplex_rna_anchor" in tags and tags & {"multiplex_dapi", "multiplex_tracked_dapi"}:
                raise ValueError(f"{trace.name}: conflicting DAPI and mRNA tags. Review the trace role first.")
            match = group in tags or (layer == "dapi" and "multiplex_tracked_dapi" in tags)
        else:
            memberships = section.series.object_groups.getObjectGroups(trace.name)
            if "multiplex_mapped_rna" in memberships:
                continue
            if memberships & ROLE_TAGS:
                is_dapi = bool({"multiplex_dapi", "multiplex_tracked_dapi"} & memberships)
                is_rna = "multiplex_rna_anchor" in memberships
                # Never guess an untagged trace's identity in a shared object.
                if is_dapi and is_rna:
                    raise ValueError(f"{trace.name}: untagged trace belongs to both layers. Review its role first.")
                match = (layer == "rna" and is_rna) or (layer == "dapi" and is_dapi)
            else:
                match = group in (tags | memberships) or trace.name.startswith(prefix)
        if match:
            found.append(trace)
    return found


@dataclass
class Prediction:
    section: int
    height: int
    contours: list
    preview: np.ndarray | None


def _contours(labels, origin, min_area, boundary):
    found = []
    # Inspect each instance's bounding box, not the entire TIFF per cell.
    for index, box in enumerate(find_objects(labels), 1):
        if box is None:
            continue
        ys, xs = box
        mask = (labels[box] == index).astype(np.uint8)
        offset = (origin[0] + xs.start, origin[1] + ys.start)
        components, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=offset)
        for contour in components:
            if cv2.contourArea(contour) < min_area:
                continue
            if boundary is None:
                contour = cv2.approxPolyDP(contour, max(0.5, 0.002 * cv2.arcLength(contour, True)), True)
            elif not boundary.contains_properly(Polygon(contour.reshape(-1, 2))):
                continue
            if len(contour) >= 3:
                found.append(contour)
    return found


def _overlay(image, contours, origin):
    # Display all selected channels as a grayscale composite with cyan outlines.
    gray = image if image.ndim == 2 else image.max(axis=-1)
    rgb = cv2.cvtColor(np.uint8(np.clip(gray * 255, 0, 255)), cv2.COLOR_GRAY2RGB)
    cv2.drawContours(rgb, contours, -1, (0, 255, 255), 1, offset=(-origin[0], -origin[1]))
    return rgb


class CellposeSession:
    def __init__(self, *, channels=(0,), min_area=25, diameter=None, gpu=False,
                 model_source="builtin", model_path=None):
        self.channels = tuple(channels)
        self.min_area = int(min_area)
        if self.min_area < 1:
            raise ValueError("Minimum ROI area must be at least one pixel.")
        self.diameter = diameter
        self.model_options = dict(gpu=gpu, model_source=model_source, model_path=model_path)
        self.model = None

    def predict(self, section, *, cellprob_threshold=0., flow_threshold=.4, boundary_trace=None, preview=True):
        image = seg._select_cellpose_channels(section, channels=self.channels)
        height = image.shape[0]
        origin = (0, 0)
        inside = interior = boundary = None
        if boundary_trace is not None:
            image, inside, interior, origin, boundary = seg._cellpose_outline_crop(image, boundary_trace, section.mag)
        image = seg._normalize_cellpose_input(image, inside)
        if self.model is None:
            self.model = seg._load_cellpose_model(**self.model_options)
        opts = dict(diameter=self.diameter, min_size=self.min_area, cellprob_threshold=cellprob_threshold,
                    flow_threshold=flow_threshold, normalize=False)
        if image.ndim == 3:
            opts["channel_axis"] = -1
        result = self.model.eval(image, **opts)
        labels = np.asarray(result[0] if isinstance(result, (tuple, list)) else result, dtype=np.int32)
        if labels.shape != image.shape[:2]:
            raise ValueError("Cellpose mask dimensions do not match the input image.")
        if interior is not None:
            touching = np.unique(labels[~interior])
            labels = np.where(np.isin(labels, touching[touching != 0]), 0, labels)
        contours = _contours(labels, origin, self.min_area, boundary)
        return Prediction(section.n, height, contours, _overlay(image, contours, origin) if preview else None)

    @staticmethod
    def existing(section, layer):
        return bool(layer_traces(section, layer))

    @staticmethod
    def apply(section, prediction, layer, *, prefix=None, legacy_names=False):
        """Append unique ROIs. Caller owns section/series persistence and undo."""
        from PyReconstruct.modules.datatypes import Trace
        if prediction.section != section.n:
            raise ValueError("Prediction belongs to a different section.")
        group, default_prefix = LAYERS[layer]
        clean_prefix = "_".join((prefix or default_prefix).split()).replace(",", "_")
        stem = clean_prefix + ("" if legacy_names else f"s{section.n}_")
        i = 0
        for contour in prediction.contours:
            while True:
                i += 1
                name = f"{stem}{i:05d}"
                if name not in section.contours and (legacy_names or name not in section.series.data["objects"]):
                    break
            trace = Trace(name, seg._color_for_index(i), closed=True)
            trace.points = seg._contour_to_points(contour, prediction.height, section.mag)
            trace.fill_mode = ("transparent", "unselected")
            trace.tags.add(group)
            section.addTrace(trace, log_event=True)
            section.series.object_groups.add(group, name)
        return len(prediction.contours)


def reviewed_mask(section, layer, shape):
    h, w = shape
    labels = np.zeros(shape, np.int32)
    traces = layer_traces(section, layer)
    if not traces:
        raise ValueError(f"Section {section.n}: no reviewed {layer} outlines found.")
    for i, trace in enumerate(traces, 1):
        pts = np.asarray(trace.asPixels(section.mag, h, subpix=True), dtype=float)
        where = f"Section {section.n}, ROI {trace.name}"
        if (not trace.closed or trace.negative or len(pts) < 3 or not np.isfinite(pts).all()
                or not Polygon(pts).is_valid):
            raise ValueError(f"{where}: supply a closed, positive, non-crossing outline.")
        p = np.rint(pts).astype(np.int32)
        x, y, bw, bh = cv2.boundingRect(p)
        if (pts.min(axis=0) < 0).any() or (pts.max(axis=0) > [w-1, h-1]).any() or cv2.contourArea(p) == 0:
            raise ValueError(f"{where}: outline falls outside the image or has no area.")
        patch = np.zeros((bh, bw), np.uint8)
        cv2.fillPoly(patch, [p], 1, offset=(-x, -y))
        dest = labels[y:y+bh, x:x+bw]
        inside = patch.astype(bool)
        if dest[inside].any():
            raise ValueError(f"{where}: outlines overlap; correct them before training.")
        dest[inside] = i
    return labels
