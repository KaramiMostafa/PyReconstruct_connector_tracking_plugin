"""Read one section at a time; edit only ROIs present in the reviewed scope."""
from collections import Counter
from dataclasses import dataclass
import re

import numpy as np
import pandas as pd
from shapely import intersects_xy, prepare, union_all
from shapely.geometry import Polygon

from .hungarian_inapp import _Ref, _apply_link_feedback, _trace_matches_source_group, TRACKED_DAPI_GROUP
from .tracking_job import FEATURES, isolated_tracks


@dataclass(frozen=True)
class Identity:
    name: str
    center: tuple
    index: int

    def getCentroid(self):
        return self.center


def polygon(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("Tracking area needs at least three finite points.")
    poly = Polygon(points)
    if not poly.is_valid or poly.area <= 0:
        raise ValueError("Tracking area must be a closed outline without crossings.")
    return poly


def measurements(series, numbers, source_prefix, source_group, scope, cancelled):
    allowed = set(series.object_groups.getGroupObjects(source_group)) if source_group else None
    shared = None
    boundary = "tracking_area"
    if scope is not None:
        boundary = scope["name"]
        if not boundary:
            raise ValueError("Enter the name of the tracking boundary.")
        if scope["mode"] == "aligned":
            shared = polygon(scope["points"])
            prepare(shared)
        elif scope["mode"] != "per_section":
            raise ValueError("Unknown tracking area mode.")
    rows, refs, skipped = [], {}, []
    for sn in numbers:
        if cancelled():
            raise InterruptedError("Tracking stopped before saving.")
        section = series.loadSection(sn)
        tform = section.tform
        mask = shared
        if scope and mask is None:
            contour = section.contours.get(boundary)
            if not contour or not contour.traces:
                skipped.append(sn)
                continue
            polygons = []
            for trace in contour.traces:
                if not trace.closed or trace.negative:
                    raise ValueError(f"Section {sn}: every '{boundary}' outline must be closed and positive.")
                try:
                    polygons.append(polygon(tform.map(trace.points)))
                except ValueError as exc:
                    raise ValueError(f"Section {sn}, '{boundary}': {exc}") from exc
            mask = polygons[0] if len(polygons) == 1 else union_all(polygons)
            prepare(mask)
        entries = []
        for name, contour in section.contours.items():
            if name in {"domain1", boundary} or (source_prefix and not name.startswith(source_prefix)):
                continue
            if allowed is not None and name not in allowed:
                continue
            for idx, tr in enumerate(contour.traces):
                if not tr.closed or tr.negative or len(tr.points) < 3 or not _trace_matches_source_group(tr, source_group):
                    continue
                center = tr.getCentroid()
                x,y = tform.map(*center)
                if not np.isfinite((x,y)).all():
                    raise ValueError(f"Section {sn}: invalid centroid in {name}.")
                if mask is not None and not intersects_xy(mask, x, y):
                    continue
                pts = np.asarray(tform.map(tr.points), float)
                if not np.isfinite(pts).all():
                    raise ValueError(f"Section {sn}: invalid coordinates in {name}.")
                edge = np.roll(pts,-1,axis=0)-pts
                # Center before shoelace to retain precision far from the origin.
                u,v = (pts-pts[0]).T
                area = .5*abs(u @ np.roll(v,-1) - v @ np.roll(u,-1))
                if area <= 0:
                    continue
                perimeter = np.hypot(edge[:,0],edge[:,1]).sum()
                feat = (x,y,area,perimeter,*np.ptp(pts,axis=0),4*np.pi*area/perimeter**2)
                entries.append((feat, _Ref(sn, Identity(name, center, idx))))
        entries.sort(key=lambda e: e[0][:3])
        refs[sn] = [ref for _,ref in entries]
        rows.extend((sn, i, *feat) for i,(feat,_) in enumerate(entries))
    return pd.DataFrame(rows, columns=["FrameID","Label",*FEATURES]), refs, skipped


def write_tracks(series, refs, tracks, prefix, states, publish):
    objects = series.data["objects"]
    selected = Counter(ref.trace.name for frame in refs.values() for ref in frame)
    # Never merge a new identity with an untouched cell (including cells in
    # other sections of a partial range or another layer sharing the prefix).
    reserved = {name for name in objects if name.startswith(prefix) and
                (name not in selected or series.data.getCount(name) != selected[name])}
    suffix, names = 0, {}
    for tid in sorted(tracks.TrackID.unique()):
        while f"{prefix}{suffix:05d}" in reserved:
            suffix += 1
        names[tid] = f"{prefix}{suffix:05d}"
        suffix += 1
    groups = {n: set(series.object_groups.getObjectGroups(n)) for n in selected}
    if states is not None:
        states.addState()
    def save_section(sn, frame):
        section = series.loadSection(int(sn))
        before = states[section] if states is not None else None
        edits = []
        for r in frame.itertuples():
            ref = refs[sn][r.Label].trace
            edits.append((section.contours[ref.name].traces[ref.index], names[r.TrackID]))
        for tr, name in edits:
            old = tr.name
            section.editTraceAttributes([tr], name=name, color=None, tags=None, mode=None,
                                        add_tags=False, log_event=True)
            for g in groups[old] | {TRACKED_DAPI_GROUP}:
                series.object_groups.add(g, name)
        if before is not None:
            before.addState(section, series)
            states.addSectionUndo(section.n)
        section.save(update_series_data=True)
    def save_all(dispatch):
        for sn, frame in tracks.groupby("FrameID"):
            dispatch(sn, lambda: save_section(sn, frame))
    if publish is None:
        save_all(lambda sn, operation: operation())
    else:
        publish(save_all)
    series.save()


def run_tracking(series, start, end, engine, prefix, source_prefix, source_group, apply_feedback,
                 return_details, compute, *, scope=None, states=None, publish=None, **options):
    numbers = [s for s in sorted(series.sections) if start <= s <= end]
    if len(numbers) < 2:
        raise ValueError("Choose a range containing at least two sections.")
    if not prefix or re.search(r"[\s,]", prefix):
        raise ValueError("Use a non-empty track prefix without spaces or commas.")
    def calculate(cancelled=lambda: False):
        df, refs, missing = measurements(series, numbers, source_prefix, source_group, scope, cancelled)
        if df.FrameID.nunique() < 2:
            if scope and scope["mode"] == "per_section":
                name = scope["name"]
                span = f"sections {numbers[0]}–{numbers[-1]}"
                if not refs:
                    raise ValueError(f"No outlines named '{name}' in {span}. Check the boundary object name "
                                     "and section range. No ROIs were changed.")
                raise ValueError(f"Found '{name}' on {len(refs)} of {len(numbers)} sections in {span}, "
                                 f"but only {df.FrameID.nunique()} contained eligible cells inside. "
                                 "Tracking needs at least two. Check the outlines and source filters.")
            raise ValueError("Need eligible cells on at least two sections. Check the group, range and boundaries.")
        tracks = isolated_tracks(df, engine, cancelled, **options)
        expected = pd.MultiIndex.from_frame(df[["FrameID","Label"]])
        got = pd.MultiIndex.from_frame(tracks[["FrameID","Label"]])
        if not (got.is_unique and got.sort_values().equals(expected.sort_values())) or tracks.duplicated(["FrameID","TrackID"]).any():
            raise ValueError("Worker returned inconsistent identities; no changes were saved.")
        stats = {"evaluated": 0, "applied": 0}
        auto_links = len(tracks) - tracks.TrackID.nunique()
        if apply_feedback and getattr(series, "jser_fp", None):
            from .feedback import dapi_link_constraints, load_feedback
            _apply_link_feedback(tracks, refs, {k:k for k in refs}, dapi_link_constraints(load_feedback(series)),
                                 stats=stats, strict=scope is not None)
        if cancelled():
            raise InterruptedError("Tracking stopped before saving.")
        return refs, tracks, stats, missing, auto_links
    refs, tracks, stats, missing, auto_links = compute(calculate)
    write_tracks(series, refs, tracks, prefix, states, publish)
    if return_details:
        return dict(renamed=len(tracks), feedback_evaluated=stats["evaluated"], feedback_applied=stats["applied"],
                    missing_boundaries=missing, auto_links=int(auto_links), sections=int(tracks.FrameID.nunique()))
    return len(tracks)
