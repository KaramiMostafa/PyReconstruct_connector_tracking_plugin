from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import pandas as pd

import math

TRACKED_DAPI_GROUP = "multiplex_tracked_dapi"
DAPI_GROUPS = {"multiplex_dapi", TRACKED_DAPI_GROUP}
DAPI_TRACE_TAG = "multiplex_dapi"
RNA_TRACE_TAGS = {"multiplex_rna_anchor", "multiplex_mapped_rna"}


@dataclass
class _Ref:
    section_num: int
    trace: object


def _trace_matches_source_group(trace, source_group: str) -> bool:
    """Prevent RNA traces sharing a tracked object name from entering DAPI tracking."""
    if source_group not in DAPI_GROUPS:
        return True
    tags = {str(tag) for tag in getattr(trace, "tags", set())}
    if DAPI_TRACE_TAG in tags:
        return True
    return not bool(tags & RNA_TRACE_TAGS)


def _nearest_ref_index(frame_refs: List[_Ref], name: str, centroid, *, strict=False) -> int | None:
    if not frame_refs:
        return None
    if centroid is not None:
        # A tracking rerun can rename every trace.  The saved centroid identifies
        # the reviewed physical ROI more reliably than its previous track name.
        cx, cy = float(centroid[0]), float(centroid[1])
        index = min(
            range(len(frame_refs)),
            key=lambda index: (
                (
                    float(frame_refs[index].trace.getCentroid()[0]) - cx
                ) ** 2 + (
                    float(frame_refs[index].trace.getCentroid()[1]) - cy
                ) ** 2,
                str(frame_refs[index].trace.name) != str(name),
            ),
        )
        if strict and math.dist(frame_refs[index].trace.getCentroid(), (cx, cy)) > 1e-5:
            return None
        return index
    if strict:
        return None  # Cannot safely resolve a cropped-out ROI by its old name alone.
    exact = [index for index, ref in enumerate(frame_refs) if str(ref.trace.name) == str(name)]
    return exact[0] if len(exact) == 1 else None


def _apply_link_feedback(tracks_df, refs, frame_for_section, records, stats=None, *, strict=False) -> int:
    """Apply explicit link/unlink constraints to the computed TrackIDs."""
    applied = 0
    evaluated = 0
    next_track_id = int(tracks_df["TrackID"].max()) + 1
    for record in records:
        source_frame = frame_for_section.get(int(record.get("section", -1)))
        target_frame = frame_for_section.get(int(record.get("secondary_section", -1)))
        if source_frame is None or target_frame is None or source_frame == target_frame:
            continue
        if source_frame > target_frame:
            source_frame, target_frame = target_frame, source_frame
            source_name, target_name = record.get("secondary_name"), record.get("primary_name")
            source_centroid, target_centroid = record.get("secondary_centroid"), record.get("primary_centroid")
        else:
            source_name, target_name = record.get("primary_name"), record.get("secondary_name")
            source_centroid, target_centroid = record.get("primary_centroid"), record.get("secondary_centroid")
        source_label = _nearest_ref_index(refs[source_frame], source_name, source_centroid, strict=strict)
        target_label = _nearest_ref_index(refs[target_frame], target_name, target_centroid, strict=strict)
        if source_label is None or target_label is None:
            continue
        source_rows = tracks_df[
            (tracks_df["FrameID"] == source_frame) & (tracks_df["Label"] == source_label)
        ]
        target_rows = tracks_df[
            (tracks_df["FrameID"] == target_frame) & (tracks_df["Label"] == target_label)
        ]
        if source_rows.empty or target_rows.empty:
            continue
        evaluated += 1
        source_tid = int(source_rows.iloc[0]["TrackID"])
        target_tid = int(target_rows.iloc[0]["TrackID"])
        verdict = str(record.get("verdict"))
        if verdict == "incorrect" and source_tid == target_tid:
            mask = (tracks_df["TrackID"] == target_tid) & (tracks_df["FrameID"] >= target_frame)
            tracks_df.loc[mask, "TrackID"] = next_track_id
            next_track_id += 1
            applied += 1
        elif verdict == "correct" and source_tid != target_tid:
            # Force the reviewed target ROI onto the source identity. If both
            # identities already occupy the same later frames, swap their
            # target-side trajectories instead of silently skipping the link.
            source_mask = (
                (tracks_df["TrackID"] == source_tid)
                & (tracks_df["FrameID"] >= target_frame)
            )
            target_mask = (
                (tracks_df["TrackID"] == target_tid)
                & (tracks_df["FrameID"] >= target_frame)
            )
            if bool(target_mask.any()):
                sentinel = next_track_id
                next_track_id += 1
                tracks_df.loc[source_mask, "TrackID"] = sentinel
                tracks_df.loc[target_mask, "TrackID"] = source_tid
                tracks_df.loc[source_mask, "TrackID"] = target_tid
                applied += 1
    if stats is not None:
        stats.update({"evaluated": evaluated, "applied": applied})
    return applied


def run_hungarian_tracking_on_series(series, start_sec, end_sec, prefix="cell_", source_prefix="",
                                     source_group="", apply_feedback=True, return_details=False,
                                     compute=lambda fn: fn(), *, scope=None, compensate=True, states=None, publish=None):
    from .tracking_series import run_tracking
    return run_tracking(series, start_sec, end_sec, "hungarian", prefix, source_prefix, source_group,
                        apply_feedback, return_details, compute, scope=scope, compensate=compensate, states=states,
                        publish=publish)
