from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from pyrecon_connector import create_cellpose_session
from pyrecon_connector.cellpose_workflow import reviewed_mask, layer_traces


def section():
    s = Mock(n=6, mag=0.25)
    s.series.object_groups.getObjectGroups.return_value = set()
    return s


def trace(name, tag, points):
    return SimpleNamespace(name=name, tags={tag}, closed=True, negative=False,
                           asPixels=lambda *a, **kw: points)


def test_preview_is_read_only_and_reuses_model(monkeypatch):
    from pyrecon_connector import segmentation_inapp as seg
    image = np.arange(4096).reshape(64, 64)
    labels = np.zeros((64, 64), np.int32)
    labels[10:20, 15:25] = 1
    model = Mock()
    model.eval.return_value = labels
    loader = Mock(return_value=model)
    monkeypatch.setattr(seg, "_load_cellpose_model", loader)
    monkeypatch.setattr(seg, "_select_cellpose_channels", lambda *a, **kw: image)
    session = create_cellpose_session(channels=[0], min_area=5)
    s = section()
    result = session.predict(s)
    assert len(result.contours) == 1
    assert result.preview.shape == (64, 64, 3)
    assert tuple(result.preview[10, 15]) != tuple(result.preview[10, 14])
    assert session.predict(s, cellprob_threshold=-2, flow_threshold=0.6, preview=False).preview is None
    assert model.eval.call_args.kwargs["cellprob_threshold"] == -2
    assert model.eval.call_args.kwargs["flow_threshold"] == 0.6
    loader.assert_called_once()
    s.save.assert_not_called()
    s.addTrace.assert_not_called()


def test_reviewed_masks_separate_role_even_for_shared_tracked_names():
    s = section()
    pts = [(2, 3), (10, 3), (10, 12), (2, 12)]
    dapi = trace("cell_1", "multiplex_dapi", pts)
    rna = trace("cell_1", "multiplex_rna_anchor", pts)
    mapped = trace("cell_1", "multiplex_mapped_rna", pts)
    s.tracesAsList.return_value = [dapi, rna, mapped]
    s.series.object_groups.getObjectGroups.return_value = {"multiplex_dapi", "multiplex_rna_anchor"}
    assert layer_traces(s, "dapi") == [dapi]
    assert layer_traces(s, "rna") == [rna]
    mask = reviewed_mask(s, "rna", (25, 30))
    assert mask[5, 6] == 1 and mask[22, 6] == 0


@pytest.mark.parametrize("layer,tag", [("dapi", "multiplex_dapi"), ("rna", "multiplex_rna_anchor")])
def test_training_overlap_keeps_prior_pixels_and_skips_duplicate_without_editing_traces(layer, tag):
    s = section()
    def rect(x, y, right, bottom):
        return [(x, y), (right, y), (right, bottom), (x, bottom)]
    points = [rect(2, 2, 8, 10), rect(2, 2, 8, 10), rect(8, 2, 15, 10), rect(24, 10, 30, 15)]
    traces = [trace(f"cell_{i}", tag, pts) for i, pts in enumerate(points)]
    s.tracesAsList.return_value = traces
    events = []
    expected = np.zeros((20, 32), np.int32)
    expected[2:11, 2:9] = 1
    expected[2:11, 9:16] = 2
    expected[10:16, 24:31] = 3
    assert np.array_equal(reviewed_mask(s, layer, expected.shape, adjustments=events), expected)
    assert [(r["roi"], r["action"], r["shared_pixels"]) for r in events] == [
        ("cell_1", "skipped", 63), ("cell_2", "trimmed", 9)]
    assert [t.asPixels() for t in traces] == points
    assert np.array_equal(reviewed_mask(s, layer, expected.shape), expected)
    s.save.assert_not_called()


@pytest.mark.parametrize("last_y, kept", [(5, False), (6, True)])
def test_small_remainder_matches_cellpose_gui_outline_plus_fill_minimum(last_y, kept):
    s = section()
    s.tracesAsList.return_value = [
        trace("prior", "multiplex_dapi", [(2,2), (8,2), (8,10), (2,10)]),
        trace("later", "multiplex_dapi", [(7,2), (9,2), (9,last_y), (7,last_y)])]
    labels = reviewed_mask(s, "dapi", (20, 20))
    assert np.all(labels[2:last_y+1, 9] == (2 if kept else 0))
    assert np.all(labels[2:11, 2:9] == 1)


@pytest.mark.parametrize("case", ["open", "outside", "empty", "negative", "crossed"])
def test_reject_invalid_training_annotations(case):
    s = section()
    cell = trace("dapi_1", "multiplex_dapi", [(2, 2), (8, 2), (8, 8), (2, 8)])
    s.tracesAsList.return_value = [cell]
    if case == "open":
        cell.closed = False
    elif case == "negative":
        cell.negative = True
    elif case == "empty":
        s.tracesAsList.return_value = []
    elif case == "crossed":
        cell.asPixels = lambda *a, **kw: [(2, 2), (8, 8), (8, 2), (2, 8)]
    with pytest.raises(ValueError):
        reviewed_mask(s, "dapi", (4, 4) if case == "outside" else (20, 20))


def test_cellpose_rasterizes_retraced_edge_without_rejecting_whole_section():
    s = section()
    pts = [(2, 2), (8, 2), (8, 4), (10, 4), (8, 4), (8, 8), (2, 8)]
    s.tracesAsList.return_value = [trace("touching_edge", "multiplex_dapi", pts)]
    mask = reviewed_mask(s, "dapi", (20, 20))
    assert mask[2:9, 2:9].all() and mask[4, 10] == 1
