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


@pytest.mark.parametrize("case", ["overlap", "open", "outside", "empty", "negative", "crossed"])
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
    elif case == "overlap":
        s.tracesAsList.return_value.append(cell)
    elif case == "crossed":
        cell.asPixels = lambda *a, **kw: [(2, 2), (8, 8), (8, 2), (2, 8)]
    with pytest.raises(ValueError):
        reviewed_mask(s, "dapi", (4, 4) if case == "outside" else (20, 20))
