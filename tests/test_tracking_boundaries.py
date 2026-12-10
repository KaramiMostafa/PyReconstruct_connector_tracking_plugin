from types import SimpleNamespace

import pytest

from pyrecon_connector.tracking_series import measurements, run_tracking


def square(x, width, **flags):
    points = [(x, 0), (x + width, 0), (x + width, width), (x, width)]
    return SimpleNamespace(points=points, getCentroid=lambda: (x + width/2, width/2),
                           **{"closed": True, "negative": False, **flags})


def series_with(outlines):
    cells = {"left": [square(1, 1)], "gap": [square(7, 1)], "right": [square(11, 1)]}
    def section(n):
        traces = dict(cells, **({"circle": outlines} if n == 0 else {}))
        return SimpleNamespace(
            contours={name: SimpleNamespace(traces=items) for name, items in traces.items()},
            tform=SimpleNamespace(map=lambda *coords: coords if len(coords) == 2 else coords[0]))
    return SimpleNamespace(loadSection=section, sections={0: None, 1: None})


SCOPE = {"mode": "per_section", "name": "circle"}


def test_disjoint_and_duplicate_outlines_do_not_fill_the_gap_or_duplicate_cells():
    s = series_with([square(0, 3), square(10, 3), square(0, 3)])
    df, refs, skipped = measurements(s, [0, 1], "", "", SCOPE, lambda: False)
    assert [ref.trace.name for ref in refs[0]] == ["left", "right"]
    assert len(df) == 2 and skipped == [1]


@pytest.mark.parametrize("invalid", [square(8, 3, closed=False), square(8, 3, negative=True)])
def test_invalid_outline_identifies_section_and_boundary(invalid):
    with pytest.raises(ValueError, match="Section 0.*circle.*closed"):
        measurements(series_with([square(0, 3), invalid]), [0, 1], "", "", SCOPE, lambda: False)


def test_unmatched_name_reports_requested_range_without_tracking_whole_slides():
    with pytest.raises(ValueError, match="No .*'other'.*0.*1"):
        run_tracking(series_with([square(0, 3)]), 0, 1, "hungarian", "cell_", "", "",
                     False, True, lambda work: work(), scope=dict(SCOPE, name="other"))
