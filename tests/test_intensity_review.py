import numpy as np
import pytest
from pyrecon_connector.multiplex_analysis import outlier_cutoff, measure_roi_pixels


def test_outlier_rule_is_section_local_and_not_a_forced_positive_fraction():
    x = [5, 6, 7, 8, 9, 10, 100, float("nan")]
    assert outlier_cutoff(x, 3) == pytest.approx(8 + 3*1.4826*2)
    assert outlier_cutoff(x, 4) > outlier_cutoff(x, 3)
    assert outlier_cutoff([10]*20, 3) is None
    assert outlier_cutoff([1, 2, 9], 3) is None


def test_measurement_uses_actual_channel_pixels_and_ignores_nan():
    a = np.arange(36, dtype=float).reshape(6, 6)
    a[2, 2] = np.nan
    stats = measure_roi_pixels(a, [1,3,3,1], [1,1,3,3])
    assert stats["pixel_count"] == 8
    assert stats["mean_intensity"] == pytest.approx(np.nanmean(a[1:4,1:4]))
