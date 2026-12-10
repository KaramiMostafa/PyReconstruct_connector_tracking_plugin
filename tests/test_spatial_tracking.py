"""Known identities are test labels only; neither engine sees them."""
import numpy as np
import pandas as pd
import pytest


def crowded_pair(n=384, seed=4001):
    rng = np.random.default_rng(seed)
    a = rng.uniform([0, 0], [150, 130], (n, 2))
    area = rng.uniform(2, 9, n)
    b = a + [7, -5] + 1.5 * np.sin(a[:, ::-1] / 30) + rng.normal(0, .16, a.shape)
    keep = rng.permutation(n)[n // 12:]
    births = rng.uniform([0, 0], [150, 130], (n // 12, 2))
    def frame(xy, size, sn):
        return pd.DataFrame(dict(FrameID=sn, Label=np.arange(len(xy)), Centroid_X=xy[:, 0],
            Centroid_Y=xy[:, 1], Area=size, Perimeter=4*np.sqrt(size),
            BBox_Width=np.sqrt(size), BBox_Height=np.sqrt(size), Compactness=.78))
    return pd.concat([frame(a, area, 0), frame(np.vstack([b[keep], births]),
        np.r_[area[keep]*rng.uniform(.9, 1.1, len(keep)), area[:len(births)]], 1)]), keep


def scores(tracks, keep):
    a, b = (tracks[tracks.FrameID == t].set_index('Label').TrackID for t in [0, 1])
    assert a.is_unique and b.is_unique
    linked = b.isin(a)
    correct = (a.loc[keep].to_numpy() == b.loc[:len(keep)-1].to_numpy()).sum()
    return correct / max(1, linked.sum()), correct / len(keep)


@pytest.mark.parametrize('engine', ['hungarian', 'bayesian'])
@pytest.mark.parametrize('n', [384,5000])
def test_deformation_with_births_and_disappearances(engine,n):
    from pyrecon_connector.tracking_job import numeric_tracks
    df, keep = crowded_pair(n)
    result = numeric_tracks(df, engine, train_epochs=1)
    precision, recall = scores(result, keep)
    assert precision > .92 and recall > .90, (precision, recall)


def test_gap_starts_new_identities_and_keeps_last_frame():
    from pyrecon_connector.tracking_job import numeric_tracks
    df, _ = crowded_pair(24)
    df.loc[df.FrameID == 1, "FrameID"] = 3
    for engine in ("hungarian", "bayesian"):
        tracks = numeric_tracks(df, engine, train_epochs=1)
        assert len(tracks) == len(df)
        assert not set(tracks[tracks.FrameID == 0].TrackID) & set(tracks[tracks.FrameID == 3].TrackID)
