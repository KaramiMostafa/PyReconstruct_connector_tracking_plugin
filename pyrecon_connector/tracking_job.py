"""Numeric worker: receives only measurements, never project paths or writable ROIs."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


FEATURES = ["Centroid_X", "Centroid_Y", "Area", "Perimeter", "BBox_Width", "BBox_Height", "Compactness"]


def _embeddings(frames, df, pairs, model_path, epochs):
    import torch
    from tracking_BayesianTransformer import BayesianTransformerForCellTracking, load_model, train_bnn
    # Isolated CPU worker, including on Intel Macs. Repeat identical runs.
    torch.set_num_threads(min(2, os.cpu_count() or 1))
    torch.manual_seed(0)
    np.random.seed(0)
    if model_path:
        model, mean, std, features = load_model(model_path)
        if len(features) == 0 or any(f not in FEATURES for f in features):
            raise ValueError("Checkpoint requests unavailable ROI measurements.")
    else:
        features = FEATURES
        x = df[features].to_numpy(np.float32)
        mean, std = x.mean(axis=0), x.std(axis=0)
        if not any(len(src) and len(frames[t+1]) > 1 for (t,_), (src,_) in pairs.items()):
            # No pseudo-label triplets: do not score with a random network.
            return {}
        model = BayesianTransformerForCellTracking(input_dim=len(features))
        model = train_bnn(model, list(pairs), df, features, positive_pairs=pairs, num_epochs=epochs,
                          batch_size=128, early_stopping_patience=5, device="cpu")
    mean, std = np.asarray(mean, np.float32), np.asarray(std, np.float32)
    if (mean.shape != (len(features),) or mean.shape != std.shape or not np.isfinite(mean).all()
            or not np.isfinite(std).all() or (std < 0).any()):
        raise ValueError("Invalid normalization values in Bayesian features/checkpoint.")
    model.eval()
    result = {}
    with torch.inference_mode():
        for t, f in frames.items():
            x = (f[list(features)].to_numpy(np.float32)-mean)/(std+1e-8)
            blocks = [model(torch.from_numpy(x[i:i+256]).unsqueeze(1), sample=False)[:2]
                      for i in range(0, len(x), 256)]
            result[t] = tuple(torch.cat(parts)[:, 0].numpy() for parts in zip(*blocks))
    return result


def numeric_tracks(df, engine, *, compensate=True, motion_threshold=None, model_path=None, train_epochs=20):
    from tracking_hungarian.spatial import assign_nuclei
    if engine not in ("hungarian", "bayesian") or train_epochs < 1:
        raise ValueError("Invalid tracker or number of training epochs.")
    if df.empty or not np.isfinite(df[FEATURES].to_numpy()).all() or (df.Area <= 0).any():
        raise ValueError("No valid ROI measurements. Check for empty or malformed contours.")
    df = df.sort_values(["FrameID","Label"])
    frames = dict(tuple(df.groupby("FrameID", sort=True)))
    opts = dict(compensate=compensate, max_motion=np.inf if motion_threshold is None else motion_threshold)
    pairs = {(t,t+1): assign_nuclei(f, frames[t+1], **opts) for t,f in frames.items() if t+1 in frames}
    emb = _embeddings(frames, df, pairs, model_path, train_epochs) if engine == "bayesian" and pairs else {}
    rows, next_id, last = [], 0, None
    for t, f in frames.items():
        ids = np.full(len(f), -1, dtype=int)
        if (t-1,t) in pairs:
            src, dst = (assign_nuclei(frames[t-1], f, embeddings=(*emb[t-1], *emb[t]), **opts)
                        if emb else pairs[t-1,t])
            ids[dst] = last[src]
        new = ids < 0
        ids[new] = np.arange(next_id, next_id + new.sum())
        next_id += new.sum()
        rows.append(pd.DataFrame(dict(FrameID=t, Label=f.Label.to_numpy(), TrackID=ids)))
        last = ids
    return pd.concat(rows, ignore_index=True)


def isolated_tracks(df, engine, cancelled, **options):
    command = ([sys.executable, "--tracking-worker"] if getattr(sys, "frozen", False)
               else [sys.executable, "-m", "pyrecon_connector.tracking_job"])
    with TemporaryDirectory(prefix="pyrecon-track-") as tmp:
        root = Path(tmp)
        df.to_csv(root/"input.csv", index=False)
        (root/"options.json").write_text(json.dumps(options))
        with (root/"errors.log").open("wb") as log:
            proc = subprocess.Popen([*command, tmp, engine],
                                    stdout=subprocess.DEVNULL, stderr=log)
            try:
                while proc.poll() is None:
                    if cancelled():
                        raise InterruptedError("Tracking stopped. No track changes were saved.")
                    try:
                        proc.wait(timeout=.2)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
        if proc.returncode:
            with (root/"errors.log").open("rb") as log:
                log.seek(max(0, log.seek(0, 2)-2000))
                detail = log.read().decode(errors="replace").strip()
            raise RuntimeError(f"{engine} worker exited ({proc.returncode}); no ROIs changed. "
                               f"If memory is limited, try a smaller area or range.\n{detail}")
        return pd.read_csv(root/"tracks.csv")


def worker_main(directory, engine):
    root = Path(directory)
    numeric_tracks(pd.read_csv(root/"input.csv", float_precision="round_trip"), engine,
                   **json.loads((root/"options.json").read_text())).to_csv(root/"tracks.csv", index=False)


if __name__ == "__main__":
    worker_main(*sys.argv[1:])
