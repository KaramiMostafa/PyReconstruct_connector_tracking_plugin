"""Fine-tune only on approved sections. Isolate native training and publish on success."""
import json
import logging
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np


def train_reviewed_cellpose(series, section_numbers, layer, channels, output_dir, *, approved=False,
                           epochs=100, gpu=False, cancelled=lambda: False, progress=lambda msg: None,
                           return_details=False):
    if not approved:
        raise ValueError("Expert approval of complete section outlines is required.")
    from .cellpose_workflow import reviewed_mask
    from .segmentation_inapp import _select_cellpose_channels

    sections = list(dict.fromkeys(section_numbers))
    output = Path(output_dir)
    if not sections or not output.is_dir() or not 2 <= int(epochs) <= 1000:
        raise ValueError("Choose reviewed sections, an existing output directory, and 2–1000 epochs.")
    run = f"cellpose-{layer}-{uuid4().hex[:12]}"
    with TemporaryDirectory(prefix=".cellpose-review-", dir=output) as temp:
        root = Path(temp)
        examples = []
        overlap_summary = {"trimmed": 0, "skipped": 0}
        for n in sections:
            if cancelled():
                raise InterruptedError("Training cancelled; no model was published.")
            if n not in series.sections:
                raise ValueError(f"Reviewed section {n} is missing; correct the section list.")
            progress(f"Checking reviewed outlines on section {n}…")
            section = series.loadSection(n)
            image = _select_cellpose_channels(section, channels)
            adjustments = []
            labels = reviewed_mask(section, layer, image.shape[:2], adjustments=adjustments)
            for adjustment in adjustments:
                overlap_summary[adjustment["action"]] += 1
            np.savez(root / f"{n}.npz", image=image, labels=labels)
            examples.append(dict(section=n, image=section.src, cells=int(labels.max()),
                                 overlap_adjustments=adjustments))
        manifest = dict(series=series.name, layer=layer, channels=list(channels), examples=examples,
                        epochs=int(epochs), gpu=bool(gpu), base_model="cpsam", expert_approved=True,
                        overlap_summary=overlap_summary, overlap_policy="first trace keeps shared pixels")
        (root / "review.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        progress("Training a separate model. You can stop without changing the project.")
        with (root / "train.log").open("wb") as log, (root / "train.log").open("rb") as reader:
            child = subprocess.Popen([sys.executable, "-u", "-m", __name__, str(root)],
                                     stdout=log, stderr=subprocess.STDOUT)
            try:
                while child.poll() is None:
                    if cancelled():
                        raise InterruptedError("Training cancelled; no model was published.")
                    try:
                        child.wait(timeout=.25)
                    except subprocess.TimeoutExpired:
                        for line in reader.readlines():
                            if b", train_loss=" in line:
                                epoch = line.split(b", train_loss=", 1)[0].split()[-1]
                                if epoch.isdigit():
                                    progress(f"Training: epoch {int(epoch)+1} of {epochs}…")
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
        if child.returncode or not (root / "models" / "weights").is_file():
            with (root / "train.log").open("rb") as log:
                log.seek(max(0, log.seek(0, 2)-3000))
                detail = log.read().decode(errors="replace").strip()
            raise RuntimeError(f"Training did not finish (exit {child.returncode}). {detail}")
        if cancelled():
            raise InterruptedError("Training cancelled; no model was published.")
        # Same filesystem: publish the checkpoint and provenance together, never a partial model.
        (root / "review.json").rename(root / "models/review.json")
        (root / "train.log").rename(root / "models/train.log")
        (root / "models").rename(output / run)
    path = str(output / run / "weights")
    return dict(weights=path, **overlap_summary) if return_details else path


def _train(root):
    from cellpose import train
    from .segmentation_inapp import _load_cellpose_model, _normalize_cellpose_input

    config = json.loads((root / "review.json").read_text(encoding="utf-8"))
    images, masks = [], []
    for example in config["examples"]:
        with np.load(root / f"{example['section']}.npz", allow_pickle=False) as sample:
            images.append(_normalize_cellpose_input(sample["image"]))
            masks.append(sample["labels"])
    model = _load_cellpose_model(gpu=config["gpu"])
    train.train_seg(model.net, train_data=images, train_labels=masks, channel_axis=-1,
                    save_path=str(root), model_name="weights", n_epochs=config["epochs"],
                    learning_rate=1e-5, weight_decay=0.1, batch_size=1, min_train_masks=1,
                    normalize=False)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    _train(Path(sys.argv[1]))
