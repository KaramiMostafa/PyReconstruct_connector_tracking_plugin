import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from pyrecon_connector import cellpose_training as training
from pyrecon_connector import segmentation_inapp as seg


@pytest.fixture
def approved(tmp_path, monkeypatch):
    image = np.arange(64*64, dtype=np.uint16).reshape(64, 64)
    monkeypatch.setattr(seg, "_select_cellpose_channels", lambda section, channels: image)
    trace = SimpleNamespace(name="dapi_1", closed=True, negative=False, tags={"multiplex_dapi"},
                            asPixels=lambda *a, **k: [(10, 10), (26, 10), (26, 26), (10, 26)])
    duplicate = SimpleNamespace(**{**vars(trace), "name": "dapi_duplicate"})
    section = SimpleNamespace(n=1, mag=.25, src="section1.tif", tracesAsList=lambda: [trace, duplicate])
    series = SimpleNamespace(name="test", sections={1: True}, loadSection=lambda n: section)
    def run(**kwargs):
        return training.train_reviewed_cellpose(series, [1], "dapi", [0], tmp_path, epochs=2, **kwargs)
    return run


def test_training_requires_approval(approved, tmp_path):
    with pytest.raises(ValueError, match="approval"):
        approved()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("outcome", ["success", "error", "stop"])
def test_isolated_training_publishes_only_completed_checkpoints(approved, tmp_path, monkeypatch, outcome):
    child = Mock()
    child.returncode = 1 if outcome == "error" else 0
    child.poll.return_value = None if outcome == "stop" else child.returncode
    active = []
    def launch(cmd, **kwargs):
        assert cmd[2:4] == ["-m", "pyrecon_connector.cellpose_training"]
        root = Path(cmd[-1])
        with np.load(root / "1.npz") as sample:
            assert sample["labels"].max() == 1 and sample["image"].shape == (64, 64)
        (root / "models").mkdir()
        (root / "models/weights").write_bytes(b"example")
        active.append(child)
        return child
    monkeypatch.setattr(training.subprocess, "Popen", launch)
    if outcome == "success":
        path = Path(approved(approved=True))
        assert path.is_file() and path.parent.parent == tmp_path
        manifest = json.loads((path.parent / "review.json").read_text())
        assert manifest["expert_approved"] and manifest["examples"][0]["cells"] == 1
        assert manifest["examples"][0]["overlap_adjustments"][0]["roi"] == "dapi_duplicate"
        assert manifest["overlap_summary"] == {"trimmed": 0, "skipped": 1}
        details = approved(approved=True, return_details=True)
        assert Path(details["weights"]).is_file() and details["skipped"] == 1
        assert not list(tmp_path.glob(".cellpose-review-*"))
    else:
        with pytest.raises(InterruptedError if outcome == "stop" else RuntimeError):
            approved(approved=True, cancelled=lambda: outcome == "stop" and bool(active))
        assert not list(tmp_path.iterdir())
        if outcome == "stop":
            child.kill.assert_called_once()
            child.wait.assert_called_once()


def test_real_cellpose_training_api_updates_weights_on_reviewed_masks(tmp_path, monkeypatch):
    """Exercise Cellpose's real optimizer and flow conversion without a 1.2 GB test model."""
    import torch
    from torch import nn
    class TinyNet(nn.Module):
        device = torch.device("cpu")
        dtype = torch.float32

        def __init__(self):
            super().__init__()
            self.out = nn.Conv2d(3, 3, kernel_size=1)
            self.diam_mean = nn.Parameter(torch.tensor([30.]), requires_grad=False)
            self.diam_labels = nn.Parameter(torch.tensor([30.]), requires_grad=False)

        def forward(self, x):
            return [self.out(x)]

        def save_model(self, filename):
            torch.save(self.state_dict(), filename)

    model = TinyNet()
    previous = model.out.weight.detach().clone()
    monkeypatch.setattr(seg, "_load_cellpose_model", lambda **opts: SimpleNamespace(net=model))
    from pyrecon_connector.cellpose_workflow import reviewed_mask
    def cell(name, x):
        points = [(x,12), (x+19,12), (x+19,31), (x,31)]
        return SimpleNamespace(name=name, closed=True, negative=False, tags={"multiplex_dapi"},
                               asPixels=lambda *a, **kw: points)
    cells = [cell("dapi_s10_00072", 21), cell("dapi_s10_00073", 40), cell("duplicate", 40)]
    labels = reviewed_mask(SimpleNamespace(n=10, mag=1., tracesAsList=lambda: cells), "dapi", (64, 80))
    assert labels.max() == 2 and (labels[12:32, 40] == 1).all()
    np.savez(tmp_path/"1.npz", image=np.stack([labels*99, labels*12], axis=-1), labels=labels)
    (tmp_path/"review.json").write_text(json.dumps(dict(examples=[dict(section=1)], epochs=2, gpu=False)))
    training._train(tmp_path)
    saved = torch.load(tmp_path/"models/weights", weights_only=True)
    assert not torch.equal(previous, saved["out.weight"])
