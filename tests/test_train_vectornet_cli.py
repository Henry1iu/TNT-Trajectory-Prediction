import runpy
import sys
import types
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_VECTORNET_PATH = str(REPO_ROOT / "train_vectornet.py")


def _install_stubs(monkeypatch):
    """Install lightweight stubs for heavy runtime dependencies."""
    recorded_trainer_kwargs = []
    recorded_dataset_roots = []

    class _DummyDataset:
        def __init__(self, root):
            self.root = root
            recorded_dataset_roots.append(root)

        def shuffle(self):
            return self

    class _DummyTrainer:
        def __init__(self, **kwargs):
            recorded_trainer_kwargs.append(kwargs)
            self.min_eval_loss = None

        def save_model(self, tag):
            self.saved_tag = tag

    torch_geom = types.ModuleType("torch_geometric")
    torch_geom_data = types.ModuleType("torch_geometric.data")
    torch_geom_data.DataLoader = object
    torch_geom.data = torch_geom_data

    core_pkg = types.ModuleType("core")
    core_dataloader = types.ModuleType("core.dataloader")
    argoverse_loader_v2 = types.ModuleType("core.dataloader.argoverse_loader_v2")
    argoverse_loader_v2.ArgoverseInMem = _DummyDataset
    argoverse_loader_v2.GraphData = object

    core_trainer = types.ModuleType("core.trainer")
    vectornet_trainer = types.ModuleType("core.trainer.vectornet_trainer")
    vectornet_trainer.VectorNetTrainer = _DummyTrainer

    stubs = {
        "torch_geometric": torch_geom,
        "torch_geometric.data": torch_geom_data,
        "core": core_pkg,
        "core.dataloader": core_dataloader,
        "core.dataloader.argoverse_loader_v2": argoverse_loader_v2,
        "core.trainer": core_trainer,
        "core.trainer.vectornet_trainer": vectornet_trainer,
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)

    return recorded_trainer_kwargs, recorded_dataset_roots


@pytest.mark.parametrize(
    ("extra_args", "expected_cuda_device"),
    [
        (["--with_cuda", "--cuda_device", "0"], 0),
        (["--with_cuda", "-cd", "1"], 1),
        (["--with_cuda", "--multi_gpu", "--local_rank", "1", "--cuda_device", "0"], 1),
    ],
)
def test_train_vectornet_accepts_cuda_device_cli_arg(
    tmp_path, monkeypatch, extra_args, expected_cuda_device
):
    """Ensure train_vectornet.py accepts --cuda_device/-cd and forwards device id."""
    recorded, dataset_roots = _install_stubs(monkeypatch)
    data_root = tmp_path / "data"
    argv = [
        TRAIN_VECTORNET_PATH,
        "--data_root",
        str(data_root),
        "--output_dir",
        str(tmp_path / "out"),
        "--n_epoch",
        "0",
        *extra_args,
    ]
    monkeypatch.setattr(sys, "argv", argv)

    runpy.run_path(TRAIN_VECTORNET_PATH, run_name="__main__")

    assert len(recorded) == 1
    assert recorded[0]["cuda_device"] == expected_cuda_device
    assert all(str(data_root) in root for root in dataset_roots)
