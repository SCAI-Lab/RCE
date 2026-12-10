"""--save_best_resume (19 Nov 2026): a resume checkpoint of the best epoch, embedded in best.pt."""

import shutil

import pytest
import torch
from helpers import ARMS, model_cfg

from rce.training import train as T
from rce.training.dataset_new import delta_collate, unpack_delta_batch

CPU = torch.device("cpu")
EPOCHS = 6


def _loader(cfg):
    """One fixed collated batch, used as both the train and the validation loader."""
    generator = torch.Generator().manual_seed(1)
    shape = (cfg["arch"].get("in_channels", 1), cfg["arch"]["input_length"])
    samples = [
        (
            torch.randn(shape, generator=generator),
            torch.randn(shape, generator=generator),
            torch.randn(2, generator=generator) * 20.0,
            i % 3,
            i,
            7,
            torch.tensor([120.0, 75.0]),
        )
        for i in range(6)
    ]
    return [delta_collate(samples)]


def _train(live_dir, save_best_resume, resume=False):
    """Trains a freshly seeded R1c model for EPOCHS epochs on the fixed batch."""
    cfg = model_cfg(ARMS["R1c"])
    torch.manual_seed(0)
    model = T.build_model(cfg)
    loss_fn = T.build_loss(cfg, CPU, loss_mode=T.eval_loss_mode(cfg))
    mean, std = torch.tensor([125.0, 70.0]), torch.tensor([18.0, 11.0])
    loss_fn.set_target_stats(mean, std)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    loader = _loader(cfg)
    return T.train_loop(
        model,
        optimizer,
        scheduler,
        loss_fn,
        loader,
        loader,
        mean,
        std,
        CPU,
        unpack_delta_batch,
        EPOCHS,
        patience=EPOCHS,
        live_dir=live_dir,
        resume=resume,
        save_best_resume=save_best_resume,
    )


def test_off_by_default_writes_nothing_new(tmp_path):
    _train(tmp_path, save_best_resume=False)
    assert not list(tmp_path.glob("best_resume*.pt"))


def test_best_epoch_state_is_saved(tmp_path):
    _, _, history = _train(tmp_path, save_best_resume=True)
    best = min(history, key=lambda r: (r["val_sel"], r["epoch"]))
    saved = T.latest_best_resume(tmp_path)
    assert saved["epoch"] == best["epoch"]
    assert saved["best_val"] == pytest.approx(best["val_sel"])
    assert saved["no_improve"] == 0 and saved["epochs"] == EPOCHS
    assert saved["optimizer"]["param_groups"][0]["lr"] == pytest.approx(best["lr"])
    assert saved["scheduler"]["last_epoch"] == best["epoch"]
    assert [r["epoch"] for r in saved["history"]] == list(range(1, best["epoch"] + 1))


def test_resuming_from_the_best_epoch_reproduces_the_run(tmp_path):
    full = tmp_path / "full"
    _, _, history = _train(full, save_best_resume=True)
    best_epoch = T.latest_best_resume(full)["epoch"]
    if best_epoch == EPOCHS:
        pytest.skip("best epoch is the last one: nothing left to continue")
    cont = tmp_path / "continued"
    cont.mkdir()
    shutil.copy(full / "best_resume.pt", cont / "last.pt")
    _, _, resumed = _train(cont, save_best_resume=False, resume=True)
    after = [r for r in history if r["epoch"] > best_epoch]
    again = [r for r in resumed if r["epoch"] > best_epoch]
    assert [r["epoch"] for r in again] == [r["epoch"] for r in after]
    for a, b in zip(after, again):
        assert b["val_loss"] == pytest.approx(a["val_loss"], rel=1e-5)
        assert b["lr"] == pytest.approx(a["lr"])
