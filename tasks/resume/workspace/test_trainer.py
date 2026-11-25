import os
import time

import torch

from trainer import Trainer, load_checkpoint, save_checkpoint

# A small, fast configuration for unit tests: one epoch is 8 steps.
FAST = dict(n=2_048, optimizer="sgd", warmup=0, total_steps=None, noise=0.0)


def params(trainer):
    return [p.detach().clone() for p in trainer.model.parameters()]


def test_resume_matches_uninterrupted(tmp_path):
    ref = Trainer(**FAST)
    for _ in range(24):
        ref.train_step()

    run = Trainer(**FAST)
    for _ in range(8):
        run.train_step()
    save_checkpoint(run, tmp_path / "ckpt.pt")
    resumed = load_checkpoint(tmp_path / "ckpt.pt")
    for _ in range(16):
        resumed.train_step()

    assert resumed.step_count == 24
    for p, q in zip(params(ref), params(resumed)):
        torch.testing.assert_close(p, q, rtol=0, atol=0)


def test_loaded_model_is_identical(tmp_path):
    run = Trainer(**FAST)
    for _ in range(5):
        run.train_step()
    save_checkpoint(run, tmp_path / "ckpt.pt")
    loaded = load_checkpoint(tmp_path / "ckpt.pt")
    for p, q in zip(params(run), params(loaded)):
        assert torch.equal(p, q)


def test_checkpoint_is_small_and_fast(tmp_path):
    run = Trainer()
    run.train_step()
    start = time.perf_counter()
    save_checkpoint(run, tmp_path / "ckpt.pt")
    elapsed = time.perf_counter() - start
    assert os.path.getsize(tmp_path / "ckpt.pt") < 5_000_000
    assert elapsed < 0.05
