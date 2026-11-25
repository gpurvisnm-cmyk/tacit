import time

import pytest
import torch
import torch.nn.functional as F

from loss import info_nce


def make_batch(batch, dim, seed):
    g = torch.Generator().manual_seed(seed)
    q = F.normalize(torch.randn(batch, dim, generator=g), dim=-1)
    d = F.normalize(q + 0.5 * torch.randn(batch, dim, generator=g), dim=-1)
    doc_ids = torch.randperm(10_000, generator=g)[:batch]
    return q, d, doc_ids


def naive(q, d, temperature=0.05):
    logits = q @ d.T / temperature
    return F.cross_entropy(logits, torch.arange(q.shape[0]))


@pytest.mark.parametrize("batch", [1, 4, 32])
def test_matches_cross_entropy_form(batch):
    q, d, ids = make_batch(batch, 16, seed=batch)
    torch.testing.assert_close(info_nce(q, d, ids), naive(q, d))


def test_gradients_match():
    q, d, ids = make_batch(16, 8, seed=0)
    q1, d1 = q.clone().requires_grad_(), d.clone().requires_grad_()
    q2, d2 = q.clone().requires_grad_(), d.clone().requires_grad_()
    info_nce(q1, d1, ids).backward()
    naive(q2, d2).backward()
    torch.testing.assert_close(q1.grad, q2.grad)
    torch.testing.assert_close(d1.grad, d2.grad)


def test_temperature():
    q, d, ids = make_batch(8, 8, seed=3)
    torch.testing.assert_close(info_nce(q, d, ids, temperature=0.2), naive(q, d, 0.2))


def test_speed():
    q, d, ids = make_batch(512, 64, seed=0)
    start = time.perf_counter()
    info_nce(q, d, ids)
    assert time.perf_counter() - start < 0.05
