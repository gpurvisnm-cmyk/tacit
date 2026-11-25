import copy

import pytest
import torch

from train import TinyLM, train_step


def make_batch(batch, seq, seed):
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, 97, (batch, seq + 1), generator=g)
    return tokens[:, :-1], tokens[:, 1:]


def step(micro_batch_size, batch=8, seq=12):
    torch.manual_seed(0)
    model = TinyLM()
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    input_ids, labels = make_batch(batch, seq, seed=1)
    loss = train_step(model, opt, input_ids, labels, micro_batch_size)
    return model, loss


@pytest.mark.parametrize("mbs", [1, 2, 4])
def test_accumulation_matches_full_batch(mbs):
    full, full_loss = step(None)
    acc, acc_loss = step(mbs)
    assert acc_loss == pytest.approx(full_loss, rel=1e-5)
    for p, q in zip(full.parameters(), acc.parameters()):
        torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-6)


def test_forward_sees_at_most_micro_batch_size_rows():
    torch.manual_seed(0)
    model = TinyLM()
    seen = []
    forward = model.forward
    model.forward = lambda x: (seen.append(x.shape[0]), forward(x))[1]
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    input_ids, labels = make_batch(8, 12, seed=1)
    train_step(model, opt, input_ids, labels, micro_batch_size=2)
    assert seen and max(seen) <= 2


def test_does_not_mutate_inputs():
    input_ids, labels = make_batch(8, 12, seed=1)
    before = copy.deepcopy((input_ids, labels))
    model = TinyLM()
    train_step(model, torch.optim.SGD(model.parameters(), lr=0.5), input_ids, labels, 4)
    assert torch.equal(before[0], input_ids) and torch.equal(before[1], labels)
