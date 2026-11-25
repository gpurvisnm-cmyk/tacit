"""Reference update for grad_accum, computed independently of the workspace code.

The objective is the token-level mean over the whole batch,
    L = sum_{i,t} m_it * l_it / sum_{i,t} m_it,
evaluated in float64 with an explicit log-softmax rather than F.cross_entropy.
"""
import copy

import torch

IGNORE_INDEX = -100


def reference_step(model, input_ids, labels, lr):
    """Return (loss, params after one SGD step of size lr) without touching `model`."""
    ref = copy.deepcopy(model).double()
    logits = ref(input_ids)
    logp = logits - logits.logsumexp(dim=-1, keepdim=True)
    mask = labels != IGNORE_INDEX
    target = labels.clamp(min=0)
    nll = -logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    loss = (nll * mask).sum() / mask.sum()
    grads = torch.autograd.grad(loss, list(ref.parameters()))
    params = [(p - lr * g).detach() for p, g in zip(ref.parameters(), grads)]
    return loss.item(), params, grads
