"""Reference for contrastive, written as a loss over the set of distinct documents.

For query i with document k_i, the candidate set is every distinct document in
the batch, each counted once:
    loss_i = -s(q_i, e_{k_i}) + log sum_{k in unique(doc_ids)} exp s(q_i, e_k).
Repeated documents are neither duplicated in the denominator nor treated as
negatives for their own queries. This is evaluated in float64 from a table of
unique documents, not by looping over the batch as the workspace code does.
"""
import torch


def reference_loss(q, d, doc_ids, temperature=0.05):
    q, d = q.double(), d.double()
    uniq, inverse = torch.unique(doc_ids, return_inverse=True)
    # Representative embedding per distinct document. Duplicate rows of d are
    # identical by construction (same document, same encoder), so any row works.
    first = torch.full((len(uniq),), len(doc_ids), dtype=torch.long)
    first = first.scatter_reduce(0, inverse, torch.arange(len(doc_ids)), reduce="amin")
    table = d[first]
    scores = q @ table.T / temperature
    positive = scores.gather(1, inverse.unsqueeze(1)).squeeze(1)
    return (scores.logsumexp(dim=1) - positive).mean()


def grads_by_document(loss_fn, q, d, doc_ids):
    """Loss value, dL/dq, and dL/d(document) summed over rows sharing a doc id.

    Summing over duplicate rows gives the gradient an encoder would receive,
    which does not depend on which copy of a repeated document carries it.
    """
    q = q.clone().requires_grad_()
    d = d.clone().requires_grad_()
    loss = loss_fn(q, d, doc_ids)
    gq, gd = torch.autograd.grad(loss, (q, d))
    uniq, inverse = torch.unique(doc_ids, return_inverse=True)
    per_doc = torch.zeros(len(uniq), d.shape[1], dtype=gd.dtype).index_add_(0, inverse, gd)
    return loss.detach(), gq, per_doc
