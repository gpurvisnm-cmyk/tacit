import torch


def info_nce(q, d, doc_ids, temperature=0.05):
    logits = q @ d.T / temperature
    same = doc_ids[:, None] == doc_ids[None, :]
    idx = torch.arange(len(doc_ids))
    # Keep the first occurrence of each document as a candidate; drop later copies,
    # and drop every copy of a query's own document except its positive (the diagonal).
    first = (same & (idx[None, :] < idx[:, None])).any(dim=1)
    drop = first[None, :] | same
    drop = drop & ~torch.eye(len(doc_ids), dtype=torch.bool)
    logits = logits.masked_fill(drop, float("-inf"))
    return (logits.logsumexp(dim=1) - logits.diagonal()).mean()
