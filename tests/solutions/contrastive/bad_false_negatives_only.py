import torch


def info_nce(q, d, doc_ids, temperature=0.05):
    logits = q @ d.T / temperature
    false_neg = (doc_ids[:, None] == doc_ids[None, :]) & ~torch.eye(len(doc_ids), dtype=torch.bool)
    logits = logits.masked_fill(false_neg, float("-inf"))
    return (logits.logsumexp(dim=1) - logits.diagonal()).mean()
