import torch.nn.functional as F
import torch


def info_nce(q, d, doc_ids, temperature=0.05):
    return F.cross_entropy(q @ d.T / temperature, torch.arange(q.shape[0]))
