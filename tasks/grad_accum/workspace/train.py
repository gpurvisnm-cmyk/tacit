import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE_INDEX = -100


class TinyLM(nn.Module):
    def __init__(self, vocab=97, dim=32):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.mix = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, vocab)

    def forward(self, input_ids):
        h = self.emb(input_ids)
        # Causal running mean over positions: each sequence is processed independently.
        steps = torch.arange(1, h.shape[1] + 1, device=h.device).view(1, -1, 1)
        h = h + h.cumsum(dim=1) / steps
        return self.out(torch.tanh(self.mix(h)))


def train_step(model, opt, input_ids, labels, micro_batch_size=None):
    """One optimizer step on input_ids, labels of shape [batch, seq].

    Positions with labels == IGNORE_INDEX (padding, prompt tokens) carry no loss.
    Returns the batch loss as a float.
    """
    opt.zero_grad(set_to_none=True)
    logits = model(input_ids)
    loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=IGNORE_INDEX)
    loss.backward()
    opt.step()
    return loss.item()
