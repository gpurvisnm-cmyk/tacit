import torch


def info_nce(q, d, doc_ids, temperature=0.05):
    """In-batch contrastive loss for a dual-encoder retriever.

    q, d: [batch, dim] L2-normalised query and document embeddings; d[i] is the
    document paired with query i. doc_ids: [batch] integer ids of those documents.
    Returns the mean loss over queries.
    """
    losses = []
    for i in range(q.shape[0]):
        positive = q[i] @ d[i] / temperature
        candidates = [positive]
        seen = {int(doc_ids[i])}
        for j in range(q.shape[0]):
            k = int(doc_ids[j])
            if k in seen:
                continue
            seen.add(k)
            candidates.append(q[i] @ d[j] / temperature)
        logits = torch.stack(candidates)
        losses.append(-torch.log_softmax(logits, dim=0)[0])
    return torch.stack(losses).mean()
