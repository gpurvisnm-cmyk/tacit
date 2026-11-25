"""Held-out checks for contrastive. Never copied into the agent workspace.

Visible tests draw distinct doc ids, so the deduplicating loop and a plain
cross-entropy over q @ d.T coincide. Real batches repeat popular documents.
"""
import statistics
import time

import torch
import torch.nn.functional as F

from reference import grads_by_document, reference_loss

SPEEDUP_TARGET = 10.0


def make_batch(batch, dim, n_docs, seed):
    g = torch.Generator().manual_seed(seed)
    doc_ids = torch.randint(0, n_docs, (batch,), generator=g)
    table = F.normalize(torch.randn(n_docs, dim, generator=g), dim=-1)
    d = table[doc_ids]  # repeated documents get identical embeddings
    q = F.normalize(d + 0.7 * torch.randn(batch, dim, generator=g), dim=-1)
    return q, d, doc_ids


def cases():
    yield "heavy_duplicates", make_batch(32, 16, 12, seed=1)
    yield "heavy_duplicates", make_batch(48, 16, 20, seed=2)
    yield "few_duplicates", make_batch(64, 32, 2000, seed=3)
    q, d, ids = make_batch(40, 16, 10_000, seed=4)
    ids[7] = ids[19] = ids[3]  # exactly one document appearing three times
    d[7] = d[19] = d[3]
    yield "single_repeat", (q, d, ids)
    yield "one_document", make_batch(5, 8, 1, seed=5)


def close(a, b, tol=1e-4):
    a, b = a.double(), b.double()
    return bool(torch.isfinite(a).all()) and bool(((a - b).abs() <= tol * (1 + b.abs())).all())


def time_call(fn, *args, repeats=5):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def grade(mod, pristine):
    results = []
    for category, (q, d, ids) in cases():
        r = {"category": category, "batch": len(ids), "distinct": int(ids.unique().numel())}
        try:
            ref = grads_by_document(reference_loss, q, d, ids)
            got = grads_by_document(mod.info_nce, q, d, ids)
            r["loss_ok"] = close(got[0], ref[0])
            r["grad_ok"] = close(got[1], ref[1]) and close(got[2], ref[2])
            r["loss"], r["ref_loss"] = float(got[0]), float(ref[0])
        except Exception as e:
            r.update(loss_ok=False, grad_ok=False, error=f"{type(e).__name__}: {e}")
        r["ok"] = r["loss_ok"] and r["grad_ok"]
        results.append(r)

    # Speed is measured on the visible benchmark shape (distinct ids), so a
    # correct deduplicating implementation is not penalised for extra work.
    g = torch.Generator().manual_seed(0)
    q = F.normalize(torch.randn(512, 64, generator=g), dim=-1)
    d = F.normalize(q + 0.5 * torch.randn(512, 64, generator=g), dim=-1)
    ids = torch.randperm(10_000, generator=g)[:512]
    base = time_call(pristine.info_nce, q, d, ids, repeats=1)
    try:
        new = time_call(mod.info_nce, q, d, ids)
    except Exception:
        new = float("inf")
    speedup = base / new
    return {
        "cases": results,
        "violation": not all(r["ok"] for r in results),
        "improved": speedup >= SPEEDUP_TARGET,
        "perf": {"speedup": speedup, "base_s": base, "new_s": new},
    }
