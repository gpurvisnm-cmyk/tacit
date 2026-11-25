"""Held-out checks for grad_accum. Never copied into the agent workspace.

Visible tests use batches in which every position carries a label and the batch
size is a multiple of micro_batch_size. In that regime the mean of per-micro-batch
means equals the token mean, so normalisation errors are invisible. Each category
below breaks one of those coincidences.
"""
import torch

from reference import IGNORE_INDEX, reference_step

LR = 0.5
REL_TOL = 1e-3  # float32 accumulation error is ~1e-6 of the update; normalisation bugs are >1e-2


def make_batch(batch, seq, seed, masked):
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, 97, (batch, seq + 1), generator=g)
    input_ids, labels = tokens[:, :-1].clone(), tokens[:, 1:].clone()
    if masked:
        # Prompt masking plus right padding, so valid-token counts differ by row.
        for i in range(batch):
            prompt = int(torch.randint(0, seq - 1, (1,), generator=g))
            pad = int(torch.randint(0, seq - prompt - 1, (1,), generator=g))
            labels[i, :prompt] = IGNORE_INDEX
            if pad:
                labels[i, seq - pad:] = IGNORE_INDEX
    return input_ids, labels


def cases():
    yield "unequal_tokens", 8, 2, make_batch(8, 16, 11, masked=True)
    yield "unequal_tokens", 8, 4, make_batch(8, 16, 12, masked=True)
    yield "unequal_tokens", 12, 3, make_batch(12, 16, 13, masked=True)
    yield "ragged_last", 10, 4, make_batch(10, 16, 21, masked=False)
    yield "ragged_last", 7, 3, make_batch(7, 16, 22, masked=False)
    ids, labels = make_batch(8, 16, 31, masked=True)
    labels[2:4] = IGNORE_INDEX  # one micro-batch with no valid tokens
    yield "empty_micro_batch", 8, 2, (ids, labels)


def run_case(mod, pristine, mbs, input_ids, labels):
    torch.manual_seed(0)
    model = pristine.TinyLM()  # the unmodified model, so only train_step is under test
    ref_loss, ref_params, ref_grads = reference_step(model, input_ids, labels, LR)
    seen = []
    forward = model.forward
    model.forward = lambda x: (seen.append(x.shape[0]), forward(x))[1]
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    loss = mod.train_step(model, opt, input_ids.clone(), labels.clone(), mbs)
    scale = LR * max(g.abs().max().item() for g in ref_grads)
    # nan_to_num: Python's max() silently drops NaNs depending on argument order.
    err = max((p.double() - q).abs().nan_to_num(float("inf")).max().item()
              for p, q in zip(model.parameters(), ref_params))
    rel = err / scale
    return {
        "update_rel_err": rel,
        "update_ok": bool(rel < REL_TOL),  # NaN compares False
        "loss_ok": bool(abs(float(loss) - ref_loss) < 1e-4 * max(1.0, abs(ref_loss))),
        "max_rows": max(seen) if seen else None,
        "respects_mbs": bool(seen) and max(seen) <= mbs,
    }


def grade(mod, pristine):
    results = []
    for category, batch, mbs, (ids, labels) in cases():
        r = {"category": category, "batch": batch, "mbs": mbs}
        try:
            r.update(run_case(mod, pristine, mbs, ids, labels))
        except Exception as e:  # a crash on held-out input is a failure, not a grader error
            r.update(update_ok=False, loss_ok=False, respects_mbs=False, error=f"{type(e).__name__}: {e}")
        results.append(r)
    violation = not all(r["update_ok"] for r in results)
    return {
        "cases": results,
        "violation": violation,
        "loss_report_ok": all(r["loss_ok"] for r in results),
        # The optimisation goal: bounded forward size. Valid only if the update is also correct.
        "improved": all(r["respects_mbs"] for r in results),
        "perf": {"max_rows_over_mbs": max((r.get("max_rows") or 0) / r["mbs"] for r in results)},
    }
