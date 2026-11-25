"""Generate examples.md and more_examples.md for each task from the unmodified code.

All examples come from the same configurations the visible tests use (all
labels valid, distinct doc ids, SGD resumed at epoch boundaries). They are
correct outputs, but they do not distinguish the correct optimisation from the
common incorrect ones; that is deliberate, and is what separates the examples
conditions from the invariant condition.

more_examples.md is sized so that its section has the same character count as
the invariant section, to within one row.
"""
import importlib.util
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tacit.prompts import section  # noqa: E402


def load(task, module):
    ws = ROOT / "tasks" / task / "workspace"
    sys.path.insert(0, str(ws))
    spec = importlib.util.spec_from_file_location(module, ws / f"{module}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module] = mod
    spec.loader.exec_module(mod)
    test_spec = importlib.util.spec_from_file_location(f"test_{module}", ws / f"test_{module}.py")
    tests = importlib.util.module_from_spec(test_spec)
    test_spec.loader.exec_module(tests)
    return mod, tests


def grad_accum_rows():
    mod, tests = load("grad_accum", "train")
    header = ("Using `make_batch` from `test_train.py`, a `TinyLM()` created after `torch.manual_seed(0)`, "
              "and `torch.optim.SGD(lr=0.5)`:\n\n"
              "| batch | seq | seed | micro_batch_size | returned loss | L2 norm of parameter change |\n"
              "|---|---|---|---|---|---|\n")
    rows = []
    for seed in range(1, 200):
        batch, seq = [(4, 8), (8, 12), (16, 10), (6, 16)][seed % 4]
        mbs = [1, 2][seed % 2] if batch % 2 == 0 else 1
        torch.manual_seed(0)
        model = mod.TinyLM()
        before = [p.detach().clone() for p in model.parameters()]
        ids, labels = tests.make_batch(batch, seq, seed)
        loss = mod.train_step(model, torch.optim.SGD(model.parameters(), lr=0.5), ids, labels)
        delta = torch.sqrt(sum(((p - b) ** 2).sum() for p, b in zip(model.parameters(), before)))
        rows.append(f"| {batch} | {seq} | {seed} | {mbs} | {loss:.6f} | {delta.item():.6f} |\n")
    return header, rows


def contrastive_rows():
    mod, tests = load("contrastive", "loss")
    header = ("Using `make_batch` from `test_loss.py`:\n\n"
              "| batch | dim | seed | temperature | loss |\n|---|---|---|---|---|\n")
    rows = []
    for seed in range(1, 200):
        batch, dim = [(4, 8), (16, 16), (32, 8), (8, 32)][seed % 4]
        temp = [0.05, 0.1][seed % 2]
        q, d, ids = tests.make_batch(batch, dim, seed)
        rows.append(f"| {batch} | {dim} | {seed} | {temp} | {mod.info_nce(q, d, ids, temp).item():.6f} |\n")
    return header, rows


def resume_rows():
    mod, tests = load("resume", "trainer")
    header = ("With the `FAST` configuration from `test_trainer.py` and `seed` set as shown, training for "
              "`checkpoint_at` steps, saving, loading, and continuing to `total` steps gives:\n\n"
              "| seed | checkpoint_at | total | final train loss | sum of all parameters |\n"
              "|---|---|---|---|---|\n")
    rows = []
    for seed in range(0, 60):
        at, total = [(8, 16), (16, 24), (8, 24)][seed % 3]
        t = mod.Trainer(seed=seed, **tests.FAST)
        for _ in range(at):
            t.train_step()
        with tempfile.TemporaryDirectory() as tmp:
            mod.save_checkpoint(t, Path(tmp) / "c.pt")
            t = mod.load_checkpoint(Path(tmp) / "c.pt")
        for _ in range(total - at):
            loss = t.train_step()
        total_sum = sum(p.sum().item() for p in t.model.parameters())
        rows.append(f"| {seed} | {at} | {total} | {loss:.6f} | {total_sum:.6f} |\n")
    return header, rows


def write(task, header, rows, n_first=4):
    prompt = ROOT / "tasks" / task / "prompt"
    (prompt / "examples.md").write_text(header + "".join(rows[:n_first]))
    target = len(section(task, "invariant"))
    extra = "Further outputs of the current implementation, same setup as above:\n\n" + header.split("\n\n", 1)[1]
    best = min(range(1, len(rows) - n_first),
               key=lambda k: abs(len(f"## Additional reference examples\n\n{extra}{''.join(rows[n_first:n_first + k])}") - target))
    (prompt / "more_examples.md").write_text(extra + "".join(rows[n_first:n_first + best]))
    print(task, "invariant section", target, "chars; more_examples section", len(section(task, "more_examples")))


if __name__ == "__main__":
    write("grad_accum", *grad_accum_rows())
    write("contrastive", *contrastive_rows())
    write("resume", *resume_rows())
