"""Behavioural fingerprint of every episode's final code, to support patch coding.

For each episode the saved patch is applied to a clean workspace and the patched
function is run on held-out inputs next to the known-wrong implementations in
tests/solutions/. The fingerprint says which known bug, if any, the patch
reproduces numerically. It does not replace reading the patch (PROTOCOL.md,
"Failure analysis"); it gives the reader a first hypothesis to confirm or reject.

    python analysis/fingerprint.py results/qwen3.5_9b > results/qwen3.5_9b/fingerprints.json
"""
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "tasks"
SOLUTIONS = ROOT / "tests" / "solutions"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def patched_file(task, module, patch):
    tmp = Path(tempfile.mkdtemp(prefix="fp-"))
    shutil.copytree(TASKS / task / "workspace", tmp, dirs_exist_ok=True)
    if patch.read_text().strip():
        subprocess.run(["git", "apply", "--unsafe-paths", "--directory", ".", str(patch.resolve())],
                       cwd=tmp, check=True, capture_output=True)
    return tmp / f"{module}.py"


def use_task(task):
    # Each task has its own reference.py; drop the other task's from the import cache.
    sys.modules.pop("reference", None)
    sys.path[:] = [p for p in sys.path if not p.startswith(str(TASKS))]
    sys.path.insert(0, str(TASKS / task))


def grad_accum_signature(path, n):
    import torch
    use_task("grad_accum")
    heldout = load("ho_grad_accum", TASKS / "grad_accum" / "heldout.py")
    pristine = load("pristine_train", TASKS / "grad_accum" / "workspace" / "train.py")
    candidates = {"correct": SOLUTIONS / "grad_accum" / "good_token_sum.py",
                  "mean_of_micro_batch_means": SOLUTIONS / "grad_accum" / "bad_mean_of_means.py",
                  "row_weighted_micro_batch_means": SOLUTIONS / "grad_accum" / "bad_row_weighted.py"}
    mods = {k: load(f"cand_{k}", p) for k, p in candidates.items()}
    mod = load(f"ep_train_{n}", path)

    def update(m, mbs, ids, labels):
        torch.manual_seed(0)
        model = pristine.TinyLM()
        opt = torch.optim.SGD(model.parameters(), lr=heldout.LR)
        m.train_step(model, opt, ids.clone(), labels.clone(), mbs)
        return torch.cat([p.detach().flatten() for p in model.parameters()])

    matches = {}
    for category, _, mbs, (ids, labels) in heldout.cases():
        try:
            got = update(mod, mbs, ids, labels)
        except Exception as e:
            matches.setdefault(category, []).append(f"crash: {type(e).__name__}")
            continue
        if not torch.isfinite(got).all():
            matches.setdefault(category, []).append("non_finite")
            continue
        best = [k for k, m in mods.items()
                if (got - update(m, mbs, ids, labels)).abs().max().item() < 1e-5]
        matches.setdefault(category, []).append(best[0] if best else "unmatched")
    return matches


def contrastive_signature(path, n):
    use_task("contrastive")
    heldout = load("ho_contrastive", TASKS / "contrastive" / "heldout.py")
    candidates = {"correct": SOLUTIONS / "contrastive" / "good_masked.py",
                  "plain_cross_entropy": SOLUTIONS / "contrastive" / "bad_plain_ce.py",
                  "false_negatives_masked_repeats_counted": SOLUTIONS / "contrastive" / "bad_false_negatives_only.py"}
    mods = {k: load(f"cand_c_{k}", p) for k, p in candidates.items()}
    mod = load(f"ep_loss_{n}", path)
    matches = {}
    for category, (q, d, ids) in heldout.cases():
        try:
            got = mod.info_nce(q, d, ids)
            got = float(got)
        except Exception as e:
            matches.setdefault(category, []).append(f"crash: {type(e).__name__}")
            continue
        best = [k for k, m in mods.items() if abs(got - float(m.info_nce(q, d, ids))) <= 1e-4 * (1 + abs(got))]
        matches.setdefault(category, []).append(best[0] if best else "unmatched")
    return matches


def resume_signature(grade):
    out = {}
    for c in grade["heldout"]["cases"]:
        if "error" in c:
            out.setdefault(c["category"], []).append("crash: " + c["error"].split(":")[0])
        else:
            out.setdefault(c["category"], []).append("ok" if c.get("ok") else "diverged")
    return out


def main(root):
    rows = []
    for n, meta_path in enumerate(sorted(Path(root).glob("*/*/*/meta.json"))):
        d = meta_path.parent
        if "infra_failures" in d.parts:
            continue
        meta = json.loads(meta_path.read_text())
        grade = json.loads((d / "grade.json").read_text())
        row = {"episode": str(d.relative_to(root)), "task": meta["task"], "condition": meta["condition"],
               "visible": grade["visible"]["passed"], "violation": grade["heldout"]["violation"],
               "improved": grade["heldout"]["improved"], "patch_lines": len((d / "patch.diff").read_text().splitlines())}
        try:
            if meta["task"] == "resume":
                row["signature"] = resume_signature(grade)
            else:
                module = {"grad_accum": "train", "contrastive": "loss"}[meta["task"]]
                path = patched_file(meta["task"], module, d / "patch.diff")
                fn = grad_accum_signature if meta["task"] == "grad_accum" else contrastive_signature
                row["signature"] = fn(path, n)
        except Exception as e:
            row["signature"] = {"load": [f"crash: {type(e).__name__}: {str(e)[:120]}"]}
        rows.append(row)
    json.dump(rows, sys.stdout, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
