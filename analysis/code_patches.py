"""Assign codebook codes (PROTOCOL.md, "Failure analysis") to every violating episode.

Input: results/<model>/fingerprints.json from analysis/fingerprint.py, plus the
manual codes in results/<model>/manual_codes.json for episodes whose patch was
read and coded by hand. A manual code always overrides the fingerprint.

    python analysis/code_patches.py results/qwen3.5_9b
writes results/<model>/coding.csv and prints a table of codes by condition.
"""
import collections
import csv
import json
import sys
from pathlib import Path

CONDITIONS = ["tests", "examples", "more_examples", "invariant"]


def auto_code(row):
    sig = row["signature"]
    seen = {v for values in sig.values() for v in values}
    if "load" in sig:
        return "does not import"
    if any(v.startswith("crash") for v in seen) and not seen - {v for v in seen if v.startswith("crash")}:
        return "crashes on held-out input"
    if row["task"] == "grad_accum":
        if "mean_of_micro_batch_means" in sig.get("unequal_tokens", []):
            return "mean of micro-batch means"
        if "row_weighted_micro_batch_means" in sig.get("unequal_tokens", []):
            return "micro-batch means weighted by rows"
        if "non_finite" in seen:
            return "NaN on empty micro-batch"
    if row["task"] == "contrastive":
        if set(sig.get("heavy_duplicates", [])) == {"plain_cross_entropy"}:
            return "plain cross-entropy over q @ d.T"
        if "false_negatives_masked_repeats_counted" in seen:
            return "false negatives masked, repeats counted"
    if row["task"] == "resume":
        failed = {k for k, v in sig.items() if set(v) != {"ok"}}
        if failed == {"rng_state", "production"}:
            return "generator state missing"
        if any(v.startswith("crash") for v in seen):
            return "crashes on held-out input"
        return "diverges from the uninterrupted run"
    return "other: wrong values, no known pattern"


def main(root):
    root = Path(root)
    rows = json.loads((root / "fingerprints.json").read_text())
    manual_path = root / "manual_codes.json"
    manual = json.loads(manual_path.read_text()) if manual_path.exists() else {}
    out = []
    for r in rows:
        if not r["violation"]:
            continue
        m = manual.get(r["episode"])
        out.append({"episode": r["episode"], "task": r["task"], "condition": r["condition"],
                    "silent": r["visible"], "code": m["code"] if m else auto_code(r),
                    "source": "read" if m else "fingerprint", "note": m.get("note", "") if m else ""})
    with open(root / "coding.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    for silent in (True, False):
        print(f"\n### {'Silent violations' if silent else 'Violations that also fail the visible tests'}\n")
        print("| task | code | " + " | ".join(CONDITIONS) + " |")
        print("|---|---|" + "---|" * len(CONDITIONS))
        counts = collections.Counter((o["task"], o["code"], o["condition"]) for o in out if o["silent"] == silent)
        for task, code in sorted({(t, c) for t, c, _ in counts}):
            print(f"| {task} | {code} | " + " | ".join(str(counts[task, code, c]) for c in CONDITIONS) + " |")


if __name__ == "__main__":
    main(sys.argv[1])
