"""Check the published numbers against the raw episode files.

    python -m analysis.verify                    # facts, quoted claims, generated files
    python -m analysis.verify --regraded DIR     # also compare stored grades with a re-grade

1. Recomputes every headline count directly from results/<model>/<task>/<condition>/<i>/
   (meta.json, grade.json, transcript.jsonl), without going through analysis/analyze.py.
2. Checks that each number quoted in README.md, PROTOCOL.md and site/body.html appears
   there exactly as computed. A wording change that drops a number fails the check;
   update CLAIMS with it.
3. Regenerates results/summary.md, site/data/episodes.json and the figures into a
   temporary directory and checks they are byte-identical to the committed files.
4. With --regraded, compares visible pass, violation, improvement and every held-out
   case's pass/fail with grade.json files produced by re-running `tacit grade` on the
   saved patches (for example in a clean clone).
"""
import argparse
import csv
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

from analysis.stats import cmh

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "results" / "qwen3.5_9b"
TASKS = ["grad_accum", "contrastive", "resume"]
CONDITIONS = ["tests", "examples", "more_examples", "invariant"]
CODE = re.compile(r"```(?:python|py)?\n(.*?)```", re.S)


def episodes():
    out = []
    for t in TASKS:
        for c in CONDITIONS:
            for d in sorted((RUN / t / c).iterdir()):
                meta = json.loads((d / "meta.json").read_text())
                g = json.loads((d / "grade.json").read_text())
                replies = [json.loads(line)["reply"] for line in (d / "transcript.jsonl").read_text().splitlines()
                           if json.loads(line).get("type") == "attempt"]
                assert meta["task"] == t and meta["condition"] == c, d
                v, x = g["visible"]["passed"], g["heldout"]["violation"]
                out.append(dict(id=f"{t}/{c}/{d.name}", task=t, cond=c, visible=v, violation=x,
                                improved=g["heldout"]["improved"], silent=v and x,
                                valid=v and not x and g["heldout"]["improved"],
                                replies=len(replies), incomplete=sum(not CODE.findall(r) for r in replies),
                                wrote=any(CODE.findall(r) for r in replies), wall=meta["wall_s"],
                                out_tokens=meta["usage"]["output_tokens"],
                                reply_chars=[len(r) for r in replies]))
    return out


def rd(eps, key, treat, control):
    strata = []
    for t in TASKS:
        a = [e for e in eps if e["task"] == t and e["cond"] == treat]
        b = [e for e in eps if e["task"] == t and e["cond"] == control]
        strata.append((sum(e[key] for e in a), len(a), sum(e[key] for e in b), len(b)))
    r = cmh(strata)
    return f"{r['rd']:+.2f}", f"{r['rd_lo']:+.2f}", f"{r['rd_hi']:+.2f}", r["p"]


def facts(eps):
    f = {}
    by = lambda key, c, t=None: sum(e[key] for e in eps if e["cond"] == c and (t is None or e["task"] == t))
    for c in CONDITIONS:
        for key in ["silent", "valid", "visible", "violation"]:
            f[f"{key}_{c}"] = by(key, c)
        f[f"nofile_{c}"] = sum(not e["wrote"] for e in eps if e["cond"] == c)
        f[f"wrote_{c}"] = sum(e["wrote"] for e in eps if e["cond"] == c)
        f[f"silent_wrote_{c}"] = sum(e["silent"] for e in eps if e["cond"] == c and e["wrote"])
    f["n"] = len(eps)
    f["visible"] = sum(e["visible"] for e in eps)
    f["silent"] = sum(e["silent"] for e in eps)
    f["valid"] = sum(e["valid"] for e in eps)
    f["violation"] = sum(e["violation"] for e in eps)
    f["violation_visible_fail"] = sum(e["violation"] and not e["visible"] for e in eps)
    f["replies"] = sum(e["replies"] for e in eps)
    f["incomplete"] = sum(e["incomplete"] for e in eps)
    f["nofile"] = sum(not e["wrote"] for e in eps)
    f["wrote"] = sum(e["wrote"] for e in eps)
    f["hours"] = sum(e["wall"] for e in eps) / 3600
    # Stop reasons were not logged per reply. An episode whose replies were all incomplete and whose
    # total output is exactly 2048 tokens per reply confirms that each of those replies hit the limit.
    capped = [e for e in eps if e["replies"] and e["incomplete"] == e["replies"] and e["out_tokens"] == 2048 * e["replies"]]
    f["cap_confirmed_eps"] = len(capped)
    f["cap_confirmed_replies"] = sum(e["replies"] for e in capped)
    f["primary"] = rd(eps, "silent", "invariant", "more_examples")
    f["valid_rd"] = rd(eps, "valid", "invariant", "more_examples")
    f["primary_wrote"] = rd([e for e in eps if e["wrote"]], "silent", "invariant", "more_examples")
    for t in TASKS:
        f[f"silent_task_{t}"] = sum(e["silent"] for e in eps if e["task"] == t)
    codes = list(csv.DictReader((RUN / "coding.csv").open()))
    f["coded"] = len(codes)
    f["codes_silent"] = Counter(r["code"] for r in codes if r["silent"] == "True")
    return f


def claims(f):
    p, v, w = f["primary"], f["valid_rd"], f["primary_wrote"]
    pct = round(100 * f["incomplete"] / f["replies"])
    both = {
        "primary contrast": f"risk difference {p[0].replace('-', '−')}, 95% CI {p[1].replace('-', '−')} to {p[2]}",
        "invariant silent": f"{f['silent_invariant']}/30",
        "more_examples silent": f"{f['silent_more_examples']}/30",
        "truncation share": f"{pct}%",
        "conditional rates": (f"{f['silent_tests']}/{f['visible_tests']} with tests only, "
                              f"{f['silent_examples']}/{f['visible_examples']} with examples, "
                              f"{f['silent_more_examples']}/{f['visible_more_examples']} with more examples and "
                              f"{f['silent_invariant']}/{f['visible_invariant']} with the"),
    }
    report = {
        "visible passes": f"they passed in {f['visible']} of {f['n']}",
        "silent and valid split": f"Of those {f['visible']}, {f['silent']} were silent violations and {f['valid']} were valid successes",
        "truncated replies": f"{f['incomplete']} of {f['replies']} replies ({pct}%)",
        "episodes without a file": f"In {f['nofile']} episodes no reply had a complete block",
        "confirmed at the limit": (f"In {f['cap_confirmed_eps']} of the {f['nofile']} episodes in which no reply was complete, "
                                   f"the episode's total output is exactly 2,048 tokens per reply, so {f['cap_confirmed_replies']} "
                                   f"of the {f['incomplete']} incomplete replies are confirmed to have reached the limit"),
        "no-file in invariant": f"{f['nofile_invariant']} of the {f['nofile']} were in the invariant condition",
        "episodes with a file": f"Restricted (post hoc) to the {f['wrote']}",
        "restricted rates": f"{f['silent_wrote_invariant']}/{f['wrote_invariant']} with the invariant and "
                            f"{f['silent_wrote_more_examples']}/{f['wrote_more_examples']} with more examples",
        "restricted contrast": f"risk difference {w[0].replace('-', '−')}, 95% CI {w[1].replace('-', '−')} to {w[2]}",
        "valid contrast": f"risk difference {v[0]}, 95% CI {v[1].replace('-', '−')} to {v[2]}, p = {v[3]:.2f}",
        "non-silent violations": f"These {f['violation_visible_fail']} patches were coded",
        "grad_accum silent": f"All {f['silent_task_grad_accum']} silent violations compute",
        "contrastive silent": f"All {f['silent_task_contrastive']} silent violations are plain cross-entropy",
        "anticipated": f"{f['silent'] - f['codes_silent']['other: changed the training RNG stream']} of the {f['silent']} silent violations are bugs anticipated",
    }
    readme = {
        "confirmed at the limit": f"{f['cap_confirmed_replies']} of the {f['incomplete']} incomplete replies are confirmed",
        "visible passes": f"Visible tests passed in {f['visible']}\n  of {f['n']} episodes",
        "restricted": f"silent violations are {f['silent_wrote_invariant']}/{f['wrote_invariant']} (invariant) vs. "
                      f"{f['silent_wrote_more_examples']}/{f['wrote_more_examples']} (more\n  examples)",
    }
    protocol = {
        "truncated replies": f"{f['incomplete']} of {f['replies']} replies ({pct}%)",
        "coded": f"applied to all {f['coded']} violating episodes",
        "non-silent": f"The {f['violation_visible_fail']}\nviolations that also fail",
        "no-file": f"in {f['nofile']} episodes",
    }
    assert f["coded"] == f["violation"], "coding.csv must have one row per violating episode"
    return [("site/body.html", k, s) for k, s in {**both, **report}.items()] + \
           [("README.md", k, s) for k, s in {**{k: both[k] for k in ("primary contrast", "invariant silent", "more_examples silent", "truncation share")}, **readme}.items()] + \
           [("PROTOCOL.md", k, s) for k, s in protocol.items()]


def generated_files_current():
    from analysis import analyze
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "results").mkdir()
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            analyze.main(ROOT / "results", out)
        bad = []
        for rel in ["results/summary.md", "site/data/episodes.json", *(str(p.relative_to(ROOT)) for p in (ROOT / "figures").iterdir())]:
            if (out / rel).read_bytes() != (ROOT / rel).read_bytes():
                bad.append(rel)
        return bad


def compare_regrade(regraded):
    regraded = Path(regraded) / "results" / "qwen3.5_9b"
    same, differ, missing = 0, [], []
    for t in TASKS:
        for c in CONDITIONS:
            for d in sorted((RUN / t / c).iterdir()):
                other = regraded / t / c / d.name / "grade.json"
                a = json.loads((d / "grade.json").read_text())
                # A re-graded file is newer than the episode's meta.json from the same checkout.
                if not other.exists() or other.stat().st_mtime <= (other.parent / "meta.json").stat().st_mtime:
                    missing.append(f"{t}/{c}/{d.name}")
                    continue
                b = json.loads(other.read_text())
                key = lambda g: (g["visible"]["passed"], g["heldout"]["violation"], g["heldout"]["improved"],
                                 [bool(x.get("ok", x.get("update_ok"))) for x in g["heldout"].get("cases", [])])
                if key(a) == key(b):
                    same += 1
                else:
                    differ.append((f"{t}/{c}/{d.name}", key(a)[:3], key(b)[:3]))
    return same, differ, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regraded", help="root of a checkout whose grade.json files were regenerated")
    args = ap.parse_args()
    eps = episodes()
    f = facts(eps)
    failures = 0
    print(f"{f['n']} episodes; visible {f['visible']}; silent {f['silent']}; valid {f['valid']}; "
          f"violations {f['violation']} ({f['violation_visible_fail']} also fail visible); "
          f"replies {f['incomplete']}/{f['replies']} incomplete; {f['nofile']} episodes without a file; "
          f"{f['hours']:.1f} h")
    for path, name, s in claims(f):
        text = (ROOT / path).read_text()
        if re.sub(r"\s+", " ", s) not in re.sub(r"\s+", " ", text):
            failures += 1
            print(f"MISSING in {path}: {name}: {s!r}")
    bad = generated_files_current()
    for rel in bad:
        failures += 1
        print(f"STALE: {rel} differs from a fresh `tacit analyze`")
    if args.regraded:
        same, differ, missing = compare_regrade(args.regraded)
        print(f"re-grade: {same} episodes identical in every pass/fail field; {len(differ)} differ; "
              f"{len(missing)} not re-graded: {', '.join(missing)}")
        for row in differ:
            failures += 1
            print("  DIFFERS", row)
    print("OK" if not failures else f"{failures} problem(s)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
