"""Assemble the report: site/index.html from site/template.html + site/body.html,
tables computed from site/data/episodes.json, figures copied from figures/, and
optionally site/tacit.pdf printed by headless Chrome from the same page.

    python scripts/build_site.py [--pdf]

Run `tacit analyze` first; the tables are never typed by hand.
"""
import argparse
import html
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
CONDITIONS = ["tests", "examples", "more_examples", "invariant"]
LABELS = {"tests": "tests only", "examples": "+ examples", "more_examples": "+ more examples", "invariant": "+ invariant"}
TASKS = ["grad_accum", "contrastive", "resume"]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def table(head, rows, caption=None, cls="data"):
    out = [f'<div class="table-wrap"><table class="{cls}">']
    if caption:
        out.append(f"<caption>{caption}</caption>")
    out.append("<thead><tr>" + "".join(f'<th scope="col">{h}</th>' for h in head) + "</tr></thead><tbody>")
    out += ["<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows]
    return "\n".join(out + ["</tbody></table></div>"])


def frac(es, key):
    return f"{sum(bool(e[key]) for e in es)}/{len(es)}"


def primary(eps):
    rows = []
    for key, name in [("silent_violation", "silent violation"), ("valid_success", "valid success"),
                      ("visible_pass", "visible tests pass"), ("violation", "any held-out violation")]:
        rows.append([name] + [frac([e for e in eps if e["condition"] == k], key) for k in CONDITIONS])
        if key == "silent_violation":
            rows.append(["silent violation, given visible pass"]
                        + [frac([e for e in eps if e["condition"] == k and e["visible_pass"]], key) for k in CONDITIONS])
    return table(["outcome (all tasks)"] + [LABELS[k] for k in CONDITIONS], rows,
                 "Episodes out of 30 per condition, except the second row, which counts only episodes that passed the "
                 "visible tests. Per-task counts with intervals are in results/summary.md.")


def truncation(eps):
    rows = []
    for t in TASKS:
        cells = []
        for k in CONDITIONS:
            es = [e for e in eps if e["task"] == t and e["condition"] == k]
            cells.append(f"{sum(e['incomplete_replies'] for e in es)}/{sum(e['attempts'] for e in es)}"
                         f" · {sum(not e['wrote_code'] for e in es)}")
        rows.append([f"<code>{t}</code>"] + cells)
    return table(["task"] + [LABELS[k] for k in CONDITIONS], rows,
                 "Replies without a complete code block / all replies · episodes with no complete file (of 10).")


def codes(eps):
    rows = []
    for silent in (True, False):
        c = Counter((e["task"], e["code"], e["condition"]) for e in eps if e["violation"] and e["visible_pass"] == silent)
        for t, code in sorted({(t, code) for t, code, _ in c}, key=lambda x: (TASKS.index(x[0]), x[1])):
            rows.append([("silent" if silent else "fails visible"), f"<code>{t}</code>", html.escape(code)]
                        + [str(c[(t, code, k)]) for k in CONDITIONS])
    short = {"tests": "tests", "examples": "+ ex.", "more_examples": "+ more ex.", "invariant": "+ inv."}
    return table(["", "task", "code"] + [short[k] for k in CONDITIONS], rows,
                 "Every violating episode, by codebook code and condition (tests only, + examples, + more examples, + invariant). "
                 "Silent violations were also read; the rest are coded from fingerprints.", cls="data codes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true")
    args = ap.parse_args()
    eps = json.loads((SITE / "data" / "episodes.json").read_text())
    body = (SITE / "body.html").read_text()
    for marker, fn in [("primary", primary), ("truncation", truncation), ("codes", codes)]:
        body = body.replace(f"<!--TABLE:{marker}-->", fn(eps))
    assert "<!--" not in body.replace("<!-- ", ""), "unfilled placeholder"
    page = (SITE / "template.html").read_text().replace("<!--CONTENT-->", body)
    (SITE / "index.html").write_text(page)
    # Loaded with a script tag so the explorer also works when the page is opened from disk.
    (SITE / "data" / "episodes.js").write_text("window.TACIT_EPISODES = " + json.dumps(eps) + ";\n")
    (SITE / "figures").mkdir(exist_ok=True)
    for f in (ROOT / "figures").glob("*.svg"):
        shutil.copy(f, SITE / "figures" / f.name)
    print("wrote", SITE / "index.html")
    if args.pdf:
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        "--virtual-time-budget=15000", f"--print-to-pdf={SITE / 'tacit.pdf'}",
                        (SITE / "index.html").as_uri()], check=True, capture_output=True)
        print("wrote", SITE / "tacit.pdf")


if __name__ == "__main__":
    main()
