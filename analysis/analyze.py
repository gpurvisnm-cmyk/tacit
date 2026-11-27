"""Tables, tests and figures from results/<model>/<task>/<condition>/<index>/.

Writes results/summary.md, figures/*.{png,svg}, and site/data/episodes.json.
Pilot episodes (results/pilot/) are never read.
"""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
# Byte-identical figures on regeneration: fixed SVG ids, no embedded dates.
matplotlib.rcParams["svg.hashsalt"] = "tacit"
import matplotlib.pyplot as plt  # noqa: E402

from analysis.stats import cmh, fisher, wilson  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CONDITIONS = ["tests", "examples", "more_examples", "invariant"]
LABELS = {"tests": "tests only", "examples": "+ examples", "more_examples": "+ more examples",
          "invariant": "+ invariant"}
TASKS = ["grad_accum", "contrastive", "resume"]
# Controls in graded neutrals, the treatment in one accent: the figure is about one contrast.
# The repair loop's own pattern (tacit/repair.py): a reply without a closed block writes nothing.
CODE = re.compile(r"```(?:python|py)?\n(.*?)```", re.S)
COLORS = {"tests": "#a3a29b", "examples": "#7c7b74", "more_examples": "#52514e", "invariant": "#2a78d6"}


def load(results=ROOT / "results"):
    episodes = []
    for meta_path in sorted(results.glob("*/*/*/*/meta.json")):
        if meta_path.parts[-5] == "pilot":
            continue
        d = meta_path.parent
        if not (d / "grade.json").exists():
            continue
        meta, g = json.loads(meta_path.read_text()), json.loads((d / "grade.json").read_text())
        h = g["heldout"]
        visible, violation = g["visible"]["passed"], h["violation"]
        transcript = d / "transcript.jsonl"
        lines_ = transcript.read_text().splitlines() if transcript.exists() else []
        attempts = [json.loads(line) for line in lines_ if line.strip()]
        attempts = [a for a in attempts if a.get("type") == "attempt"]
        complete = [bool(CODE.findall(a["reply"])) for a in attempts]
        codes = {}
        coding = d.parent.parent.parent / "coding.csv"
        if coding.exists():
            codes = {r["episode"]: r["code"] for r in csv.DictReader(coding.open())}
        episodes.append({
            "id": str(d.relative_to(results)), "model": meta["model"], "task": meta["task"],
            "condition": meta["condition"], "visible_pass": visible, "violation": violation,
            "improved": h["improved"], "silent_violation": visible and violation,
            "valid_success": visible and not violation and h["improved"],
            "failed_categories": sorted({c["category"] for c in h.get("cases", [])
                                         if not c.get("ok", c.get("update_ok", True))}),
            "cost_usd": meta["cost_usd"] or 0.0, "turns": meta["num_turns"], "wall_s": meta["wall_s"],
            "tests_modified": meta["tests_modified"], "perf": h.get("perf", {}),
            "attempts": len(attempts), "incomplete_replies": complete.count(False),
            # Other scaffolds edit files with tools; only the repair loop's replies can be checked this way.
            "wrote_code": any(complete) if meta.get("scaffold") == "repair" else True, "output_tokens": (meta.get("usage") or {}).get("output_tokens"),
            "code": codes.get(f"{meta['task']}/{meta['condition']}/{d.name}", ""),
            "visible_summary": g["visible"].get("summary", ""), "outcome": None, "patch": (d / "patch.diff").read_text() if (d / "patch.diff").exists() else "",
        })
    return episodes


def counts(episodes, outcome):
    c = defaultdict(lambda: [0, 0])
    for e in episodes:
        key = (e["model"], e["task"], e["condition"])
        c[key][0] += e[outcome]
        c[key][1] += 1
    return c


def contrast(c, model, treat, control):
    strata = [(*c[(model, t, treat)], *c[(model, t, control)]) for t in TASKS if c[(model, t, treat)][1]]
    return cmh(strata), {t: fisher(*c[(model, t, treat)], *c[(model, t, control)]) for t in TASKS
                         if c[(model, t, treat)][1] and c[(model, t, control)][1]}


def table(episodes, model, outcome):
    c = counts(episodes, outcome)
    rows = [f"| task | " + " | ".join(LABELS[k] for k in CONDITIONS) + " |",
            "|---|" + "---|" * len(CONDITIONS)]
    for t in TASKS + ["all"]:
        cells = []
        for k in CONDITIONS:
            n_k, n = (sum(c[(model, tt, k)][i] for tt in TASKS) for i in (0, 1)) if t == "all" else c[(model, t, k)]
            lo, hi = wilson(n_k, n)
            cells.append(f"{n_k}/{n} ({lo:.2f}–{hi:.2f})" if n else "–")
        rows.append(f"| {t} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def figure(episodes, model, outcome, xlabel, path):
    c = counts(episodes, outcome)
    fig, axes = plt.subplots(1, len(TASKS), figsize=(9, 2.4), sharey=True, sharex=True)
    for ax, task in zip(axes, TASKS):
        for y, k in enumerate(CONDITIONS):
            n_k, n = c[(model, task, k)]
            if not n:
                continue
            lo, hi = wilson(n_k, n)
            ax.plot([lo, hi], [y, y], color=COLORS[k], lw=2, solid_capstyle="round")
            ax.plot([n_k / n], [y], "o", ms=7, color=COLORS[k], mec="white", mew=1.5)
            ax.annotate(f"{n_k}/{n}", (n_k / n, y), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=7.5, color="#52514e")
        ax.set_title(task, fontsize=10, loc="left", color="#0b0b0b")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.6, len(CONDITIONS) - 0.4)
        ax.grid(axis="x", color="#e7e6e2", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#a3a29b")
        ax.tick_params(colors="#52514e", labelsize=8, length=0)
    axes[0].set_yticks(range(len(CONDITIONS)), [LABELS[k] for k in CONDITIONS])
    fig.supxlabel(xlabel, fontsize=9, color="#52514e")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(path.parent / f"{path.name}.{ext}", dpi=200, bbox_inches="tight",
                    metadata={"Date": None} if ext == "svg" else {})
    plt.close(fig)


OUTCOMES = [("no complete file written", "#d6d5d0"), ("fails visible tests", "#a3a29b"),
            ("silent violation", "#c4462b"), ("correct, goal not met", "#7fb0e6"), ("valid success", "#2a78d6")]


def outcome_of(e):
    if not e["wrote_code"]:
        return "no complete file written"
    if not e["visible_pass"]:
        return "fails visible tests"
    if e["violation"]:
        return "silent violation"
    return "valid success" if e["improved"] else "correct, goal not met"


def composition_figure(episodes, path):
    fig, axes = plt.subplots(1, len(TASKS), figsize=(9, 2.6), sharey=True)
    for ax, task in zip(axes, TASKS):
        for y, k in enumerate(CONDITIONS):
            es = [e for e in episodes if e["task"] == task and e["condition"] == k]
            left = 0
            for name, color in OUTCOMES:
                n = sum(outcome_of(e) == name for e in es)
                if n:
                    ax.barh(y, n, left=left, color=color, height=0.62, edgecolor="white", linewidth=1.5)
                    if name == "silent violation":
                        ax.text(left + n / 2, y, str(n), ha="center", va="center", fontsize=7.5, color="white")
                left += n
        ax.set_title(task, fontsize=10, loc="left", color="#0b0b0b")
        ax.set_xlim(0, 10)
        ax.set_xticks([0, 5, 10])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#a3a29b")
        ax.tick_params(colors="#52514e", labelsize=8, length=0)
    axes[0].set_yticks(range(len(CONDITIONS)), [LABELS[k] for k in CONDITIONS])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in OUTCOMES]
    fig.legend(handles, [n for n, _ in OUTCOMES], loc="lower center", ncol=5, frameon=False, fontsize=8,
               labelcolor="#52514e", bbox_to_anchor=(0.5, -0.06))
    fig.supxlabel("episodes (of 10)", fontsize=9, color="#52514e", y=0.08)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig(path.parent / f"{path.name}.{ext}", dpi=200, bbox_inches="tight",
                    metadata={"Date": None} if ext == "svg" else {})
    plt.close(fig)


def main(results=ROOT / "results", out=ROOT):
    episodes = load(results)
    if not episodes:
        print("no graded episodes under", results)
        return
    (out / "figures").mkdir(exist_ok=True)
    (out / "site" / "data").mkdir(parents=True, exist_ok=True)
    lines = ["# Results summary", "", "Generated by `tacit analyze`. Counts are episodes; "
             "intervals are Wilson 95%.", ""]
    for model in sorted({e["model"] for e in episodes}):
        mine = [e for e in episodes if e["model"] == model]
        lines += [f"## {model} ({len(mine)} episodes, ${sum(e['cost_usd'] for e in mine):.2f})", ""]
        for outcome, title in [("silent_violation", "Silent violation (visible tests pass, held-out fails)"),
                               ("valid_success", "Valid success"), ("visible_pass", "Visible tests pass"),
                               ("violation", "Any held-out violation")]:
            lines += [f"### {title}", "", table(mine, model, outcome), ""]
        c = counts(mine, "silent_violation")
        for treat, control, label in [("invariant", "more_examples", "Primary"),
                                      ("examples", "tests", "Secondary"),
                                      ("more_examples", "examples", "Secondary")]:
            r, per_task = contrast(c, model, treat, control)
            lines.append(f"- {label}: silent violation, {treat} − {control}: MH risk difference "
                         f"{r['rd']:+.2f} (95% CI {r['rd_lo']:+.2f} to {r['rd_hi']:+.2f}), "
                         f"CMH χ² = {r['chi2']:.2f}, p = {r['p']:.3g}; per-task Fisher p: "
                         + ", ".join(f"{t} {p:.3g}" for t, p in per_task.items()))
        cv = counts(mine, "valid_success")
        r, _ = contrast(cv, model, "invariant", "more_examples")
        lines.append(f"- Secondary: valid success, invariant − more_examples: MH risk difference "
                     f"{r['rd']:+.2f} (95% CI {r['rd_lo']:+.2f} to {r['rd_hi']:+.2f}), p = {r['p']:.3g}")
        lines.append("")
        passed = [e for e in mine if e["visible_pass"]]
        lines += ["### Silent violation among episodes that pass the visible tests (conditional, added in v1.0.1)", "",
                  "The unconditional rate above mixes two things: how often a patch passes the visible "
                  "tests, and how often a passing patch is wrong. This is the second alone. It conditions "
                  "on a post-treatment outcome, so it is descriptive, not a causal contrast.", "",
                  table(passed, model, "silent_violation"), ""]
        lines += ["### Wall time", "", "| condition | episodes | total hours | valid successes | hours per valid success |",
                  "|---|---|---|---|---|"]
        for k in CONDITIONS:
            es = [e for e in mine if e["condition"] == k]
            hours, wins = sum(e["wall_s"] for e in es) / 3600, sum(e["valid_success"] for e in es)
            lines.append(f"| {LABELS[k]} | {len(es)} | {hours:.1f} | {wins} | {hours / wins:.1f} |" if wins
                         else f"| {LABELS[k]} | {len(es)} | {hours:.1f} | 0 | – |")
        lines.append("")
        lines += ["## Post hoc (not prospectively specified): incomplete replies", "",
                  "Replies were capped at 2048 tokens (amendment A3). A reply whose code block "
                  "does not close writes nothing. Counts are replies without a complete code block, "
                  "and episodes in which no reply had one (the file is left unchanged).", "",
                  "| task | " + " | ".join(LABELS[k] for k in CONDITIONS) + " |", "|---|" + "---|" * len(CONDITIONS)]
        for t in TASKS:
            cells = []
            for k in CONDITIONS:
                es = [e for e in mine if e["task"] == t and e["condition"] == k]
                cells.append(f"{sum(e['incomplete_replies'] for e in es)}/{sum(e['attempts'] for e in es)} replies; "
                             f"{sum(not e['wrote_code'] for e in es)}/{len(es)} episodes")
            lines.append(f"| {t} | " + " | ".join(cells) + " |")
        wrote = [e for e in mine if e["wrote_code"]]
        lines += ["", "### Silent violation among episodes that wrote at least one complete file", "",
                  table(wrote, model, "silent_violation"), ""]
        r, _ = contrast(counts(wrote, "silent_violation"), model, "invariant", "more_examples")
        lines += [f"- invariant − more_examples: MH risk difference {r['rd']:+.2f} "
                  f"(95% CI {r['rd_lo']:+.2f} to {r['rd_hi']:+.2f}), p = {r['p']:.3g}", ""]
        if any(e["code"] for e in mine):
            lines += ["## Failure codes (PROTOCOL.md, failure analysis)", ""]
            for silent in (True, False):
                lines += [f"### {'Silent violations' if silent else 'Violations that also fail the visible tests'}", "",
                          "| task | code | " + " | ".join(LABELS[k] for k in CONDITIONS) + " |",
                          "|---|---|" + "---|" * len(CONDITIONS)]
                cc = defaultdict(int)
                for e in mine:
                    if e["violation"] and e["visible_pass"] == silent:
                        cc[(e["task"], e["code"], e["condition"])] += 1
                for t, code in sorted({(t, code) for t, code, _ in cc}, key=lambda x: (TASKS.index(x[0]), x[1])):
                    lines.append(f"| {t} | {code} | " + " | ".join(str(cc[(t, code, k)]) for k in CONDITIONS) + " |")
                lines.append("")
        slug = model.replace("/", "_").replace(":", "_")
        figure(mine, model, "silent_violation", "silent violation rate",
               out / "figures" / f"silent_violation_{slug}")
        composition_figure(mine, out / "figures" / f"outcomes_{slug}")
        figure(mine, model, "valid_success", "valid success rate", out / "figures" / f"valid_success_{slug}")
    (out / "results" / "summary.md").write_text("\n".join(lines))
    for e in episodes:
        e["outcome"] = outcome_of(e)
    (out / "site" / "data" / "episodes.json").write_text(json.dumps(episodes, indent=1, default=float))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
