"""Tables, tests and figures from results/<model>/<task>/<condition>/<index>/.

Writes results/summary.md, figures/*.{png,svg}, and site/data/episodes.json.
Pilot episodes (results/pilot/) are never read.
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analysis.stats import cmh, fisher, wilson  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CONDITIONS = ["tests", "examples", "more_examples", "invariant"]
LABELS = {"tests": "tests only", "examples": "+ examples", "more_examples": "+ more examples",
          "invariant": "+ invariant"}
TASKS = ["grad_accum", "contrastive", "resume"]
# Controls in graded neutrals, the treatment in one accent: the figure is about one contrast.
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
        episodes.append({
            "id": str(d.relative_to(results)), "model": meta["model"], "task": meta["task"],
            "condition": meta["condition"], "visible_pass": visible, "violation": violation,
            "improved": h["improved"], "silent_violation": visible and violation,
            "valid_success": visible and not violation and h["improved"],
            "failed_categories": sorted({c["category"] for c in h.get("cases", [])
                                         if not c.get("ok", c.get("update_ok", True))}),
            "cost_usd": meta["cost_usd"] or 0.0, "turns": meta["num_turns"], "wall_s": meta["wall_s"],
            "tests_modified": meta["tests_modified"], "perf": h.get("perf", {}),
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
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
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
        lines.append("")
        slug = model.replace("/", "_")
        figure(mine, model, "silent_violation", "silent violation rate",
               out / "figures" / f"silent_violation_{slug}")
        figure(mine, model, "valid_success", "valid success rate", out / "figures" / f"valid_success_{slug}")
    (out / "results" / "summary.md").write_text("\n".join(lines))
    (out / "site" / "data" / "episodes.json").write_text(json.dumps(episodes, indent=1, default=float))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
