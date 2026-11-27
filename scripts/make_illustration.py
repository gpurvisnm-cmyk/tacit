"""Illustration for the report: per-token loss weight under L and L_mean.

    python scripts/make_illustration.py

Writes site/figures/token_weights.{svg,png}. Analytic, not experimental data:
with labelled-token counts n_k, L weights every token 1/sum(n), while L_mean
(the mean of per-micro-batch means) weights a token in micro-batch k by 1/(K n_k).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "tacit"
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "site" / "figures" / "token_weights"
NEUTRAL, ACCENT, INK, MUTED = "#a3a29b", "#2a78d6", "#1a1a19", "#7c7b74"


def weights(counts):
    total, k = sum(counts), len(counts)
    return [1 / total for _ in counts], [1 / (k * n) for n in counts]


def main():
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK})
    cases = [("Equal counts: 8 and 8 labelled tokens", (8, 8)),
             ("Unequal counts: 12 and 4 labelled tokens", (12, 4))]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
    w = 0.36
    for ax, (title, counts) in zip(axes, cases):
        true, mean = weights(counts)
        xs = range(len(counts))
        ax.bar([x - w / 2 - 0.01 for x in xs], true, w, color=NEUTRAL, label=r"$L$ (objective)")
        ax.bar([x + w / 2 + 0.01 for x in xs], mean, w, color=ACCENT, label=r"$L_{\mathrm{mean}}$ (model's patches)")
        for x, (a, b) in enumerate(zip(true, mean)):
            ax.text(x - w / 2 - 0.01, a + 0.003, f"1/{round(1 / a)}", ha="center", fontsize=8, color=INK)
            ax.text(x + w / 2 + 0.01, b + 0.003, f"1/{round(1 / b)}", ha="center", fontsize=8, color=INK)
        ax.set_xticks(list(xs), [f"micro-batch {i + 1}\n($n_{i + 1}$ = {n})" for i, n in enumerate(counts)])
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.set_ylim(0, 0.145)
        ax.grid(axis="y", color="#e2e1dc", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("weight per token")
    for ax in axes:
        ax.set_ylim(0, 0.17)
    axes[0].text(0.5, 0.095, "identical: the visible tests\ncannot tell them apart", ha="center", fontsize=8, color=MUTED)
    axes[1].text(1.0, 0.142, "3× the weight of micro-batch 1", ha="center", fontsize=8, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(OUT.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight", metadata={"Date": None} if ext == "svg" else {})
    print("wrote", OUT)


if __name__ == "__main__":
    main()
