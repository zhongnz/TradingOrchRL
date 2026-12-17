"""Plot the three frozen operating points without inventing intermediate thresholds."""
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).parent
NAMES = ["Accept", "Withhold", "Random", "Rule", "Luna", "Gradient",
         "Evolution", "Grid", "Oracle", "Logistic"]


def plot():
    with (ROOT / "policy_results.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    maximum = max(float(r["selective_risk"] or 0) for r in rows)
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.6), sharey=True)
    fig.subplots_adjust(left=.075, bottom=.31, top=.76, right=.98, wspace=.12)
    fig.text(.04, .91, "Automatic release vs. error risk", fontsize=19, weight="bold", color="#112f46")
    fig.text(.04, .85, "30 drafts, 12 issuers  ·  Failures include 7 abstentions and 1 wrong number",
             fontsize=12, color="#41576a")
    for ax, tau in zip(axes, dict.fromkeys(r["tau"] for r in rows), strict=True):
        groups = defaultdict(list)
        omitted = []
        for r in rows:
            if r["tau"] != tau:
                continue
            if not r["selective_risk"]:
                omitted.append(r["policy"])
            else:
                groups[float(r["coverage"]), float(r["selective_risk"])].append(r["policy"])
        ax.set_title(f"τ = {float(tau):.2f}", fontweight="bold", color="#112f46")
        ax.set(xlim=(.38, 1.04), ylim=(-.09*max(.05, maximum), max(.05, maximum)*1.22),
               xlabel="Drafts released", xticks=[.4, .6, .8, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[:].set_visible(False)
        ax.grid(color="#dee6eb", linewidth=.8)
        ax.set_axisbelow(True)
        for (x, y), names in groups.items():
            color = "#a34706" if "P4" in names else "#00685e"
            ax.scatter(x, y, s=55, color=color, marker="D" if "P8" in names else "o")
            neighbor = any(0 < x-u < .09 and abs(y-v) < .02 for u, v in groups)
            right = not neighbor and x > .55
            ax.annotate(" ".join(names), (x, y), xytext=(-3 if right else 3, 8),
                        textcoords="offset points", ha="right" if right else "left",
                        weight="bold", fontsize=9, color=color)
        ax.text(.5, -.29, "No releases: " + ", ".join(omitted), transform=ax.transAxes,
                ha="center", color="#41576a", size=9)
    axes[0].set_ylabel("Failures among released drafts")
    for i, name in enumerate(NAMES):
        fig.text(.065 + (i % 5)*.19, .085 - .045*(i//5), f"P{i}   {name}",
                 size=10, color="#112f46")
    fig.savefig(ROOT / "risk_coverage.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot()
