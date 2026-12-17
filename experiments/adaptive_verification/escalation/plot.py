"""Plot the three frozen operating points without inventing intermediate thresholds."""
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).parent
LABELS = {"P5": "RL", "P6": "Evolution", "P4": "Risk-aware LLM",
          "P0": "Always Accept", "P1": "Always Escalate", "P8": "Oracle"}


def plot(output=ROOT / "risk_coverage.png"):
    with (ROOT / "policy_results.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["policy"] in LABELS]
    maximum = max(float(r["selective_risk"] or 0) for r in rows)
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.1), sharey=True)
    fig.subplots_adjust(left=.075, bottom=.24, top=.74, right=.98, wspace=.12)
    fig.text(.04, .92, "How often did released drafts fail?", fontsize=19, weight="bold", color="#112f46")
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
        primary = " · primary" if tau == "0.2" else ""
        ax.set_title(f"τ = {float(tau):.2f}{primary}", fontweight="bold", color="#112f46")
        ax.set(xlim=(.38, 1.04), ylim=(-.09*max(.05, maximum), max(.05, maximum)*1.22),
               xlabel="Drafts released", xticks=[.4, .6, .8, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[:].set_visible(False)
        ax.grid(color="#dee6eb", linewidth=.8)
        ax.set_axisbelow(True)
        for (x, y), names in groups.items():
            if "P4" in names:
                color, marker = "#a34706", "s"
            elif "P5" in names or "P6" in names:
                color, marker = "#00685e", "o"
            else:
                color, marker = "#526477", "D"
            ax.scatter(x, y, s=55, color=color, marker=marker)
            right = "P8" not in names
            label = " + ".join(LABELS[p] for p in names)
            ax.annotate(label, (x, y), xytext=(-3 if right else 3, 8),
                        textcoords="offset points", ha="right" if right else "left",
                        weight="bold", fontsize=9, color=color)
        if omitted != ["P1"]:
            raise ValueError("Expected only Always Escalate to have zero coverage")
    axes[0].set_ylabel("Failures among released drafts")
    fig.text(.04, .04, "RL and evolution coincide at all three settings. Always Escalate releases no drafts, so its failure rate is undefined.",
             size=11, color="#41576a")
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot()
