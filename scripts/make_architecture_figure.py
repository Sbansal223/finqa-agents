"""Fig 1: the FinTeam architecture (PROJECT_PLAN §2). Writes report/figures/fig1_architecture.png.

    python scripts/make_architecture_figure.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "report" / "figures" / "fig1_architecture.png"
BLUE, LIGHT, ORANGE, GREY, GREEN = "#1f4e9e", "#dce8f7", "#c55a11", "#f2f2f2", "#2e7d32"


def box(ax, x, y, w, h, title, sub, face, edge, shape="round,pad=0.02,rounding_size=0.08"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=shape, fc=face, ec=edge, lw=1.6))
    ax.text(x, y + (0.1 if sub else 0), title, ha="center", va="center", fontsize=11, fontweight="bold", color="#1a1a1a")
    if sub:
        ax.text(x, y - 0.17, sub, ha="center", va="center", fontsize=8.5, color="#404040")


def arrow(ax, p, q, label="", color="#404040", rad=0.0, dy=0.12, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=14, color=color, lw=1.4,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls, shrinkA=2, shrinkB=2))
    if label:
        mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        ax.text(mx, my + dy, label, ha="center", va="center", fontsize=8.5, color=color)


def main():
    fig, ax = plt.subplots(figsize=(13.5, 5.2))
    ax.set_xlim(0, 14.3)
    ax.set_ylim(0, 5.3)
    ax.axis("off")

    y = 2.5
    box(ax, 1.05, y, 1.9, 1.0, "Question +", "earnings report\n(text + table)", GREY, "#7f7f7f")
    box(ax, 4.0, y, 2.2, 1.0, "Data Extractor", "finds numbers + sources", LIGHT, BLUE)
    box(ax, 7.25, y, 2.0, 1.0, "Quant", "writes Python", LIGHT, BLUE)
    box(ax, 7.25, 0.75, 2.1, 0.75, "Python sandbox", "separate process, 10 s", GREY, "#7f7f7f")
    box(ax, 10.4, y, 2.2, 1.0, "Auditor", "checks facts + formula", "#fbe5d6", ORANGE)
    box(ax, 13.25, y, 1.8, 0.8, "Final answer", "", "#e2f0d9", GREEN)

    arrow(ax, (2.0, y), (2.9, y))
    arrow(ax, (5.1, y), (6.25, y), "facts (JSON)", dy=0.22)
    arrow(ax, (8.25, y), (9.3, y), "facts, code,\nresult", dy=-0.3)
    arrow(ax, (11.5, y), (12.35, y), "APPROVE", color=GREEN, dy=0.22)
    arrow(ax, (6.95, y - 0.5), (6.95, 1.13))
    arrow(ax, (7.55, 1.13), (7.55, y - 0.5))
    ax.text(6.85, 1.8, "code", ha="right", va="center", fontsize=8.5, color="#404040")
    ax.text(7.65, 1.8, "result or error\n(1 retry on error)", ha="left", va="center", fontsize=8.5, color="#404040")
    # REVISE loops: the big one (to the Extractor) arcs over the small one (to the Quant)
    arrow(ax, (11.2, y + 0.5), (4.0, y + 0.5), color=ORANGE, rad=0.5)
    ax.text(7.6, y + 0.5 + 0.5 * 7.2 / 2 + 0.17, "REVISE: wrong fact → Extractor redoes it (with the Auditor's issues)",
            ha="center", va="center", fontsize=8.5, color=ORANGE)
    arrow(ax, (9.7, y + 0.5), (7.6, y + 0.5), color=ORANGE, rad=0.6)
    ax.text(8.65, y + 0.5 + 0.6 * 2.1 / 2 + 0.2, "REVISE: wrong formula\n→ Quant redoes it",
            ha="center", va="center", fontsize=8.5, color=ORANGE)
    ax.text(7.15, 0.08, "Orchestrator (plain Python) passes structured JSON between agents · up to 2 revision rounds · "
            "every call through call_llm (Qwen 2.5 7B, local)", ha="center", va="center", fontsize=8.5, color="#595959",
            style="italic")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
