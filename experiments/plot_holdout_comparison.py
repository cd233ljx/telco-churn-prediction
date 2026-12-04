"""Plot the pre-specified E1 conditions using saved holdout metrics only."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

from src.plots import STYLES, BLUE, ORANGE

ROOT = Path(__file__).resolve().parents[1]

def main():
    metrics = pd.read_csv(ROOT / "outputs/test/test_metrics.csv").set_index("id")
    figdir = ROOT / "outputs/figures"
    models = ["Dummy", "LR", "KNN", "CART", "RF", "XGB"]
    with plt.rc_context(STYLES):
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.05), sharey=True, layout="constrained")
        for ax, metric, title in zip(axes, ["ap", "roc_auc"], ["Average precision", "ROC-AUC"]):
            for i, model in enumerate(models):
                t0 = metrics.at[f"{model}_F0_W0_T0", metric]
                if model != "Dummy":
                    t1 = metrics.at[f"{model}_F0_W0_T1", metric]
                    ax.plot([t0, t1], [i-.1, i+.1], color=".72", lw=1)
                    ax.scatter(t1, i+.1, color=ORANGE, s=32, marker="s", zorder=3)
                ax.scatter(t0, i-.1, color=BLUE, s=38, zorder=3)
            ax.set(xlabel=title, xlim=(0.20, .90), xticks=[.2,.3,.4,.5,.6,.7,.8,.9])
            ax.set_yticks(range(len(models)), ["Dummy", "LR", "KNN", "CART", "RF", "XGBoost"])
            ax.grid(axis="x", alpha=.18)
        axes[0].invert_yaxis()
        fig.suptitle("Independent test performance  ·  F0, unweighted", fontsize=11, fontweight="bold")
        fig.legend(handles=[Line2D([], [], marker=m, linestyle="", color=c, label=l)
                            for m,c,l in [("o",BLUE,"T0   Fixed"),("s",ORANGE,"T1   Tuned on development")]],
                   loc="outside lower center", ncol=2, frameon=False)
        for ext in ["png","svg"]:
            fig.savefig(figdir/f"test_model_comparison.{ext}", dpi=320, bbox_inches="tight", facecolor="white")
        plt.close(fig)

if __name__ == "__main__":
    main()
