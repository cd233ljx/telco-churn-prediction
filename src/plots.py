"""Figures E1–E3 from saved development results; no data-loading or holdout API."""
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE = "#24648A", "#C66F42"
AUX = ["accuracy", "precision", "recall", "f1", "roc_auc"]
AUX_NAMES = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
STYLES = {"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
          "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
          "legend.fontsize": 9, "axes.spines.top": False, "axes.spines.right": False}


def _save(fig, path):
    fig.savefig(path, dpi=320, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _ap_and_aux(fold, summary, figs):
    models = ["Dummy", "LR", "KNN", "CART", "RF", "XGB" if "XGB" in fold.model.values else "GB"]
    labels = ["Dummy", "LR", "KNN", "CART", "RF", "XGBoost" if models[-1] == "XGB" else "GB (fallback)"]
    folds = fold.query("features == 'F0' and weight == 'W0'")
    sums = summary.query("features == 'F0' and weight == 'W0'").set_index(["model", "tuning"])
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 4.35), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("E1  |  Model comparison on development folds", fontsize=11, fontweight="bold")
    for ax, t, col, label in zip(axes, ["T0", "T1"], [BLUE, ORANGE], ["Fixed parameters", "Inner-CV tuning"]):
        for i, m in enumerate(models):
            if (m, t) not in sums.index:
                continue
            g = folds[(folds.model == m) & (folds.tuning == t)].sort_values("fold")
            row = sums.loc[(m, t)]
            ax.scatter(g.ap, i + np.linspace(-.17, .17, len(g)), s=15, color="#6E7A83", zorder=3)
            ax.errorbar(row.ap_mean, i, xerr=row.ap_std, fmt="D", color=col, ms=5, capsize=3, zorder=4)
        ax.set_title(label + " (" + t + ")")
        ax.set_yticks(range(len(models)), labels)
        ax.set_xlabel("Average precision")
        ax.grid(axis="x", alpha=.18)
    axes[0].invert_yaxis()
    fig.legend(handles=[Line2D([], [], color="#6E7A83", marker="o", ls="None", ms=4, label="Outer fold"),
                        Line2D([], [], color="0.25", marker="D", ls="-", ms=4, label="Mean ± 1 SD")],
               loc="outside lower center", ncol=2, frameon=False)
    _save(fig, figs / "e1_development_ap.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.15), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("scores", ["#F8FAFC", "#C6DEE8", "#39779B", "#12394F"])
    cmap.set_bad("#F4F4F4")
    fig.suptitle("E1  |  Mean development scores at the fixed operating point", fontsize=11, fontweight="bold")
    for ax, t in zip(axes, ["T0", "T1"]):
        frame = sums.xs(t, level="tuning").reindex(models)
        a = frame[[k + "_mean" for k in AUX]].to_numpy(dtype=float)
        im = ax.imshow(a, aspect="auto", cmap=cmap, norm=Normalize(0, 1))
        for i, j in np.ndindex(a.shape):
            v = a[i, j]
            ax.text(j, i, f"{v:.3f}" if np.isfinite(v) else "—", ha="center", va="center",
                    size=9, color="white" if v >= .63 else "#152A35")
        ax.set_title("Fixed parameters (T0)" if t == "T0" else "Inner-CV tuning (T1)")
        ax.set_xticks(range(len(AUX)), AUX_NAMES, rotation=25, ha="right")
        ax.set_yticks(range(len(models)), labels)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.colorbar(im, ax=axes.tolist(), shrink=.82, label="Mean score")
    _save(fig, figs / "e1_development_auxiliary.png")


def _paired(fold, figs, dev):
    models = ["LR", "RF"]
    e2 = fold.query("model in @models and tuning == 'T0' and weight == 'W0'")
    piv = e2.pivot(index=["model", "fold"], columns="features", values="ap").sort_index()
    if piv.shape != (10, 2) or piv.isna().any().any():
        raise ValueError("E2 requires matched F0/F1 AP across five folds for LR and RF")
    piv["delta_F1_minus_F0"] = piv["F1"] - piv["F0"]
    piv.to_csv(dev / "e2_paired_ap.csv", encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.9), sharey=True, layout="constrained")
    fig.suptitle("E2  |  Feature engineering on matched development folds", fontsize=11, fontweight="bold")
    for ax, m, col in zip(axes, models, [BLUE, ORANGE]):
        d = piv.loc[m, ["F0", "F1"]]
        ax.plot([0, 1], d.T, marker="o", color="#89959D", alpha=.65, lw=1.1, ms=3)
        ax.plot([0, 1], d.mean(), color=col, marker="D", lw=2.2, ms=5)
        ax.set_xticks([0, 1], ["F0", "F1"])
        ax.set_xlim(-.24, 1.24)
        ax.set_title(m)
        ax.grid(axis="y", alpha=.18)
    axes[0].set_ylabel("Average precision")
    fig.legend(handles=[Line2D([], [], color="#89959D", marker="o", ms=3, label="Same fold"),
                        Line2D([], [], color="0.25", marker="D", ms=4, label="Five-fold mean")],
               loc="outside lower center", ncol=2, frameon=False)
    _save(fig, figs / "e2_features_paired.png")

    e3 = fold.query("model in @models and features == 'F1'").copy()
    e3["group"] = e3.weight + "/" + e3.tuning
    g = ["W0/T0", "W1/T0", "W0/T1", "W1/T1"]
    wide = e3.pivot(index=["model", "fold"], columns="group", values="ap")[g].sort_index()
    if wide.shape != (10, 4) or wide.isna().any().any():
        raise ValueError("E3 requires matched AP across all four settings")
    diffs = []
    for a, b in combinations(g, 2):
        sub = wide[[a, b]].rename(columns={a:"from_ap", b:"to_ap"}).reset_index()
        sub["from_setting"], sub["to_setting"] = a, b
        sub["delta_ap"] = sub.to_ap - sub.from_ap
        diffs.append(sub)
    pd.concat(diffs, ignore_index=True).to_csv(dev / "e3_paired_ap.csv", index=False, encoding="utf-8-sig")
    interaction = (wide["W1/T1"] - wide["W0/T1"]) - (wide["W1/T0"] - wide["W0/T0"])
    interaction.rename("interaction_ap").to_csv(dev / "e3_interaction_ap.csv", encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.9), sharey=True, layout="constrained")
    fig.suptitle("E3  |  Class weighting and tuning on development folds (F1)", fontsize=11, fontweight="bold")
    for ax, m in zip(axes, models):
        d = wide.loc[m]
        for i, (w, col, mk) in enumerate([("W0", BLUE, "o"), ("W1", ORANGE, "s")]):
            vals = d[[w + "/T0", w + "/T1"]]
            x = np.array([0, 1]) + (-.04 if i == 0 else .04)
            ax.errorbar(x, vals.mean(), yerr=vals.std(ddof=1), color=col, marker=mk, ms=5,
                        lw=1.7, capsize=4, label=w + ("  Unweighted" if i == 0 else "  Balanced"))
        ax.set_xticks([0, 1], ["Fixed (T0)", "Tuned (T1)"])
        ax.set_xlim(-.22, 1.22)
        ax.set_title(m)
        ax.grid(axis="y", alpha=.18)
    axes[0].set_ylabel("Average precision (mean ± 1 SD)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=2, frameon=False)
    _save(fig, figs / "e3_weight_tuning.png")


def run():
    """Render reproducible 320-dpi PNGs and save fold-matched effect sizes."""
    dev = ROOT / "outputs" / "development"
    figs = ROOT / "outputs" / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    fold = pd.read_csv(dev / "fold_metrics.csv", encoding="utf-8-sig")
    summary = pd.read_csv(dev / "cv_summary.csv", encoding="utf-8-sig")
    if len(fold) != 95 or len(summary) != 19:
        raise ValueError("Plots require all 19 conditions and all 95 outer fits")
    with plt.rc_context(STYLES):
        _ap_and_aux(fold, summary, figs)
        _paired(fold, figs, dev)
