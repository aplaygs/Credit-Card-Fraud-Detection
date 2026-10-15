from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import precision_recall_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_results(folder: Path, y: np.ndarray, scores: dict, metrics: dict, shap: dict) -> None:
    ink, blue, teal = "#122943", "#526BBB", "#008477"
    with plt.rc_context(
        {
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#BAC6CF",
            "xtick.color": ink,
            "ytick.color": ink,
            "font.size": 11,
            "axes.titleweight": "bold",
            "axes.titlepad": 14,
        }
    ):
        fig, (pr, bar) = plt.subplots(
            1, 2, figsize=(12, 4.7), layout="constrained", gridspec_kw={"wspace": 0.07}
        )
        for (name, values), color in zip(scores.items(), [blue, teal], strict=True):
            row = metrics[name]
            if row["ap"] is None:
                continue
            p, r, _ = precision_recall_curve(y, values)
            pr.step(r, p, where="post", label=f"{name}    AP {row['ap']:.3f}", lw=2, color=color)
            if row["recall"] is None:
                continue
            pr.scatter(
                row["recall"], row["precision"], s=95, color=color, edgecolor="white", zorder=4
            )
        pr.set(xlim=(0, 1.02), ylim=(0, 1.05), xlabel="Recall", ylabel="Precision")
        pr.set_title(f"Test   /   markers at K = {row['k']}", loc="left")
        if pr.lines:
            pr.legend(loc="lower left", frameon=False, fontsize=10)
        else:
            pr.text(0.5, 0.5, "No positive labels", ha="center")
        pr.grid(color="#EBEFF3")
        pr.set_axisbelow(True)
        names = sorted(shap, key=shap.__getitem__)[-8:]
        bars = bar.barh(names, [shap[k] for k in names], color=teal, height=0.65)
        bar.bar_label(bars, fmt="%.3f", padding=5, fontsize=10)
        bar.margins(x=0.22)
        bar.set_xlabel("Mean |SHAP| on training sample (log-odds)")
        bar.set_title("CatBoost   /   strongest features", loc="left")
        fig.savefig(folder / "performance.png", dpi=150)
        plt.close(fig)
