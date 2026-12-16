"""Figure 6 (Pearson correlation matrix) and the correlation results of Section 4.2.

Outputs: outputs/figure6_correlations.pdf/.png, outputs/correlations_pearson.csv,
outputs/correlations_spearman.csv, outputs/results_02_correlations.json
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.stats import spearmanr

from common import GOVERNANCE, LABELS, OUT, boot_ci, load

ORDER = GOVERNANCE + ["Q4", "Q7", "Q11", "Q10"]  # governance practices, alignment and overall, value


def rho(a, b):
    return spearmanr(a, b).correlation


def main():
    df = load()
    pear = df[ORDER].corr(method="pearson")
    spear = df[ORDER].corr(method="spearman")
    pear.rename(index=LABELS, columns=LABELS).round(2).to_csv(OUT / "correlations_pearson.csv")
    spear.rename(index=LABELS, columns=LABELS).round(2).to_csv(OUT / "correlations_spearman.csv")

    below_max = df["Q10"] < 5
    r_bm = spearmanr(df.loc[below_max, "Q10"], df.loc[below_max, "governance"])
    res = {
        "pearson_value": {LABELS[q]: round(pear.loc["Q10", q], 2) for q in ORDER if q != "Q10"},
        "pearson_alignment_vs_governance_range": [round(pear.loc["Q4", GOVERNANCE].min(), 2),
                                                  round(pear.loc["Q4", GOVERNANCE].max(), 2)],
        "spearman_value": {LABELS[q]: round(spear.loc["Q10", q], 2) for q in ORDER if q != "Q10"},
        "spearman_value_governance": rho(df["Q10"], df["governance"]),
        "spearman_value_governance_ci": list(boot_ci(rho, df["Q10"], df["governance"])),
        "below_max_n": int(below_max.sum()),
        "below_max_rho": r_bm.correlation,
        "below_max_p": r_bm.pvalue,
    }
    (OUT / "results_02_correlations.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    labels = [LABELS[q] for q in ORDER]
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(pear.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(ORDER)), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(ORDER)), labels, fontsize=8)
    for i in range(len(ORDER)):
        for j in range(len(ORDER)):
            v = pear.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.6 else "black")
    for pos in (len(GOVERNANCE) - 0.5, len(ORDER) - 1.5):
        ax.axhline(pos, color="black", lw=1)
        ax.axvline(pos, color="black", lw=1)
    k = len(ORDER) - 1
    ax.add_patch(Rectangle((-0.5, k - 0.5), len(ORDER), 1, fill=False, ec="black", lw=2))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    fig.tight_layout()
    fig.savefig(OUT / "figure6_correlations.pdf", bbox_inches="tight")
    fig.savefig(OUT / "figure6_correlations.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
