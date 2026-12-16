"""Table 4 and the involvement results of Section 4.3.

Outputs: outputs/table4_involvement.csv, outputs/results_03_involvement.json
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, spearmanr, pearsonr, rankdata

from common import CHALLENGES, OUT, boot_ci, load, save_table

GROUPS = ["high", "medium", "low_or_none"]
MEASURES = {"Q10": "Perceived value", "Q4": "Strategic alignment", "governance": "Governance score",
            "contrast": "Value minus governance"}


def partial_spearman(x, y, z):
    """Spearman correlation of x and y controlling for z (Pearson on rank residuals)."""
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    A = np.column_stack([np.ones_like(rz), rz])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return pearsonr(ex, ey)[0]


def main():
    df = load()
    rows = []
    for g in GROUPS:
        sub = df[df["involvement_group"] == g]
        row = {"involvement": g, "n": len(sub)}
        for m, name in MEASURES.items():
            row[f"{name} mean"] = round(sub[m].mean(), 2)
            row[f"{name} sd"] = round(sub[m].std(ddof=1), 2)
        rows.append(row)
    for stat in ("H", "p"):
        row = {"involvement": stat, "n": None}
        for m, name in MEASURES.items():
            H, p = kruskal(*[df.loc[df["involvement_group"] == g, m] for g in GROUPS])
            row[f"{name} mean"] = round(H, 2) if stat == "H" else ("<0.001" if p < 0.001 else round(p, 3))
            row[f"{name} sd"] = None
        rows.append(row)
    t4 = save_table(pd.DataFrame(rows), "table4_involvement")

    hi = df[df["involvement"] == "high"]
    me = df[df["involvement"] == "medium"]
    diff = lambda a, b: np.mean(a) - np.mean(b)

    def boot_diff(col):
        rng = np.random.default_rng(42)
        a, b = hi[col].to_numpy(), me[col].to_numpy()
        vals = [diff(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(5000)]
        return list(np.percentile(vals, [2.5, 97.5]))

    hm = df[df["involvement"].isin(["high", "medium"])]
    lvl = df["involvement_level"]
    res = {
        "governance_diff_high_minus_medium": diff(hi["governance"], me["governance"]),
        "governance_diff_ci": boot_diff("governance"),
        "contrast_diff_high_minus_medium": diff(hi["contrast"], me["contrast"]),
        "contrast_diff_ci": boot_diff("contrast"),
        "mannwhitney_contrast_p": mannwhitneyu(hi["contrast"], me["contrast"]).pvalue,
        "pct_value_gt_gov_high": round(100 * (hi["contrast"] > 0).mean(), 1),
        "pct_value_gt_gov_medium": round(100 * (me["contrast"] > 0).mean(), 1),
        "rho_involvement_value": spearmanr(lvl, df["Q10"]).correlation,
        "rho_involvement_value_ci": list(boot_ci(lambda a, b: spearmanr(a, b).correlation, lvl, df["Q10"])),
        "rho_involvement_alignment": spearmanr(lvl, df["Q4"]).correlation,
        "rho_involvement_governance": spearmanr(lvl, df["governance"]).correlation,
        "rho_involvement_governance_ci": list(boot_ci(lambda a, b: spearmanr(a, b).correlation, lvl, df["governance"])),
        "rho_value_governance_medium_high": spearmanr(hm["Q10"], hm["governance"]).correlation,
        "rho_value_governance_medium_high_p": spearmanr(hm["Q10"], hm["governance"]).pvalue,
        "partial_rho_value_governance_given_involvement": partial_spearman(df["Q10"], df["governance"], lvl),
        "partial_rho_ci": list(boot_ci(partial_spearman, df["Q10"], df["governance"], lvl)),
        "challenges_pct_by_involvement": {
            name: {g: round(100 * df.loc[df["involvement_group"] == g, col].mean()) for g in GROUPS}
            for col, name in CHALLENGES.items()},
    }
    (OUT / "results_03_involvement.json").write_text(json.dumps(res, indent=2))
    print(t4.to_string(index=False))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
