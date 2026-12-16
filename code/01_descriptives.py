"""Table 3 and the respondent-level results of Section 4.1.

Outputs: outputs/table3_descriptives.csv, outputs/results_01_descriptives.json
"""
import json

import numpy as np
import pandas as pd

from common import GOVERNANCE, ITEMS, LABELS, CHALLENGES, OUT, boot_ci, load, save_table


def cronbach_alpha(x):
    x = np.asarray(x, float)
    k = x.shape[1]
    return k / (k - 1) * (1 - x.var(axis=0, ddof=1).sum() / x.sum(axis=1).var(ddof=1))


def main():
    df = load()
    rows = []
    for q in ITEMS:
        v = df[q]
        rows.append({"item": q, "indicator": LABELS[q], "mean": round(v.mean(), 2), "sd": round(v.std(ddof=1), 2),
                     "median": v.median(), "pct_4_5": round(100 * (v >= 4).mean(), 1)})
    t3 = pd.DataFrame(rows).sort_values("mean", ascending=False)
    save_table(t3, "table3_descriptives")

    high_value = df["Q10"] >= 4
    res = {
        "n": len(df),
        "value_4_5": int(high_value.sum()),
        "value_4_5_risk_1_2": int((high_value & (df["Q9"] <= 2)).sum()),
        "value_4_5_risk_3": int((high_value & (df["Q9"] == 3)).sum()),
        "value_4_5_risk_4_5": int((high_value & (df["Q9"] >= 4)).sum()),
        "value_5": int((df["Q10"] == 5).sum()),
        "value_5_risk_le3": int(((df["Q10"] == 5) & (df["Q9"] <= 3)).sum()),
        "mean_value": df["Q10"].mean(),
        "mean_value_ci": list(boot_ci(np.mean, df["Q10"])),
        "mean_governance": df["governance"].mean(),
        "mean_governance_ci": list(boot_ci(np.mean, df["governance"])),
        "mean_contrast": df["contrast"].mean(),
        "mean_contrast_ci": list(boot_ci(np.mean, df["contrast"])),
        "contrast_positive": int((df["contrast"] > 0).sum()),
        "contrast_zero": int((df["contrast"] == 0).sum()),
        "contrast_negative": int((df["contrast"] < 0).sum()),
        "cronbach_alpha_governance": cronbach_alpha(df[GOVERNANCE]),
        "challenges_pct": {name: round(100 * df[col].mean(), 1) for col, name in CHALLENGES.items()},
        # Section 3.2, sample characteristics
        "sector_pct": (100 * df["sector_group"].value_counts(normalize=True)).round(1).to_dict(),
        "involvement_counts": df["involvement"].value_counts().to_dict(),
        "high_medium_involvement_pct": round(100 * df["involvement"].isin(["high", "medium"]).mean(), 1),
    }
    (OUT / "results_01_descriptives.json").write_text(json.dumps(res, indent=2))
    print(t3.to_string(index=False))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
