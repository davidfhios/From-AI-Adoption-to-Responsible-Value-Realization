"""Compare the reproduced results with the values reported in the manuscript.

Run after the analysis scripts. Writes outputs/manuscript_check.md and exits with status 1 if a
point estimate does not match. Bootstrap confidence intervals depend on the random draws and are
checked with a tolerance of 0.05.
"""
import json
import sys

import pandas as pd

from common import OUT

r1 = json.loads((OUT / "results_01_descriptives.json").read_text())
r2 = json.loads((OUT / "results_02_correlations.json").read_text())
r3 = json.loads((OUT / "results_03_involvement.json").read_text())
r4 = json.loads((OUT / "results_04_profiles.json").read_text())
r5 = json.loads((OUT / "results_05_validation_ml.json").read_text())
t5 = pd.read_csv(OUT / "table5_profiles.csv").set_index("clustering_inputs")
t7 = pd.read_csv(OUT / "table7_profile_composition.csv").set_index("characteristic")

# (description, manuscript value, reproduced value, decimals or tolerance)
CHECKS = [
    ("Sample: finance / technology / services / industry / automotive (%)", "30.3/22.4/21.1/11.8/6.6",
     "/".join(f"{r1['sector_pct'][s]:.1f}" for s in ["finance", "technology", "services", "industry", "automotive"]), None),
    ("Sample: high / medium / low / no involvement", "39/29/5/3",
     "/".join(str(r1["involvement_counts"][k]) for k in ["high", "medium", "low", "none"]), None),
    ("Sample: high or medium involvement (%)", 89.5, r1["high_medium_involvement_pct"], 1),
    ("Challenges: data management / governance / culture / ethics / leadership (%)", "75.0/53.9/46.1/42.1/27.6",
     "/".join(f"{r1['challenges_pct'][c]:.1f}" for c in
              ["Data management", "Governance", "Organizational culture", "Ethics", "Leadership"]), None),
    ("Mean perceived value (Q10)", 4.09, r1["mean_value"], 2),
    ("Mean seven-item governance score", 2.91, r1["mean_governance"], 2),
    ("Mean value-governance contrast", 1.18, r1["mean_contrast"], 2),
    ("Respondents with value > governance", 58, r1["contrast_positive"], 0),
    ("Respondents with value = governance", 8, r1["contrast_zero"], 0),
    ("Respondents with value < governance", 10, r1["contrast_negative"], 0),
    ("Cronbach's alpha, seven governance items", 0.93, r1["cronbach_alpha_governance"], 2),
    ("Value 4-5 and risk 1-2", 22, r1["value_4_5_risk_1_2"], 0),
    ("Value = 5", 38, r1["value_5"], 0),
    ("Pearson r, value vs strategic alignment", 0.59, r2["pearson_value"]["Strategic alignment"], 2),
    ("Spearman rho, value vs strategic alignment", 0.53, r2["spearman_value"]["Strategic alignment"], 2),
    ("Spearman rho, value vs governance score", 0.07, r2["spearman_value_governance"], 2),
    ("Spearman rho, value vs governance, value < 5", 0.15, r2["below_max_rho"], 2),
    ("Governance difference, high minus medium involvement", 0.04, r3["governance_diff_high_minus_medium"], 2),
    ("Contrast difference, high minus medium involvement", 0.79, r3["contrast_diff_high_minus_medium"], 2),
    ("Mann-Whitney p, contrast high vs medium", 0.007, r3["mannwhitney_contrast_p"], 3),
    ("Spearman rho, involvement vs value", 0.65, r3["rho_involvement_value"], 2),
    ("Spearman rho, involvement vs governance", 0.14, r3["rho_involvement_governance"], 2),
    ("Partial rho, value vs governance | involvement", -0.04, r3["partial_rho_value_governance_given_involvement"], 2),
    ("Eleven indicators: P1 / P2 / P3 sizes", "12/47/17", "/".join(str(t5.loc["eleven", f"P{i}_n"]) for i in (1, 2, 3)), None),
    ("Eight indicators: P1 / P2 / P3 sizes", "11/46/19", "/".join(str(t5.loc["eight", f"P{i}_n"]) for i in (1, 2, 3)), None),
    ("Seven indicators: P1 / P2 / P3 sizes", "16/41/19", "/".join(str(t5.loc["seven", f"P{i}_n"]) for i in (1, 2, 3)), None),
    ("Seven indicators: value in P2", 4.44, t5.loc["seven", "P2_value"], 2),
    ("ARI eleven vs eight", 0.872, r4["ari_eleven_eight"], 3),
    ("ARI eight vs seven", 0.813, r4["ari_eight_seven"], 3),
    ("Kruskal-Wallis H, value across seven-indicator profiles", 8.82, r4["seven_value_kruskal"]["H"], 2),
    ("Holm p, value P2 vs P1 (seven indicators)", 0.036, r4["seven_value_mannwhitney_holm"]["P2-P1"], 3),
    ("Holm p, value P2 vs P3 (seven indicators)", 0.040, r4["seven_value_mannwhitney_holm"]["P2-P3"], 3),
    ("OLS higher minus intermediate, unadjusted", -0.56, r4["ols_higher_minus_intermediate"]["unadjusted"][0], 2),
    ("OLS higher minus intermediate, adjusted", -0.38, r4["ols_higher_minus_intermediate"]["adjusted_for_involvement"][0], 2),
    ("OLS adjusted p (HC3)", 0.15, r4["ols_higher_minus_intermediate"]["adjusted_for_involvement"][1], 2),
    ("Bootstrap (300) median ARI, eight indicators", 0.835, r4["bootstrap_eight_300"]["median"], 3),
    ("K-medoids ARI", 0.472, r4["alternative_algorithms"]["kmedoids_ranks"], 3),
    ("Average linkage ARI, percentile ranks", 0.797, r4["alternative_algorithms"]["average_linkage_percentile_ranks"], 3),
    ("Average linkage ARI, min-max ranks", 0.423, r4["alternative_algorithms"]["average_linkage_minmax_ranks"], 3),
    ("PCA variance, components 1+2 (%)", 73.7, 100 * sum(r4["pca_variance"]), 1),
    ("Bootstrap (1,000) median ARI, eleven indicators", 0.835, r5["bootstrap_eleven_1000_median_ari"], 3),
    ("Ward ARI, eleven indicators", 0.652, r5["ward_ari_eleven"], 3),
    ("Chi-square, involvement", 18.21, t7.loc["Involvement in AI initiatives", "chi2"], 2),
    ("Holm p, data management", 0.027, t7.loc["Challenge: Data management", "p_holm"], 3),
    ("RF balanced accuracy", 0.957, r5["rf_balanced_accuracy"][0], 3),
    ("Tree balanced accuracy", 0.873, r5["tree_balanced_accuracy"][0], 3),
]
CIS = [
    ("95% CI mean value", [3.83, 4.34], r1["mean_value_ci"]),
    ("95% CI mean governance", [2.72, 3.10], r1["mean_governance_ci"]),
    ("95% CI mean contrast", [0.88, 1.46], r1["mean_contrast_ci"]),
    ("95% CI rho value vs governance", [-0.20, 0.31], r2["spearman_value_governance_ci"]),
    ("95% CI governance difference", [-0.35, 0.41], r3["governance_diff_ci"]),
    ("95% CI contrast difference", [0.21, 1.34], r3["contrast_diff_ci"]),
    ("95% CI rho involvement vs value", [0.46, 0.79], r3["rho_involvement_value_ci"]),
    ("95% CI partial rho", [-0.29, 0.22], r3["partial_rho_ci"]),
]

lines = ["# Reproduced results versus manuscript", "",
         "| Result | Manuscript | Reproduced | Match |", "|---|---|---|---|"]
failed = 0
for name, ms, val, dec in CHECKS:
    if dec is None:
        ok, shown = str(ms) == str(val), val
    else:
        shown = f"{val:.{dec}f}" if dec else f"{int(round(val))}"
        ok = shown == (f"{ms:.{dec}f}" if dec else f"{int(ms)}")
    failed += not ok
    lines.append(f"| {name} | {ms} | {shown} | {'yes' if ok else 'NO'} |")
lines += ["", "Bootstrap confidence intervals (tolerance 0.05; limits depend on the random draws):", "",
          "| Interval | Manuscript | Reproduced | Within tolerance |", "|---|---|---|---|"]
for name, ms, val in CIS:
    ok = all(abs(a - b) <= 0.05 for a, b in zip(ms, val))
    failed += not ok
    lines.append(f"| {name} | [{ms[0]:.2f}, {ms[1]:.2f}] | [{val[0]:.2f}, {val[1]:.2f}] | {'yes' if ok else 'NO'} |")
(OUT / "manuscript_check.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
sys.exit(1 if failed else 0)
