"""Table 5, Figure 7 and the profile results of Section 4.4.

Outputs: outputs/table5_profiles.csv, outputs/figure7_profiles_pca.pdf/.png,
outputs/profiles_by_spec.csv (profile labels per respondent), outputs/results_04_profiles.json
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.patches import Ellipse
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from scipy.stats import kruskal, mannwhitneyu, rankdata
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from common import OUT, SEED, SPECS, PROFILE_NAMES, kmeans_profiles, load, save_table

COLORS = {"P1": "#4c72b0", "P2": "#dd8452", "P3": "#55a868"}


def bootstrap_stability(df, spec, reference, n_boot=300, seed=SEED):
    """Refit standardization and K-means on each resample, assign the original
    observations with the fitted model and compare with the reference partition."""
    X = df[SPECS[spec]].to_numpy(float)
    rng = np.random.default_rng(seed)
    aris = []
    for b in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        sc = StandardScaler().fit(X[idx])
        km = KMeans(3, n_init=50, random_state=seed).fit(sc.transform(X[idx]))
        aris.append(adjusted_rand_score(reference, km.predict(sc.transform(X))))
    return np.array(aris)


def rank_matrix(X, how):
    R = np.column_stack([rankdata(X[:, j]) for j in range(X.shape[1])])
    if how == "percentile":
        return R / len(R)
    if how == "minmax":
        return (R - R.min(0)) / (R.max(0) - R.min(0))
    return R


def k_medoids(D, k=3, n_init=50, seed=SEED, max_iter=100):
    """PAM-style alternating k-medoids on a precomputed distance matrix."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        med = rng.choice(len(D), k, replace=False)
        for _ in range(max_iter):
            lab = D[:, med].argmin(1)
            new = np.array([np.where(lab == c)[0][D[np.ix_(lab == c, lab == c)].sum(1).argmin()] for c in range(k)])
            if set(new) == set(med):
                break
            med = new
        cost = D[:, med].min(1).sum()
        if best is None or cost < best[0]:
            best = (cost, D[:, med].argmin(1))
    return best[1]


def main():
    df = load()
    profiles = pd.DataFrame({spec: kmeans_profiles(df, spec) for spec in SPECS})
    profiles.insert(0, "respondent_id", df["respondent_id"])
    profiles.to_csv(OUT / "profiles_by_spec.csv", index=False)

    rows = []
    for spec in SPECS:
        row = {"clustering_inputs": spec}
        for p in ("P1", "P2", "P3"):
            m = profiles[spec] == p
            row[f"{p}_n"] = int(m.sum())
            row[f"{p}_value"] = round(df.loc[m, "Q10"].mean(), 2)
        rows.append(row)
    t5 = save_table(pd.DataFrame(rows), "table5_profiles")

    p11 = profiles["eleven"]
    res = {
        "eleven_means_data_governance": df.groupby(p11)["Q6"].mean().round(2).to_dict(),
        "eleven_means_risk": df.groupby(p11)["Q9"].mean().round(2).to_dict(),
        "silhouette": {spec: {k: silhouette_score(StandardScaler().fit_transform(df[SPECS[spec]]),
                                                  KMeans(k, n_init=50, random_state=SEED).fit_predict(
                                                      StandardScaler().fit_transform(df[SPECS[spec]])))
                              for k in (2, 3)} for spec in SPECS},
        "ari_eleven_eight": adjusted_rand_score(profiles["eleven"], profiles["eight"]),
        "ari_eight_seven": adjusted_rand_score(profiles["eight"], profiles["seven"]),
    }

    # perceived value across the seven-indicator profiles
    p7 = profiles["seven"]
    H, p = kruskal(*[df.loc[p7 == g, "Q10"] for g in ("P1", "P2", "P3")])
    pairs = [("P2", "P1"), ("P2", "P3"), ("P1", "P3")]
    raw = [mannwhitneyu(df.loc[p7 == a, "Q10"], df.loc[p7 == b, "Q10"]).pvalue for a, b in pairs]
    res["seven_value_kruskal"] = {"H": H, "p": p}
    res["seven_value_mannwhitney_holm"] = dict(zip([f"{a}-{b}" for a, b in pairs], multipletests(raw, method="holm")[1]))

    # involvement composition and OLS (HC3) for the eight-indicator profiles
    p8 = profiles["eight"]
    res["eight_high_involvement"] = {g: f"{int(((p8 == g) & (df['involvement'] == 'high')).sum())} of {int((p8 == g).sum())}"
                                     for g in ("P1", "P2", "P3")}
    d = df.assign(profile=p8)
    m0 = smf.ols("Q10 ~ C(profile, Treatment('P2'))", d).fit(cov_type="HC3")
    # involvement entered as a four-category factor (none, low, medium, high)
    m1 = smf.ols("Q10 ~ C(profile, Treatment('P2')) + C(involvement)", d).fit(cov_type="HC3")
    term = "C(profile, Treatment('P2'))[T.P3]"
    res["ols_higher_minus_intermediate"] = {"unadjusted": [m0.params[term], m0.pvalues[term]],
                                            "adjusted_for_involvement": [m1.params[term], m1.pvalues[term]]}

    # stability and alternative algorithms
    aris = bootstrap_stability(df, "eight", profiles["eight"])
    res["bootstrap_eight_300"] = {"median": float(np.median(aris)), "mean": float(aris.mean())}
    # alternative algorithms on the eight-indicator specification, compared with its K-means partition:
    # Manhattan distances between ranked indicators (raw ranks, percentile ranks, min-max normalized ranks)
    X8 = df[SPECS["eight"]].to_numpy(float)
    alt = {"kmedoids_ranks": adjusted_rand_score(profiles["eight"], k_medoids(squareform(pdist(rank_matrix(X8, "raw"), "cityblock"))))}
    for how in ("percentile", "minmax"):
        hc = fcluster(linkage(pdist(rank_matrix(X8, how), "cityblock"), "average"), 3, "maxclust")
        alt[f"average_linkage_{how}_ranks"] = adjusted_rand_score(profiles["eight"], hc)
    res["alternative_algorithms"] = alt

    Z = StandardScaler().fit_transform(df[SPECS["eleven"]])
    pca = PCA(2).fit(Z)
    S = pca.transform(Z)
    res["pca_variance"] = pca.explained_variance_ratio_.tolist()
    (OUT / "results_04_profiles.json").write_text(json.dumps(res, indent=2, default=float))
    print(t5.to_string(index=False))
    print(json.dumps(res, indent=2, default=float))

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for g in ("P1", "P2", "P3"):
        m = (p11 == g).to_numpy()
        ax.scatter(S[m, 0], S[m, 1], s=22, alpha=0.75, color=COLORS[g], label=f"{PROFILE_NAMES[g]} (n={m.sum()})")
        c = S[m].mean(0)
        ax.scatter(*c, marker="x", s=90, color="black", lw=2)
        cov = np.cov(S[m].T)
        vals, vecs = np.linalg.eigh(cov)
        angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
        ax.add_patch(Ellipse(c, 4 * np.sqrt(vals[1]), 4 * np.sqrt(vals[0]), angle=angle,
                             fill=False, color=COLORS[g], lw=1.2))
    ax.set_xlabel(f"Principal component 1 ({100 * pca.explained_variance_ratio_[0]:.1f}% of variance)")
    ax.set_ylabel(f"Principal component 2 ({100 * pca.explained_variance_ratio_[1]:.1f}% of variance)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "figure7_profiles_pca.pdf")
    fig.savefig(OUT / "figure7_profiles_pca.png", dpi=200)


if __name__ == "__main__":
    main()
