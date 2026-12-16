"""Table 6 (internal validation), Table 7 (profile composition), Figure 8 (classification tree)
and the machine-learning profiling results of Sections 4.4-4.5.

Outputs: outputs/table6_cluster_validation.csv, outputs/table7_profile_composition.csv,
outputs/indicator_importance.csv, outputs/figure8_decision_tree.pdf/.png, outputs/results_05_validation_ml.json
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal, spearmanr
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from statsmodels.stats.multitest import multipletests

from common import CHALLENGES, ITEMS, LABELS, OUT, PROFILE_NAMES, SEED, SPECS, kmeans_profiles, load, save_table

N_PERM = 10_000
N_BOOT_CLUSTER = 1_000


def validation(df, prof):
    rows = []
    for spec, cols in SPECS.items():
        Z = StandardScaler().fit_transform(df[cols])
        for k in range(2, 6):
            lab = KMeans(k, n_init=50, random_state=SEED).fit_predict(Z)
            rows.append({"specification": spec, "k": k, "silhouette": round(silhouette_score(Z, lab), 3),
                         "davies_bouldin": round(davies_bouldin_score(Z, lab), 3),
                         "calinski_harabasz": round(calinski_harabasz_score(Z, lab), 2)})
    t6 = save_table(pd.DataFrame(rows), "table6_cluster_validation")
    two = {}
    for spec, cols in SPECS.items():
        Z = StandardScaler().fit_transform(df[cols])
        k2 = KMeans(2, n_init=50, random_state=SEED).fit_predict(Z)
        p = prof[spec]
        with_higher = k2[(p == "P3").to_numpy()][0]
        two[spec] = f"{int(((p == 'P2') & (k2 == with_higher)).sum())} of {int((p == 'P2').sum())}"
    Z = StandardScaler().fit_transform(df[SPECS["eleven"]])
    ref = prof["eleven"].to_numpy()
    rng = np.random.default_rng(SEED)
    aris = []
    for b in range(N_BOOT_CLUSTER):
        idx = rng.choice(len(Z), len(Z), replace=True)
        lab = KMeans(3, n_init=10, random_state=SEED + b + 1).fit_predict(Z[idx])
        aris.append(adjusted_rand_score(ref[idx], lab))
    ward = AgglomerativeClustering(3, linkage="ward").fit_predict(Z)
    return t6, {"two_cluster_intermediate_with_higher": two,
                "bootstrap_eleven_1000_median_ari": float(np.median(aris)),
                "ward_ari_eleven": adjusted_rand_score(ref, ward)}


def chi_square(df, prof):
    cl = prof["eleven"]
    variables = {
        "Involvement in AI initiatives": df["involvement_group"],
        "Professional background": df["profile_group"],
        "Sector": df["sector_group"].replace({"automotive": "industry"}),
    }
    variables |= {f"Challenge: {name}": df[col] for col, name in CHALLENGES.items()}
    rows_idx = pd.Categorical(cl).codes
    rows = []
    for name, var in variables.items():
        rng = np.random.default_rng(SEED)
        t = pd.crosstab(cl, var)
        chi2, _, dof, _ = chi2_contingency(t, correction=False)
        cols = pd.Categorical(var, categories=t.columns).codes

        def stat(c):
            o = np.zeros(t.shape)
            np.add.at(o, (rows_idx, c), 1)
            e = o.sum(1, keepdims=True) * o.sum(0, keepdims=True) / o.sum()
            return ((o - e) ** 2 / e).sum()

        perm = np.array([stat(rng.permutation(cols)) for _ in range(N_PERM)])
        p = (np.sum(perm >= chi2 - 1e-12) + 1) / (N_PERM + 1)
        v = np.sqrt(chi2 / (len(df) * (min(t.shape) - 1)))
        rows.append({"characteristic": name, "chi2": round(chi2, 2), "df": dof, "p_permutation": p,
                     "cramers_v": round(v, 2)})
    t7 = pd.DataFrame(rows)
    ch = t7["characteristic"].str.startswith("Challenge")
    t7.loc[ch, "p_holm"] = multipletests(t7.loc[ch, "p_permutation"], method="holm")[1].round(3)
    t7["p_permutation"] = t7["p_permutation"].round(3)
    save_table(t7, "table7_profile_composition")
    shares = {name: {p: f"{int(df.loc[cl == p, col].sum())} of {int((cl == p).sum())}" for p in ("P1", "P2", "P3")}
              for col, name in CHALLENGES.items()}
    legal = df["profile_group"] == "legal_data_protection"
    high = df["involvement"] == "high"
    return t7, {"challenge_selected_by_profile": shares,
                "legal_by_profile": {p: int((legal & (cl == p)).sum()) for p in ("P1", "P2", "P3")},
                "high_involvement_by_profile": {p: f"{int((high & (cl == p)).sum())} of {int((cl == p).sum())}"
                                                for p in ("P1", "P2", "P3")}}


def ml_profiling(df, prof):
    X = df[ITEMS].rename(columns=LABELS)
    y = prof["eleven"]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    rf = RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=SEED, n_jobs=-1)
    dt = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=SEED)
    acc_rf = cross_val_score(rf, X, y, cv=cv, scoring="balanced_accuracy")
    acc_dt = cross_val_score(dt, X, y, cv=cv, scoring="balanced_accuracy")
    perm = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        m = RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=SEED, n_jobs=-1)
        m.fit(X.iloc[tr], y.iloc[tr])
        perm.append(permutation_importance(m, X.iloc[te], y.iloc[te], n_repeats=30, random_state=SEED,
                                           scoring="balanced_accuracy").importances_mean)
    imp = pd.DataFrame({"impurity": rf.fit(X, y).feature_importances_,
                        "permutation": np.mean(perm, axis=0)}, index=X.columns)
    order = ["P1", "P2", "P3"]
    imp["kruskal_eta2_H"] = [(kruskal(*[X.loc[y == g, c] for g in order])[0] - 2) / (len(X) - 3) for c in X.columns]
    for c in ["impurity", "permutation", "kruskal_eta2_H"]:
        imp[f"rank_{c}"] = imp[c].rank(ascending=False).astype(int)
    imp = imp.sort_values("impurity", ascending=False).round(4)
    imp.to_csv(OUT / "indicator_importance.csv")
    dt.fit(X, y)
    draw_tree(dt, X, y)
    return {"rf_balanced_accuracy": [acc_rf.mean(), acc_rf.std()],
            "tree_balanced_accuracy": [acc_dt.mean(), acc_dt.std()],
            "spearman_kw_vs_impurity": spearmanr(imp["kruskal_eta2_H"], imp["impurity"]).correlation,
            "spearman_kw_vs_permutation": spearmanr(imp["kruskal_eta2_H"], imp["permutation"]).correlation,
            "importance_ranks": imp[["rank_impurity", "rank_permutation", "rank_kruskal_eta2_H"]].to_dict("index")}


def draw_tree(dt, X, y):
    t = dt.tree_
    names = list(X.columns)
    path = dt.decision_path(X)
    counts = {n: y[path[:, n].toarray().ravel() == 1].value_counts().reindex(["P1", "P2", "P3"]).fillna(0).astype(int)
              for n in range(t.node_count)}
    fill = {"P1": "#c9d6e8", "P2": "#f3d9a4", "P3": "#cfe3c3"}

    def leaves(n):
        return 1 if t.children_left[n] == -1 else leaves(t.children_left[n]) + leaves(t.children_right[n])

    pos = {}

    def layout(n, depth, x0, x1):
        pos[n] = ((x0 + x1) / 2, -depth)
        if t.children_left[n] != -1:
            l, r = t.children_left[n], t.children_right[n]
            xm = x0 + (x1 - x0) * leaves(l) / (leaves(l) + leaves(r))
            layout(l, depth + 1, x0, xm)
            layout(r, depth + 1, xm, x1)

    layout(0, 0, 0, 1)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.axis("off")
    for n, (x, yy) in pos.items():
        c = counts[n]
        cnt = f"{c['P1']} / {c['P2']} / {c['P3']}"
        if t.children_left[n] != -1:
            f = names[t.feature[n]]
            f = f.replace(" ", "\n", 1) if len(f) > 16 else f
            txt, fc = f"{f} ≤ {int(np.floor(t.threshold[n]))}?\nn = {c.sum()}\n{cnt}", "white"
            for ch, lab in [(t.children_left[n], "yes"), (t.children_right[n], "no")]:
                cx, cy = pos[ch]
                ax.annotate("", xy=(cx, cy + 0.22), xytext=(x, yy - 0.22),
                            arrowprops=dict(arrowstyle="-", color="0.35", lw=0.9))
                ax.text((x + cx) / 2 + (0.012 if lab == "no" else -0.012), (yy + cy) / 2, lab,
                        ha="left" if lab == "no" else "right", va="center", fontsize=9, color="0.1")
        else:
            maj = c.idxmax()
            txt, fc = PROFILE_NAMES[maj].replace(" (", "\n(") + f"\nn = {c.sum()}\n{cnt}", fill[maj]
        ax.text(x, yy, txt, ha="center", va="center", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.35", fc=fc, ec="0.4", lw=0.8))
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(min(p[1] for p in pos.values()) - 0.5, 0.5)
    fig.tight_layout()
    fig.savefig(OUT / "figure8_decision_tree.pdf")
    fig.savefig(OUT / "figure8_decision_tree.png", dpi=200)


def main():
    df = load()
    prof = pd.DataFrame({spec: kmeans_profiles(df, spec) for spec in SPECS})
    t6, r1 = validation(df, prof)
    t7, r2 = chi_square(df, prof)
    r3 = ml_profiling(df, prof)
    res = r1 | r2 | r3
    (OUT / "results_05_validation_ml.json").write_text(json.dumps(res, indent=2, default=float))
    print(t6.to_string(index=False))
    print(t7.to_string(index=False))
    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
