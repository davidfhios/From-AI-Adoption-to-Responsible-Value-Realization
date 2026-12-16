"""Shared definitions: data loading, item labels, governance score, profiles, seeds."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "survey_responses.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

SEED = 42
N_BOOT = 5000

ITEMS = [f"Q{i}" for i in range(1, 12)]
LABELS = {
    "Q1": "Governance structures", "Q2": "Defined responsibilities", "Q3": "Leadership understanding",
    "Q4": "Strategic alignment", "Q5": "Ethical guidelines", "Q6": "Data governance",
    "Q7": "Responsible AI readiness", "Q8": "Cross-functional coordination", "Q9": "Risk assessment",
    "Q10": "Perceived AI business value", "Q11": "Organizational AI maturity",
}
GOVERNANCE = ["Q1", "Q2", "Q3", "Q5", "Q6", "Q8", "Q9"]  # seven-item governance score
SPECS = {
    "eleven": ITEMS,
    "eight": ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q8", "Q9"],
    "seven": GOVERNANCE,
}
INVOLVEMENT_ORDER = {"none": 0, "low": 1, "medium": 2, "high": 3}
CHALLENGES = {"ch_data_management": "Data management", "ch_governance": "Governance",
              "ch_culture": "Organizational culture", "ch_ethics": "Ethics", "ch_leadership": "Leadership"}
PROFILE_NAMES = {"P1": "Lower (P1)", "P2": "Intermediate (P2)", "P3": "Higher (P3)"}


def load():
    df = pd.read_csv(DATA)
    df["governance"] = df[GOVERNANCE].mean(axis=1)
    df["contrast"] = df["Q10"] - df["governance"]
    df["involvement_level"] = df["involvement"].map(INVOLVEMENT_ORDER)
    df["involvement_group"] = df["involvement"].replace({"low": "low_or_none", "none": "low_or_none"})
    return df


def kmeans_profiles(df, spec, k=3, seed=SEED):
    """K-means on standardized indicators; labels P1/P2/P3 ordered by mean governance score."""
    Z = StandardScaler().fit_transform(df[SPECS[spec]])
    lab = KMeans(k, n_init=50, random_state=seed).fit_predict(Z)
    if k != 3:
        return pd.Series(lab, index=df.index)
    order = df.groupby(lab)["governance"].mean().sort_values().index
    names = {c: f"P{i + 1}" for i, c in enumerate(order)}
    return pd.Series(lab, index=df.index).map(names)


def boot_ci(stat, *arrays, n_boot=N_BOOT, seed=SEED):
    """Percentile bootstrap 95% CI for stat(*arrays) resampling respondents."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(stat(*[np.asarray(a)[idx] for a in arrays]))
    return np.percentile(vals, [2.5, 97.5])


def save_table(df, name, index=False):
    df.to_csv(OUT / f"{name}.csv", index=index)
    return df
