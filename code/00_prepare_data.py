"""Build the anonymized survey file from the raw questionnaire export.

The raw export is NOT part of this repository. This script documents exactly how
data/survey_responses.csv was produced from it:

- the submission timestamp and the cluster column added during the original analysis are dropped;
- the free-text professional profile is grouped into four categories;
- sectors with fewer than five respondents are grouped as "other";
- the multiple-response challenge question is split into one 0/1 column per option;
- items are renamed Q1-Q11 in questionnaire order; row order is preserved.

Usage: python code/00_prepare_data.py /path/to/raw_export.csv
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

PROFILE = {
    "Profesional Legal / Protección de Datos.": "legal_data_protection",
    "Profesional IT / Ciberseguridad.": "it_cybersecurity",
    "Directivo / Responsable de equipo": "manager_team_lead",
}
SECTOR = {
    "Finanzas.": "finance", "Tecnología.": "technology", "Servicios.": "services",
    "Industria.": "industry", "Automoción": "automotive",
}
INVOLVEMENT = {"Alto.": "high", "Medio.": "medium", "Bajo.": "low", "Ninguno.": "none"}
CHALLENGES = {
    "ch_governance": "Gobernanza.", "ch_leadership": "Liderazgo.", "ch_ethics": "Ético.",
    "ch_data_management": "Gestión de los datos.", "ch_culture": "Cultura organizativa.",
}


def main(raw_path):
    raw = pd.read_csv(raw_path, encoding="cp850")
    s = lambda i: raw.iloc[:, i].astype(str).str.strip()
    out = pd.DataFrame({"respondent_id": [f"R{i:02d}" for i in range(1, len(raw) + 1)]})
    out["profile_group"] = s(2).map(PROFILE).fillna("other")
    out["sector_group"] = s(3).map(SECTOR).fillna("other")
    out["involvement"] = s(4).map(INVOLVEMENT)
    assert out["involvement"].notna().all()
    for k in range(11):
        out[f"Q{k + 1}"] = raw.iloc[:, 5 + k].astype(int)
    options = s(16).str.split(r",\s*")
    for col, label in CHALLENGES.items():
        out[col] = options.apply(lambda xs: int(label in [x.strip() for x in xs]))
    known = set(CHALLENGES.values())
    out["ch_other"] = options.apply(lambda xs: int(any(x.strip() and x.strip() not in known for x in xs)))
    dest = ROOT / "data" / "survey_responses.csv"
    out.to_csv(dest, index=False)
    print(f"wrote {dest} ({len(out)} rows, {out.shape[1]} columns)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
