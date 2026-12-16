# From AI Adoption to Responsible Value Realization: Exploring the AI Value–Governance Gap

Data and code for the article by David López-López, Marc Bara Iniesta, Joan-Francesc Fondevila-Gascón
and Josep-Maria Marco-Simó (manuscript prepared for *Information Systems Frontiers*).

The study combines a survey of 76 professionals (February 2026) with ten semi-structured interviews.
This repository contains the anonymized survey data, the questionnaire, the code that reproduces the
quantitative results, and the interview guide.

## Contents

| Path | Content |
|---|---|
| `data/survey_responses.csv` | Anonymized survey responses (76 respondents, Q1–Q11, context variables, challenges). |
| `data/codebook.md` | Variable dictionary: column meanings, coding of involvement, items in the governance score. |
| `questionnaire/questionnaire_es.md` | Original Spanish wording of every question, with its mapping to Q1–Q11. |
| `questionnaire/questionnaire_en.md` | English translation. |
| `code/` | Analysis scripts (see below). |
| `outputs/` | Tables, figures and result files produced by the scripts. |
| `qualitative/` | Interview guide in Spanish and English, the themes reported in the article and two worked examples. |
| `CITATION.cff` | How to cite the article and this repository. |

## Reproducing the analysis

Requires Python 3.13. From the repository root:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python code/run_all.py
```

`run_all.py` runs the scripts below in order and finishes with `check_against_manuscript.py`, which
compares the reproduced values with those reported in the article and writes
`outputs/manuscript_check.md`. All random procedures use the seed 42 (`code/common.py`). The full run
takes a few minutes; most of the time goes to the permutation tests and the cross-validated models.

| Script | Produces | Article |
|---|---|---|
| `01_descriptives.py` | `table3_descriptives.csv`, `results_01_descriptives.json` | Section 3.2 (sample characteristics); Table 3; Section 4.1 (value–governance contrast, Cronbach's alpha, challenges) |
| `02_correlations.py` | `figure6_correlations.pdf`, `correlations_*.csv`, `results_02_correlations.json` | Figure 6; Section 4.2 |
| `03_involvement.py` | `table4_involvement.csv`, `results_03_involvement.json` | Table 4; Section 4.3 |
| `04_profiles.py` | `table5_profiles.csv`, `figure7_profiles_pca.pdf`, `profiles_by_spec.csv`, `results_04_profiles.json` | Table 5, Figure 7; Section 4.4 (adjusted Rand indices, bootstrap stability, K-medoids and hierarchical clustering, OLS with HC3 errors) |
| `05_validation_composition_ml.py` | `table6_cluster_validation.csv`, `table7_profile_composition.csv`, `indicator_importance.csv`, `figure8_decision_tree.pdf`, `results_05_validation_ml.json` | Tables 6–7, Figure 8; Sections 4.4–4.5 |
| `check_against_manuscript.py` | `manuscript_check.md` | Comparison with the reported values |
| `00_prepare_data.py` | `data/survey_responses.csv` | Documents how the anonymized file was built from the raw export (not included) |

Bootstrap confidence intervals are percentile intervals from 5,000 resamples. Their limits can differ
from the article in the second decimal because they depend on the random draws; the check script
accepts differences up to 0.05. All point estimates reproduce exactly.

## Software

Python 3.13.15, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.10.0, statsmodels 0.15.0,
matplotlib 3.11.2 (pinned in `requirements.txt`).

## Qualitative data

Interview notes, the complete coding records and consent forms are not included. They are available
from the corresponding author upon reasonable request, subject to participant confidentiality and
applicable data protection requirements.

## Licence

Code (`code/`): MIT licence (`LICENSE`). Data, questionnaire, qualitative material, outputs and
documentation: CC BY 4.0 (`LICENSE-DATA.md`).

## Citation

Please cite the article and this repository; citation metadata are in `CITATION.cff`.

## Contact

David López-López (corresponding author), david.lopez1@esade.edu
