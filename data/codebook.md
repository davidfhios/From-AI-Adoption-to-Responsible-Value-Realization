# Codebook: `survey_responses.csv`

76 rows (one per respondent), 21 columns, no missing values. Row order is the order of submission.
The file is produced from the raw questionnaire export by `code/00_prepare_data.py`.

| Column | Type | Values | Meaning |
|---|---|---|---|
| `respondent_id` | string | R01–R76 | Sequential identifier assigned for this file. |
| `profile_group` | category | `legal_data_protection` (19), `it_cybersecurity` (14), `manager_team_lead` (12), `other` (31) | Main professional profile. The three most frequent options are kept; all other answers (marketing, self-employed, consultant, administrative and individual open answers) are grouped as `other`. |
| `sector_group` | category | `finance` (23), `technology` (17), `services` (16), `industry` (9), `automotive` (5), `other` (6) | Main sector of activity. Sectors with fewer than five respondents are grouped as `other`. |
| `involvement` | ordinal | `high` (39), `medium` (29), `low` (5), `none` (3) | Level of contact with AI initiatives in the organization. Analyses use the numeric coding none = 0, low = 1, medium = 2, high = 3, and group comparisons combine `low` and `none`. |
| `Q1`–`Q11` | integer | 1–5 | Five-point items; wording in `questionnaire/`. |
| `ch_governance`, `ch_leadership`, `ch_ethics`, `ch_data_management`, `ch_culture` | 0/1 | 1 = selected | Options of the multiple-response question on challenges to responsible AI adoption. |
| `ch_other` | 0/1 | 1 = open answer | One respondent added an open answer ("Saber utilizarla"); the text is not included. |

## Derived measures (computed in `code/common.py`, not stored)

- **Governance score**: unweighted mean of the seven governance practices **Q1, Q2, Q3, Q5, Q6, Q8 and Q9** (structural: Q1–Q3; procedural: Q5, Q6, Q9; relational: Q8). Strategic alignment (Q4), responsible AI readiness (Q7), perceived AI business value (Q10) and overall maturity (Q11) are not part of it.
- **Value–governance contrast**: Q10 minus the governance score, per respondent.
- **Clustering specifications**: eleven indicators (Q1–Q11); eight indicators (Q1–Q6, Q8, Q9, i.e. without Q7, Q10, Q11); seven indicators (the governance score items, i.e. also without Q4).
- **Profiles**: K-means (k = 3) on the standardized indicators of each specification, labelled P1 (lower), P2 (intermediate) and P3 (higher) by their mean governance score.

## Columns removed from the raw export

- Submission timestamp.
- Free text of the profile and sector answers outside the categories above.
- The cluster label added during the first exploratory analysis (recomputed by the scripts).

## Disclosure review

The file contains no names, organizations, e-mail addresses, dates or free text. The only contextual
variables are three broad categories (profile group, sector group and level of involvement). Before
release we checked how many respondents share each combination: 3 of the 20 profile × sector
combinations, and 17 of the 37 profile × sector × involvement combinations, correspond to a single
respondent. Because the categories are broad and the file includes no identifying or organizational
information, these combinations do not allow a participant to be identified without prior knowledge of
who took part. The categories are kept because the analyses reported in the article
use them (sector percentages in Section 3.2, involvement in Section 4.3, profile composition in
Table 7).
