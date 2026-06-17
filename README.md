# Probability of Default Predictions — Discrete-Time Hazard Models and the Basel III Output Floor

Survival-analysis PD models on 4.4 million Freddie Mac mortgages, feeding a
Basel III output-floor study. Three models — logistic regression, random
forest and XGBoost — are fitted on a loan-year panel and produce **true
conditional 1-year PDs**, the quantity Basel paragraph 285 actually requires.

## The business question

Banks can compute mortgage capital two ways: the **Standardised Approach
(SA)**, which assigns risk weights purely by loan-to-value ratio, and the
**Internal Ratings-Based (IRB)** approach, which uses the bank's own
estimates of default probability. Because IRB capital falls steeply for
high-quality borrowers, Basel III caps the benefit: total IRB risk-weighted
assets may not fall below **72.5% of the SA figure** — the *output floor*.

This project asks: **who does the output floor actually bind on?** The
answer, consistent across all three PD models:

- For **subprime and near-prime** borrowers, IRB capital is roughly **double**
  SA capital — the floor is irrelevant.
- For **super-prime (FICO 760+)** borrowers, IRB capital is only **56–65%**
  of SA capital — the floor binds and forces capital back up.

<img width="1409" height="735" alt="fig_h1_agg_ratio_comparison" src="https://github.com/user-attachments/assets/b3191023-d43e-4d27-babd-6fe4a56a527a" />


The floor is therefore not a uniform backstop. It is a targeted surcharge on
exactly the borrowers banks consider safest, with the binding pattern fully
predictable from borrower credit score at origination.

# Probability of Default Predictions — Discrete-Time Hazard Models and the Basel III Output Floor

Survival-analysis PD models on 4.4 million Freddie Mac mortgages, feeding a
Basel III output-floor study. Three models — logistic regression, random
forest and XGBoost — are fitted on a loan-year panel and produce **true
conditional 1-year PDs**, the quantity Basel paragraph 285 actually requires.

## The business question

Banks can compute mortgage capital two ways: the **Standardised Approach
(SA)**, which assigns risk weights purely by loan-to-value ratio, and the
**Internal Ratings-Based (IRB)** approach, which uses the bank's own
estimates of default probability. Because IRB capital falls steeply for
high-quality borrowers, Basel III caps the benefit: total IRB risk-weighted
assets may not fall below **72.5% of the SA figure** — the *output floor*.

This project asks: **who does the output floor actually bind on?** The
answer, consistent across all three PD models:

- For **subprime and near-prime** borrowers, IRB capital is roughly **double**
  SA capital — the floor is irrelevant.
- For **super-prime (FICO 760+)** borrowers, IRB capital is only **56–65%**
  of SA capital — the floor binds and forces capital back up.

The floor is therefore not a uniform backstop. It is a targeted surcharge on
exactly the borrowers banks consider safest, with the binding pattern fully
predictable from borrower credit score at origination.

## What is new versus the freddie-mac-basel project

The companion study (https://github.com/afarukyilmaz/freddie-mac-basel)
modelled `ever_defaulted` on one row per loan — a *cumulative* PD over a
6.7–10.7 year window — and converted it to a 1-year horizon with a constant
hazard approximation. This project changes the unit of observation instead:

1. **Panel structure** — one row per loan per year of loan age
   (20.1M loan-years from 4.46M loans).
2. **Target** — `defaulted_this_year`: default in year *t* given survival to
   year *t* (a discrete-time hazard), not `ever_defaulted`.
3. **PD interpretation** — model output *is* a conditional 1-year PD.
   No horizon adjustment exists anywhere in the pipeline.
4. **Three models** compared on identical features, split and calibration.
5. **SHAP explainability** for the tree models.
6. **Hazard curves** by loan age show *when* loans default, not just whether.
7. **Aggregate floor ratios** (sum of IRB RWA / sum of SA RWA) — the floor is
   a portfolio-level rule; means of per-loan ratios have no regulatory meaning.

## Data

[Freddie Mac Single-Family Loan-Level Dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset),
origination vintages 2015, 2017 and 2019 (all quarters), monthly performance
through September 2025.

- 4,464,305 loans after cleaning (FICO, LTV, DTI, UPB, rate all valid)
- 20,081,064 loan-year panel rows; 215,671 default events (1.07% annual rate)
- Default definition: 90+ days past due, REO acquisition, or zero-balance
  code 03/09 (foreclosure / charge-off)

## Model results (held-out test set, after Platt calibration)

| Metric | Logistic | Random forest | XGBoost |
|---|---|---|---|
| AUC-ROC | 0.737 | 0.748 | **0.766** |
| Gini | 0.474 | 0.496 | **0.532** |
| KS statistic | 0.354 | 0.371 | **0.398** |
| Brier score | 0.0105 | 0.0105 | 0.0105 |
| Log-loss | 0.0554 | 0.0550 | **0.0542** |
| Mean predicted PD | 1.073% | 1.067% | 1.068% |
| Actual event rate | 1.074% | 1.074% | 1.074% |

XGBoost discriminates best; all three are essentially perfectly calibrated
(mean predicted PD within 1bp of the observed rate). The tree models also
recover the empirical hazard hump (default risk peaking around year 3 of
loan life), which a linear logistic term in loan age cannot.

## Output floor results (LGD = 20%)

Aggregate IRB/SA RWA ratio by FICO band — floor binds below 0.725:

| FICO band | Logistic | Random forest | XGBoost |
|---|---|---|---|
| <620 (subprime) | 2.40 | 1.94 | 2.05 |
| 620–659 (near-prime) | 2.02 | 1.82 | 1.91 |
| 660–719 (prime) | 1.44 | 1.38 | 1.35 |
| 720–759 (prime+) | 0.99 | 0.99 | 1.00 |
| **760+ (super-prime)** | **0.65** | **0.56** | **0.61** |
| Portfolio | 0.95 | 0.89 | 0.91 |

The monotone decline from subprime to super-prime — and the floor binding
only in the super-prime band — is robust to the choice of PD model and to
LGD assumptions from 10% to 25% (see `notebooks/02_output_floor_analysis.ipynb`).

## Methodology in one paragraph

Monthly performance records are aggregated to loan-age years; a year is a
default year if any month in it hits the default definition, and observation
stops at the first default (later years are dropped; never-defaulted loans
are right-censored, which discrete-time hazard models handle natively). A
classifier on this panel estimates P(default in year t | survived to t) from
origination features (FICO, LTV, DTI, UPB, note rate) plus the loan-age-year
index that carries the baseline hazard. Class imbalance is handled with
balanced weights and repaired by Platt scaling, keeping ranking intact while
restoring the probability scale. Each loan's year-1 hazard becomes its
point-in-time 1-year PD in the Basel IRB formula (R=0.15, PD floor 3bp,
99.9% confidence, 1.06 scaling); SA risk weights come from the Basel III
LTV table; floor ratios are aggregate sums at band and portfolio level.
Full details in [docs/methodology.md](docs/methodology.md).

## Repository layout

```
config.py                          paths, columns, Basel constants
main.py                            run the full pipeline end to end
src/
  load_origination.py              clean origination data (one row per loan)
  build_panel.py                   build the loan-year hazard panel
  models/
    hazard_common.py               shared split / calibration / metrics
    logistic_hazard.py             discrete-time logistic hazard
    random_forest_hazard.py        random forest hazard + SHAP
    xgboost_hazard.py              XGBoost hazard + SHAP
  rwa_sa.py                        Basel III SA risk weights (Table 12)
  rwa_irb.py                       Basel IRB supervisory formula
  compute_rwa.py                   floor ratios for all three models
  quality_checks.py                end-of-pipeline quality gates
notebooks/
  01_model_comparison.ipynb        ROC, calibration, hazard curves
  02_output_floor_analysis.ipynb   H1/H2 tests, LGD robustness
outputs/                           figures and result tables
docs/methodology.md                full methodological notes
```

## Setup and pipeline

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Raw Freddie Mac files are expected at the path set in config.py (DATA_RAW)

python main.py                      # full pipeline (data → models → RWA)
python src/quality_checks.py        # six automated quality gates

jupyter nbconvert --to notebook --execute --inplace notebooks/01_model_comparison.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_output_floor_analysis.ipynb
```

Raw data (~18 GB) and all processed parquet/model files are excluded from
the repository by `.gitignore`.

## Regulatory sources

- [BCBS — Basel III: Finalising post-crisis reforms (Dec 2017)](https://www.bis.org/bcbs/publ/d424.htm) — revised SA (Table 12) and the 72.5% output floor
- [BCBS — Basel II framework (Jun 2006)](https://www.bis.org/publ/bcbs128.htm) — IRB retail formula (¶328–330) and PD requirements (¶285)
- [BIS — The Basel Framework, consolidated](https://www.bis.org/basel_framework/)

---

*Research project for a dissertation on the distributional effects of the
Basel III output floor. Not investment or regulatory advice.*
![Uploading image.png…]()


## What is new versus the companion project

The companion study ([freddie-mac-basel](https://github.com/afarukyilmaz/freddie-mac-basel))
modelled `ever_defaulted` on one row per loan — a *cumulative* PD over a
6.7–10.7 year window — and converted it to a 1-year horizon with a constant
hazard approximation. This project changes the unit of observation instead:

1. **Panel structure** — one row per loan per year of loan age
   (20.1M loan-years from 4.46M loans).
2. **Target** — `defaulted_this_year`: default in year *t* given survival to
   year *t* (a discrete-time hazard), not `ever_defaulted`.
3. **PD interpretation** — model output *is* a conditional 1-year PD.
   No horizon adjustment exists anywhere in the pipeline.
4. **Three models** compared on identical features, split and calibration.
5. **SHAP explainability** for the tree models.
6. **Hazard curves** by loan age show *when* loans default, not just whether.
7. **Aggregate floor ratios** (sum of IRB RWA / sum of SA RWA) — the floor is
   a portfolio-level rule; means of per-loan ratios have no regulatory meaning.

## Data

[Freddie Mac Single-Family Loan-Level Dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset),
origination vintages 2015, 2017 and 2019 (all quarters), monthly performance
through September 2025.

- 4,464,305 loans after cleaning (FICO, LTV, DTI, UPB, rate all valid)
- 20,081,064 loan-year panel rows; 215,671 default events (1.07% annual rate)
- Default definition: 90+ days past due, REO acquisition, or zero-balance
  code 03/09 (foreclosure / charge-off)

## Model results (held-out test set, after Platt calibration)

| Metric | Logistic | Random forest | XGBoost |
|---|---|---|---|
| AUC-ROC | 0.737 | 0.748 | **0.766** |
| Gini | 0.474 | 0.496 | **0.532** |
| KS statistic | 0.354 | 0.371 | **0.398** |
| Brier score | 0.0105 | 0.0105 | 0.0105 |
| Log-loss | 0.0554 | 0.0550 | **0.0542** |
| Mean predicted PD | 1.073% | 1.067% | 1.068% |
| Actual event rate | 1.074% | 1.074% | 1.074% |

XGBoost discriminates best; all three are essentially perfectly calibrated
(mean predicted PD within 1bp of the observed rate). The tree models also
recover the empirical hazard hump (default risk peaking around year 3 of
loan life), which a linear logistic term in loan age cannot.

## Output floor results (LGD = 20%)

Aggregate IRB/SA RWA ratio by FICO band — floor binds below 0.725:

| FICO band | Logistic | Random forest | XGBoost |
|---|---|---|---|
| <620 (subprime) | 2.40 | 1.94 | 2.05 |
| 620–659 (near-prime) | 2.02 | 1.82 | 1.91 |
| 660–719 (prime) | 1.44 | 1.38 | 1.35 |
| 720–759 (prime+) | 0.99 | 0.99 | 1.00 |
| **760+ (super-prime)** | **0.65** | **0.56** | **0.61** |
| Portfolio | 0.95 | 0.89 | 0.91 |

The monotone decline from subprime to super-prime — and the floor binding
only in the super-prime band — is robust to the choice of PD model and to
LGD assumptions from 10% to 25% (see `notebooks/02_output_floor_analysis.ipynb`).

## Methodology in one paragraph

Monthly performance records are aggregated to loan-age years; a year is a
default year if any month in it hits the default definition, and observation
stops at the first default (later years are dropped; never-defaulted loans
are right-censored, which discrete-time hazard models handle natively). A
classifier on this panel estimates P(default in year t | survived to t) from
origination features (FICO, LTV, DTI, UPB, note rate) plus the loan-age-year
index that carries the baseline hazard. Class imbalance is handled with
balanced weights and repaired by Platt scaling, keeping ranking intact while
restoring the probability scale. Each loan's year-1 hazard becomes its
point-in-time 1-year PD in the Basel IRB formula (R=0.15, PD floor 3bp,
99.9% confidence, 1.06 scaling); SA risk weights come from the Basel III
LTV table; floor ratios are aggregate sums at band and portfolio level.
Full details in [docs/methodology.md](docs/methodology.md).

## Repository layout

```
config.py                          paths, columns, Basel constants
main.py                            run the full pipeline end to end
src/
  load_origination.py              clean origination data (one row per loan)
  build_panel.py                   build the loan-year hazard panel
  models/
    hazard_common.py               shared split / calibration / metrics
    logistic_hazard.py             discrete-time logistic hazard
    random_forest_hazard.py        random forest hazard + SHAP
    xgboost_hazard.py              XGBoost hazard + SHAP
  rwa_sa.py                        Basel III SA risk weights (Table 12)
  rwa_irb.py                       Basel IRB supervisory formula
  compute_rwa.py                   floor ratios for all three models
  quality_checks.py                end-of-pipeline quality gates
notebooks/
  01_model_comparison.ipynb        ROC, calibration, hazard curves
  02_output_floor_analysis.ipynb   H1/H2 tests, LGD robustness
outputs/                           figures and result tables
docs/methodology.md                full methodological notes
```

## Setup and pipeline

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Raw Freddie Mac files are expected at the path set in config.py (DATA_RAW)

python main.py                      # full pipeline (data → models → RWA)
python src/quality_checks.py        # six automated quality gates

jupyter nbconvert --to notebook --execute --inplace notebooks/01_model_comparison.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_output_floor_analysis.ipynb
```

Raw data (~18 GB) and all processed parquet/model files are excluded from
the repository by `.gitignore`.

## Regulatory sources

- [BCBS — Basel III: Finalising post-crisis reforms (Dec 2017)](https://www.bis.org/bcbs/publ/d424.htm) — revised SA (Table 12) and the 72.5% output floor
- [BCBS — Basel II framework (Jun 2006)](https://www.bis.org/publ/bcbs128.htm) — IRB retail formula (¶328–330) and PD requirements (¶285)
- [BIS — The Basel Framework, consolidated](https://www.bis.org/basel_framework/)

---

*Research project for a dissertation on the distributional effects of the
Basel III output floor. Not investment or regulatory advice.*
