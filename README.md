# Customer Churn Prediction App

An interactive machine learning web app that predicts customer churn, built with
Python, Streamlit and scikit-learn, plus an **AI retention assistant** that
explains each high-risk customer with SHAP and uses Gemini to draft the reasons,
a retention offer and a personalised email.

## Quick start

```bash
pip install -r requirements.txt

# one-off: fetch the dataset (not vendored in the repo)
curl -L -o Customer-Churn-Records.csv \
  https://raw.githubusercontent.com/241111-Python/team9-p2/main/datasets/Customer-Churn-Records.csv

python train_model.py          # writes churn_pipeline.pkl + metrics + schema + SHAP background
                               # (add --basic for the six-column model)
streamlit run churn_app.py     # launch the app
```

Optional, for LLM-written retention plans (the app works without it):

```bash
export GEMINI_API_KEY=...            # or put it in .streamlit/secrets.toml
export GEMINI_MODEL=gemini-3.6-flash # optional, this is the default
```

Then verify everything works:

```bash
python -m pytest -v        # test_churn.py + test_retention.py, fully offline
```

## Project structure

```
churn_app.py            # Streamlit UI (the app entry point)
churn_core.py           # prediction logic, no Streamlit -- this is what the tests import
retention_assistant.py  # SHAP explanations, offer catalog, Gemini call, validation, fallback
train_model.py          # trains the model, writes the artifacts below
test_churn.py           # test suite, incl. regressions for every fixed bug
test_retention.py       # retention assistant tests (LLM mocked)

churn_pipeline.pkl      # fitted Pipeline: impute -> encode -> scale -> model
feature_schema.json     # feature list, training defaults, valid ranges, threshold
model_metrics.json      # measured test-set scores
shap_background.csv     # 100 training rows SHAP compares each customer against

sample_customers.csv    # 25 rows you can upload to try the app
notebooks/              # original Colab exploration notebooks
```

## How it works

All preprocessing lives **inside** the saved pipeline. The app selects and
renames columns, then hands raw values straight to `pipeline.predict_proba`.
It never scales or encodes anything itself, which is what makes training and
serving impossible to drift apart.

`feature_schema.json` drives the UI: the single-customer form, the expected
column list and the fallback defaults are all generated from it. Retrain with a
different feature set and the app follows automatically.

## AI retention assistant

The **Retention assistant** tab turns a score into an action plan for the
top-N highest-risk customers of an uploaded batch, or for the last customer
scored in the **Single customer** tab.

```
customer row ──> pipeline ──> churn probability
      │
      └──> SHAP (exact up to 10 features, 100 training rows as background)
              │  per-feature effect in percentage points
              ▼
        top 3 risk drivers ──> prompt ──> Gemini (JSON) ──> validate ──> plan
                                                  │ fails / no key
                                                  └──> deterministic template
```

For each customer it shows:

- a bar chart of how each feature moved their churn probability,
- **reasons** in plain English, built only from the top three SHAP drivers,
- a **retention offer** chosen from a fixed catalog,
- a short **email draft**,

and the whole plan downloads as `retention_plan.csv`.

**Guardrails**

| Risk | What stops it |
|---|---|
| Invented offers ("free iPhone") | `offer_id` must be one of the catalog ids (`OFFER_CATALOG` in `retention_assistant.py`); anything else fails validation |
| Invented reasons | the model must list `drivers_used`, and every one must be a driver it was given |
| Broken or partial JSON | validated with Pydantic; on any failure the template plan is used and the row is marked `Source: template` with the reason |
| No API key / quota / network error | same template fallback, so the tab always works |
| Personal data sent to the LLM | the surname is never in the prompt; the email uses a `{name}` placeholder filled in locally |
| Unfair targeting | `Gender` still appears in the SHAP chart for staff, but is never used as a reason or to choose an offer |

A feature that sits exactly at its typical (training-median) value is never
offered as a reason, even if SHAP gives it some credit through interactions:
"Balance = 97,819 (typical 97,819) raises risk" is not something anyone can act on.
When a key is set but Gemini fails, the tab shows a warning with the API's
error code (for example `403 PERMISSION_DENIED`), never the key.

### Live test status (15 Dec 2026)

- **Checked live:** the whole tab end to end in Chrome: scoring a customer,
  SHAP drivers and chart, the template plan, and the "used the template" warning.
  Also a scripted run on the 10 highest-risk rows of `sample_customers.csv`:
  plan time median 0.38 s per customer after SHAP (about 17 s for SHAP on 10
  customers on a laptop CPU), no surname or `Gender` in any prompt, every offer
  from the catalog.
- **Gemini path, checked live** with a free-tier key and
  `GEMINI_MODEL=gemini-3.5-flash-lite` on the same 10 customers: 9 plans came
  from Gemini and 1 fell back to the template on a `503 high demand` error, so
  the fallback was tested by accident too. LLM time per plan: median 2.8 s,
  max 7.0 s. Every offer came from the catalog, the 3 Low-risk customers got
  `NO_ACTION`, and no surname or `Gender` appeared in any prompt. That run
  showed the model writing the reasons as if to the customer ("Your age
  bracket...") and hinting at the balance in the email. The prompt now asks for
  third-person staff notes and bans personal data in the email; a re-run on 3
  customers confirmed both.

Example template plan for one of the sample customers (`15752342`, 99.9% churn
probability):

```
Top drivers: NumOfProducts = 3 (typical 1) raises churn risk by 33.3 pts;
             Age = 54 (typical 37) raises churn risk by 21.9 pts;
             IsActiveMember = 0 (typical 1) raises churn risk by 5.8 pts
Offer:       Loyalty reward bonus (LOYALTY_BONUS)
Email:       Dear Bradley, Thank you for banking with us. ... we are offering
             you: loyalty reward bonus. Bonus reward points for staying another
             12 months. ...
```

SHAP values are in probability space, so `base value + contributions = the
model's probability` exactly (checked by a test). The offer catalog is an
example; edit it to match the offers your retention team can actually make.

## Model performance

Measured on a held-out 20% test split by `train_model.py` — the app reads these
from `model_metrics.json` rather than displaying hard-coded numbers.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.730 | 0.406 | 0.672 | 0.506 | 0.778 |
| Random Forest | 0.854 | 0.653 | 0.617 | 0.634 | 0.874 |
| **XGBoost (shipped)** | 0.865 | 0.698 | 0.605 | **0.648** | **0.880** |

The shipped model uses 11 features: `Age`, `Tenure`, `Balance`,
`Satisfaction Score`, `EstimatedSalary`, `Gender`, `CreditScore`,
`NumOfProducts`, `IsActiveMember`, `HasCrCard`, `Geography`.

### Six-column model

`python train_model.py --basic` trains on only the first six columns. It is
much weaker:

| Feature set | Best model | ROC AUC | F1 |
|---|---|---|---|
| `--basic` | Logistic Regression | 0.762 | 0.510 |
| full (default, shipped) | XGBoost | **0.880** | **0.648** |

### Columns deliberately excluded

`Complain` correlates with the target at **r = 0.996** — it is recorded *after*
a customer churns. Training on it yields ~99.8% accuracy and a model that is
worthless in production. `CustomerId`, `RowNumber` and `Surname` are
identifiers. `train_model.py` refuses to start if any of them appear in the
feature set.

## CSV format for batch prediction

```csv
Gender,Age,Tenure,Balance,Satisfaction Score,EstimatedSalary,CreditScore,Geography,NumOfProducts,HasCrCard,IsActiveMember
Female,42,2,1115.0,2,101348.88,619,France,1,1,1
Male,36,1,0.0,1,112542.58,608,Spain,1,0,1
```

Column matching is tolerant of case and punctuation (`estimated salary`,
`AGE`, `satisfaction_score` all match). Missing columns fall back to
training-set medians and the app warns you before showing any predictions.
Extra columns such as `CustomerId` are carried through to the output but not
used as features.

## Deployment note

The Streamlit Cloud entry point must be set to **`churn_app.py`**.
(`train_model.py` used to contain the app; it is now the training script.)

## License

MIT License © SHRUTI
