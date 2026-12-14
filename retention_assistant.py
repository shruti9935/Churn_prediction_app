"""
AI retention assistant: turns a churn score into an action plan.

For one customer it:
  1. explains the prediction with SHAP (which features pushed the churn
     probability up or down, measured in percentage points),
  2. asks Gemini for plain-English reasons, a retention offer and an email
     draft -- grounded only in the top SHAP drivers and restricted to a fixed
     offer catalog,
  3. validates the JSON that comes back, and falls back to a deterministic
     template when there is no API key or the model's answer fails validation.

No Streamlit here, so everything is unit-testable. The customer's surname is
never sent to the LLM: the email uses a {name} placeholder filled in locally.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

BACKGROUND_PATH = "shap_background.csv"
KEY_ENV = "GEMINI_API_KEY"
MODEL_ENV = "GEMINI_MODEL"
DEFAULT_MODEL = "gemini-3.6-flash"
TOP_K = 3

# Protected attributes still count in the SHAP explanation shown to staff, but
# are never offered as a "reason" or used to choose an offer: a customer must
# not get a different deal, or an email, because of their gender.
SENSITIVE_FEATURES = {"Gender"}

# --------------------------------------------------------------------------
# Offer catalog. The LLM may only pick an id from this list, so it cannot
# promise a discount the bank does not offer. Edit this to match the real
# retention budget; `drivers` says which risk drivers each offer addresses.
# --------------------------------------------------------------------------
OFFER_CATALOG = {
    "SERVICE_RECOVERY_CALL": {
        "name": "Priority service-recovery call",
        "description": "A senior agent calls within 48 hours to resolve open issues.",
        "drivers": ["Satisfaction Score"],
    },
    "NEW_CUSTOMER_CHECKIN": {
        "name": "New-customer check-in",
        "description": "A guided walkthrough of the account and a named point of contact.",
        "drivers": ["Tenure"],
    },
    "LOYALTY_BONUS": {
        "name": "Loyalty reward bonus",
        "description": "Bonus reward points for staying another 12 months.",
        "drivers": ["Tenure", "NumOfProducts", "IsActiveMember"],
    },
    "SAVINGS_RATE_BOOST": {
        "name": "Savings rate boost",
        "description": "A higher interest rate on savings balances for 12 months.",
        "drivers": ["Balance", "EstimatedSalary"],
    },
    "FINANCIAL_PLANNING_SESSION": {
        "name": "Free financial planning session",
        "description": "A one-to-one session with an advisor on goals and products.",
        "drivers": ["Age", "EstimatedSalary", "Balance", "CreditScore"],
    },
    "FEE_WAIVER": {
        "name": "Six-month fee waiver",
        "description": "Account and card fees waived for six months.",
        "drivers": ["HasCrCard", "NumOfProducts", "Geography"],
    },
    "NO_ACTION": {
        "name": "No offer (monitor only)",
        "description": "Risk is low; keep in regular communications.",
        "drivers": [],
    },
}
OFFER_IDS = tuple(OFFER_CATALOG)


# --------------------------------------------------------------------------
# SHAP explanations
# --------------------------------------------------------------------------
def load_background(schema: dict, directory=".") -> pd.DataFrame:
    """Training rows saved by train_model.py, or the schema defaults as one row."""
    path = Path(directory) / BACKGROUND_PATH
    features = schema["features"]
    if path.exists():
        bg = pd.read_csv(path)
        if all(f in bg.columns for f in features):
            return bg[features]
    return pd.DataFrame([schema["defaults"]])[features]


class Explainer:
    """
    SHAP values in probability space for the whole pipeline.

    SHAP needs numbers, so categorical columns are encoded to integer codes on
    the way in and decoded back to labels before the pipeline sees them. The
    pipeline still owns all real preprocessing.
    """

    def __init__(self, pipeline, schema: dict, background: pd.DataFrame):
        import shap  # heavy import, kept out of module load

        self.pipeline = pipeline
        self.features = list(schema["features"])
        self.categories = {
            c: list(schema["categories"].get(c, [])) for c in schema["categorical"]
        }
        bg = self._encode(background[self.features])
        masker = shap.maskers.Independent(bg, max_samples=len(bg))
        self._explainer = shap.Explainer(
            self._predict, masker, feature_names=self.features, algorithm="auto"
        )

    def _encode(self, X: pd.DataFrame) -> np.ndarray:
        out = X.copy()
        for col, cats in self.categories.items():
            lookup = {str(c): float(i) for i, c in enumerate(cats)}
            out[col] = out[col].map(lambda v: lookup.get(str(v), np.nan))
        return out.astype(float).to_numpy()

    def _decode(self, arr: np.ndarray) -> pd.DataFrame:
        X = pd.DataFrame(arr, columns=self.features)
        for col, cats in self.categories.items():
            X[col] = X[col].map(
                lambda v: cats[int(v)] if pd.notna(v) and 0 <= int(v) < len(cats) else np.nan
            ).astype("object")
        return X

    def _predict(self, arr: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(self._decode(arr))[:, 1]

    def explain(self, X: pd.DataFrame):
        """Return (base_value, contributions DataFrame), one row per customer."""
        result = self._explainer(self._encode(X[self.features]))
        values = pd.DataFrame(result.values, columns=self.features, index=X.index)
        base = float(np.ravel(result.base_values)[0])
        return base, values


@dataclass
class Driver:
    feature: str
    value: object
    typical: object
    impact_pts: float  # change in churn probability, percentage points

    @property
    def direction(self) -> str:
        return "raises" if self.impact_pts > 0 else "lowers"

    def describe(self) -> str:
        return (
            f"{self.feature} = {_fmt(self.value)} (typical {_fmt(self.typical)}) "
            f"{self.direction} churn risk by {abs(self.impact_pts):.1f} pts"
        )


def _fmt(v) -> str:
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        if pd.isna(v):
            return "missing"
        return f"{v:,.0f}" if abs(v) >= 100 or float(v).is_integer() else f"{v:,.2f}"
    return str(v)


def _same(value, typical) -> bool:
    if typical is None or pd.isna(value):
        return False
    try:
        return abs(float(value) - float(typical)) < 1e-9
    except (TypeError, ValueError):
        return str(value) == str(typical)


def top_drivers(row: pd.Series, contributions: pd.Series, schema: dict, k=TOP_K):
    """
    The k actionable features that raised risk the most (falling back to the
    largest absolute effects if none raised it). Sensitive features are skipped.
    """
    usable = contributions.drop(labels=[f for f in SENSITIVE_FEATURES if f in contributions.index])
    # A feature sitting at its typical value can still get SHAP credit through
    # interactions, but "Balance = 97,819 (typical 97,819) raises risk" is not
    # a reason anyone can act on, so such features are not offered as drivers.
    typical = schema.get("defaults", {})
    usable = usable[[not _same(row[f], typical.get(f)) for f in usable.index]] if len(usable) else usable
    order = usable.sort_values(ascending=False)
    picked = [f for f in order.index if order[f] > 0][:k] or list(
        usable.abs().sort_values(ascending=False).index[:k]
    )
    return [
        Driver(
            feature=f,
            value=row[f],
            typical=schema["defaults"].get(f),
            impact_pts=round(float(contributions[f]) * 100, 1),
        )
        for f in picked
    ]


# --------------------------------------------------------------------------
# The plan: schema, prompt, LLM call, validation, fallback
# --------------------------------------------------------------------------
class RetentionPlan(BaseModel):
    reasons: list[str] = Field(min_length=1, max_length=TOP_K)
    drivers_used: list[str] = Field(min_length=1, max_length=TOP_K)
    offer_id: Literal[OFFER_IDS]  # anything outside the catalog fails validation
    offer_rationale: str = Field(min_length=1, max_length=400)
    email_subject: str = Field(min_length=1, max_length=120)
    email_body: str = Field(min_length=1, max_length=1500)


class GroundingError(ValueError):
    """The model cited a driver it was not given."""


@dataclass
class CustomerCase:
    customer_ref: str  # id shown in the UI/CSV; never sent to the LLM
    name: str | None  # filled into the email locally; never sent to the LLM
    probability: float
    risk: str
    drivers: list[Driver] = field(default_factory=list)


SYSTEM_PROMPT = """You are a retention analyst at a retail bank.
You write a short, factual retention plan for ONE customer.

Rules:
- Base every reason ONLY on the risk drivers listed. Do not invent other causes,
  do not mention the model, SHAP, probabilities as decimals or "AI".
- Reasons are notes for the bank's retention team, not for the customer: write
  them in the third person ("The customer holds 3 products, ..."), never "you".
- The email must not mention the customer's age, balance, salary, credit score,
  location or any other personal data, and must not say why they were chosen.
- drivers_used must list the exact feature names from the drivers you used.
- offer_id MUST be one id from the offer catalog. Pick the offer whose
  "drivers" best match the top driver. Use NO_ACTION only for Low risk.
- The email is from the bank to the customer: warm, under 120 words, no
  pressure tactics, no numbers about risk, and it must start with "Dear {name},"
  exactly (keep the {name} placeholder).
- Reply with JSON only."""


def build_prompt(case: CustomerCase) -> str:
    catalog = {
        oid: {"name": o["name"], "description": o["description"], "drivers": o["drivers"]}
        for oid, o in OFFER_CATALOG.items()
    }
    drivers = "\n".join(f"- {d.describe()}" for d in case.drivers)
    return (
        f"Churn risk: {case.risk} ({case.probability * 100:.0f}% probability)\n\n"
        f"Top risk drivers (from SHAP, largest first):\n{drivers}\n\n"
        f"Offer catalog:\n{json.dumps(catalog, indent=2)}\n\n"
        "Return JSON with keys: reasons (list of 1-3 strings), drivers_used "
        "(list of feature names), offer_id, offer_rationale, email_subject, email_body."
    )


def parse_plan(raw: str, case: CustomerCase) -> RetentionPlan:
    """Validate the model's JSON and check it only cites drivers it was given."""
    text = raw.strip()
    if text.startswith("```"):  # tolerate a fenced reply
        text = text.strip("`")
        text = text[text.find("{"):]
    plan = RetentionPlan.model_validate_json(text)
    allowed = {d.feature for d in case.drivers}
    stray = [f for f in plan.drivers_used if f not in allowed]
    if stray:
        raise GroundingError(f"plan cites drivers it was not given: {stray}")
    return plan


def template_plan(case: CustomerCase) -> RetentionPlan:
    """Deterministic plan used without an API key or when the LLM output fails."""
    if case.risk == "Low":
        offer_id = "NO_ACTION"
    else:
        offer_id = next(
            (
                oid
                for d in case.drivers
                for oid, o in OFFER_CATALOG.items()
                if d.feature in o["drivers"]
            ),
            "SERVICE_RECOVERY_CALL",
        )
    offer = OFFER_CATALOG[offer_id]
    reasons = [d.describe() for d in case.drivers]
    body = (
        "Dear {name},\n\nThank you for banking with us. We would like to make "
        f"sure your account still works well for you, so we are offering you: "
        f"{offer['name'].lower()}. {offer['description']}\n\n"
        "Reply to this email or call us and we will set it up.\n\nKind regards,\n"
        "Customer Relationships Team"
    )
    return RetentionPlan(
        reasons=reasons,
        drivers_used=[d.feature for d in case.drivers],
        offer_id=offer_id,
        offer_rationale=(
            f"Matched to the top risk driver ({case.drivers[0].feature})."
            if case.drivers and offer_id != "NO_ACTION"
            else "Low risk: no incentive needed."
        ),
        email_subject="A little something to thank you for banking with us",
        email_body=body,
    )


def api_key(secrets=None) -> str | None:
    """GEMINI_API_KEY from Streamlit secrets (if given) or the environment."""
    if secrets is not None:
        try:
            if secrets.get(KEY_ENV):
                return str(secrets[KEY_ENV])
        except Exception:  # no secrets.toml at all
            pass
    return os.environ.get(KEY_ENV) or None


def _call_gemini(prompt: str, key: str, model: str | None = None) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=key)
    response = client.models.generate_content(
        model=model or os.environ.get(MODEL_ENV, DEFAULT_MODEL),
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.3,
            response_mime_type="application/json",
        ),
    )
    return response.text or ""


def _describe_error(exc: Exception) -> str:
    """Short, key-free reason for a failed API call, e.g. '403 PERMISSION_DENIED'."""
    code, status = getattr(exc, "code", None), getattr(exc, "status", None)
    if code or status:
        return " ".join(str(x) for x in (code, status) if x)
    return type(exc).__name__


def generate_plan(case: CustomerCase, key: str | None = None, llm=None) -> dict:
    """
    Build the retention plan for one customer.

    `llm` is a callable(prompt) -> str, injectable for tests; by default the
    Gemini API is used when a key is available. Returns a flat dict ready for
    display or a CSV row, with `source` = "gemini" or "template".
    """
    if llm is None and key:
        llm = lambda p: _call_gemini(p, key)  # noqa: E731

    plan, source, note = None, "template", "" if (llm or key) else "no API key"
    if llm is not None:
        try:
            plan = parse_plan(llm(build_prompt(case)), case)
            source = "gemini"
        except (ValidationError, GroundingError, ValueError) as exc:
            note = f"LLM output rejected ({type(exc).__name__}); used template"
        except Exception as exc:  # network, quota, auth
            note = f"LLM call failed ({_describe_error(exc)}); used template"
    if plan is None:
        plan = template_plan(case)

    name = case.name or "Customer"
    return {
        "Customer": case.customer_ref,
        "Churn Probability (%)": round(case.probability * 100, 1),
        "Risk": case.risk,
        "Top drivers": "; ".join(d.describe() for d in case.drivers),
        "Reasons": " | ".join(plan.reasons),
        "Offer ID": plan.offer_id,
        "Offer": OFFER_CATALOG[plan.offer_id]["name"],
        "Offer rationale": plan.offer_rationale,
        "Email subject": plan.email_subject,
        "Email body": plan.email_body.replace("{name}", str(name)),
        "Source": source,
        "Note": note,
    }


def build_cases(
    data: pd.DataFrame, X: pd.DataFrame, probs, explainer: Explainer, schema: dict,
    risk_fn, top_n: int = 10,
):
    """Explain the top_n highest-risk rows and wrap each as a CustomerCase."""
    probs = np.asarray(probs)
    order = np.argsort(-probs)[:top_n]
    idx = X.index[order]
    _, contribs = explainer.explain(X.loc[idx])
    cases = []
    for i, pos in zip(idx, order):
        ref = data.loc[i, "CustomerId"] if "CustomerId" in data.columns else f"row {pos + 1}"
        name = data.loc[i, "Surname"] if "Surname" in data.columns else None
        p = float(probs[pos])
        cases.append(
            CustomerCase(
                customer_ref=str(ref),
                name=None if pd.isna(name) else str(name),
                probability=p,
                risk=risk_fn(p),
                drivers=top_drivers(X.loc[i], contribs.loc[i], schema),
            )
        )
    return cases, contribs
